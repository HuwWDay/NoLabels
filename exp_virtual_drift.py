"""
exp_virtual_drift.py: Benchmark pure virtual drift adaptation across Coloured MNIST,
Electricity (ELEC2), and Forest Covertype using Temporal Knowledge Distillation
and Task-Grouped Prior-Constrained Replay, evaluated on held-out test splits.
"""

import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from common import (
    DEVICE,
    MLPClassifier,
    generate_dirichlet_bags,
    iter_whole_bag_batches,
    loss_prop_matching,
    build_q_matrix,
    loss_ul_surrogate,
    PriorReplayBuffer,
    evaluate_model,
    get_mnist_stream,
    get_tabular_elec2,
    get_tabular_covertype,
)

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
KD_SWEEP = [0.001, 0.05, 0.10]
REPLAY_SWEEP = [0.0, 0.5, 1.0]

DATASETS = {
    "Coloured_MNIST_Virtual": {
        "loader": lambda seed: get_mnist_stream(is_coloured=True, virtual_hue_shift=True, seed=seed),
        "num_bags": 25,
    },
    "Electricity_Virtual": {
        "loader": lambda seed: get_tabular_elec2(flip_rate=0.0, seed=seed),
        "num_bags": 10,
    },
    "Covertype_Virtual": {
        "loader": lambda seed: get_tabular_covertype(num_classes_drift=0, flip_rate=0.0, seed=seed),
        "num_bags": 10,
    },
}


def train_virtual_task(
    model,
    prev_model,
    replay_buffer,
    X,
    z,
    pi_matrix,
    task_id,
    loss_type="prop",
    epochs=40,
    lr=1e-3,
    tau=2.0,
    lambda_kd=0.0,
    gamma_replay=0.0,
    seed=42,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 97 * task_id)

    num_bags = pi_matrix.shape[0]
    bags_per_batch = max(2, num_bags // 5)  # ~5 optimizer steps per epoch
    bag_weights = torch.tensor([(z == k).sum().item() for k in range(num_bags)], dtype=torch.float32)
    q_matrix = build_q_matrix(pi_matrix, bag_weights).to(DEVICE) if loss_type == "ul" else None

    has_replay = (not replay_buffer.is_empty()) and (gamma_replay > 0)
    empty_active = torch.zeros(len(X), dtype=torch.bool)

    for _ in range(epochs):
        model.train()
        for batch_mask in iter_whole_bag_batches(z, empty_active, bags_per_batch, rng):
            bx = X[batch_mask].to(DEVICE)
            bz = z[batch_mask].to(DEVICE)

            optimizer.zero_grad()
            logits = model(bx)

            # 1. Base LLP weak supervision loss on intact bags
            if loss_type == "prop":
                loss = loss_prop_matching(logits, bz, pi_matrix)
            else:
                loss = loss_ul_surrogate(logits, bz, q_matrix)

            # 2. Temporal knowledge distillation
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx)
                kd = (tau ** 2) * F.kl_div(
                    F.log_softmax(logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction="batchmean",
                )
                loss = loss + lambda_kd * kd

            # 3. Task-grouped prior-constrained replay
            if has_replay:
                grouped = replay_buffer.sample_grouped(max_bags_per_task_step=bags_per_batch)
                r_loss_sum = torch.tensor(0.0, device=DEVICE)
                for rx, rz, rpi, rw in grouped:
                    rx, rz = rx.to(DEVICE), rz.to(DEVICE)
                    r_logits = model(rx)
                    if loss_type == "prop":
                        r_loss_sum = r_loss_sum + loss_prop_matching(r_logits, rz, rpi)
                    else:
                        rq = build_q_matrix(rpi, rw).to(DEVICE)
                        r_loss_sum = r_loss_sum + loss_ul_surrogate(r_logits, rz, rq)
                loss = loss + gamma_replay * (r_loss_sum / max(len(grouped), 1))

            loss.backward()
            optimizer.step()

    replay_buffer.push(X, z, pi_matrix, task_id=task_id)
    return model


def run_oracle(train_tasks, in_dim, num_classes, seed):
    """Fully supervised joint upper bound trained on all 3 train splits."""
    torch.manual_seed(seed)
    all_x = torch.cat([t[0] for t in train_tasks], dim=0)
    all_y = torch.cat([t[1] for t in train_tasks], dim=0)
    loader = DataLoader(TensorDataset(all_x, all_y), batch_size=128, shuffle=True, drop_last=(len(all_x) % 128 == 1))

    model = MLPClassifier(in_dim, num_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(15):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(model(bx), by).backward()
            opt.step()
    return model


def run_specialised(train_tasks, in_dim, num_classes, seed):
    """Fully supervised models trained independently on each task's train split."""
    torch.manual_seed(seed)
    models = []
    for tx, ty in train_tasks:
        m = MLPClassifier(in_dim, num_classes).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(tx, ty), batch_size=128, shuffle=True, drop_last=(len(tx) % 128 == 1))
        for _ in range(15):
            m.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                F.cross_entropy(m(bx), by).backward()
                opt.step()
        models.append(m)
    return models


def main():
    results = []
    os.makedirs("./results", exist_ok=True)

    for d_name, cfg in DATASETS.items():
        print(f"\n>>> Running Virtual Drift Benchmark: {d_name} (K={cfg['num_bags']})")

        # Supervised Upper Bounds on Held-Out Test Splits
        for seed in SEEDS:
            train_tasks, test_tasks, in_dim, num_classes, _ = cfg["loader"](seed)

            oracle_m = run_oracle(train_tasks, in_dim, num_classes, seed)
            t1_acc = evaluate_model(oracle_m, test_tasks[0][0], test_tasks[0][1])
            t2_acc = evaluate_model(oracle_m, test_tasks[1][0], test_tasks[1][1])
            t3_acc = evaluate_model(oracle_m, test_tasks[2][0], test_tasks[2][1])
            results.append({
                "Dataset": d_name, "Loss": "Supervised", "Method": "Oracle_Joint",
                "Lambda_KD": 0.0, "Gamma_Replay": 0.0, "Seed": seed,
                "Task1_Acc": t1_acc, "Task2_Acc": t2_acc, "Task3_Acc": t3_acc,
                "Stream_Mean": (t1_acc + t2_acc + t3_acc) / 3.0,
            })

            spec_models = run_specialised(train_tasks, in_dim, num_classes, seed)
            s1 = evaluate_model(spec_models[0], test_tasks[0][0], test_tasks[0][1])
            s2 = evaluate_model(spec_models[1], test_tasks[1][0], test_tasks[1][1])
            s3 = evaluate_model(spec_models[2], test_tasks[2][0], test_tasks[2][1])
            results.append({
                "Dataset": d_name, "Loss": "Supervised", "Method": "Specialised_Per_Task",
                "Lambda_KD": 0.0, "Gamma_Replay": 0.0, "Seed": seed,
                "Task1_Acc": s1, "Task2_Acc": s2, "Task3_Acc": s3,
                "Stream_Mean": (s1 + s2 + s3) / 3.0,
            })

        # LLP Continual Regularisation Sweep
        for loss_type in LOSSES:
            for l_kd in KD_SWEEP:
                for g_rep in REPLAY_SWEEP:
                    for seed in SEEDS:
                        torch.manual_seed(seed)
                        train_tasks, test_tasks, in_dim, num_classes, _ = cfg["loader"](seed)

                        model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                        prev_model = None
                        replay_buf = PriorReplayBuffer(max_bags_per_task=5, seed=seed)

                        for t_idx, (tx, ty) in enumerate(train_tasks):
                            X_cat, _, z_cat, pi = generate_dirichlet_bags(
                                tx,
                                ty,
                                num_bags=cfg["num_bags"],
                                bag_size=100,
                                num_classes=num_classes,
                                seed=seed + 1000 * t_idx,
                            )
                            model = train_virtual_task(
                                model,
                                prev_model,
                                replay_buf,
                                X_cat,
                                z_cat,
                                pi,
                                task_id=t_idx,
                                loss_type=loss_type,
                                lambda_kd=l_kd,
                                gamma_replay=g_rep,
                                seed=seed,
                            )
                            prev_model = copy.deepcopy(model)
                            prev_model.eval()

                        acc1 = evaluate_model(model, test_tasks[0][0], test_tasks[0][1])
                        acc2 = evaluate_model(model, test_tasks[1][0], test_tasks[1][1])
                        acc3 = evaluate_model(model, test_tasks[2][0], test_tasks[2][1])
                        mean_acc = (acc1 + acc2 + acc3) / 3.0

                        results.append({
                            "Dataset": d_name, "Loss": loss_type, "Method": "LLP_Virtual_Continual",
                            "Lambda_KD": l_kd, "Gamma_Replay": g_rep, "Seed": seed,
                            "Task1_Acc": acc1, "Task2_Acc": acc2, "Task3_Acc": acc3,
                            "Stream_Mean": mean_acc,
                        })
                        print(
                            f"[{d_name}] {loss_type:4s} | KD:{l_kd:5.3f} Rep:{g_rep:3.1f} | "
                            f"S:{seed} -> T1:{acc1:5.2f}% Mean:{mean_acc:5.2f}%"
                        )

        pd.DataFrame(results).to_csv("./results/exp_virtual_drift_results.csv", index=False)

    print("\nVirtual drift results saved to ./results/exp_virtual_drift_results.csv")


if __name__ == "__main__":
    main()