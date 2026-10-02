"""
exp_virtual_drift.py: Benchmark pure virtual drift adaptation across Coloured MNIST,
Electricity, and Covertype using Knowledge Distillation and Prior-Constrained Replay.
"""
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from common import (
    DEVICE, MLPClassifier, generate_dirichlet_bags, 
    loss_prop_matching, build_q_matrix, loss_ul_surrogate,
    PriorReplayBuffer, evaluate_model,
    get_virtual_coloured_mnist, get_tabular_elec2, get_tabular_covertype
)

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
KD_SWEEP = [0.001, 0.05, 0.10]
REPLAY_SWEEP = [0.0, 0.5, 1.0]

DATASETS = {
    "Coloured_MNIST_Virtual": lambda: get_virtual_coloured_mnist(),
    "Electricity_Virtual": lambda: get_tabular_elec2(apply_real_drift=False),
    "Covertype_Virtual": lambda: get_tabular_covertype(apply_real_drift=False)
}

def train_virtual_task(model, prev_model, replay_buffer, X, z, pi_matrix,
                       loss_type="prop", epochs=10, lr=1e-3, tau=2.0, 
                       lambda_kd=0.0, gamma_replay=0.0):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    num_bags = pi_matrix.shape[0]
    q_matrix = build_q_matrix(pi_matrix).to(DEVICE) if loss_type == "ul" else None

    rep_x, rep_z, rep_pi = replay_buffer.sample()
    has_replay = (rep_x is not None and gamma_replay > 0)
    if has_replay:
        rep_x, rep_z = rep_x.to(DEVICE), rep_z.to(DEVICE)
        rep_q = build_q_matrix(rep_pi).to(DEVICE) if loss_type == "ul" else None

    loader = DataLoader(TensorDataset(X, z), batch_size=128, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, bz in loader:
            bx, bz = bx.to(DEVICE), bz.to(DEVICE)
            optimizer.zero_grad()
            logits = model(bx)

            # 1. Base Surrogate Weak Loss
            if loss_type == "prop":
                loss = loss_prop_matching(logits, bz, pi_matrix)
            else:
                loss = loss_ul_surrogate(logits, bz, q_matrix)

            # 2. Knowledge Distillation Loss
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx)
                kd = (tau**2) * F.kl_div(
                    F.log_softmax(logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction='batchmean'
                )
                loss += lambda_kd * kd

            # 3. Prior-Constrained Replay Loss
            if has_replay:
                r_logits = model(rep_x)
                if loss_type == "prop":
                    r_loss = loss_prop_matching(r_logits, rep_z, rep_pi)
                else:
                    r_loss = loss_ul_surrogate(r_logits, rep_z, rep_q)
                loss += gamma_replay * r_loss

            loss.backward()
            optimizer.step()

    replay_buffer.push(X, z, pi_matrix)
    return model

def run_oracle(tasks, in_dim, num_classes, seed):
    """Oracle Joint Upper Bound (Fully Supervised on all 3 domains)."""
    torch.manual_seed(seed)
    all_x = torch.cat([t[0] for t in tasks], dim=0)
    all_y = torch.cat([t[1] for t in tasks], dim=0)
    loader = DataLoader(TensorDataset(all_x, all_y), batch_size=128, shuffle=True)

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

def run_specialised(tasks, in_dim, num_classes, seed):
    """Fully Supervised Specialised on each task independently."""
    torch.manual_seed(seed)
    models = []
    for tx, ty, _ in tasks:
        m = MLPClassifier(in_dim, num_classes).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(tx, ty), batch_size=128, shuffle=True)
        for _ in range(12):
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

    for d_name, d_fn in DATASETS.items():
        print(f"\n>>> Running Virtual Drift Benchmark: {d_name}")
        tasks, in_dim, num_classes = d_fn()

        # Run Standard Baselines Across Seeds
        for seed in SEEDS:
            # Oracle
            oracle_m = run_oracle(tasks, in_dim, num_classes, seed)
            t1_acc = evaluate_model(oracle_m, tasks[0][0], tasks[0][1])
            t2_acc = evaluate_model(oracle_m, tasks[1][0], tasks[1][1])
            t3_acc = evaluate_model(oracle_m, tasks[2][0], tasks[2][1])
            results.append({
                "Dataset": d_name, "Loss": "Supervised", "Method": "Oracle_Joint",
                "Lambda_KD": 0.0, "Gamma_Replay": 0.0, "Seed": seed,
                "Task1_Acc": t1_acc, "Task2_Acc": t2_acc, "Task3_Acc": t3_acc,
                "Stream_Mean": (t1_acc + t2_acc + t3_acc) / 3.0
            })

            # Specialised
            spec_models = run_specialised(tasks, in_dim, num_classes, seed)
            s1 = evaluate_model(spec_models[0], tasks[0][0], tasks[0][1])
            s2 = evaluate_model(spec_models[1], tasks[1][0], tasks[1][1])
            s3 = evaluate_model(spec_models[2], tasks[2][0], tasks[2][1])
            results.append({
                "Dataset": d_name, "Loss": "Supervised", "Method": "Specialised_Per_Task",
                "Lambda_KD": 0.0, "Gamma_Replay": 0.0, "Seed": seed,
                "Task1_Acc": s1, "Task2_Acc": s2, "Task3_Acc": s3,
                "Stream_Mean": (s1 + s2 + s3) / 3.0
            })

        # Run LLP Parameter Sweeps
        for loss_type in LOSSES:
            for l_kd in KD_SWEEP:
                for g_rep in REPLAY_SWEEP:
                    for seed in SEEDS:
                        torch.manual_seed(seed)
                        model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                        prev_model = None
                        replay_buf = PriorReplayBuffer(max_bags_per_task=5)

                        for t_idx, (tx, ty, tprior) in enumerate(tasks):
                            X_cat, y_cat, z_cat, pi = generate_dirichlet_bags(
                                tx, ty, tprior, num_classes=num_classes, seed=seed
                            )
                            model = train_virtual_task(
                                model, prev_model, replay_buf, X_cat, z_cat, pi,
                                loss_type=loss_type, lambda_kd=l_kd, gamma_replay=g_rep
                            )
                            prev_model = copy.deepcopy(model)
                            prev_model.eval()

                        # Evaluate Retention Matrix
                        acc1 = evaluate_model(model, tasks[0][0], tasks[0][1])
                        acc2 = evaluate_model(model, tasks[1][0], tasks[1][1])
                        acc3 = evaluate_model(model, tasks[2][0], tasks[2][1])
                        mean_acc = (acc1 + acc2 + acc3) / 3.0

                        results.append({
                            "Dataset": d_name, "Loss": loss_type, "Method": "LLP_Virtual_Continual",
                            "Lambda_KD": l_kd, "Gamma_Replay": g_rep, "Seed": seed,
                            "Task1_Acc": acc1, "Task2_Acc": acc2, "Task3_Acc": acc3,
                            "Stream_Mean": mean_acc
                        })
                        print(f"[{d_name}] Loss: {loss_type} | KD: {l_kd} | Replay: {g_rep} | Seed: {seed} -> Mean: {mean_acc:.2f}%")

    df = pd.DataFrame(results)
    df.to_csv("./results/exp_virtual_drift_results.csv", index=False)
    print("\nResults successfully saved to ./results/exp_virtual_drift_results.csv")

if __name__ == "__main__":
    main()