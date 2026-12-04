"""
exp_total_drift.py: Total Concept Drift Benchmark combining continuous covariate
shift with spatially coherent real drift across Coloured MNIST, ELEC2, and Covertype.
Evaluates Knowledge Distillation (on unlabeled instances), Task-Grouped Prior Replay,
and Discrepancy-Guided Active Medoids on held-out test splits.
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
    adjust_bag_priors_for_active,
    iter_whole_bag_batches,
    loss_prop_matching,
    build_q_matrix,
    loss_ul_surrogate,
    PriorReplayBuffer,
    select_active_indices,
    evaluate_model,
    get_mnist_stream,
    get_tabular_elec2,
    get_tabular_covertype,
)

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
KD_SWEEP = [0.01, 0.05]
REPLAY_SWEEP = [0.0, 0.5]
BUDGET_FRACTIONS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.20, 0.50, 1.0]

STRATEGIES = [
    "random",
    "global_medoids",
    "bagged_medoids_naive",
    "bagged_medoids_ranked",
    "bagged_medoids_threshold",
    "bagged_medoids_threshold_ranked",
]


def train_total_drift_task(
    model,
    prev_model,
    replay_buffer,
    X,
    y,
    z,
    pi_matrix,
    task_id,
    loss_type="prop",
    strategy="bagged_medoids_naive",
    budget_fraction=0.0,
    num_cells=25,
    epochs=40,
    lr=1e-3,
    tau=2.0,
    lambda_kd=0.05,
    gamma_replay=0.5,
    eta_proto=1.0,
    seed=42,
):
    """
    Unified continual adaptation under total drift:
    - Weak supervision on intact remaining bags with adjusted priors
    - Active prototype cross-entropy on queried medoids
    - Temporal KD restricted to unlabeled instances (does not fight active corrections)
    - Task-grouped prior-constrained replay on historical bags
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 97 * task_id)

    N = len(X)
    budget_count = int(np.round(budget_fraction * N))
    act_idx = select_active_indices(
        strategy, model, X, z, pi_matrix, budget_count, num_cells=num_cells, seed=seed
    )

    active_mask = torch.zeros(N, dtype=torch.bool)
    if len(act_idx) > 0:
        active_mask[act_idx] = True

    num_bags = pi_matrix.shape[0]
    bags_per_batch = max(2, num_bags // 5)
    has_replay = (not replay_buffer.is_empty()) and (gamma_replay > 0)

    def _compute_replay_loss():
        grouped = replay_buffer.sample_grouped(max_bags_per_task_step=bags_per_batch)
        r_sum = torch.tensor(0.0, device=DEVICE)
        for rx, rz, rpi, rw in grouped:
            rx, rz = rx.to(DEVICE), rz.to(DEVICE)
            r_logits = model(rx)
            if loss_type == "prop":
                r_sum = r_sum + loss_prop_matching(r_logits, rz, rpi)
            else:
                rq = build_q_matrix(rpi, rw).to(DEVICE)
                r_sum = r_sum + loss_ul_surrogate(r_logits, rz, rq)
        return r_sum / max(len(grouped), 1)

    # Fully supervised budget (B = 100%)
    if active_mask.all():
        loader = DataLoader(
            TensorDataset(X, y), batch_size=128, shuffle=True, drop_last=(N % 128 == 1)
        )
        for _ in range(15):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(bx), by)
                if has_replay:
                    loss = loss + gamma_replay * _compute_replay_loss()
                loss.backward()
                optimizer.step()
        replay_buffer.push(X, z, pi_matrix, task_id=task_id)
        return model

    # Adjust unlabeled bag priors for removed active points
    pi_unlab, unlab_weights = adjust_bag_priors_for_active(z, y, active_mask, pi_matrix)
    q_unlab = build_q_matrix(pi_unlab, unlab_weights).to(DEVICE) if loss_type == "ul" else None

    act_x = X[active_mask]
    act_y = y[active_mask]
    has_active = len(act_x) > 0

    for _ in range(epochs):
        model.train()
        for batch_mask in iter_whole_bag_batches(z, active_mask, bags_per_batch, rng):
            bx_unlab = X[batch_mask].to(DEVICE)
            bz_unlab = z[batch_mask].to(DEVICE)

            optimizer.zero_grad()

            if has_active:
                if len(act_x) > 128:
                    sub = rng.choice(len(act_x), size=128, replace=False)
                    bx_act = act_x[sub].to(DEVICE)
                    by_act = act_y[sub].to(DEVICE)
                else:
                    bx_act = act_x.to(DEVICE)
                    by_act = act_y.to(DEVICE)

                logits_all = model(torch.cat([bx_unlab, bx_act], dim=0))
                n_u = len(bx_unlab)
                logits_unlab = logits_all[:n_u]
                logits_act = logits_all[n_u:]
            else:
                logits_unlab = model(bx_unlab)
                logits_act = None

            # 1. Weak supervision on remaining unlabeled bags
            if loss_type == "prop":
                loss = loss_prop_matching(logits_unlab, bz_unlab, pi_unlab)
            else:
                loss = loss_ul_surrogate(logits_unlab, bz_unlab, q_unlab)

            # 2. Supervised active prototype loss
            if logits_act is not None:
                loss = loss + eta_proto * F.cross_entropy(logits_act, by_act)

            # 3. Temporal KD on unlabeled stream instances only
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx_unlab)
                kd = (tau ** 2) * F.kl_div(
                    F.log_softmax(logits_unlab / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction="batchmean",
                )
                loss = loss + lambda_kd * kd

            # 4. Task-grouped historical bag replay
            if has_replay:
                loss = loss + gamma_replay * _compute_replay_loss()

            loss.backward()
            optimizer.step()

    replay_buffer.push(X, z, pi_matrix, task_id=task_id)
    return model


def main():
    results = []
    os.makedirs("./results", exist_ok=True)

    drift_scenarios = [
        {"regime": "Intensity_2_Classes", "classes": 2, "rate": 0.20},
        {"regime": "Intensity_2_Classes", "classes": 2, "rate": 0.50},
        {"regime": "Intensity_2_Classes", "classes": 2, "rate": 1.00},
        {"regime": "Spread_20pct_Rate", "classes": 4, "rate": 0.20},
        {"regime": "Spread_20pct_Rate", "classes": 6, "rate": 0.20},
    ]

    dataset_specs = [
        ("Coloured_MNIST_Total", 25, 25),
        ("Electricity_Total", 10, 15),
        ("Covertype_Total", 10, 15),
    ]

    for d_name, num_bags, num_cells in dataset_specs:
        print(f"\n=======================================================")
        print(f" RUNNING TOTAL DRIFT BENCHMARK: {d_name} (K={num_bags})")
        print(f"=======================================================")

        for drift_cfg in drift_scenarios:
            regime = drift_cfg["regime"]
            k_cls = drift_cfg["classes"]
            p_flip = drift_cfg["rate"]

            if d_name == "Electricity_Total" and k_cls > 2:
                continue

            for loss_type in LOSSES:
                for l_kd in KD_SWEEP:
                    for g_rep in REPLAY_SWEEP:
                        for strat in STRATEGIES:
                            for frac in BUDGET_FRACTIONS:
                                if frac == 0.0 and strat != "bagged_medoids_naive":
                                    continue

                                for seed in SEEDS:
                                    torch.manual_seed(seed)

                                    if d_name == "Coloured_MNIST_Total":
                                        train_tasks, test_tasks, in_dim, num_classes, total_flip_pct = get_mnist_stream(
                                            is_coloured=True,
                                            virtual_hue_shift=True,
                                            num_classes_drift=k_cls,
                                            flip_rate=p_flip,
                                            seed=seed,
                                        )
                                    elif d_name == "Electricity_Total":
                                        train_tasks, test_tasks, in_dim, num_classes, total_flip_pct = get_tabular_elec2(
                                            flip_rate=p_flip, seed=seed
                                        )
                                    else:
                                        train_tasks, test_tasks, in_dim, num_classes, total_flip_pct = get_tabular_covertype(
                                            num_classes_drift=k_cls, flip_rate=p_flip, seed=seed
                                        )

                                    model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                                    prev_model = None
                                    replay_buf = PriorReplayBuffer(max_bags_per_task=5, seed=seed)

                                    for t_idx, (tx, ty) in enumerate(train_tasks):
                                        X_cat, y_cat, z_cat, pi = generate_dirichlet_bags(
                                            tx,
                                            ty,
                                            num_bags=num_bags,
                                            bag_size=100,
                                            num_classes=num_classes,
                                            seed=seed + 1000 * t_idx,
                                        )
                                        b_frac = frac if t_idx == 2 else 0.0
                                        model = train_total_drift_task(
                                            model,
                                            prev_model,
                                            replay_buf,
                                            X_cat,
                                            y_cat,
                                            z_cat,
                                            pi,
                                            task_id=t_idx,
                                            loss_type=loss_type,
                                            strategy=strat,
                                            budget_fraction=b_frac,
                                            num_cells=num_cells,
                                            lambda_kd=l_kd,
                                            gamma_replay=g_rep,
                                            seed=seed,
                                        )
                                        prev_model = copy.deepcopy(model)
                                        prev_model.eval()

                                    t1_acc = evaluate_model(model, test_tasks[0][0], test_tasks[0][1])
                                    t2_acc = evaluate_model(model, test_tasks[1][0], test_tasks[1][1])
                                    t3_acc = evaluate_model(model, test_tasks[2][0], test_tasks[2][1])
                                    t3_drift_acc = evaluate_model(
                                        model, test_tasks[2][0], test_tasks[2][1], mask=test_tasks[2][2]
                                    )
                                    stream_mean = (t1_acc + t2_acc + t3_acc) / 3.0

                                    results.append({
                                        "Dataset": d_name,
                                        "Loss": loss_type,
                                        "Drift_Regime": regime,
                                        "Num_Drifted_Classes": k_cls,
                                        "Intra_Class_Flip_Rate": p_flip,
                                        "Total_Flip_Pct": round(total_flip_pct * 100.0, 2),
                                        "Lambda_KD": l_kd,
                                        "Gamma_Replay": g_rep,
                                        "Strategy": strat,
                                        "Budget_Fraction": frac,
                                        "Seed": seed,
                                        "Task1_Retention": t1_acc,
                                        "Task2_Retention": t2_acc,
                                        "Task3_Recovery": t3_acc,
                                        "Task3_Drifted_Region_Acc": t3_drift_acc,
                                        "Stream_Mean": stream_mean,
                                    })
                                    print(
                                        f"[{d_name}] {loss_type:4s} | Flips:{total_flip_pct * 100:4.1f}% | "
                                        f"KD:{l_kd} Rep:{g_rep} | {strat:31s} | B:{frac * 100:4.1f}% | "
                                        f"S:{seed} -> T3:{t3_acc:5.1f}% DriftReg:{t3_drift_acc:5.1f}% Mean:{stream_mean:5.1f}%"
                                    )

            pd.DataFrame(results).to_csv("./results/exp_total_drift_varying_results.csv", index=False)

    print("\nTotal drift results saved to ./results/exp_total_drift_varying_results.csv")


if __name__ == "__main__":
    main()