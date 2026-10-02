"""
exp_total_drift.py: Total Concept Drift Benchmark combining simultaneous feature shift
and label permutations across Coloured MNIST, ELEC2, and Covertype with KD, Replay,
and Active Prototype Querying.
"""

import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from common import (
    DEVICE, MLPClassifier, generate_dirichlet_bags, 
    loss_prop_matching, build_q_matrix, loss_ul_surrogate,
    PriorReplayBuffer, evaluate_model,
    get_total_coloured_mnist, get_tabular_elec2, get_tabular_covertype
)
from exp_real_drift import select_active_indices

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
KD_SWEEP = [0.01, 0.05]
REPLAY_SWEEP = [0.0, 0.5]
BUDGET_FRACTIONS = [0.0, 0.02, 0.10, 0.50]
STRATEGIES = ["random", "global_medoids", "rebagged_discrepancy_medoids"]

DATASETS = {
    "Coloured_MNIST_Total": lambda: get_total_coloured_mnist(),
    "Electricity_Total": lambda: get_tabular_elec2(apply_real_drift=True),
    "Covertype_Total": lambda: get_tabular_covertype(apply_real_drift=True)
}

def train_total_drift_task(model, prev_model, replay_buffer, X, y, z, pi_matrix,
                           loss_type="prop", strategy="rebagged_discrepancy_medoids",
                           budget_fraction=0.0, epochs=10, lr=1e-3, tau=2.0,
                           lambda_kd=0.05, gamma_replay=0.5, seed=42):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = len(X)
    budget_count = int(np.round(budget_fraction * N))

    act_idx = select_active_indices(strategy, model, X, z, pi_matrix, budget_count, seed=seed)
    has_active = len(act_idx) > 0

    if has_active:
        X_act, y_act = X[act_idx].to(DEVICE), y[act_idx].to(DEVICE)
        unlab_mask = np.ones(N, dtype=bool)
        unlab_mask[act_idx] = False
        X_unlab, z_unlab = X[unlab_mask], z[unlab_mask]
    else:
        X_unlab, z_unlab = X, z

    q_matrix = build_q_matrix(pi_matrix).to(DEVICE) if loss_type == "ul" else None
    rep_x, rep_z, rep_pi = replay_buffer.sample()
    has_replay = (rep_x is not None and gamma_replay > 0)
    if has_replay:
        rep_x, rep_z = rep_x.to(DEVICE), rep_z.to(DEVICE)
        rep_q = build_q_matrix(rep_pi).to(DEVICE) if loss_type == "ul" else None

    loader = DataLoader(TensorDataset(X_unlab, z_unlab), batch_size=128, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, bz in loader:
            bx, bz = bx.to(DEVICE), bz.to(DEVICE)
            optimizer.zero_grad()
            logits = model(bx)

            if not has_active:
                # Weak base loss
                if loss_type == "prop":
                    loss = loss_prop_matching(logits, bz, pi_matrix)
                else:
                    loss = loss_ul_surrogate(logits, bz, q_matrix)
            else:
                # Active prototype supervision
                act_logits = model(X_act)
                loss = F.cross_entropy(act_logits, y_act)

            # Temporal Distillation
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx)
                kd = (tau**2) * F.kl_div(
                    F.log_softmax(logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction='batchmean'
                )
                loss += lambda_kd * kd

            # Prior Replay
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

def main():
    results = []
    os.makedirs("./results", exist_ok=True)

    for d_name, d_fn in DATASETS.items():
        print(f"\n=======================================================")
        print(f"       RUNNING TOTAL DRIFT BENCHMARK: {d_name}")
        print(f"=======================================================")
        tasks, in_dim, num_classes = d_fn()

        for loss_type in LOSSES:
            for l_kd in KD_SWEEP:
                for g_rep in REPLAY_SWEEP:
                    for strat in STRATEGIES:
                        for frac in BUDGET_FRACTIONS:
                            if frac == 0.0 and strat != "rebagged_discrepancy_medoids":
                                continue

                            for seed in SEEDS:
                                torch.manual_seed(seed)
                                model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                                prev_model = None
                                replay_buf = PriorReplayBuffer(max_bags_per_task=5)

                                for t_idx, (tx, ty, tprior) in enumerate(tasks):
                                    X_cat, y_cat, z_cat, pi = generate_dirichlet_bags(
                                        tx, ty, tprior, num_classes=num_classes, seed=seed
                                    )
                                    b_frac = frac if t_idx == 2 else 0.0
                                    model = train_total_drift_task(
                                        model, prev_model, replay_buf, X_cat, y_cat, z_cat, pi,
                                        loss_type=loss_type, strategy=strat, budget_fraction=b_frac,
                                        lambda_kd=l_kd, gamma_replay=g_rep, seed=seed
                                    )
                                    prev_model = copy.deepcopy(model)
                                    prev_model.eval()

                                # Comprehensive Stream Evaluation
                                t1_acc = evaluate_model(model, tasks[0][0], tasks[0][1])
                                t2_acc = evaluate_model(model, tasks[1][0], tasks[1][1])
                                t3_acc = evaluate_model(model, tasks[2][0], tasks[2][1])
                                stream_mean = (t1_acc + t2_acc + t3_acc) / 3.0

                                results.append({
                                    "Dataset": d_name, "Loss": loss_type, "Lambda_KD": l_kd,
                                    "Gamma_Replay": g_rep, "Strategy": strat, "Budget_Fraction": frac,
                                    "Seed": seed, "Task1_Retention": t1_acc, "Task2_Retention": t2_acc,
                                    "Task3_Recovery": t3_acc, "Stream_Mean": stream_mean
                                })
                                print(f"[{d_name}] {loss_type} | KD:{l_kd} Rep:{g_rep} | {strat:26s} | B:{frac*100:4.1f}% | S:{seed} -> T3:{t3_acc:.1f}% Mean:{stream_mean:.1f}%")

    df = pd.DataFrame(results)
    df.to_csv("./results/exp_total_drift_results.csv", index=False)
    print("\nResults successfully saved to ./results/exp_total_drift_results.csv")

if __name__ == "__main__":
    main()