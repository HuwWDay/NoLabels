"""
exp_total_drift.py: Total Concept Drift Benchmark combining continuous feature shift
with controlled, partial label flips across Coloured MNIST, ELEC2, and Covertype.
Evaluates Knowledge Distillation, Prior Replay, and Active Querying across 6 Active Strategies:
- random
- global_medoids
- bagged_medoids_naive
- bagged_medoids_ranked
- bagged_medoids_threshold
- bagged_medoids_threshold_ranked
"""

import os
import copy
import colorsys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_covtype, fetch_openml
from common import (
    DEVICE, MLPClassifier, generate_dirichlet_bags, 
    loss_prop_matching, build_q_matrix, loss_ul_surrogate,
    PriorReplayBuffer, evaluate_model, load_base_mnist
)
from exp_real_drift import select_active_indices, apply_controlled_label_drift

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
    "bagged_medoids_threshold_ranked"
]

# -------------------------------------------------------------------------
# 1. Total Drift Stream Generators (Feature Shifts + Controlled Label Flips)
# -------------------------------------------------------------------------
def get_total_coloured_mnist(num_classes_drift=2, flip_rate=0.10, seed=42, max_samples=18000):
    """Virtual hue shift across Tasks 1, 2, 3 paired with controlled label flips at Task 3."""
    X, y = load_base_mnist(max_samples)
    samples_per_task = len(X) // 3
    hue_angles = [0.0, 20.0 / 360.0, 40.0 / 360.0]
    tasks = []

    total_drift_pct = 0.0
    for t in range(3):
        start, end = t * samples_per_task, (t + 1) * samples_per_task
        task_x, task_y_prior = X[start:end], y[start:end].clone()

        if t == 2:
            task_y_true, total_drift_pct = apply_controlled_label_drift(
                task_y_prior, num_classes_to_drift=num_classes_drift, 
                flip_rate=flip_rate, seed=seed
            )
        else:
            task_y_true = task_y_prior.clone()

        # Continuous virtual hue rotation
        rgb = colorsys.hsv_to_rgb(hue_angles[t], 0.8, 1.0)
        rgb_tensor = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
        c_x = (task_x.unsqueeze(1).repeat(1, 3, 1, 1) * rgb_tensor).view(len(task_x), -1)
        tasks.append((c_x, task_y_true, task_y_prior))

    return tasks, 3 * 28 * 28, 10, total_drift_pct

def get_total_elec2(flip_rate=0.10, seed=42):
    """Temporal stream windowing paired with controlled binary label flips at Task 3."""
    elec = fetch_openml(name='electricity', version=1, as_frame=True)
    df = elec.frame.dropna()
    feature_cols = [c for c in df.columns if c not in ['class', 'date']]
    X = pd.get_dummies(df[feature_cols]).values.astype(np.float32)
    y = (df['class'].astype(str) == 'UP').values.astype(np.int64)

    X = StandardScaler().fit_transform(X)
    split_size = len(X) // 3
    tasks = []

    total_drift_pct = 0.0
    for t in range(3):
        t_x = torch.tensor(X[t * split_size:(t + 1) * split_size], dtype=torch.float32)
        t_y_prior = torch.tensor(y[t * split_size:(t + 1) * split_size], dtype=torch.long)

        if t == 2:
            t_y_true, total_drift_pct = apply_controlled_label_drift(
                t_y_prior, num_classes_to_drift=2, flip_rate=flip_rate, seed=seed
            )
        else:
            t_y_true = t_y_prior.clone()

        tasks.append((t_x, t_y_true, t_y_prior))

    return tasks, X.shape[1], 2, total_drift_pct

def get_total_covertype(num_classes_drift=2, flip_rate=0.10, seed=42, max_samples=18000):
    """Sequential feature windowing paired with pairwise label flips across forest types at Task 3."""
    cov = fetch_covtype()
    X = cov.data[:max_samples].astype(np.float32)
    y = (cov.target[:max_samples] - 1).astype(np.int64)
    X = StandardScaler().fit_transform(X)

    split_size = len(X) // 3
    tasks = []

    total_drift_pct = 0.0
    for t in range(3):
        t_x = torch.tensor(X[t * split_size:(t + 1) * split_size], dtype=torch.float32)
        t_y_prior = torch.tensor(y[t * split_size:(t + 1) * split_size], dtype=torch.long)

        if t == 2:
            k_drift = min(num_classes_drift, 6)
            t_y_true, total_drift_pct = apply_controlled_label_drift(
                t_y_prior, num_classes_to_drift=k_drift, flip_rate=flip_rate, seed=seed
            )
        else:
            t_y_true = t_y_prior.clone()

        tasks.append((t_x, t_y_true, t_y_prior))

    return tasks, X.shape[1], 7, total_drift_pct

# -------------------------------------------------------------------------
# 2. Adaptation Trainer Supporting Partial and Supervised Budgets
# -------------------------------------------------------------------------
def train_total_drift_task(model, prev_model, replay_buffer, X, y, z, pi_matrix,
                           loss_type="prop", strategy="bagged_medoids_naive",
                           budget_fraction=0.0, epochs=10, lr=1e-3, tau=2.0,
                           lambda_kd=0.05, gamma_replay=0.5, eta_proto=1.0, seed=42):
    """
    Augmented weak supervision + active prototype + replay for Total Drift streams.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = len(X)
    budget_count = int(np.round(budget_fraction * N))

    act_idx = select_active_indices(strategy, model, X, z, pi_matrix, budget_count, seed=seed)
    active_mask = torch.zeros(N, dtype=torch.bool)
    if len(act_idx) > 0:
        active_mask[act_idx] = True

    q_matrix = build_q_matrix(pi_matrix).to(DEVICE) if loss_type == "ul" else None

    # Sample historical replay bags
    rep_x, rep_z, rep_pi = replay_buffer.sample()
    has_replay = (rep_x is not None and gamma_replay > 0)
    if has_replay:
        rep_x, rep_z = rep_x.to(DEVICE), rep_z.to(DEVICE)
        rep_q = build_q_matrix(rep_pi).to(DEVICE) if loss_type == "ul" else None

    dataset = TensorDataset(X, y, z, active_mask)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, by, bz, b_is_act in loader:
            bx = bx.to(DEVICE)
            by = by.to(DEVICE)
            bz = bz.to(DEVICE)
            b_is_act = b_is_act.to(DEVICE)

            optimizer.zero_grad()
            logits = model(bx)
            loss = torch.tensor(0.0, device=DEVICE)

            # 1. Weak supervision on unlabelled instances
            unlab_mask = ~b_is_act
            if unlab_mask.sum() > 0:
                if loss_type == "prop":
                    loss += loss_prop_matching(logits[unlab_mask], bz[unlab_mask], pi_matrix)
                else:
                    loss += loss_ul_surrogate(logits[unlab_mask], bz[unlab_mask], q_matrix)

            # 2. Active prototype cross-entropy on labeled instances
            if b_is_act.sum() > 0:
                loss += eta_proto * F.cross_entropy(logits[b_is_act], by[b_is_act])

            # 3. Knowledge distillation on all stream instances
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx)
                kd = (tau**2) * F.kl_div(
                    F.log_softmax(logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction='batchmean'
                )
                loss += lambda_kd * kd

            # 4. Prior-constrained replay on historical bags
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

# -------------------------------------------------------------------------
# 3. Main Total Drift Benchmark Runner
# -------------------------------------------------------------------------
def main():
    results = []
    os.makedirs("./results", exist_ok=True)

    # Drift configurations matching the real drift regimes
    drift_scenarios = [
        # Regime A: Intensity Sweep on 2 classes
        {"regime": "Intensity_2_Classes", "classes": 2, "rate": 0.10},
        {"regime": "Intensity_2_Classes", "classes": 2, "rate": 0.30},
        {"regime": "Intensity_2_Classes", "classes": 2, "rate": 0.50},
        # Regime B: Spread Sweep with 10% flip across 4 and 6 classes
        {"regime": "Spread_10pct_Rate",  "classes": 4, "rate": 0.10},
        {"regime": "Spread_10pct_Rate",  "classes": 6, "rate": 0.10},
    ]

    for d_name in ["Coloured_MNIST_Total", "Electricity_Total", "Covertype_Total"]:
        print(f"\n=======================================================")
        print(f"       RUNNING TOTAL DRIFT BENCHMARK: {d_name}")
        print(f"=======================================================")

        for drift_cfg in drift_scenarios:
            regime = drift_cfg["regime"]
            k_cls = drift_cfg["classes"]
            p_flip = drift_cfg["rate"]

            # Binary ELEC2 only supports 2 classes
            if d_name == "Electricity_Total" and k_cls > 2:
                continue

            for loss_type in LOSSES:
                for l_kd in KD_SWEEP:
                    for g_rep in REPLAY_SWEEP:
                        for strat in STRATEGIES:
                            for frac in BUDGET_FRACTIONS:
                                # Passive baseline (B=0) only runs once for the baseline strategy
                                if frac == 0.0 and strat != "bagged_medoids_naive":
                                    continue

                                for seed in SEEDS:
                                    torch.manual_seed(seed)

                                    if d_name == "Coloured_MNIST_Total":
                                        tasks, in_dim, num_classes, total_flip_pct = get_total_coloured_mnist(
                                            num_classes_drift=k_cls, flip_rate=p_flip, seed=seed
                                        )
                                    elif d_name == "Electricity_Total":
                                        tasks, in_dim, num_classes, total_flip_pct = get_total_elec2(
                                            flip_rate=p_flip, seed=seed
                                        )
                                    else:
                                        tasks, in_dim, num_classes, total_flip_pct = get_total_covertype(
                                            num_classes_drift=k_cls, flip_rate=p_flip, seed=seed
                                        )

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

                                    t1_acc = evaluate_model(model, tasks[0][0], tasks[0][1])
                                    t2_acc = evaluate_model(model, tasks[1][0], tasks[1][1])
                                    t3_acc = evaluate_model(model, tasks[2][0], tasks[2][1])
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
                                        "Stream_Mean": stream_mean
                                    })
                                    print(f"[{d_name}] {loss_type} | Flips:{total_flip_pct*100:4.1f}% | KD:{l_kd} Rep:{g_rep} | {strat:32s} | B:{frac*100:4.1f}% | S:{seed} -> T3:{t3_acc:.1f}% Mean:{stream_mean:.1f}%")

            # Checkpoint to CSV after each scenario
            df = pd.DataFrame(results)
            df.to_csv("./results/exp_total_drift_varying_results.csv", index=False)

    print("\nTotal drift benchmarks complete. Final results saved to ./results/exp_total_drift_varying_results.csv")

if __name__ == "__main__":
    main()