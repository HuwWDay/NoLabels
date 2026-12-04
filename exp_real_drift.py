"""
exp_real_drift.py: Benchmark pure real concept drift under spatially coherent
decision-boundary flips (preserving delta_bar ~ 0) on Standard and Coloured MNIST.
Evaluates active adaptation with adjusted unlabeled bag priors and whole-bag batching
on held-out test splits (reporting both overall and drifted-region accuracy).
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
    select_active_indices,
    evaluate_model,
    get_mnist_stream,
)

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
BUDGET_FRACTIONS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.20, 0.50, 1.0]

STRATEGIES = [
    "random",
    "global_medoids",
    "bagged_medoids_naive",
    "bagged_medoids_ranked",
    "bagged_medoids_threshold",
    "bagged_medoids_threshold_ranked",
]


def train_active_adaptation(
    model,
    prev_model,
    X,
    y,
    z,
    pi_matrix,
    loss_type="prop",
    strategy="random",
    budget_fraction=0.0,
    num_cells=25,
    epochs=40,
    lr=1e-3,
    tau=2.0,
    lambda_kd=0.0,
    eta_proto=1.0,
    seed=42,
):
    """
    Trains on intact demographic bags with exact prior adjustment for queried
    active prototypes. Note lambda_kd defaults to 0.0 under pure real drift so
    distillation does not fight the newly shifted decision boundary.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    N = len(X)
    budget_count = int(np.round(budget_fraction * N))
    act_idx = select_active_indices(
        strategy, model, X, z, pi_matrix, budget_count, num_cells=num_cells, seed=seed
    )

    active_mask = torch.zeros(N, dtype=torch.bool)
    if len(act_idx) > 0:
        active_mask[act_idx] = True

    # Fully supervised regime (B = 100%)
    if active_mask.all():
        loader = DataLoader(
            TensorDataset(X, y), batch_size=128, shuffle=True, drop_last=(N % 128 == 1)
        )
        for _ in range(15):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                F.cross_entropy(model(bx), by).backward()
                optimizer.step()
        return model

    # Adjust unlabeled bag priors by subtracting revealed labels of active points
    pi_unlab, unlab_weights = adjust_bag_priors_for_active(z, y, active_mask, pi_matrix)
    q_unlab = build_q_matrix(pi_unlab, unlab_weights).to(DEVICE) if loss_type == "ul" else None

    act_x = X[active_mask]
    act_y = y[active_mask]
    has_active = len(act_x) > 0

    num_bags = pi_matrix.shape[0]
    bags_per_batch = max(2, num_bags // 5)

    for _ in range(epochs):
        model.train()
        for batch_mask in iter_whole_bag_batches(z, active_mask, bags_per_batch, rng):
            bx_unlab = X[batch_mask].to(DEVICE)
            bz_unlab = z[batch_mask].to(DEVICE)

            optimizer.zero_grad()

            # Concatenate active prototypes into the same forward pass so BatchNorm
            # remains stable even when active budget is tiny.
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

            # 1. Weak supervision on remaining unlabeled instances using adjusted priors
            if loss_type == "prop":
                loss = loss_prop_matching(logits_unlab, bz_unlab, pi_unlab)
            else:
                loss = loss_ul_surrogate(logits_unlab, bz_unlab, q_unlab)

            # 2. Supervised cross-entropy on queried medoid prototypes
            if logits_act is not None:
                loss = loss + eta_proto * F.cross_entropy(logits_act, by_act)

            # 3. Optional KD (unlabeled instances only)
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx_unlab)
                kd = (tau ** 2) * F.kl_div(
                    F.log_softmax(logits_unlab / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction="batchmean",
                )
                loss = loss + lambda_kd * kd

            loss.backward()
            optimizer.step()

    return model


def main():
    results = []
    os.makedirs("./results", exist_ok=True)
    datasets_cfg = ["Standard_MNIST_Real", "Coloured_MNIST_Real"]

    drift_experiments = []
    # Regime A: Spatial intensity sweep on 2 classes (up to full swap p=1.0)
    for p in [0.10, 0.20, 0.50, 1.00]:
        drift_experiments.append({
            "regime": "Intensity_Sweep_2_Classes",
            "classes": 2,
            "rate": p,
        })
    # Regime B: Spread sweep across 4, 6, 8, 10 classes
    for k in [4, 6, 8, 10]:
        drift_experiments.append({
            "regime": "Spread_Sweep_20pct_Rate",
            "classes": k,
            "rate": 0.20,
        })

    for exp_cfg in drift_experiments:
        regime = exp_cfg["regime"]
        k_classes = exp_cfg["classes"]
        p_rate = exp_cfg["rate"]

        print(f"\n==================================================================")
        print(f" DRIFT CONFIG: {regime} | Classes: {k_classes} | Flip Rate: {p_rate * 100:.0f}%")
        print(f"==================================================================")

        for d_name in datasets_cfg:
            is_coloured = "Coloured" in d_name

            for loss_type in LOSSES:
                for strat in STRATEGIES:
                    for frac in BUDGET_FRACTIONS:
                        if frac == 0.0 and strat != "bagged_medoids_naive":
                            continue

                        for seed in SEEDS:
                            torch.manual_seed(seed)
                            train_tasks, test_tasks, in_dim, num_classes, total_flip_pct = get_mnist_stream(
                                is_coloured=is_coloured,
                                virtual_hue_shift=False,
                                num_classes_drift=k_classes,
                                flip_rate=p_rate,
                                seed=seed,
                            )

                            model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                            prev_model = None

                            for t_idx, (tx, ty) in enumerate(train_tasks):
                                X_cat, y_cat, z_cat, pi = generate_dirichlet_bags(
                                    tx,
                                    ty,
                                    num_bags=25,
                                    bag_size=100,
                                    num_classes=num_classes,
                                    seed=seed + 1000 * t_idx,
                                )
                                b_frac = frac if t_idx == 2 else 0.0
                                model = train_active_adaptation(
                                    model,
                                    prev_model,
                                    X_cat,
                                    y_cat,
                                    z_cat,
                                    pi,
                                    loss_type=loss_type,
                                    strategy=strat,
                                    budget_fraction=b_frac,
                                    num_cells=25,
                                    lambda_kd=0.0,
                                    seed=seed + t_idx,
                                )
                                prev_model = copy.deepcopy(model)
                                prev_model.eval()

                            te_x, te_y, te_drift_mask = test_tasks[2]
                            acc3 = evaluate_model(model, te_x, te_y)
                            drift_acc3 = evaluate_model(model, te_x, te_y, mask=te_drift_mask)

                            results.append({
                                "Dataset": d_name,
                                "Loss": loss_type,
                                "Drift_Regime": regime,
                                "Num_Drifted_Classes": k_classes,
                                "Intra_Class_Flip_Rate": p_rate,
                                "Total_Flip_Pct": round(total_flip_pct * 100.0, 2),
                                "Strategy": strat,
                                "Budget_Fraction": frac,
                                "Seed": seed,
                                "Task3_Recovery_Acc": acc3,
                                "Task3_Drifted_Region_Acc": drift_acc3,
                            })
                            print(
                                f"[{d_name}] {loss_type:4s} | Flips:{total_flip_pct * 100:4.1f}% | "
                                f"{strat:31s} | B:{frac * 100:5.1f}% | S:{seed} -> "
                                f"All:{acc3:5.2f}% DriftReg:{drift_acc3:5.2f}%"
                            )

        pd.DataFrame(results).to_csv("./results/exp_real_drift_varying_results.csv", index=False)

    print("\nReal drift results saved to ./results/exp_real_drift_varying_results.csv")


if __name__ == "__main__":
    main()