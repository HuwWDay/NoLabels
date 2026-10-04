"""
exp_real_drift.py: Benchmark pure real concept drift under varying Active Learning budgets
(0% to 100%) comparing Random, Global Medoids (no rebagging), and Voronoi Rebagged Medoids.
"""

import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from common import (
    DEVICE, MLPClassifier, generate_dirichlet_bags, 
    loss_prop_matching, build_q_matrix, loss_ul_surrogate,
    evaluate_model, get_real_standard_mnist, get_real_coloured_mnist
)

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
BUDGET_FRACTIONS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0] # 0% to 100%
STRATEGIES = ["random", "global_medoids", "rebagged_discrepancy_medoids"]

DATASETS = {
    "Standard_MNIST_Real": lambda: get_real_standard_mnist(),
    "Coloured_MNIST_Real": lambda: get_real_coloured_mnist()
}

def select_active_indices(strategy, model, X, z, pi_matrix, budget_count, num_cells=25, seed=42):
    if budget_count <= 0:
        return np.array([], dtype=int)
    N = len(X)
    budget_count = min(budget_count, N)
    X_np = X.cpu().numpy()

    if strategy == "random":
        np.random.seed(seed)
        return np.random.choice(N, size=budget_count, replace=False)

    elif strategy == "global_medoids":
        # Global k-medoids across unbagged input space
        km = KMeans(n_clusters=budget_count, random_state=seed, n_init='auto').fit(X_np)
        selected = []
        for c_idx in range(budget_count):
            pts = np.where(km.labels_ == c_idx)[0]
            if len(pts) > 0:
                dist = np.linalg.norm(X_np[pts] - km.cluster_centers_[c_idx], axis=1)
                selected.append(pts[np.argmin(dist)])
        return np.array(selected, dtype=int)

    elif strategy == "rebagged_discrepancy_medoids":
        # Proposed: Unsupervised Voronoi Tessellation -> Local Discrepancy -> Medoids
        km = KMeans(n_clusters=num_cells, random_state=seed, n_init='auto').fit(X_np)
        labels = km.labels_
        centroids = km.cluster_centers_

        model.eval()
        with torch.no_grad():
            preds = F.softmax(model(X.to(DEVICE)), dim=-1).cpu().numpy()

        S = pi_matrix.shape[0]
        pi_np = pi_matrix.cpu().numpy()
        delta_v = np.zeros(num_cells)
        cell_pts = {}

        for v in range(num_cells):
            idx_v = np.where(labels == v)[0]
            cell_pts[v] = idx_v
            if len(idx_v) == 0:
                continue
            pi_hat_v = preds[idx_v].mean(axis=0)
            z_v = z[idx_v].cpu().numpy()
            w_vs = np.bincount(z_v, minlength=S).astype(float) / len(idx_v)
            pi_bayes_v = w_vs @ pi_np
            delta_v[v] = np.sum((pi_hat_v - pi_bayes_v) ** 2)

        # Allocate budget proportional to ||Delta_v||_2^2
        p_cells = np.exp(delta_v / (np.std(delta_v) + 1e-6))
        p_cells = p_cells / np.sum(p_cells)
        cell_quotas = np.random.multinomial(budget_count, p_cells)

        selected = []
        for v in range(num_cells):
            q = cell_quotas[v]
            pts = cell_pts[v]
            if q <= 0 or len(pts) == 0:
                continue
            dists = np.linalg.norm(X_np[pts] - centroids[v], axis=1)
            medoids = pts[np.argsort(dists)[:min(q, len(pts))]]
            selected.extend(medoids.tolist())

        if len(selected) < budget_count:
            rem = budget_count - len(selected)
            fill = np.random.choice(list(set(range(N)) - set(selected)), size=rem, replace=False)
            selected.extend(fill.tolist())

        return np.array(selected[:budget_count], dtype=int)

def train_active_adaptation(model, prev_model, X, y, z, pi_matrix, 
                            loss_type="prop", strategy="random", budget_fraction=0.0, 
                            epochs=12, lr=1e-3, tau=2.0, lambda_kd=0.05, seed=42):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = len(X)
    budget_count = int(np.round(budget_fraction * N))
    
    act_idx = select_active_indices(strategy, model, X, z, pi_matrix, budget_count, seed=seed)
    has_active = len(act_idx) > 0
    is_fully_supervised = (len(act_idx) == N)

    # -------------------------------------------------------------
    # Case 1: 100% Active Budget (Pure Supervised Mini-batches)
    # -------------------------------------------------------------
    if is_fully_supervised:
        loader = DataLoader(TensorDataset(X[act_idx], y[act_idx]), batch_size=128, shuffle=True)
        for epoch in range(epochs):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(bx), by)
                loss.backward()
                optimizer.step()
        return model

    # -------------------------------------------------------------
    # Case 2: Partial Budget or Passive (0 <= B < 1.0)
    # -------------------------------------------------------------
    if has_active:
        X_act, y_act = X[act_idx].to(DEVICE), y[act_idx].to(DEVICE)
        unlab_mask = np.ones(N, dtype=bool)
        unlab_mask[act_idx] = False
        X_unlab, z_unlab = X[unlab_mask], z[unlab_mask]
    else:
        X_unlab, z_unlab = X, z

    q_matrix = build_q_matrix(pi_matrix).to(DEVICE) if loss_type == "ul" else None
    loader = DataLoader(TensorDataset(X_unlab, z_unlab), batch_size=128, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for bx, bz in loader:
            bx, bz = bx.to(DEVICE), bz.to(DEVICE)
            optimizer.zero_grad()
            logits = model(bx)

            if not has_active:
                # Passive LLP baseline (demonstrates epistemic collapse)
                if loss_type == "prop":
                    loss = loss_prop_matching(logits, bz, pi_matrix)
                else:
                    loss = loss_ul_surrogate(logits, bz, q_matrix)
            else:
                # Active prototype loss + distillation on unlabelled points
                act_logits = model(X_act)
                loss_proto = F.cross_entropy(act_logits, y_act)
                if prev_model is not None:
                    with torch.no_grad():
                        t_logits = prev_model(bx)
                    kd = (tau**2) * F.kl_div(
                        F.log_softmax(logits / tau, dim=-1),
                        F.softmax(t_logits / tau, dim=-1),
                        reduction='batchmean'
                    )
                else:
                    kd = torch.tensor(0.0, device=DEVICE)
                loss = loss_proto + lambda_kd * kd

            loss.backward()
            optimizer.step()

    return model

def main():
    results = []
    os.makedirs("./results", exist_ok=True)

    for d_name, d_fn in DATASETS.items():
        print(f"\n>>> Running Pure Real Drift Benchmark: {d_name}")
        tasks, in_dim, num_classes = d_fn()

        for loss_type in LOSSES:
            for strat in STRATEGIES:
                for frac in BUDGET_FRACTIONS:
                    if frac == 0.0 and strat != "rebagged_discrepancy_medoids":
                        continue # B=0 is shared passive baseline

                    for seed in SEEDS:
                        torch.manual_seed(seed)
                        model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                        prev_model = None

                        for t_idx, (tx, ty, tprior) in enumerate(tasks):
                            X_cat, y_cat, z_cat, pi = generate_dirichlet_bags(
                                tx, ty, tprior, num_classes=num_classes, seed=seed
                            )
                            # Apply active querying specifically at drift timepoint (t_idx=2)
                            b_frac = frac if t_idx == 2 else 0.0
                            model = train_active_adaptation(
                                model, prev_model, X_cat, y_cat, z_cat, pi,
                                loss_type=loss_type, strategy=strat, budget_fraction=b_frac,
                                seed=seed
                            )
                            prev_model = copy.deepcopy(model)
                            prev_model.eval()

                        # Evaluate post-drift target recovery (Task 3)
                        acc3 = evaluate_model(model, tasks[2][0], tasks[2][1])
                        results.append({
                            "Dataset": d_name, "Loss": loss_type, "Strategy": strat,
                            "Budget_Fraction": frac, "Seed": seed, "Task3_Recovery_Acc": acc3
                        })
                        print(f"[{d_name}] Loss: {loss_type} | Strat: {strat:28s} | B: {frac*100:5.1f}% | Seed: {seed} -> Acc: {acc3:.2f}%")

    df = pd.DataFrame(results)
    df.to_csv("./results/exp_real_drift_results.csv", index=False)
    print("\nResults successfully saved to ./results/exp_real_drift_results.csv")

if __name__ == "__main__":
    main()