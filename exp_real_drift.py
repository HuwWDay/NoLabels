"""
exp_real_drift.py: Benchmark real concept drift under controlled label-flip fractions.
Sweeps:
- Regime A (Intensity): 2 classes with flip rate p in {0.1, 0.2, 0.3, 0.4, 0.5}
- Regime B (Spread): 2, 4, 6, 8, 10 classes with fixed flip rate p = 0.1
Records exact theoretical minimum label requirements (Total_Flip_Pct).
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
    evaluate_model, load_base_mnist
)

SEEDS = [42, 123, 456]
LOSSES = ["prop", "ul"]
BUDGET_FRACTIONS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.20, 0.50, 1.0]
STRATEGIES = ["random", "global_medoids", "rebagged_discrepancy_medoids"]

# -------------------------------------------------------------------------
# Dynamic Real Drift Injector (Pairwise Symmetrical Flips Preserving delta_bar = 0)
# -------------------------------------------------------------------------
def apply_controlled_label_drift(y_prior, num_classes_to_drift=2, flip_rate=0.10, seed=42):
    """
    Symmetrically swaps labels between disjoint pairs of classes with probability `flip_rate`.
    Guarantees global marginal balance delta_bar = 0 (pure epistemic masking).
    Returns:
        y_true: drifted label tensor
        total_flip_pct: actual percentage of instances in the dataset that changed label
    """
    rng = np.random.RandomState(seed)
    y_true = y_prior.clone()
    num_pairs = num_classes_to_drift // 2
    
    # Select fixed pairs: (0, 1), (2, 3), (4, 5), (6, 7), (8, 9)
    pairs = [(2 * i, 2 * i + 1) for i in range(num_pairs)]
    
    total_flipped = 0
    for c_a, c_b in pairs:
        idx_a = torch.where(y_prior == c_a)[0].cpu().numpy()
        idx_b = torch.where(y_prior == c_b)[0].cpu().numpy()
        
        n_flip_a = int(np.round(len(idx_a) * flip_rate))
        n_flip_b = int(np.round(len(idx_b) * flip_rate))
        
        chosen_a = rng.choice(idx_a, size=n_flip_a, replace=False)
        chosen_b = rng.choice(idx_b, size=n_flip_b, replace=False)
        
        y_true[chosen_a] = c_b
        y_true[chosen_b] = c_a
        total_flipped += (len(chosen_a) + len(chosen_b))
        
    actual_flip_pct = float(total_flipped) / len(y_prior)
    return y_true, actual_flip_pct

def get_stream_with_drift_config(is_coloured=False, num_classes_drift=2, flip_rate=0.10, seed=42):
    """Builds a 3-task stream where Task 3 has the specified drift parameters."""
    import colorsys
    X, y = load_base_mnist(max_samples=18000)
    samples_per_task = len(X) // 3
    tasks = []

    # If coloured, use fixed hue=0 across timepoints so features remain stationary (pure real drift)
    if is_coloured:
        rgb = colorsys.hsv_to_rgb(0.0, 0.8, 1.0)
        rgb_tensor = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
        X_feat = (X.unsqueeze(1).repeat(1, 3, 1, 1) * rgb_tensor).view(len(X), -1)
        in_dim = 3 * 28 * 28
    else:
        X_feat = X.view(len(X), -1)
        in_dim = 28 * 28

    total_drift_pct = 0.0
    for t in range(3):
        start, end = t * samples_per_task, (t + 1) * samples_per_task
        task_x = X_feat[start:end]
        task_y_prior = y[start:end].clone()

        if t == 2:
            task_y_true, total_drift_pct = apply_controlled_label_drift(
                task_y_prior, num_classes_to_drift=num_classes_drift, 
                flip_rate=flip_rate, seed=seed
            )
        else:
            task_y_true = task_y_prior.clone()

        tasks.append((task_x, task_y_true, task_y_prior))

    return tasks, in_dim, 10, total_drift_pct

# -------------------------------------------------------------------------
# Active Sampling Routines
# -------------------------------------------------------------------------
def select_active_indices(strategy, model, X, z, pi_matrix, budget_count, num_cells=25, seed=42):
    if budget_count <= 0:
        return np.array([], dtype=int)
    N = len(X)
    budget_count = min(budget_count, N)
    X_np = X.cpu().numpy()
    # At 100% budget, all instances are queried — bypass KMeans
    if budget_count >= N:
        return np.arange(N, dtype=int)

    if strategy == "random":
        np.random.seed(seed)
        return np.random.choice(N, size=budget_count, replace=False)

    elif strategy == "global_medoids":
        km = KMeans(n_clusters=budget_count, random_state=seed, n_init='auto').fit(X_np)
        selected = []
        for c_idx in range(budget_count):
            pts = np.where(km.labels_ == c_idx)[0]
            if len(pts) > 0:
                dist = np.linalg.norm(X_np[pts] - km.cluster_centers_[c_idx], axis=1)
                selected.append(pts[np.argmin(dist)])
        return np.array(selected, dtype=int)

    elif strategy == "rebagged_discrepancy_medoids":
        km = KMeans(n_clusters=num_cells, random_state=seed, n_init='auto').fit(X_np)
        labels, centroids = km.labels_, km.cluster_centers_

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

        # Allocate budget proportional to discrepancy
        p_cells = np.exp(delta_v / (np.std(delta_v) + 1e-6))
        p_cells = p_cells / np.sum(p_cells)
        cell_quotas = np.random.multinomial(budget_count, p_cells)

        selected = []
        for v in range(num_cells):
            q, pts = cell_quotas[v], cell_pts[v]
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

# -------------------------------------------------------------------------
# Training Function (Supports B=0, 0 < B < 1, and B=1.0)
# -------------------------------------------------------------------------
def train_active_adaptation(model, prev_model, X, y, z, pi_matrix, 
                            loss_type="prop", strategy="random", budget_fraction=0.0, 
                            epochs=12, lr=1e-3, tau=2.0, lambda_kd=0.05, eta_proto=1.0, seed=42):
    """
    Augmented weak supervision + active prototype objective:
    - Unlabelled instances (is_active == False) contribute weak proportion loss (L_surr).
    - Labeled instances (is_active == True) contribute prototype cross-entropy (L_proto).
    - All instances contribute temporal knowledge distillation (L_KD).
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = len(X)
    budget_count = int(np.round(budget_fraction * N))
    
    # 1. Query active prototype set
    act_idx = select_active_indices(strategy, model, X, z, pi_matrix, budget_count, seed=seed)
    
    active_mask = torch.zeros(N, dtype=torch.bool)
    if len(act_idx) > 0:
        active_mask[act_idx] = True

    q_matrix = build_q_matrix(pi_matrix).to(DEVICE) if loss_type == "ul" else None

    # Mini-batch loader over all instances, carrying features, true labels, bag IDs, and active flags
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

            # -------------------------------------------------------------
            # A. Base Weak Supervision Term (Unlabelled Instances)
            # -------------------------------------------------------------
            unlab_mask = ~b_is_act
            if unlab_mask.sum() > 0:
                if loss_type == "prop":
                    loss_weak = loss_prop_matching(logits[unlab_mask], bz[unlab_mask], pi_matrix)
                else:
                    loss_weak = loss_ul_surrogate(logits[unlab_mask], bz[unlab_mask], q_matrix)
                loss += loss_weak

            # -------------------------------------------------------------
            # B. Active Prototype Supervision Term (Labeled Instances)
            # -------------------------------------------------------------
            if b_is_act.sum() > 0:
                loss_proto = F.cross_entropy(logits[b_is_act], by[b_is_act])
                loss += eta_proto * loss_proto

            # -------------------------------------------------------------
            # C. Temporal Knowledge Distillation Term (All Stream Instances)
            # -------------------------------------------------------------
            if prev_model is not None and lambda_kd > 0:
                with torch.no_grad():
                    t_logits = prev_model(bx)
                kd = (tau**2) * F.kl_div(
                    F.log_softmax(logits / tau, dim=-1),
                    F.softmax(t_logits / tau, dim=-1),
                    reduction='batchmean'
                )
                loss += lambda_kd * kd

            loss.backward()
            optimizer.step()

    return model
# -------------------------------------------------------------------------
# Main Grid Execution
# -------------------------------------------------------------------------
def main():
    results = []
    os.makedirs("./results", exist_ok=True)
    datasets = ["Standard_MNIST_Real", "Coloured_MNIST_Real"]

    # Define the two experiment suites:
    drift_experiments = []
    
    # 1. Regime A: Intensity Sweep on 2 classes
    for p in [0.10, 0.20, 0.30, 0.40, 0.50]:
        drift_experiments.append({
            "regime": "Intensity_Sweep_2_Classes",
            "classes": 2,
            "rate": p
        })

    # 2. Regime B: Spread Sweep with 10% flip across 2, 4, 6, 8, 10 classes
    for k in [2, 4, 6, 8, 10]:
        # Avoid duplicate (k=2, p=0.10 already run in Regime A)
        if k == 2:
            continue
        drift_experiments.append({
            "regime": "Spread_Sweep_10pct_Rate",
            "classes": k,
            "rate": 0.10
        })

    for exp_cfg in drift_experiments:
        regime = exp_cfg["regime"]
        k_classes = exp_cfg["classes"]
        p_rate = exp_cfg["rate"]
        
        print(f"\n==================================================================")
        print(f" DRIFT CONFIG: {regime} | Classes: {k_classes} | Flip Rate: {p_rate*100:.0f}%")
        print(f"==================================================================")

        for d_name in datasets:
            is_coloured = ("Coloured" in d_name)

            for loss_type in LOSSES:
                for strat in STRATEGIES:
                    for frac in BUDGET_FRACTIONS:
                        if frac == 0.0 and strat != "rebagged_discrepancy_medoids":
                            continue

                        for seed in SEEDS:
                            torch.manual_seed(seed)
                            
                            tasks, in_dim, num_classes, total_flip_pct = get_stream_with_drift_config(
                                is_coloured=is_coloured, 
                                num_classes_drift=k_classes, 
                                flip_rate=p_rate, 
                                seed=seed
                            )
                            
                            model = MLPClassifier(in_dim, num_classes).to(DEVICE)
                            prev_model = None

                            for t_idx, (tx, ty, tprior) in enumerate(tasks):
                                X_cat, y_cat, z_cat, pi = generate_dirichlet_bags(
                                    tx, ty, tprior, num_classes=num_classes, seed=seed
                                )
                                b_frac = frac if t_idx == 2 else 0.0
                                model = train_active_adaptation(
                                    model, prev_model, X_cat, y_cat, z_cat, pi,
                                    loss_type=loss_type, strategy=strat, budget_fraction=b_frac,
                                    seed=seed
                                )
                                prev_model = copy.deepcopy(model)
                                prev_model.eval()

                            acc3 = evaluate_model(model, tasks[2][0], tasks[2][1])
                            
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
                                "Task3_Recovery_Acc": acc3
                            })
                            print(f"[{d_name}] {loss_type} | Flips: {total_flip_pct*100:4.1f}% | {strat:28s} | B: {frac*100:5.1f}% | S: {seed} -> Acc: {acc3:.2f}%")

        # Checkpoint to CSV after each drift regime completes
        df = pd.DataFrame(results)
        df.to_csv("./results/exp_real_drift_varying_results.csv", index=False)

    print("\nAll experiments complete. Final results saved to ./results/exp_real_drift_varying_results.csv")

if __name__ == "__main__":
    main()