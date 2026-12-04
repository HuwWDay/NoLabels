"""
common.py: Shared dataset generators (with held-out test splits), neural
architectures, whole-bag LLP loss functions, task-grouped replay buffer,
spatially coherent real-drift injectors, and discrepancy-guided active samplers.
"""

import shutil
from pathlib import Path
import colorsys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_covtype, fetch_openml
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------------------
# Neural Network Architecture
# -------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    def __init__(self, in_dim, num_classes, hidden_dims=(256, 128)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x):
        return self.net(x)


# -------------------------------------------------------------------------
# Bagging, Prior Adjustment & Whole-Bag Batching
# -------------------------------------------------------------------------
def generate_dirichlet_bags(
    X,
    y_true,
    num_bags=25,
    bag_size=100,
    alpha=0.3,
    num_classes=10,
    seed=42,
    center_on_empirical=True,
):
    """
    Partitions instances into K heterogeneous bags from the *current* true labels y_true.
    When center_on_empirical=True, Dirichlet concentration is alpha * C * p_emp so that
    expected pooled priors match the stream marginal (exact Dir(alpha) on balanced data,
    and avoids artificial uniform prior shift on imbalanced tabular streams).
    """
    rng = np.random.default_rng(seed)

    y_np = y_true.cpu().numpy()
    class_indices = {c: np.where(y_np == c)[0] for c in range(num_classes)}
    present_classes = [c for c in range(num_classes) if len(class_indices[c]) > 0]

    if center_on_empirical:
        counts_emp = np.array([len(class_indices[c]) for c in present_classes], dtype=np.float64)
        emp_prior = counts_emp / counts_emp.sum()
        alpha_vec = np.maximum(alpha * len(present_classes) * emp_prior, 1e-2)
    else:
        alpha_vec = np.full(len(present_classes), alpha, dtype=np.float64)

    bags_x, bags_y, bag_ids = [], [], []
    pi_matrix = torch.zeros(num_bags, num_classes, dtype=torch.float32)

    for k in range(num_bags):
        proportions = rng.dirichlet(alpha_vec)
        sampled_counts = rng.multinomial(bag_size, proportions)

        bag_x, bag_y = [], []
        for idx_p, c in enumerate(present_classes):
            count = int(sampled_counts[idx_p])
            if count == 0:
                continue
            pool = class_indices[c]
            chosen = rng.choice(pool, size=count, replace=(len(pool) < count))
            bag_x.append(X[chosen])
            bag_y.append(y_true[chosen])

        k_x = torch.cat(bag_x, dim=0)
        k_y = torch.cat(bag_y, dim=0)

        # Compute exact empirical bag prior from actual sampled instances
        actual_counts = torch.bincount(k_y, minlength=num_classes).float()
        pi_matrix[k] = actual_counts / len(k_y)

        bags_x.append(k_x)
        bags_y.append(k_y)
        bag_ids.append(torch.full((len(k_x),), k, dtype=torch.long))

    return torch.cat(bags_x), torch.cat(bags_y), torch.cat(bag_ids), pi_matrix


def adjust_bag_priors_for_active(z, y_true, active_mask, pi_matrix):
    """
    Subtracts revealed ground-truth labels of queried active prototypes from each
    bag's total class counts so unlabeled bag priors remain unbiased.
    Returns (pi_unlab, unlab_bag_counts).
    """
    num_bags, num_classes = pi_matrix.shape
    pi_unlab = torch.zeros_like(pi_matrix)
    unlab_bag_counts = torch.zeros(num_bags, dtype=torch.float32)

    for k in range(num_bags):
        bag_mask = (z == k)
        total_n = int(bag_mask.sum().item())
        if total_n == 0:
            continue

        total_counts = torch.round(pi_matrix[k] * total_n)
        act_in_bag = bag_mask & active_mask
        if act_in_bag.sum() > 0:
            act_counts = torch.bincount(y_true[act_in_bag], minlength=num_classes).float()
        else:
            act_counts = torch.zeros(num_classes, dtype=torch.float32)

        rem_counts = (total_counts - act_counts).clamp(min=0.0)
        rem_n = rem_counts.sum().item()
        if rem_n > 0:
            pi_unlab[k] = rem_counts / rem_n
            unlab_bag_counts[k] = rem_n

    return pi_unlab, unlab_bag_counts


def iter_whole_bag_batches(z, active_mask, bags_per_batch, rng):
    """
    Yields index masks for whole-bag batches containing only unlabeled instances
    from the selected bags, preserving exact bag-level empirical averages.
    """
    unique_bags = torch.unique(z[~active_mask]).cpu().numpy()
    if len(unique_bags) == 0:
        return
    rng.shuffle(unique_bags)
    for start in range(0, len(unique_bags), bags_per_batch):
        batch_bags = unique_bags[start:start + bags_per_batch]
        bag_sel = torch.isin(z, torch.tensor(batch_bags, dtype=z.dtype)) & (~active_mask)
        if bag_sel.sum() > 0:
            yield bag_sel


# -------------------------------------------------------------------------
# LLP Weak Supervision Losses
# -------------------------------------------------------------------------
def loss_prop_matching(logits, bag_ids, pi_matrix, eps=1e-8):
    """
    Direct Bag-Level Proportion Matching (L_prop).
    Uses reduction='sum' for 1D class distributions so KL is not divided by C,
    and averages over the number of bags actually present in the batch.
    """
    probs = F.softmax(logits, dim=-1)
    present_bags = torch.unique(bag_ids)
    kl_total = torch.tensor(0.0, device=logits.device)
    active_bags = 0

    for k in present_bags:
        mask = (bag_ids == k)
        if mask.sum() == 0:
            continue
        pi_pred = probs[mask].mean(dim=0)
        pi_target = pi_matrix[k].to(logits.device)
        kl = F.kl_div((pi_pred + eps).log(), pi_target, reduction="sum")
        kl_total = kl_total + kl
        active_bags += 1

    return kl_total / max(active_bags, 1)


def build_q_matrix(pi_matrix, bag_weights=None):
    """
    Surrogate transformation matrix Q (shape C x K) mapping class posteriors
    to bag assignment posteriors P(Z=k | Y=c), weighted by actual bag sizes.
    """
    K, C = pi_matrix.shape
    if bag_weights is None or bag_weights.sum() <= 0:
        p_z = torch.ones(K, dtype=torch.float32) / K
    else:
        p_z = bag_weights.float() / bag_weights.float().sum()

    joint = pi_matrix.float() * p_z.unsqueeze(1)
    p_y = joint.sum(dim=0, keepdim=True).clamp(min=1e-8)
    return (joint / p_y).t()


def loss_ul_surrogate(logits, bag_ids, q_matrix, eps=1e-8):
    """Instance-Level Surrogate-Set Classification (L_UL)."""
    p_y_x = F.softmax(logits, dim=-1)
    p_z_x = torch.matmul(p_y_x, q_matrix)
    log_p_z_x = torch.log(p_z_x.gather(1, bag_ids.unsqueeze(1)).clamp(min=eps))
    return -log_p_z_x.mean()


# -------------------------------------------------------------------------
# Task-Grouped Prior Replay Buffer
# -------------------------------------------------------------------------
class PriorReplayBuffer:
    """
    Stores intact historical unlabelled bags grouped by task_id so that L_UL
    evaluates surrogate matrices Q_{t'} within each task without breaking X _|_ Z | Y.
    """

    def __init__(self, max_bags_per_task=5, seed=42):
        self.max_bags_per_task = max_bags_per_task
        self.rng = np.random.default_rng(seed)
        self.tasks = {}  # task_id -> list of {'X', 'pi'}

    def push(self, X, z, pi_matrix, task_id):
        unique_bags = torch.unique(z).cpu().numpy()
        n_keep = min(self.max_bags_per_task, len(unique_bags))
        sampled_bags = self.rng.choice(unique_bags, size=n_keep, replace=False)

        bag_list = []
        for b_id in sampled_bags:
            mask = (z == int(b_id))
            if mask.sum() == 0:
                continue
            bag_list.append({
                "X": X[mask].detach().cpu().clone(),
                "pi": pi_matrix[int(b_id)].detach().cpu().clone(),
            })
        self.tasks[task_id] = bag_list

    def is_empty(self):
        return len(self.tasks) == 0

    def sample_grouped(self, max_bags_per_task_step=None):
        """
        Returns a list of (rep_x, rep_z, rep_pi, bag_weights) tuples, one per
        stored historical task.
        """
        grouped = []
        for task_id, bags in self.tasks.items():
            if len(bags) == 0:
                continue
            if max_bags_per_task_step is not None and len(bags) > max_bags_per_task_step:
                chosen_idx = self.rng.choice(len(bags), size=max_bags_per_task_step, replace=False)
                chosen_bags = [bags[i] for i in chosen_idx]
            else:
                chosen_bags = bags

            rep_x = torch.cat([b["X"] for b in chosen_bags], dim=0)
            rep_z = torch.cat(
                [torch.full((len(b["X"]),), i, dtype=torch.long) for i, b in enumerate(chosen_bags)],
                dim=0,
            )
            rep_pi = torch.stack([b["pi"] for b in chosen_bags], dim=0)
            bag_weights = torch.tensor([len(b["X"]) for b in chosen_bags], dtype=torch.float32)
            grouped.append((rep_x, rep_z, rep_pi, bag_weights))
        return grouped


# -------------------------------------------------------------------------
# Spatially Coherent Real Concept Drift Injector
# -------------------------------------------------------------------------
def fit_spatial_drift_rules(X_train, y_train, num_classes_to_drift=2, flip_rate=0.20, seed=42):
    """
    Fits deterministic, spatially coherent pairwise label-flip rules on X_train/y_train.
    - For flip_rate >= 1.0: performs a full pairwise class swap (c_a <-> c_b).
    - For 0 < flip_rate < 1.0: flips 100% of labels inside the top-quantile half-space
      along each class's first principal component, matching flip counts between c_a and c_b
      so global class priors remain balanced (delta_bar ~ 0) while genuinely shifting the
      Bayes decision boundary in a spatially smooth (Lipschitz) region.
    """
    rng = np.random.default_rng(seed)
    X_np = X_train.cpu().numpy()
    y_np = y_train.cpu().numpy()

    num_pairs = num_classes_to_drift // 2
    pairs = [(2 * i, 2 * i + 1) for i in range(num_pairs)]
    rules = []

    for c_a, c_b in pairs:
        idx_a = np.where(y_np == c_a)[0]
        idx_b = np.where(y_np == c_b)[0]
        if len(idx_a) == 0 or len(idx_b) == 0:
            continue

        if flip_rate >= 1.0:
            rules.append({"c_a": c_a, "c_b": c_b, "full_swap": True})
            continue

        n_flip = min(int(np.round(len(idx_a) * flip_rate)), int(np.round(len(idx_b) * flip_rate)))
        if n_flip <= 0:
            continue

        def _fit_halfspace(indices, k_flip):
            pts = X_np[indices]
            mean = pts.mean(axis=0)
            centered = pts - mean
            if len(pts) > 1 and np.linalg.norm(centered) > 1e-8:
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                direction = vh[0]
            else:
                direction = rng.normal(size=pts.shape[1])
                direction /= (np.linalg.norm(direction) + 1e-8)

            proj = centered @ direction
            # Pick threshold so exactly k_flip training points satisfy proj >= thresh
            sorted_proj = np.sort(proj)
            thresh = float(sorted_proj[len(sorted_proj) - k_flip])
            return mean.astype(np.float32), direction.astype(np.float32), thresh

        mean_a, dir_a, thresh_a = _fit_halfspace(idx_a, n_flip)
        mean_b, dir_b, thresh_b = _fit_halfspace(idx_b, n_flip)

        rules.append({
            "c_a": c_a,
            "c_b": c_b,
            "full_swap": False,
            "mean_a": mean_a,
            "dir_a": dir_a,
            "thresh_a": thresh_a,
            "mean_b": mean_b,
            "dir_b": dir_b,
            "thresh_b": thresh_b,
        })

    return rules


def apply_spatial_drift_rules(X, y_base, rules):
    """
    Applies fitted spatial drift rules identically to train or test data.
    Returns (y_drifted, drifted_mask, actual_flip_fraction).
    """
    X_np = X.cpu().numpy()
    y_np = y_base.cpu().numpy()
    y_out = y_np.copy()
    drifted_mask = np.zeros(len(y_np), dtype=bool)

    for r in rules:
        c_a, c_b = r["c_a"], r["c_b"]
        mask_a = (y_np == c_a)
        mask_b = (y_np == c_b)

        if r["full_swap"]:
            flip_a = mask_a
            flip_b = mask_b
        else:
            proj_a = (X_np - r["mean_a"]) @ r["dir_a"]
            proj_b = (X_np - r["mean_b"]) @ r["dir_b"]
            flip_a = mask_a & (proj_a >= r["thresh_a"])
            flip_b = mask_b & (proj_b >= r["thresh_b"])

        y_out[flip_a] = c_b
        y_out[flip_b] = c_a
        drifted_mask |= (flip_a | flip_b)

    actual_flip_frac = float(drifted_mask.mean()) if len(y_np) > 0 else 0.0
    return (
        torch.tensor(y_out, dtype=torch.long),
        torch.tensor(drifted_mask, dtype=torch.bool),
        actual_flip_frac,
    )


# -------------------------------------------------------------------------
# Active Sampling Routines (Discrepancy-Guided Voronoi Medoids)
# -------------------------------------------------------------------------
def _allocate_quotas_deterministic(weights, budget_count, capacities):
    """
    Largest-remainder proportional quota allocation respecting per-cell capacities.
    Eliminates multinomial sampling noise and guarantees sum(quotas) == budget_count.
    """
    n_cells = len(weights)
    quotas = np.zeros(n_cells, dtype=int)
    remaining = int(min(budget_count, capacities.sum()))
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)

    while remaining > 0:
        avail = (capacities - quotas) > 0
        if not np.any(avail):
            break
        w_avail = np.where(avail, w, 0.0)
        if w_avail.sum() <= 0:
            w_avail = avail.astype(np.float64)

        exact = remaining * (w_avail / w_avail.sum())
        add = np.floor(exact).astype(int)
        add = np.minimum(add, capacities - quotas)
        quotas += add
        remaining -= int(add.sum())

        if remaining > 0:
            rem_avail = (capacities - quotas) > 0
            frac = np.where(rem_avail, exact - np.floor(exact), -1.0)
            order = np.argsort(frac)[::-1]
            progressed = False
            for idx in order:
                if remaining == 0:
                    break
                if quotas[idx] < capacities[idx] and (w_avail[idx] > 0 or np.all(w_avail[rem_avail] == 0)):
                    quotas[idx] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    return quotas


def _stable_softmax(values):
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 1:
        return np.array([1.0], dtype=np.float64)
    scale = np.std(vals) + 1e-6
    shifted = (vals - np.max(vals)) / scale
    exps = np.exp(np.clip(shifted, -50.0, 0.0))
    return exps / exps.sum()


def select_active_indices(strategy, model, X, z, pi_matrix, budget_count, num_cells=25, seed=42):
    """
    Selects budget_count instance indices to query using one of 6 strategies:
    random, global_medoids, bagged_medoids_naive, bagged_medoids_ranked,
    bagged_medoids_threshold, bagged_medoids_threshold_ranked.
    """
    N = len(X)
    if budget_count <= 0:
        return np.array([], dtype=int)
    budget_count = min(int(budget_count), N)
    if budget_count >= N:
        return np.arange(N, dtype=int)

    rng = np.random.default_rng(seed)
    X_np = X.cpu().numpy()

    if strategy == "random":
        return rng.choice(N, size=budget_count, replace=False)

    if strategy == "global_medoids":
        n_unique = len(np.unique(X_np, axis=0))
        n_clusters = max(1, min(budget_count, n_unique))
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto").fit(X_np)
        selected = []
        for c_idx in range(n_clusters):
            pts = np.where(km.labels_ == c_idx)[0]
            if len(pts) > 0:
                dists = np.linalg.norm(X_np[pts] - km.cluster_centers_[c_idx], axis=1)
                selected.append(int(pts[np.argmin(dists)]))
        if len(selected) < budget_count:
            pool = np.setdiff1d(np.arange(N), np.array(selected, dtype=int))
            fill = rng.choice(pool, size=budget_count - len(selected), replace=False)
            selected.extend(fill.tolist())
        return np.array(selected[:budget_count], dtype=int)

    # 1. Synthetic Voronoi Tessellation & Discrepancy Sensing
    n_unique = len(np.unique(X_np, axis=0))
    n_cells = max(2, min(num_cells, n_unique))
    km = KMeans(n_clusters=n_cells, random_state=seed, n_init="auto").fit(X_np)
    labels, centroids = km.labels_, km.cluster_centers_

    model.eval()
    with torch.no_grad():
        preds = F.softmax(model(X.to(DEVICE)), dim=-1).cpu().numpy()

    S = pi_matrix.shape[0]
    pi_np = pi_matrix.cpu().numpy()
    z_np = z.cpu().numpy()

    delta_v = np.zeros(n_cells, dtype=np.float64)
    cell_pts = {}
    capacities = np.zeros(n_cells, dtype=int)

    for v in range(n_cells):
        idx_v = np.where(labels == v)[0]
        cell_pts[v] = idx_v
        capacities[v] = len(idx_v)
        if len(idx_v) == 0:
            continue
        pi_hat_v = preds[idx_v].mean(axis=0)
        w_vs = np.bincount(z_np[idx_v], minlength=S).astype(np.float64) / len(idx_v)
        pi_bayes_v = w_vs @ pi_np
        delta_v[v] = float(np.sum((pi_hat_v - pi_bayes_v) ** 2))

    # 2. Filtering & Quota Allocation
    weights = np.zeros(n_cells, dtype=np.float64)
    num_top = max(1, int(np.ceil(n_cells * 0.20)))

    if strategy == "bagged_medoids_naive":
        weights = _stable_softmax(delta_v)

    elif strategy == "bagged_medoids_ranked":
        ranked_cells = np.argsort(delta_v)[::-1][:num_top]
        weights[ranked_cells] = np.maximum(delta_v[ranked_cells], 1e-12)

    elif strategy == "bagged_medoids_threshold":
        med = float(np.median(delta_v))
        mad = float(np.median(np.abs(delta_v - med))) + 1e-8
        cutoff = med + 1.0 * mad
        survivors = np.where(delta_v > cutoff)[0]
        if len(survivors) > 0:
            weights[survivors] = _stable_softmax(delta_v[survivors])
        else:
            weights = np.ones(n_cells, dtype=np.float64)

    elif strategy == "bagged_medoids_threshold_ranked":
        med = float(np.median(delta_v))
        mad = float(np.median(np.abs(delta_v - med))) + 1e-8
        cutoff = med + 1.0 * mad
        excess = np.maximum(0.0, delta_v - cutoff)
        survivors = np.where(excess > 0)[0]
        if len(survivors) > 0:
            # Apply BOTH threshold and top-20% ranking cutoff
            sorted_surv = survivors[np.argsort(excess[survivors])[::-1]][:num_top]
            weights[sorted_surv] = excess[sorted_surv]
        else:
            top_fallback = np.argsort(delta_v)[::-1][:min(2, n_cells)]
            weights[top_fallback] = 1.0

    else:
        raise ValueError(f"Unknown active sampling strategy: {strategy}")

    cell_quotas = _allocate_quotas_deterministic(weights, budget_count, capacities)

    # 3. Spaced-out Medoid Prototype Extraction within each Cell
    selected = []
    for v in range(n_cells):
        q = int(cell_quotas[v])
        pts = cell_pts[v]
        if q <= 0 or len(pts) == 0:
            continue
        if q >= len(pts):
            selected.extend(pts.tolist())
        elif q == 1:
            dists = np.linalg.norm(X_np[pts] - centroids[v], axis=1)
            selected.append(int(pts[np.argmin(dists)]))
        else:
            # Sub-cluster inside Voronoi cell to obtain spaced-out prototypes
            cell_x = X_np[pts]
            n_sub = min(q, len(np.unique(cell_x, axis=0)))
            if n_sub <= 1:
                dists = np.linalg.norm(cell_x - centroids[v], axis=1)
                selected.extend(pts[np.argsort(dists)[:q]].tolist())
            else:
                sub_km = KMeans(n_clusters=n_sub, random_state=seed + v, n_init="auto").fit(cell_x)
                sub_sel = []
                for sc in range(n_sub):
                    sc_local = np.where(sub_km.labels_ == sc)[0]
                    if len(sc_local) > 0:
                        d = np.linalg.norm(cell_x[sc_local] - sub_km.cluster_centers_[sc], axis=1)
                        sub_sel.append(int(pts[sc_local[np.argmin(d)]]))
                if len(sub_sel) < q:
                    rem_pts = np.setdiff1d(pts, np.array(sub_sel, dtype=int))
                    d_rem = np.linalg.norm(X_np[rem_pts] - centroids[v], axis=1)
                    sub_sel.extend(rem_pts[np.argsort(d_rem)[:q - len(sub_sel)]].tolist())
                selected.extend(sub_sel[:q])

    if len(selected) < budget_count:
        pool = np.setdiff1d(np.arange(N), np.array(selected, dtype=int))
        fill = rng.choice(pool, size=budget_count - len(selected), replace=False)
        selected.extend(fill.tolist())

    return np.array(selected[:budget_count], dtype=int)


# -------------------------------------------------------------------------
# Evaluation Routine
# -------------------------------------------------------------------------
def evaluate_model(model, X, y, mask=None, batch_size=256):
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        X = X[mask]
        y = y[mask]

    model.eval()
    correct, total = 0, 0
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            preds = model(bx).argmax(dim=-1)
            correct += (preds == by).sum().item()
            total += by.size(0)
    return 100.0 * (correct / total) if total > 0 else 0.0


# -------------------------------------------------------------------------
# Dataset Generators (Strict Train/Test Splits, No Scaler Leakage)
# -------------------------------------------------------------------------
def load_base_mnist(max_train=18000, max_test=9000):
    """
    Loads official MNIST train and test splits with reliable mirror fallbacks.
    Returns (X_train, y_train, X_test, y_test) with shapes (N, 28, 28) in [0, 1].
    """
    datasets.MNIST.mirrors = [
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "http://yann.lecun.com/exdb/mnist/",
    ]
    transform = transforms.Compose([transforms.ToTensor()])
    raw_dir = Path("./data/MNIST/raw")

    try:
        tr = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        te = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        X_tr = tr.data[:max_train].float() / 255.0
        y_tr = tr.targets[:max_train].long()
        X_te = te.data[:max_test].float() / 255.0
        y_te = te.targets[:max_test].long()
        return X_tr, y_tr, X_te, y_te
    except Exception as err:
        print(f"[Warning] Torchvision download failed: {err}. Trying OpenML fallback...")
        if raw_dir.exists():
            shutil.rmtree(raw_dir, ignore_errors=True)

    mnist_openml = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X_all = mnist_openml.data.astype(np.float32) / 255.0
    y_all = mnist_openml.target.astype(np.int64)

    X_tr = torch.tensor(X_all[:max_train], dtype=torch.float32).view(-1, 28, 28)
    y_tr = torch.tensor(y_all[:max_train], dtype=torch.long)
    X_te = torch.tensor(X_all[60000:60000 + max_test], dtype=torch.float32).view(-1, 28, 28)
    y_te = torch.tensor(y_all[60000:60000 + max_test], dtype=torch.long)
    return X_tr, y_tr, X_te, y_te


def _colour_mnist_images(X_gray, hue_angle):
    rgb = colorsys.hsv_to_rgb(hue_angle, 0.8, 1.0)
    rgb_tensor = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
    c_x = X_gray.unsqueeze(1).repeat(1, 3, 1, 1) * rgb_tensor
    return c_x.view(c_x.shape[0], -1)


def get_mnist_stream(
    is_coloured=False,
    virtual_hue_shift=False,
    num_classes_drift=0,
    flip_rate=0.0,
    seed=42,
    max_train=18000,
    max_test=9000,
):
    """
    Unified MNIST stream generator returning:
        train_tasks: list of (X_tr, y_tr)
        test_tasks:  list of (X_te, y_te, drifted_mask_te)
        in_dim, num_classes, actual_train_flip_pct
    """
    X_tr, y_tr, X_te, y_te = load_base_mnist(max_train=max_train, max_test=max_test)
    tr_per_task = len(X_tr) // 3
    te_per_task = len(X_te) // 3

    hue_angles = [0.0, 20.0 / 360.0, 40.0 / 360.0] if virtual_hue_shift else [0.0, 0.0, 0.0]
    in_dim = 3 * 28 * 28 if is_coloured else 28 * 28

    train_tasks, test_tasks = [], []
    actual_flip_pct = 0.0

    for t in range(3):
        tx_tr = X_tr[t * tr_per_task:(t + 1) * tr_per_task]
        ty_tr = y_tr[t * tr_per_task:(t + 1) * tr_per_task].clone()
        tx_te = X_te[t * te_per_task:(t + 1) * te_per_task]
        ty_te = y_te[t * te_per_task:(t + 1) * te_per_task].clone()

        if is_coloured:
            fx_tr = _colour_mnist_images(tx_tr, hue_angles[t])
            fx_te = _colour_mnist_images(tx_te, hue_angles[t])
        else:
            fx_tr = tx_tr.view(len(tx_tr), -1)
            fx_te = tx_te.view(len(tx_te), -1)

        if t == 2 and num_classes_drift > 0 and flip_rate > 0.0:
            rules = fit_spatial_drift_rules(
                fx_tr, ty_tr, num_classes_to_drift=num_classes_drift, flip_rate=flip_rate, seed=seed
            )
            ty_tr, _, actual_flip_pct = apply_spatial_drift_rules(fx_tr, ty_tr, rules)
            ty_te, drift_mask_te, _ = apply_spatial_drift_rules(fx_te, ty_te, rules)
        else:
            drift_mask_te = torch.zeros(len(ty_te), dtype=torch.bool)

        train_tasks.append((fx_tr, ty_tr))
        test_tasks.append((fx_te, ty_te, drift_mask_te))

    return train_tasks, test_tasks, in_dim, 10, actual_flip_pct


def _split_and_scale_tabular(X_all, y_all, num_classes, num_classes_drift=0, flip_rate=0.0, seed=42):
    """
    Splits a temporal tabular stream into 3 windows, holds out 20% test data per window,
    fits StandardScaler strictly on Task 0 training data, and optionally injects spatial
    real drift consistently on Task 2 train & test splits.
    """
    rng = np.random.default_rng(seed)
    split_size = len(X_all) // 3
    raw_train, raw_test = [], []

    for t in range(3):
        xw = X_all[t * split_size:(t + 1) * split_size]
        yw = y_all[t * split_size:(t + 1) * split_size]
        perm = rng.permutation(len(xw))
        n_tr = int(0.8 * len(xw))
        raw_train.append((xw[perm[:n_tr]], yw[perm[:n_tr]]))
        raw_test.append((xw[perm[n_tr:]], yw[perm[n_tr:]]))

    # Fit scaler strictly on Task 0 training split to prevent future feature leakage
    scaler = StandardScaler().fit(raw_train[0][0])

    train_tasks, test_tasks = [], []
    actual_flip_pct = 0.0

    for t in range(3):
        fx_tr = torch.tensor(scaler.transform(raw_train[t][0]), dtype=torch.float32)
        ty_tr = torch.tensor(raw_train[t][1], dtype=torch.long)
        fx_te = torch.tensor(scaler.transform(raw_test[t][0]), dtype=torch.float32)
        ty_te = torch.tensor(raw_test[t][1], dtype=torch.long)

        if t == 2 and num_classes_drift > 0 and flip_rate > 0.0:
            k_drift = min(num_classes_drift, (num_classes // 2) * 2)
            rules = fit_spatial_drift_rules(
                fx_tr, ty_tr, num_classes_to_drift=k_drift, flip_rate=flip_rate, seed=seed
            )
            ty_tr, _, actual_flip_pct = apply_spatial_drift_rules(fx_tr, ty_tr, rules)
            ty_te, drift_mask_te, _ = apply_spatial_drift_rules(fx_te, ty_te, rules)
        else:
            drift_mask_te = torch.zeros(len(ty_te), dtype=torch.bool)

        train_tasks.append((fx_tr, ty_tr))
        test_tasks.append((fx_te, ty_te, drift_mask_te))

    return train_tasks, test_tasks, X_all.shape[1], num_classes, actual_flip_pct


def get_tabular_elec2(flip_rate=0.0, seed=42):
    """Electricity (ELEC2) temporal stream with optional spatial real drift at Task 3."""
    elec = fetch_openml(name="electricity", version=1, as_frame=True, parser="liac-arff")
    df = elec.frame.dropna()
    feature_cols = [c for c in df.columns if c not in ["class", "date"]]
    X = pd.get_dummies(df[feature_cols], dtype=np.float32).values.astype(np.float32)
    y = (df["class"].astype(str) == "UP").values.astype(np.int64)
    k_drift = 2 if flip_rate > 0.0 else 0
    return _split_and_scale_tabular(X, y, num_classes=2, num_classes_drift=k_drift, flip_rate=flip_rate, seed=seed)


def get_tabular_covertype(num_classes_drift=0, flip_rate=0.0, seed=42, max_samples=18000):
    """Forest Covertype temporal stream with optional spatial real drift at Task 3."""
    cov = fetch_covtype()
    X = cov.data[:max_samples].astype(np.float32)
    y = (cov.target[:max_samples] - 1).astype(np.int64)
    return _split_and_scale_tabular(
        X, y, num_classes=7, num_classes_drift=num_classes_drift, flip_rate=flip_rate, seed=seed
    )