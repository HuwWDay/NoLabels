"""
common.py: Shared dataset generators, neural architectures, LLP loss functions,
and evaluation routines for HPC benchmarking.
"""

import os
import copy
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
# Neural Network Architectures
# -------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    def __init__(self, in_dim, num_classes, hidden_dims=[256, 128]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], num_classes)
        )

    def forward(self, x):
        return self.net(x)

# -------------------------------------------------------------------------
# Bagging & Weak Supervision Priors
# -------------------------------------------------------------------------
def generate_dirichlet_bags(X, y_true, y_weak_prior, num_bags=25, bag_size=100, 
                            alpha=0.3, num_classes=10, seed=42):
    """
    Partitions instances into K bags governed by class priors sampled from Dirichlet(alpha).
    Simulates epistemic masking by reporting historical bag proportions Pi from y_weak_prior.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    class_indices = {c: torch.where(y_weak_prior == c)[0].tolist() for c in range(num_classes)}
    bags_x, bags_y_true, bag_ids = [], [], []
    pi_matrix = torch.zeros(num_bags, num_classes)

    for k in range(num_bags):
        proportions = np.random.dirichlet([alpha] * num_classes)
        class_counts = np.random.multinomial(bag_size, proportions)
        
        bag_x, bag_yt = [], []
        for c, count in enumerate(class_counts):
            if count == 0 or len(class_indices[c]) == 0:
                continue
            sampled = np.random.choice(class_indices[c], size=count, replace=(len(class_indices[c]) < count))
            bag_x.append(X[sampled])
            bag_yt.append(y_true[sampled])

        k_x = torch.cat(bag_x, dim=0)
        k_yt = torch.cat(bag_yt, dim=0)
        
        # Historical aggregate prior (simulating weak proportion knowledge)
        pi_matrix[k] = torch.tensor(class_counts, dtype=torch.float32) / bag_size
        
        bags_x.append(k_x)
        bags_y_true.append(k_yt)
        bag_ids.append(torch.full((len(k_x),), k, dtype=torch.long))

    return torch.cat(bags_x), torch.cat(bags_y_true), torch.cat(bag_ids), pi_matrix

# -------------------------------------------------------------------------
# LLP Weak Supervision Losses
# -------------------------------------------------------------------------
def loss_prop_matching(logits, bag_ids, pi_matrix, eps=1e-8):
    """Direct Bag-Level Proportion Matching (L_prop)."""
    probs = F.softmax(logits, dim=-1)
    num_bags = pi_matrix.shape[0]
    kl_total = 0.0
    for k in range(num_bags):
        mask = (bag_ids == k)
        if mask.sum() == 0:
            continue
        pi_pred = probs[mask].mean(dim=0)
        pi_target = pi_matrix[k].to(logits.device)
        kl = F.kl_div((pi_pred + eps).log(), pi_target, reduction='batchmean')
        kl_total += kl
    return kl_total / num_bags

def build_q_matrix(pi_matrix):
    """Surrogate transformation matrix Q mapping posteriors to bag assignments."""
    K, C = pi_matrix.shape
    p_z = torch.ones(K) / K
    joint = pi_matrix * p_z.unsqueeze(1)
    p_y = joint.sum(dim=0, keepdim=True) + 1e-8
    return (joint / p_y).t()

def loss_ul_surrogate(logits, bag_ids, q_matrix, eps=1e-8):
    """Instance-Level Surrogate-Set Classification (L_UL)."""
    p_y_x = F.softmax(logits, dim=-1)
    p_z_x = torch.matmul(p_y_x, q_matrix)
    log_p_z_x = torch.log(p_z_x.gather(1, bag_ids.unsqueeze(1)).clamp(min=eps))
    return -log_p_z_x.mean()

# -------------------------------------------------------------------------
# Replay Buffer
# -------------------------------------------------------------------------
class PriorReplayBuffer:
    """Stores intact historical unlabelled bags and their class prior vectors."""
    def __init__(self, max_bags_per_task=10):
        self.max_bags_per_task = max_bags_per_task
        self.buffer = []

    def push(self, X, z, pi_matrix):
        unique_bags = torch.unique(z).tolist()
        sampled_bags = np.random.choice(
            unique_bags, 
            size=min(self.max_bags_per_task, len(unique_bags)), 
            replace=False
        )
        for k_idx, b_id in enumerate(sampled_bags):
            mask = (z == b_id)
            self.buffer.append({
                'X': X[mask].clone(),
                'z': torch.full((mask.sum(),), k_idx, dtype=torch.long),
                'pi': pi_matrix[b_id].clone()
            })

    def sample(self):
        if len(self.buffer) == 0:
            return None, None, None
        rep_x = torch.cat([b['X'] for b in self.buffer], dim=0)
        rep_z = torch.cat([torch.full((len(b['X']),), i, dtype=torch.long) for i, b in enumerate(self.buffer)], dim=0)
        rep_pi = torch.stack([b['pi'] for b in self.buffer], dim=0)
        return rep_x, rep_z, rep_pi

# -------------------------------------------------------------------------
# Evaluation Routine
# -------------------------------------------------------------------------
def evaluate_model(model, X, y, batch_size=256):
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
# Dataset Generators
# -------------------------------------------------------------------------
def load_base_mnist(max_samples=18000):
    """
    Robust MNIST loader with working mirror endpoints and OpenML fallback.
    """
    # 1. Prioritize reliable mirrors over yann.lecun.com
    datasets.MNIST.mirrors = [
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "http://yann.lecun.com/exdb/mnist/",
    ]
    
    transform = transforms.Compose([transforms.ToTensor()])
    raw_dir = Path("./data/MNIST/raw")

    try:
        mnist = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        X = mnist.data[:max_samples].float() / 255.0
        y = mnist.targets[:max_samples]
        return X, y
    except Exception as err:
        print(f"[Warning] Torchvision download failed: {err}. Purging corrupted cache and trying OpenML fallback...")
        if raw_dir.exists():
            shutil.rmtree(raw_dir, ignore_errors=True)

    # 2. Direct fallback via OpenML
    try:
        from sklearn.datasets import fetch_openml
        print("[Info] Fetching MNIST via OpenML...")
        mnist_openml = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X_np = mnist_openml.data[:max_samples].astype(np.float32) / 255.0
        y_np = mnist_openml.target[:max_samples].astype(np.int64)

        X = torch.tensor(X_np, dtype=torch.float32).view(-1, 28, 28)
        y = torch.tensor(y_np, dtype=torch.long)
        return X, y
    except Exception as fallback_err:
        raise RuntimeError(
            f"Failed to fetch MNIST through torchvision and OpenML: {fallback_err}\n"
            "If your compute node lacks internet access, run the download command once on a login node:\n"
            "  python -c \"import torchvision; torchvision.datasets.MNIST('./data', download=True)\""
        )

def get_virtual_coloured_mnist(max_samples=18000):
    """Coloured MNIST: Invariant posterior, varying hue per task."""
    X, y = load_base_mnist(max_samples)
    samples_per_task = max_samples // 3
    hue_angles = [0.0, 20.0 / 360.0, 40.0 / 360.0]
    tasks = []

    for t in range(3):
        start, end = t * samples_per_task, (t + 1) * samples_per_task
        task_x, task_y = X[start:end], y[start:end]
        
        rgb = colorsys.hsv_to_rgb(hue_angles[t], 0.8, 1.0)
        rgb_tensor = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
        c_x = task_x.unsqueeze(1).repeat(1, 3, 1, 1) * rgb_tensor
        c_x = c_x.view(c_x.shape[0], -1)
        tasks.append((c_x, task_y.clone(), task_y.clone()))

    return tasks, 3 * 28 * 28, 10

def get_real_standard_mnist(max_samples=18000):
    """Standard Grayscale MNIST: Invariant features, symmetrical label swapping at t=2."""
    X, y = load_base_mnist(max_samples)
    samples_per_task = max_samples // 3
    perm_map = torch.tensor([(i + 1) % 10 for i in range(10)]) # Cyclic permutation
    tasks = []

    for t in range(3):
        start, end = t * samples_per_task, (t + 1) * samples_per_task
        task_x = X[start:end].view(samples_per_task, -1)
        task_y_prior = y[start:end].clone()
        task_y_true = perm_map[task_y_prior] if t == 2 else task_y_prior.clone()
        tasks.append((task_x, task_y_true, task_y_prior))

    return tasks, 28 * 28, 10

def get_real_coloured_mnist(max_samples=18000):
    """Coloured MNIST: Fixed color (hue=0) across all timepoints, label swapping at t=2."""
    X, y = load_base_mnist(max_samples)
    samples_per_task = max_samples // 3
    perm_map = torch.tensor([(i + 1) % 10 for i in range(10)])
    tasks = []

    rgb = colorsys.hsv_to_rgb(0.0, 0.8, 1.0)
    rgb_tensor = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
    c_x = X.unsqueeze(1).repeat(1, 3, 1, 1) * rgb_tensor
    c_x = c_x.view(c_x.shape[0], -1)

    for t in range(3):
        start, end = t * samples_per_task, (t + 1) * samples_per_task
        task_x = c_x[start:end]
        task_y_prior = y[start:end].clone()
        task_y_true = perm_map[task_y_prior] if t == 2 else task_y_prior.clone()
        tasks.append((task_x, task_y_true, task_y_prior))

    return tasks, 3 * 28 * 28, 10

def get_total_coloured_mnist(max_samples=18000):
    """Coloured MNIST: Both hue changes and label permutations occur."""
    X, y = load_base_mnist(max_samples)
    samples_per_task = max_samples // 3
    perm_map = torch.tensor([(i + 1) % 10 for i in range(10)])
    hue_angles = [0.0, 20.0 / 360.0, 40.0 / 360.0]
    tasks = []

    for t in range(3):
        start, end = t * samples_per_task, (t + 1) * samples_per_task
        task_x, task_y_prior = X[start:end], y[start:end].clone()
        task_y_true = perm_map[task_y_prior] if t == 2 else task_y_prior.clone()

        rgb = colorsys.hsv_to_rgb(hue_angles[t], 0.8, 1.0)
        rgb_tensor = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
        c_x = task_x.unsqueeze(1).repeat(1, 3, 1, 1) * rgb_tensor
        c_x = c_x.view(c_x.shape[0], -1)
        tasks.append((c_x, task_y_true, task_y_prior))

    return tasks, 3 * 28 * 28, 10

def get_tabular_elec2(apply_real_drift=False):
    """Electricity (ELEC2) Stream."""
    elec = fetch_openml(name='electricity', version=1, as_frame=True)
    df = elec.frame.dropna()
    feature_cols = [c for c in df.columns if c not in ['class', 'date']]
    X = pd.get_dummies(df[feature_cols]).values.astype(np.float32)
    y = (df['class'].astype(str) == 'UP').values.astype(np.int64)

    X = StandardScaler().fit_transform(X)
    split_size = len(X) // 3
    tasks = []

    for t in range(3):
        t_x = torch.tensor(X[t * split_size:(t + 1) * split_size], dtype=torch.float32)
        t_y_prior = torch.tensor(y[t * split_size:(t + 1) * split_size], dtype=torch.long)
        t_y_true = (1 - t_y_prior) if (apply_real_drift and t == 2) else t_y_prior.clone()
        tasks.append((t_x, t_y_true, t_y_prior))

    return tasks, X.shape[1], 2

def get_tabular_covertype(apply_real_drift=False, max_samples=18000):
    """Forest Covertype Stream."""
    cov = fetch_covtype()
    X = cov.data[:max_samples].astype(np.float32)
    y = (cov.target[:max_samples] - 1).astype(np.int64)
    X = StandardScaler().fit_transform(X)

    split_size = len(X) // 3
    perm_map = torch.tensor([(i + 1) % 7 for i in range(7)])
    tasks = []

    for t in range(3):
        t_x = torch.tensor(X[t * split_size:(t + 1) * split_size], dtype=torch.float32)
        t_y_prior = torch.tensor(y[t * split_size:(t + 1) * split_size], dtype=torch.long)
        t_y_true = perm_map[t_y_prior] if (apply_real_drift and t == 2) else t_y_prior.clone()
        tasks.append((t_x, t_y_true, t_y_prior))

    return tasks, X.shape[1], 7