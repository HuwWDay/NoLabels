"""
train_active_llp.py: Unified Active Learning Continual Experiment Driver for LLP.
Supports both image streams (Coloured MNIST) and tabular streams (Electricity, Covertype).
Compares Discrepancy-Guided Medoid querying against Uncertainty and Random baselines
when concept drift occurs in weakly supervised streams.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dataset import ColouredMNISTStream
from tabular_stream import TabularStream
from losses import BagProportionLoss, SurrogateSetClassificationLoss
from models import ContinualMLP, ContinualWrapper
from active_learning import DriftGuidedActiveLearner


def evaluate_task(model: torch.nn.Module, test_x: torch.Tensor, test_y: torch.Tensor, batch_size: int = 512) -> float:
    """Computes instance classification accuracy on a target evaluation set."""
    model.eval()
    correct = 0
    total = len(test_y)
    device = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, total, batch_size):
            bx = test_x[i:i + batch_size].to(device)
            by = test_y[i:i + batch_size].to(device)
            logits = model(bx)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == by).sum().item()
    return (correct / total) * 100.0


def select_uncertainty_samples(model: torch.nn.Module, instances: torch.Tensor, budget: int, batch_size: int = 512) -> list[int]:
    """Selects instances with minimal prediction margin (highest boundary ambiguity)."""
    model.eval()
    device = next(model.parameters()).device
    margins = []
    with torch.no_grad():
        for i in range(0, len(instances), batch_size):
            bx = instances[i:i + batch_size].to(device)
            probs = torch.softmax(model(bx), dim=1)
            top2 = torch.topk(probs, k=2, dim=1).values
            margin = (top2[:, 0] - top2[:, 1]).cpu().numpy()
            margins.extend(margin)
    margins = np.array(margins)
    return np.argsort(margins)[:budget].tolist()


def select_random_samples(total_count: int, budget: int, seed: int = 42) -> list[int]:
    """Uniform random instance baseline."""
    np.random.seed(seed)
    return np.random.choice(total_count, size=budget, replace=False).tolist()


def plot_active_comparison(
    task_retention_matrix: list[list[float]],
    dataset_name: str,
    strategy: str,
    budget: int,
    loss_type: str,
    seed: int,
    output_dir: str
):
    """Generates task retention and recovery plot without plt.title."""
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    num_phases = len(task_retention_matrix)
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b"]

    for task_idx in range(num_phases):
        task_accs = [
            task_retention_matrix[eval_phase][task_idx]
            for eval_phase in range(task_idx, num_phases)
        ]
        eval_steps = list(range(task_idx + 1, num_phases + 1))
        ax.plot(
            eval_steps,
            task_accs,
            marker="o",
            lw=2,
            color=colors[task_idx % len(colors)],
            label=f"Task {task_idx + 1}"
        )

    ax.set_xlabel("Streaming Phase")
    ax.set_ylabel("Instance Accuracy (%)")
    ax.set_xticks(list(range(1, num_phases + 1)))
    ax.set_ylim([0, 105])
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, loc="lower left")
    plt.tight_layout()
    acc_plot_path = os.path.join(output_dir, f"retention_{dataset_name}_{loss_type}_{strategy}_B{budget}_seed{seed}.png")
    fig.savefig(acc_plot_path)
    plt.close(fig)


def run_active_experiment(
    dataset_name: str = "cmnist",
    loss_type: str = "prop",
    strategy: str = "medoid",
    budget: int = 100,
    seed: int = 42,
    epochs_per_task: int = 20,
    eta_al: float = 1.0,
    data_dir: str = "./data",
    output_dir: str = "./results_active"
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Dataset initialisation & task configuration
    if dataset_name == "cmnist":
        stream = ColouredMNISTStream(root=data_dir)
        input_dim = 3 * 28 * 28
        num_classes = 10
        num_phases = 3
        # Phase 3 introduces real drift via label permutation[cite: 3, 4, 8]
        cmnist_configs = [
            {"id": 0, "hue": 0.0, "real_drift": None},
            {"id": 1, "hue": 20.0, "real_drift": None},
            {"id": 2, "hue": 40.0, "real_drift": {3: 8, 8: 3, 4: 9, 9: 4}},
        ]
    else:
        stream = TabularStream(dataset_name=dataset_name, root=data_dir)
        input_dim = stream.input_dim
        num_classes = stream.num_classes
        num_phases = 3

    # 2. Continual architecture setup[cite: 8]
    backbone = ContinualMLP(input_dim=input_dim, num_classes=num_classes)[cite: 8]
    model = ContinualWrapper(backbone).to(device)[cite: 8]

    lr = 3e-3[cite: 8]
    weight_decay = 1e-4[cite: 8]
    batch_size = 256
    lambda_kd = 0.05 if loss_type == "prop" else 0.10[cite: 9]

    eval_cache = []
    evaluation_records = []
    task_retention_matrix = []

    print("=" * 70)
    print(f"Active LLP Run: Dataset={dataset_name.upper()} | Loss={loss_type.upper()} | Strategy={strategy} | Budget={budget} | Seed={seed}")
    print("=" * 70)

    for task_idx in range(num_phases):
        print(f"\n--- Phase {task_idx + 1}/{num_phases} ---")

        # 3. Stream window fetching & Bag generation
        if dataset_name == "cmnist":
            t_cfg = cmnist_configs[task_idx]
            has_drift = t_cfg["real_drift"] is not None
            train_x, train_y = stream.get_task_data(
                task_id=t_cfg["id"],
                hue_angle=t_cfg["hue"],
                real_drift_pairs=t_cfg["real_drift"],
                is_train=True
            )
            test_x, test_y = stream.get_task_data(
                task_id=t_cfg["id"],
                hue_angle=t_cfg["hue"],
                real_drift_pairs=t_cfg["real_drift"],
                is_train=False
            )
            bagged_data = stream.create_bagged_dataset(
                train_x, train_y, num_bags=100, bag_size=100, alpha=0.3, seed=seed + task_idx
            )[cite: 8]
        else:
            # Tabular prequential tasks naturally undergo concept drift
            has_drift = (task_idx > 0)
            train_x, train_y, test_x, test_y = stream.get_stream_task(task_id=task_idx, window_size=3000)
            bagged_data = stream.create_bagged_dataset(
                train_x, train_y, num_bags=20, alpha=0.5, seed=seed + task_idx
            )[cite: 8]

        eval_cache.append((test_x, test_y))
        loader = DataLoader(bagged_data, batch_size=batch_size, shuffle=True)

        # 4. Active prototype / sample acquisition
        active_loader = None
        if has_drift and strategy != "none" and budget > 0:
            print(f"Triggering Active Protocol ({strategy.upper()}) with Budget B = {budget}...")

            if strategy == "medoid":
                num_cells = 25 if dataset_name == "cmnist" else 10
                al_agent = DriftGuidedActiveLearner(num_spatial_cells=num_cells, drift_threshold=0.03)[cite: 10, 11]
                queried_indices = al_agent.select_prototypes(
                    images=train_x,
                    bag_indices=bagged_data.bag_indices,
                    true_source_priors=bagged_data.priors,
                    model=model.backbone,
                    budget=budget
                )
            elif strategy == "uncertainty":
                queried_indices = select_uncertainty_samples(
                    model=model.backbone,
                    instances=train_x,
                    budget=budget
                )
            elif strategy == "random":
                queried_indices = select_random_samples(
                    total_count=len(train_x),
                    budget=budget,
                    seed=seed + task_idx
                )
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            queried_x = train_x[queried_indices]
            queried_y = train_y[queried_indices]
            active_dataset = TensorDataset(queried_x, queried_y)
            active_loader = DataLoader(active_dataset, batch_size=min(32, budget), shuffle=True)
            print(f"Acquired {len(queried_indices)} ground-truth labeled prototypes.")

        # 5. Objectives & Optimisation[cite: 3, 8]
        optimizer = torch.optim.AdamW(model.backbone.parameters(), lr=lr, weight_decay=weight_decay)[cite: 8]
        if loss_type == "prop":
            criterion = BagProportionLoss()[cite: 3]
        elif loss_type == "ul":
            criterion = SurrogateSetClassificationLoss(bagged_data.priors.to(device))[cite: 3]
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        active_iter = iter(active_loader) if active_loader is not None else None

        for epoch in range(1, epochs_per_task + 1):
            model.train()
            running_loss = 0.0

            for bx, _, b_bag_idx, _ in loader:
                bx = bx.to(device)
                b_bag_idx = b_bag_idx.to(device)

                optimizer.zero_grad()
                logits = model(bx)
                probs = torch.softmax(logits, dim=1)

                if loss_type == "prop":
                    surr_loss = criterion(probs, b_bag_idx, bagged_data.priors)[cite: 3]
                else:
                    surr_loss = criterion(probs, b_bag_idx)[cite: 3]

                kd_loss = model.compute_kd_loss(bx) if task_idx > 0 else torch.tensor(0.0, device=device)[cite: 8]
                total_loss = surr_loss + lambda_kd * kd_loss[cite: 7]

                # Prototype supervision loss[cite: 7]
                if active_loader is not None:
                    try:
                        ax_batch, ay_batch = next(active_iter)
                    except StopIteration:
                        active_iter = iter(active_loader)
                        ax_batch, ay_batch = next(active_iter)

                    ax_batch = ax_batch.to(device)
                    ay_batch = ay_batch.to(device)
                    al_logits = model(ax_batch)
                    proto_loss = F.cross_entropy(al_logits, ay_batch)
                    total_loss = total_loss + eta_al * proto_loss[cite: 7]

                total_loss.backward()
                optimizer.step()
                running_loss += total_loss.item()

            mean_loss = running_loss / len(loader)
            if epoch % 5 == 0 or epoch == epochs_per_task:
                print(f"Epoch {epoch:02d}/{epochs_per_task:02d} | Loss: {mean_loss:.4f}")

        # Update teacher snapshot[cite: 8]
        model.freeze_teacher()

        # 6. Retention evaluation[cite: 8]
        print(f"\nEvaluation Matrix after Phase {task_idx + 1}:")
        phase_accs = []
        for seen_idx, (t_x, t_y) in enumerate(eval_cache):
            acc = evaluate_task(model.backbone, t_x, t_y)
            phase_accs.append(acc)
            print(f"  Task {seen_idx + 1} Acc: {acc:.2f}%")

            evaluation_records.append({
                "dataset": dataset_name,
                "loss_type": loss_type,
                "strategy": strategy,
                "budget": budget,
                "seed": seed,
                "evaluated_at_phase": task_idx + 1,
                "target_task": seen_idx + 1,
                "accuracy": acc
            })

        task_retention_matrix.append(phase_accs)
        print(f"  Stream Mean: {np.mean(phase_accs):.2f}%")

    # 7. Save CSVs and figures without plt.title
    tag = f"{dataset_name}_{loss_type}_{strategy}_B{budget}_seed{seed}"
    df = pd.DataFrame(evaluation_records)
    csv_path = os.path.join(output_dir, f"metrics_{tag}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[Saved CSV]: {csv_path}")

    plot_active_comparison(
        task_retention_matrix=task_retention_matrix,
        dataset_name=dataset_name,
        strategy=strategy,
        budget=budget,
        loss_type=loss_type,
        seed=seed,
        output_dir=output_dir
    )
    print(f"[Saved Plot]: Output figures written to {output_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Active Learning for Drifting LLP")
    parser.add_argument("--dataset", type=str, default="cmnist", choices=["cmnist", "electricity", "covertype"])
    parser.add_argument("--loss", type=str, default="prop", choices=["prop", "ul"], help="Surrogate loss")[cite: 3]
    parser.add_argument("--strategy", type=str, default="medoid", choices=["medoid", "uncertainty", "random", "none"])
    parser.add_argument("--budget", type=int, default=100, help="Label budget B at drift phases")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per phase")[cite: 8]
    parser.add_argument("--eta_al", type=float, default=1.0, help="Supervision weight on AL loss")
    parser.add_argument("--data_dir", type=str, default="./data", help="Data root directory")
    parser.add_argument("--output_dir", type=str, default="./results_active", help="Results folder")
    args = parser.parse_args()

    run_active_experiment(
        dataset_name=args.dataset,
        loss_type=args.loss,
        strategy=args.strategy,
        budget=args.budget,
        seed=args.seed,
        epochs_per_task=args.epochs,
        eta_al=args.eta_al,
        data_dir=args.data_dir,
        output_dir=args.output_dir
    )