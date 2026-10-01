"""
train_llp.py: Continual learning driver for Learning from Label Proportions (LLP).
Supports L_prop and L_UL objectives, logs evaluation matrices to CSV, and generates
loss and accuracy trajectory plots (without titles) for publications.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from dataset import ColouredMNISTStream
from losses import BagProportionLoss, SurrogateSetClassificationLoss
from models import ContinualMLP, ContinualWrapper


def evaluate_task(model: torch.nn.Module, test_imgs: torch.Tensor, test_labels: torch.Tensor, batch_size: int = 512) -> float:
    """Computes instance classification accuracy on a target evaluation set."""
    model.eval()
    correct = 0
    total = len(test_labels)
    device = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, total, batch_size):
            bx = test_imgs[i:i + batch_size].to(device)
            by = test_labels[i:i + batch_size].to(device)
            logits = model(bx)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == by).sum().item()
    return (correct / total) * 100.0


def plot_metrics(
    epoch_losses: list[float],
    task_retention_matrix: list[list[float]],
    loss_type: str,
    seed: int,
    output_dir: str
):
    """
    Plots training loss and task accuracy progression without plt.title.
    Saves standalone figures for the paper.
    """
    # 1. Training Loss Trajectory Plot
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    ax.plot(range(1, len(epoch_losses) + 1), epoch_losses, color="#1f77b4", lw=2, label="Total Loss")
    ax.set_xlabel("Cumulative Epochs")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True)
    plt.tight_layout()
    loss_plot_path = os.path.join(output_dir, f"loss_curve_{loss_type}_seed{seed}.png")
    fig.savefig(loss_plot_path)
    plt.close(fig)

    # 2. Task Accuracy / Retention Progression Plot
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    num_phases = len(task_retention_matrix)
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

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
    acc_plot_path = os.path.join(output_dir, f"retention_curve_{loss_type}_seed{seed}.png")
    fig.savefig(acc_plot_path)
    plt.close(fig)


def run_experiment(
    loss_type: str = "prop",
    seed: int = 42,
    epochs_per_task: int = 20,
    data_dir: str = "./data",
    output_dir: str = "./results"
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stream = ColouredMNISTStream(root=data_dir)

    # Continual Phases: 0 deg (Red), 20 deg (Orange), 40 deg (Yellow/Green)
    # Phase 3 introduces real drift: Swap labels (3 <-> 8) and (4 <-> 9)
    tasks = [
        {"id": 0, "hue": 0.0, "real_drift": None},
        {"id": 1, "hue": 20.0, "real_drift": None},
        {"id": 2, "hue": 40.0, "real_drift": {3: 8, 8: 3, 4: 9, 9: 4}},
    ]

    backbone = ContinualMLP(input_dim=3 * 28 * 28, num_classes=10)
    model = ContinualWrapper(backbone).to(device)

    lr = 3e-3
    weight_decay = 1e-4
    batch_size = 256
    lambda_kd = 0.05 if loss_type == "prop" else 0.10

    eval_cache = []
    epoch_losses = []
    evaluation_records = []
    task_retention_matrix = []

    print("=" * 60)
    print(f"Starting LLP Experiment: Objective={loss_type.upper()} | Seed={seed}")
    print("=" * 60)

    for task_idx, t_cfg in enumerate(tasks):
        print(f"\n--- Phase {task_idx + 1}: Hue={t_cfg['hue']}°, Real Drift={t_cfg['real_drift'] is not None} ---")

        # 1. Fetch streaming data
        train_imgs, train_targets = stream.get_task_data(
            task_id=t_cfg["id"],
            hue_angle=t_cfg["hue"],
            real_drift_pairs=t_cfg["real_drift"],
            is_train=True
        )
        test_imgs, test_targets = stream.get_task_data(
            task_id=t_cfg["id"],
            hue_angle=t_cfg["hue"],
            real_drift_pairs=t_cfg["real_drift"],
            is_train=False
        )
        eval_cache.append((test_imgs, test_targets))

        # 2. Partition training data into weakly supervised bags
        bagged_data = stream.create_bagged_dataset(
            train_imgs,
            train_targets,
            num_bags=100,
            bag_size=100,
            alpha=0.3,
            seed=seed + task_idx
        )
        loader = DataLoader(bagged_data, batch_size=batch_size, shuffle=True)

        # 3. Setup loss objective
        optimizer = torch.optim.AdamW(model.backbone.parameters(), lr=lr, weight_decay=weight_decay)
        if loss_type == "prop":
            criterion = BagProportionLoss()
        elif loss_type == "ul":
            criterion = SurrogateSetClassificationLoss(bagged_data.priors.to(device))
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        # 4. Training loop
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
                    surr_loss = criterion(probs, b_bag_idx, bagged_data.priors)
                else:
                    surr_loss = criterion(probs, b_bag_idx)

                kd_loss = model.compute_kd_loss(bx) if task_idx > 0 else torch.tensor(0.0, device=device)
                total_loss = surr_loss + lambda_kd * kd_loss
                total_loss.backward()
                optimizer.step()

                running_loss += total_loss.item()

            mean_epoch_loss = running_loss / len(loader)
            epoch_losses.append(mean_epoch_loss)

            if epoch % 5 == 0 or epoch == epochs_per_task:
                print(f"Epoch {epoch:02d}/{epochs_per_task:02d} | Loss: {mean_epoch_loss:.4f}")

        # Anchor current model as teacher for the next phase
        model.freeze_teacher()

        # 5. Evaluate backward retention and current task accuracy
        print(f"\nEvaluation Matrix after Phase {task_idx + 1}:")
        phase_accuracies = []
        for seen_idx, (t_x, t_y) in enumerate(eval_cache):
            acc = evaluate_task(model.backbone, t_x, t_y)
            phase_accuracies.append(acc)
            print(f"  Task {seen_idx + 1} Acc: {acc:.2f}%")

            evaluation_records.append({
                "loss_type": loss_type,
                "seed": seed,
                "evaluated_at_phase": task_idx + 1,
                "target_task": seen_idx + 1,
                "accuracy": acc
            })

        task_retention_matrix.append(phase_accuracies)
        print(f"  Stream Mean: {np.mean(phase_accuracies):.2f}%")

    # 6. Save metrics to CSV
    metrics_df = pd.DataFrame(evaluation_records)
    csv_path = os.path.join(output_dir, f"metrics_{loss_type}_seed{seed}.csv")
    metrics_df.to_csv(csv_path, index=False)
    print(f"\n[Saved CSV]: {csv_path}")

    # Also export the training loss trajectory to CSV
    loss_df = pd.DataFrame({
        "cumulative_epoch": range(1, len(epoch_losses) + 1),
        "loss": epoch_losses
    })
    loss_csv_path = os.path.join(output_dir, f"loss_trajectory_{loss_type}_seed{seed}.csv")
    loss_df.to_csv(loss_csv_path, index=False)
    print(f"[Saved CSV]: {loss_csv_path}")

    # 7. Generate plots without plt.title
    plot_metrics(
        epoch_losses=epoch_losses,
        task_retention_matrix=task_retention_matrix,
        loss_type=loss_type,
        seed=seed,
        output_dir=output_dir
    )
    print(f"[Saved Plots]: Figures saved in {output_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLP Continual Training Driver")
    parser.add_argument("--loss", type=str, default="prop", choices=["prop", "ul"], help="Surrogate loss type")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per task phase")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory where MNIST data is stored")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save CSVs and plots")
    args = parser.parse_args()

    run_experiment(
        loss_type=args.loss,
        seed=args.seed,
        epochs_per_task=args.epochs,
        data_dir=args.data_dir,
        output_dir=args.output_dir
    )