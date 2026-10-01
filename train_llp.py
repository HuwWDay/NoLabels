"""
train_llp.py: Continual learning driver for Learning from Label Proportions (LLP).
Supports L_prop and L_UL objectives. Writes evaluation matrices and loss traces to CSV.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import ColouredMNISTStream
from losses import BagProportionLoss, SurrogateSetClassificationLoss
from models import ContinualMLP, ContinualWrapper


def evaluate_task(model: torch.nn.Module, test_imgs: torch.Tensor, test_labels: torch.Tensor, batch_size: int = 512) -> float:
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

    # 3-Phase Stream with Real Drift at Phase 3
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

    print("=" * 60)
    print(f"Starting LLP Run: Loss={loss_type.upper()} | Seed={seed}")
    print("=" * 60)

    for task_idx, t_cfg in enumerate(tasks):
        print(f"\n--- Phase {task_idx + 1}/{len(tasks)}: Hue={t_cfg['hue']}° ---")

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

        bagged_data = stream.create_bagged_dataset(
            train_imgs,
            train_targets,
            num_bags=100,
            bag_size=100,
            alpha=0.3,
            seed=seed + task_idx
        )
        loader = DataLoader(bagged_data, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(model.backbone.parameters(), lr=lr, weight_decay=weight_decay)
        if loss_type == "prop":
            criterion = BagProportionLoss()
        elif loss_type == "ul":
            criterion = SurrogateSetClassificationLoss(bagged_data.priors.to(device))
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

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
            epoch_losses.append({
                "dataset": "cmnist",
                "loss_type": loss_type,
                "strategy": "passive_kd",
                "budget": 0,
                "seed": seed,
                "phase": task_idx + 1,
                "epoch_in_phase": epoch,
                "cumulative_epoch": len(epoch_losses) + 1,
                "loss": mean_epoch_loss
            })

            if epoch % 5 == 0 or epoch == epochs_per_task:
                print(f"Epoch {epoch:02d}/{epochs_per_task:02d} | Loss: {mean_epoch_loss:.4f}")

        model.freeze_teacher()

        # Prequential evaluation across seen domains
        for seen_idx, (t_x, t_y) in enumerate(eval_cache):
            acc = evaluate_task(model.backbone, t_x, t_y)
            evaluation_records.append({
                "dataset": "cmnist",
                "loss_type": loss_type,
                "strategy": "passive_kd",
                "budget": 0,
                "seed": seed,
                "evaluated_at_phase": task_idx + 1,
                "target_task": seen_idx + 1,
                "accuracy": acc
            })

    # Save to CSV
    tag = f"cmnist_{loss_type}_passive_seed{seed}"
    metrics_df = pd.DataFrame(evaluation_records)
    metrics_path = os.path.join(output_dir, f"metrics_{tag}.csv")
    metrics_df.to_csv(metrics_path, index=False)

    loss_df = pd.DataFrame(epoch_losses)
    loss_path = os.path.join(output_dir, f"loss_{tag}.csv")
    loss_df.to_csv(loss_path, index=False)

    print(f"\n[Run Finished] Exported results to:\n - {metrics_path}\n - {loss_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLP Continual Training Driver (CSV Only)")
    parser.add_argument("--loss", type=str, default="prop", choices=["prop", "ul"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results")
    args = parser.parse_args()

    run_experiment(
        loss_type=args.loss,
        seed=args.seed,
        epochs_per_task=args.epochs,
        data_dir=args.data_dir,
        output_dir=args.output_dir
    )