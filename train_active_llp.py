"""
train_active_llp.py: Active Learning Continual Experiment Driver for LLP.
Supports both image (cmnist) and tabular streams. Outputs CSV metrics only.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dataset import ColouredMNISTStream
from tabular_stream import TabularStream
from losses import BagProportionLoss, SurrogateSetClassificationLoss
from models import ContinualMLP, ContinualWrapper
from active_learning import DriftGuidedActiveLearner


def evaluate_task(
    model: torch.nn.Module,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    batch_size: int = 512
) -> dict[str, float]:
    """Computes top-1 instance classification accuracy."""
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

    acc = (correct / total) * 100.0
    return {"accuracy": acc}


def select_uncertainty_samples(model: torch.nn.Module, instances: torch.Tensor, budget: int, batch_size: int = 512) -> list[int]:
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
    np.random.seed(seed)
    return np.random.choice(total_count, size=budget, replace=False).tolist()


def run_active_experiment(
    dataset_name: str = "cmnist",
    loss_type: str = "prop",
    strategy: str = "medoid",
    budget: int = 100,
    seed: int = 42,
    epochs_per_task: int = 20,
    eta_al: float = 1.0,
    data_dir: str = "./data",
    output_dir: str = "./results"
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_name == "cmnist":
        stream = ColouredMNISTStream(root=data_dir)
        input_dim = 3 * 28 * 28
        num_classes = 10
        num_phases = 3
        # NEW (Option 1: Full Symmetric Permutation):
        cmnist_configs = [
            {"id": 0, "hue": 0.0, "real_drift": None},
            {"id": 1, "hue": 20.0, "real_drift": None},
            {
                "id": 2,
                "hue": 40.0,
                "real_drift": {
                    0: 1, 1: 0,
                    2: 3, 3: 2,
                    4: 5, 5: 4,
                    6: 7, 7: 6,
                    8: 9, 9: 8
                }
            },
        ]
    else:
        stream = TabularStream(dataset_name=dataset_name, root=data_dir)
        input_dim = stream.input_dim
        num_classes = stream.num_classes
        num_phases = 3

    backbone = ContinualMLP(input_dim=input_dim, num_classes=num_classes)
    model = ContinualWrapper(backbone).to(device)

    lr = 3e-3
    weight_decay = 1e-4
    batch_size = 256
    lambda_kd = 0.05 if loss_type == "prop" else 0.10

    eval_cache = []
    evaluation_records = []
    epoch_losses = []

    print("=" * 70)
    print(f"Active LLP: Data={dataset_name.upper()} | Loss={loss_type.upper()} | Strat={strategy} | B={budget} | Seed={seed}")
    print("=" * 70)

    for task_idx in range(num_phases):
        print(f"\n--- Phase {task_idx + 1}/{num_phases} ---")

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
            )
        else:
            has_drift = (task_idx > 0)
            train_x, train_y, test_x, test_y = stream.get_stream_task(task_id=task_idx, window_size=3000)
            bagged_data = stream.create_bagged_dataset(
                train_x, train_y, num_bags=20, alpha=0.5, seed=seed + task_idx
            )

        eval_cache.append((test_x, test_y))
        loader = DataLoader(bagged_data, batch_size=batch_size, shuffle=True)

        active_loader = None
        if has_drift and strategy != "none" and budget > 0:
            print(f"Sampling {budget} prototypes using {strategy.upper()}...")
            if strategy == "medoid":
                num_cells = 25 if dataset_name == "cmnist" else 10
                al_agent = DriftGuidedActiveLearner(num_spatial_cells=num_cells, drift_threshold=0.03)
                queried_indices = al_agent.select_prototypes(
                    images=train_x,
                    bag_indices=bagged_data.bag_indices,
                    true_source_priors=bagged_data.priors,
                    model=model.backbone,
                    budget=budget
                )
            elif strategy == "uncertainty":
                queried_indices = select_uncertainty_samples(model.backbone, train_x, budget=budget)
            elif strategy == "random":
                queried_indices = select_random_samples(len(train_x), budget=budget, seed=seed + task_idx)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            queried_x = train_x[queried_indices]
            queried_y = train_y[queried_indices]
            active_dataset = TensorDataset(queried_x, queried_y)
            active_loader = DataLoader(active_dataset, batch_size=min(32, budget), shuffle=True)

        optimizer = torch.optim.AdamW(model.backbone.parameters(), lr=lr, weight_decay=weight_decay)
        if loss_type == "prop":
            criterion = BagProportionLoss()
        elif loss_type == "ul":
            criterion = SurrogateSetClassificationLoss(bagged_data.priors.to(device))
        else:
            raise ValueError(f"Unknown loss: {loss_type}")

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
                    surr_loss = criterion(probs, b_bag_idx, bagged_data.priors)
                else:
                    surr_loss = criterion(probs, b_bag_idx)

                kd_loss = model.compute_kd_loss(bx) if task_idx > 0 else torch.tensor(0.0, device=device)
                total_loss = surr_loss + lambda_kd * kd_loss

                if active_loader is not None:
                    try:
                        ax_b, ay_b = next(active_iter)
                    except StopIteration:
                        active_iter = iter(active_loader)
                        ax_b, ay_b = next(active_iter)

                    ax_b, ay_b = ax_b.to(device), ay_b.to(device)
                    proto_loss = F.cross_entropy(model(ax_b), ay_b)
                    total_loss = total_loss + eta_al * proto_loss

                total_loss.backward()
                optimizer.step()
                running_loss += total_loss.item()

            mean_epoch_loss = running_loss / len(loader)
            epoch_losses.append({
                "dataset": dataset_name,
                "loss_type": loss_type,
                "strategy": strategy,
                "budget": budget,
                "seed": seed,
                "phase": task_idx + 1,
                "epoch_in_phase": epoch,
                "cumulative_epoch": len(epoch_losses) + 1,
                "loss": mean_epoch_loss
            })

            if epoch % 5 == 0 or epoch == epochs_per_task:
                print(f"Epoch {epoch:02d}/{epochs_per_task:02d} | Loss: {mean_epoch_loss:.4f}")

        model.freeze_teacher()

        # NEW:
        for seen_idx, (t_x, t_y) in enumerate(eval_cache):
            metrics = evaluate_task(model.backbone, t_x, t_y)
            acc = metrics["accuracy"]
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

    tag = f"{dataset_name}_{loss_type}_{strategy}_B{budget}_seed{seed}"
    metrics_path = os.path.join(output_dir, f"metrics_{tag}.csv")
    pd.DataFrame(evaluation_records).to_csv(metrics_path, index=False)

    loss_path = os.path.join(output_dir, f"loss_{tag}.csv")
    pd.DataFrame(epoch_losses).to_csv(loss_path, index=False)

    print(f"\n[Completed] Exported CSV files:\n - {metrics_path}\n - {loss_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Active Learning for Drifting LLP (CSV Only)")
    parser.add_argument("--dataset", type=str, default="cmnist", choices=["cmnist", "electricity", "covertype"])
    parser.add_argument("--loss", type=str, default="prop", choices=["prop", "ul"])
    parser.add_argument("--strategy", type=str, default="medoid", choices=["medoid", "uncertainty", "random", "none"])
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--eta_al", type=float, default=1.0)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results")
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