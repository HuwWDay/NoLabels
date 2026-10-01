"""
collate_and_plot.py: Aggregates metrics across seeds and produces individual
summary CSVs and publication plots for each (dataset, loss_type) combination.
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_all_metrics(search_dirs: list[str]) -> pd.DataFrame:
    """Recursively collects and concatenates all metrics_*.csv files."""
    files = []
    for d in search_dirs:
        if os.path.exists(d):
            files.extend(glob.glob(os.path.join(d, "metrics_*.csv")))
            files.extend(glob.glob(os.path.join(d, "**", "metrics_*.csv"), recursive=True))

    files = list(set(files))
    if not files:
        raise FileNotFoundError(f"No metrics_*.csv files located in {search_dirs}")

    print(f"Found {len(files)} metric files. Loading data...")
    df_list = [pd.read_csv(f) for f in files]
    full_df = pd.concat(df_list, ignore_index=True)

    # Standardize passive baseline tagging to strategy='passive', budget=0
    full_df["strategy"] = full_df["strategy"].replace({"passive_kd": "passive", "none": "passive"})
    full_df["budget"] = full_df["budget"].fillna(0).astype(int)

    return full_df


def process_dataset_loss_pairs(df: pd.DataFrame, output_dir: str = "./figures_summary"):
    os.makedirs(output_dir, exist_ok=True)

    # Extract all distinct (dataset, loss_type) pairings
    pairs = df[["dataset", "loss_type"]].drop_duplicates().values

    # Aesthetic configurations
    color_map = {
        "medoid": "#1f77b4",       # Solid blue
        "uncertainty": "#ff7f0e",  # Orange
        "random": "#2ca02c",       # Green
        "passive": "#7f7f7f"       # Gray dashed
    }
    marker_map = {"medoid": "o", "uncertainty": "s", "random": "^", "passive": "x"}

    for dataset_name, loss_type in pairs:
        print(f"\nProcessing: Dataset='{dataset_name}' | Loss='{loss_type}'")

        # 1. Filter for current dataset & loss at the final evaluation phase
        sub = df[(df["dataset"] == dataset_name) & 
                 (df["loss_type"] == loss_type) & 
                 (df["evaluated_at_phase"] == 3)]

        if sub.empty:
            print(f"  Warning: No phase 3 evaluations for {dataset_name} + {loss_type}. Skipping.")
            continue

        # 2. Compute seed-level aggregates per (strategy, budget, target_task)
        agg = sub.groupby(["strategy", "budget", "target_task"])["accuracy"].agg(
            mean_acc="mean",
            std_acc="std",
            count="count"
        ).reset_index()

        agg["sem_acc"] = agg["std_acc"] / np.sqrt(agg["count"].clip(lower=1))

        # 3. Pivot into a structured summary table for Tasks 1, 2, and 3
        summary_table = agg.pivot(
            index=["strategy", "budget"],
            columns="target_task",
            values=["mean_acc", "std_acc"]
        )

        # Flatten multi-level columns
        summary_table.columns = [f"task_{col[1]}_{col[0].replace('_acc', '')}" for col in summary_table.columns]
        summary_table = summary_table.reset_index().sort_values(by=["strategy", "budget"])

        # Export individual summary CSV
        csv_filename = os.path.join(output_dir, f"summary_{dataset_name}_{loss_type}.csv")
        summary_table.to_csv(csv_filename, index=False)
        print(f"  [Saved Summary CSV]: {csv_filename}")

        # 4. Generate side-by-side plot: Task 3 (Drift Adaptation) and Task 1 (Retention)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300, sharex=True)

        # Plot for Task 3 (Current Real Drift Task)
        ax_drift = axes[0]
        # Plot for Task 1 (Historical Task 1 Retention)
        ax_ret = axes[1]

        for target_task_id, ax, label_y in [
            (3, ax_drift, "Task 3 (Real Drift) Accuracy (%)"),
            (1, ax_ret, "Task 1 (Retention) Accuracy (%)")
        ]:
            task_data = agg[agg["target_task"] == target_task_id]

            # Check if a passive baseline (budget=0) exists to draw reference line
            passive_row = task_data[task_data["strategy"] == "passive"]
            if not passive_row.empty:
                p_mean = passive_row["mean_acc"].values[0]
                p_sem = passive_row["sem_acc"].values[0]
                ax.axhline(p_mean, color=color_map["passive"], linestyle="--", lw=1.5, label="Passive (B=0)")
                ax.axhspan(p_mean - p_sem, p_mean + p_sem, color=color_map["passive"], alpha=0.12)

            # Plot active strategies across budgets
            active_strats = [s for s in ["medoid", "uncertainty", "random"] if s in task_data["strategy"].unique()]
            for strat in active_strats:
                s_data = task_data[task_data["strategy"] == strat].sort_values("budget")
                if s_data.empty:
                    continue

                ax.plot(
                    s_data["budget"],
                    s_data["mean_acc"],
                    marker=marker_map.get(strat, "o"),
                    lw=2,
                    color=color_map.get(strat, "#000000"),
                    label=strat.capitalize()
                )
                ax.fill_between(
                    s_data["budget"],
                    s_data["mean_acc"] - s_data["sem_acc"],
                    s_data["mean_acc"] + s_data["sem_acc"],
                    color=color_map.get(strat, "#000000"),
                    alpha=0.15
                )

            ax.set_xlabel("Active Labelling Budget (B)")
            ax.set_ylabel(label_y)
            ax.set_ylim([0, 105])
            ax.grid(True, linestyle="--", alpha=0.5)

        # Deduplicate and place a single clean legend above or inside
        axes[0].legend(frameon=True, loc="lower right")
        axes[1].legend(frameon=True, loc="lower left")

        plt.tight_layout()
        plot_filename = os.path.join(output_dir, f"plot_{dataset_name}_{loss_type}.png")
        fig.savefig(plot_filename)
        plt.close(fig)
        print(f"  [Saved Plot]: {plot_filename}")


if __name__ == "__main__":
    # Point this list to wherever your CSVs are stored
    DIRECTORIES_TO_SCAN = ["./results", "./results_active"]
    OUTPUT_DIRECTORY = "./figures_summary"

    metrics_df = load_all_metrics(DIRECTORIES_TO_SCAN)
    process_dataset_loss_pairs(metrics_df, output_dir=OUTPUT_DIRECTORY)