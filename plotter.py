"""
collate_and_plot.py: Robust aggregation script across CMNIST and Tabular streams.
Dynamically handles variable phase counts, produces summary CSVs and side-by-side plots
for each (dataset, loss_type) combination without plt.title.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_all_metrics(search_dirs: list[str]) -> pd.DataFrame:
    """Recursively locates and concatenates all metrics_*.csv files."""
    files = []
    for d in search_dirs:
        if os.path.exists(d):
            files.extend(glob.glob(os.path.join(d, "metrics_*.csv")))
            files.extend(glob.glob(os.path.join(d, "**", "metrics_*.csv"), recursive=True))

    files = list(set(files))
    if not files:
        raise FileNotFoundError(f"No metrics_*.csv files located in {search_dirs}")

    print(f"Discovered {len(files)} metric files across directories. Loading...")
    df_list = [pd.read_csv(f) for f in files]
    full_df = pd.concat(df_list, ignore_index=True)

    # Standardize baseline tags
    full_df["strategy"] = full_df["strategy"].replace({"passive_kd": "passive", "none": "passive"})
    full_df["budget"] = full_df["budget"].fillna(0).astype(int)

    return full_df


def process_dataset_loss_pairs(df: pd.DataFrame, output_dir: str = "./figures_summary"):
    os.makedirs(output_dir, exist_ok=True)

    pairs = df[["dataset", "loss_type"]].drop_duplicates().values

    color_map = {
        "medoid": "#1f77b4",       # Solid blue
        "uncertainty": "#ff7f0e",  # Orange
        "random": "#2ca02c",       # Green
        "passive": "#7f7f7f"       # Gray dashed
    }
    marker_map = {"medoid": "o", "uncertainty": "s", "random": "^", "passive": "x"}

    for dataset_name, loss_type in pairs:
        print(f"\nProcessing: Dataset='{dataset_name}' | Loss='{loss_type}'")

        ds_sub = df[(df["dataset"] == dataset_name) & (df["loss_type"] == loss_type)]
        if ds_sub.empty:
            continue

        # Dynamically determine final evaluation phase for this dataset
        final_phase = ds_sub["evaluated_at_phase"].max()
        target_drift_task = final_phase  # Drift task is the latest task window
        target_retention_task = 1        # Historical baseline is Task 1

        sub = ds_sub[ds_sub["evaluated_at_phase"] == final_phase]

        if sub.empty:
            print(f"  Warning: No data found at final phase {final_phase}. Skipping.")
            continue

        # 1. Aggregate across seeds
        agg = sub.groupby(["strategy", "budget", "target_task"])["accuracy"].agg(
            mean_acc="mean",
            std_acc="std",
            count="count"
        ).reset_index()

        agg["sem_acc"] = agg["std_acc"] / np.sqrt(agg["count"].clip(lower=1))

        # 2. Pivot into a structured summary table
        summary_table = agg.pivot(
            index=["strategy", "budget"],
            columns="target_task",
            values=["mean_acc", "std_acc"]
        )

        summary_table.columns = [f"task_{col[1]}_{col[0].replace('_acc', '')}" for col in summary_table.columns]
        summary_table = summary_table.reset_index().sort_values(by=["strategy", "budget"])

        csv_filename = os.path.join(output_dir, f"summary_{dataset_name}_{loss_type}.csv")
        summary_table.to_csv(csv_filename, index=False)
        print(f"  [Saved Summary CSV]: {csv_filename}")

        # 3. Side-by-side plot: Drift Task vs. Task 1 Retention
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300, sharex=True)
        ax_drift = axes[0]
        ax_ret = axes[1]

        task_eval_pairs = [
            (target_drift_task, ax_drift, f"Task {target_drift_task} (Drift Adaptation) Accuracy (%)"),
            (target_retention_task, ax_ret, f"Task {target_retention_task} (Historical Retention) Accuracy (%)")
        ]

        for target_task_id, ax, label_y in task_eval_pairs:
            task_data = agg[agg["target_task"] == target_task_id]

            # Passive baseline line (B=0)
            passive_row = task_data[task_data["strategy"] == "passive"]
            if not passive_row.empty:
                p_mean = passive_row["mean_acc"].values[0]
                p_sem = passive_row["sem_acc"].values[0]
                ax.axhline(p_mean, color=color_map["passive"], linestyle="--", lw=1.5, label="Passive (B=0)")
                if pd.notnull(p_sem):
                    ax.axhspan(p_mean - p_sem, p_mean + p_sem, color=color_map["passive"], alpha=0.12)

            # Active curves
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
                if not s_data["sem_acc"].isna().all():
                    ax.fill_between(
                        s_data["budget"],
                        s_data["mean_acc"] - s_data["sem_acc"].fillna(0),
                        s_data["mean_acc"] + s_data["sem_acc"].fillna(0),
                        color=color_map.get(strat, "#000000"),
                        alpha=0.15
                    )

            ax.set_xlabel("Active Labelling Budget (B)")
            ax.set_ylabel(label_y)
            ax.set_ylim([0, 105])
            ax.grid(True, linestyle="--", alpha=0.5)

        axes[0].legend(frameon=True, loc="lower right")
        axes[1].legend(frameon=True, loc="lower left")

        plt.tight_layout()
        plot_filename = os.path.join(output_dir, f"plot_{dataset_name}_{loss_type}.png")
        fig.savefig(plot_filename)
        plt.close(fig)
        print(f"  [Saved Plot]: {plot_filename}")


if __name__ == "__main__":
    DIRECTORIES_TO_SCAN = ["./results", "./results_active"]
    OUTPUT_DIRECTORY = "./figures_summary"

    metrics_df = load_all_metrics(DIRECTORIES_TO_SCAN)
    process_dataset_loss_pairs(metrics_df, output_dir=OUTPUT_DIRECTORY)