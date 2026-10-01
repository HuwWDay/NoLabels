"""
collate_and_plot.py: Aggregates CSV results across all runs, seeds, and budgets.
Generates publication-quality Matplotlib figures (without plt.title) and formats
LaTeX tables for Section 7 of the paper.
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_all_metrics(results_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Finds and concatenates all metrics and loss CSVs in the results directory."""
    metric_files = glob.glob(os.path.join(results_dir, "metrics_*.csv"))
    loss_files = glob.glob(os.path.join(results_dir, "loss_*.csv"))

    if not metric_files:
        raise FileNotFoundError(f"No metrics CSVs found in {results_dir}")

    df_metrics = pd.concat([pd.read_csv(f) for f in metric_files], ignore_index=True)
    df_loss = pd.concat([pd.read_csv(f) for f in loss_files], ignore_index=True) if loss_files else pd.DataFrame()

    return df_metrics, df_loss


def plot_budget_vs_accuracy(df: pd.DataFrame, output_dir: str):
    """
    Plots Instance Classification Accuracy on the drifting task (Task 3)
    as a function of Active Budget B across strategies.
    """
    datasets = df["dataset"].unique()
    loss_types = df["loss_type"].unique()

    palette = {
        "medoid": "#1f77b4",       # Solid blue (proposed)
        "uncertainty": "#ff7f0e",  # Orange
        "random": "#2ca02c",       # Green
        "passive_kd": "#7f7f7f"    # Gray
    }
    markers = {"medoid": "o", "uncertainty": "s", "random": "^", "passive_kd": "x"}

    for d_name in datasets:
        for l_type in loss_types:
            sub = df[(df["dataset"] == d_name) & 
                     (df["loss_type"] == l_type) & 
                     (df["evaluated_at_phase"] == 3) & 
                     (df["target_task"] == 3)]

            if sub.empty:
                continue

            fig, ax = plt.subplots(figsize=(6, 4), dpi=300)

            for strat in ["medoid", "uncertainty", "random"]:
                strat_data = sub[sub["strategy"] == strat]
                if strat_data.empty:
                    continue

                agg = strat_data.groupby("budget")["accuracy"].agg(["mean", "std", "count"]).reset_index()
                agg["sem"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))

                ax.plot(
                    agg["budget"],
                    agg["mean"],
                    marker=markers.get(strat, "o"),
                    lw=2,
                    color=palette.get(strat, "#000000"),
                    label=f"Strategy: {strat.capitalize()}"
                )
                ax.fill_between(
                    agg["budget"],
                    agg["mean"] - agg["sem"],
                    agg["mean"] + agg["sem"],
                    color=palette.get(strat, "#000000"),
                    alpha=0.15
                )

            # Passive reference (budget = 0)
            passive_sub = df[(df["dataset"] == d_name) & 
                             (df["loss_type"] == l_type) & 
                             (df["strategy"] == "passive_kd") & 
                             (df["evaluated_at_phase"] == 3) & 
                             (df["target_task"] == 3)]
            if not passive_sub.empty:
                pass_mean = passive_sub["accuracy"].mean()
                ax.axhline(pass_mean, color=palette["passive_kd"], linestyle="--", label="Passive (B=0)")

            ax.set_xlabel("Label Budget (B)")
            ax.set_ylabel("Drift Phase Accuracy (%)")
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(frameon=True, loc="lower right")
            plt.tight_layout()

            save_path = os.path.join(output_dir, f"fig_budget_recovery_{d_name}_{l_type}.png")
            fig.savefig(save_path)
            plt.close(fig)
            print(f"[Generated Figure]: {save_path}")


def generate_latex_table(df: pd.DataFrame, output_dir: str):
    """
    Generates a LaTeX table reporting Task 3 (Current Drift Task) and
    Task 1 (Historical Retention) across strategies and budgets.
    """
    # Evaluate at final phase 3
    final_eval = df[df["evaluated_at_phase"] == 3]

    grouped = final_eval.groupby(
        ["dataset", "loss_type", "strategy", "budget", "target_task"]
    )["accuracy"].agg(["mean", "std"]).reset_index()

    # Pivot into Task 1 (Old) and Task 3 (Current)
    pivot_mean = grouped.pivot(
        index=["dataset", "loss_type", "strategy", "budget"],
        columns="target_task",
        values="mean"
    ).reset_index()

    pivot_std = grouped.pivot(
        index=["dataset", "loss_type", "strategy", "budget"],
        columns="target_task",
        values="std"
    ).reset_index()

    merged = pd.merge(pivot_mean, pivot_std, on=["dataset", "loss_type", "strategy", "budget"], suffixes=("_mean", "_std"))

    # Format cell strings: Mean \pm Std
    merged["Task 1 (Old)"] = merged.apply(lambda r: f"{r['1_mean']:.2f} $\\pm$ {r['1_std']:.2f}" if pd.notnull(r['1_std']) else f"{r['1_mean']:.2f}", axis=1)
    merged["Task 3 (Drift)"] = merged.apply(lambda r: f"{r['3_mean']:.2f} $\\pm$ {r['3_std']:.2f}" if pd.notnull(r['3_std']) else f"{r['3_mean']:.2f}", axis=1)

    out_table = merged[["dataset", "loss_type", "strategy", "budget", "Task 1 (Old)", "Task 3 (Drift)"]]
    latex_code = out_table.to_latex(index=False, escape=False)

    tex_path = os.path.join(output_dir, "active_summary_table.tex")
    with open(tex_path, "w") as f:
        f.write(latex_code)
    print(f"[Generated LaTeX Table]: {tex_path}")


if __name__ == "__main__":
    RESULTS_DIR = "./results"
    PLOTS_DIR = "./results/plots"
    os.makedirs(PLOTS_DIR, exist_ok=True)

    metrics_df, loss_df = load_all_metrics(RESULTS_DIR)
    print(f"Loaded {len(metrics_df)} evaluation rows across all runs.")

    # 1. Plot Budget vs. Recovery Accuracy
    plot_budget_vs_accuracy(metrics_df, output_dir=PLOTS_DIR)

    # 2. Export LaTeX summary table
    generate_latex_table(metrics_df, output_dir=PLOTS_DIR)