import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------------------
# Configuration & Styling
# ------------------------------------------------------------------------------
RESULTS_DIR = "./results"  # Change to "." if CSVs are in the current folder
OUT_TABLES = "paper_assets/tables"
OUT_FIGS = "paper_assets/figures"
os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

STRATEGY_LABELS = {
    "random": "Random",
    "global_medoids": "Global Medoids",
    "bagged_medoids_naive": "Bagged Medoids (Naive)",
    "bagged_medoids_ranked": "Bagged Medoids (Ranked)",
    "bagged_medoids_threshold": "Bagged Medoids (Thresh.)",
    "bagged_medoids_threshold_ranked": "Bagged Medoids (Thresh.+Rank)",
}

DATASET_LABELS = {
    "Coloured_MNIST_Virtual": "Coloured MNIST",
    "Electricity_Virtual": "ELEC2",
    "Covertype_Virtual": "Covertype",
    "Standard_MNIST_Real": "Standard MNIST",
    "Coloured_MNIST_Real": "Coloured MNIST",
    "Coloured_MNIST_Total": "Coloured MNIST",
    "Electricity_Total": "ELEC2",
    "Covertype_Total": "Covertype",
}

LOSS_LABELS = {
    "prop": "Prop. Match",
    "ul": "UL Surrogate",
    "Supervised": "Supervised",
}


def fmt_mean_std(mean: float, std: float, bold: bool = False) -> str:
    text = f"{mean:.2f} $\\pm$ {std:.2f}"
    return f"\\textbf{{{text}}}" if bold else text


def broadcast_zero_budget(df: pd.DataFrame) -> pd.DataFrame:
    """Duplicate B=0.0 baseline rows to all strategies for clean curve origins."""
    zero_df = df[df["Budget_Fraction"] == 0.0].copy()
    if zero_df.empty:
        return df
    other_strats = [s for s in df["Strategy"].unique() if s != "bagged_medoids_naive"]
    frames = [df]
    for strat in other_strats:
        copy_df = zero_df.copy()
        copy_df["Strategy"] = strat
        frames.append(copy_df)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------------------
# 1. Virtual Drift: Table + Sensitivity Heatmaps
# ------------------------------------------------------------------------------
def make_virtual_drift_table(df: pd.DataFrame, out_path: str) -> None:
    agg = (
        df.groupby(["Dataset", "Loss", "Method", "Lambda_KD", "Gamma_Replay"])
        .agg(
            T1_m=("Task1_Acc", "mean"), T1_s=("Task1_Acc", "std"),
            T2_m=("Task2_Acc", "mean"), T2_s=("Task2_Acc", "std"),
            T3_m=("Task3_Acc", "mean"), T3_s=("Task3_Acc", "std"),
            M_m=("Stream_Mean", "mean"), M_s=("Stream_Mean", "std"),
        )
        .reset_index()
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pure virtual drift benchmark (mean $\pm$ std over 3 seeds). For LLP methods, we report the unregularised baseline ($\lambda_{\text{KD}}=0.001, \gamma_{\text{rep}}=0.0$) alongside the best $(\lambda_{\text{KD}}, \gamma_{\text{rep}})$ configuration by Stream Mean. Best LLP Stream Mean per dataset is in \textbf{bold}.}",
        r"\label{tab:virtual_drift}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Dataset & Method / Loss & $(\lambda_{\text{KD}}, \gamma_{\text{rep}})$ & Task 1 (\%) & Task 2 (\%) & Task 3 (\%) & Stream Mean (\%) \\",
        r"\midrule",
    ]

    ds_order = ["Coloured_MNIST_Virtual", "Electricity_Virtual", "Covertype_Virtual"]
    for i, ds in enumerate(ds_order):
        sub = agg[agg["Dataset"] == ds]
        llp_sub = sub[sub["Method"] == "LLP_Virtual_Continual"]
        best_llp_mean = llp_sub["M_m"].max()

        rows = []
        for m_name, label in [
            ("Oracle_Joint", "Oracle (Joint)"),
            ("Specialised_Per_Task", "Specialised (Per-Task)"),
        ]:
            r = sub[sub["Method"] == m_name].iloc[0]
            rows.append((label, "---", r, False))

        for loss in ["prop", "ul"]:
            lsub = llp_sub[llp_sub["Loss"] == loss]
            base = lsub[(lsub["Lambda_KD"] == 0.001) & (lsub["Gamma_Replay"] == 0.0)].iloc[0]
            best = lsub.loc[lsub["M_m"].idxmax()]
            rows.append((
                f"{LOSS_LABELS[loss]} (Base)",
                f"({base['Lambda_KD']:.3f}, {base['Gamma_Replay']:.1f})",
                base,
                np.isclose(base["M_m"], best_llp_mean),
            ))
            if not (np.isclose(best["Lambda_KD"], base["Lambda_KD"]) and np.isclose(best["Gamma_Replay"], base["Gamma_Replay"])):
                rows.append((
                    f"{LOSS_LABELS[loss]} (Best)",
                    f"({best['Lambda_KD']:.3f}, {best['Gamma_Replay']:.1f})",
                    best,
                    np.isclose(best["M_m"], best_llp_mean),
                ))

        for idx, (mlabel, cfg_str, r, is_best) in enumerate(rows):
            ds_col = f"\\multirow{{{len(rows)}}}{{*}}{{{DATASET_LABELS[ds]}}}" if idx == 0 else ""
            lines.append(
                f"{ds_col} & {mlabel} & {cfg_str} & "
                f"{fmt_mean_std(r['T1_m'], r['T1_s'])} & "
                f"{fmt_mean_std(r['T2_m'], r['T2_s'])} & "
                f"{fmt_mean_std(r['T3_m'], r['T3_s'])} & "
                f"{fmt_mean_std(r['M_m'], r['M_s'], bold=is_best)} \\\\"
            )
        if i < len(ds_order) - 1:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_virtual_heatmaps(df: pd.DataFrame, out_prefix: str) -> None:
    llp = df[df["Method"] == "LLP_Virtual_Continual"]
    ds_order = ["Coloured_MNIST_Virtual", "Electricity_Virtual", "Covertype_Virtual"]
    losses = ["prop", "ul"]

    fig, axes = plt.subplots(len(losses), len(ds_order), figsize=(10.5, 5.2), sharey=True)
    for r_idx, loss in enumerate(losses):
        for c_idx, ds in enumerate(ds_order):
            ax = axes[r_idx, c_idx]
            sub = llp[(llp["Dataset"] == ds) & (llp["Loss"] == loss)]
            piv = sub.pivot_table(index="Lambda_KD", columns="Gamma_Replay", values="Stream_Mean", aggfunc="mean")
            sns.heatmap(piv, annot=True, fmt=".2f", cmap="viridis", ax=ax, cbar=True, linewidths=0.5)
            if r_idx == 0:
                ax.set_title(DATASET_LABELS[ds], fontweight="bold")
            ax.set_xlabel(r"Replay Weight $\gamma_{\mathrm{rep}}$" if r_idx == 1 else "")
            ax.set_ylabel(f"{LOSS_LABELS[loss]}\n" + r"KD Weight $\lambda_{\mathrm{KD}}$" if c_idx == 0 else "")

    plt.tight_layout()
    plt.savefig(out_prefix + ".pdf")
    plt.savefig(out_prefix + ".png")
    plt.close(fig)


# ------------------------------------------------------------------------------
# 2. Real Drift: Table + Budget Recovery Curves
# ------------------------------------------------------------------------------
def make_real_drift_table(
    df: pd.DataFrame,
    out_path: str,
    dataset: str = "Coloured_MNIST_Real",
    loss: str = "prop",
    budget: float = 0.04,
) -> None:
    sub = df[(df["Dataset"] == dataset) & (df["Loss"] == loss) & (df["Budget_Fraction"] == budget)]
    agg = (
        sub.groupby(["Drift_Regime", "Num_Drifted_Classes", "Intra_Class_Flip_Rate", "Strategy"])
        .agg(Dr_m=("Task3_Drifted_Region_Acc", "mean"), Dr_s=("Task3_Drifted_Region_Acc", "std"))
        .reset_index()
    )

    scenarios = [
        ("Intensity_Sweep_2_Classes", 2, 0.2, r"2 cls, $p=0.2$"),
        ("Intensity_Sweep_2_Classes", 2, 0.5, r"2 cls, $p=0.5$"),
        ("Intensity_Sweep_2_Classes", 2, 1.0, r"2 cls, $p=1.0$"),
        ("Spread_Sweep_20pct_Rate", 6, 0.2, r"6 cls, $p=0.2$"),
        ("Spread_Sweep_20pct_Rate", 10, 0.2, r"10 cls, $p=0.2$"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Pure real drift recovery on {DATASET_LABELS[dataset]} ({LOSS_LABELS[loss]}) at active budget $B={int(budget*100)}\\%$. Drifted-Region Accuracy (mean $\\pm$ std over 3 seeds). Best per scenario in \\textbf{{bold}}.}}",
        r"\label{tab:real_drift}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(scenarios) + "}",
        r"\toprule",
        "Strategy & " + " & ".join(s[3] for s in scenarios) + r" \\",
        r"\midrule",
    ]

    best_map = {
        (reg, k, p): agg[(agg["Drift_Regime"] == reg) & (agg["Num_Drifted_Classes"] == k) & (agg["Intra_Class_Flip_Rate"] == p)]["Dr_m"].max()
        for reg, k, p, _ in scenarios
    }

    for strat, label in STRATEGY_LABELS.items():
        cells = [label]
        for reg, k, p, _ in scenarios:
            row = agg[
                (agg["Drift_Regime"] == reg)
                & (agg["Num_Drifted_Classes"] == k)
                & (agg["Intra_Class_Flip_Rate"] == p)
                & (agg["Strategy"] == strat)
            ]
            if row.empty:
                cells.append("---")
            else:
                r = row.iloc[0]
                cells.append(fmt_mean_std(r["Dr_m"], r["Dr_s"], bold=np.isclose(r["Dr_m"], best_map[(reg, k, p)])))
        lines.append(" & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_real_drift_curves(
    df: pd.DataFrame,
    out_prefix: str,
    dataset: str = "Coloured_MNIST_Real",
    loss: str = "prop",
    max_budget: float = 0.20,
) -> None:
    sub = df[(df["Dataset"] == dataset) & (df["Loss"] == loss) & (df["Budget_Fraction"] <= max_budget)]
    panels = [
        ("Intensity_Sweep_2_Classes", 2, 0.5, "Intensity: 2 Classes, 50% Flip"),
        ("Intensity_Sweep_2_Classes", 2, 1.0, "Intensity: 2 Classes, 100% Flip"),
        ("Spread_Sweep_20pct_Rate", 6, 0.2, "Spread: 6 Classes, 20% Flip"),
    ]

    palette = sns.color_palette("colorblind", len(STRATEGY_LABELS))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)

    for ax, (reg, k, p, title) in zip(axes, panels):
        psub = sub[(sub["Drift_Regime"] == reg) & (sub["Num_Drifted_Classes"] == k) & (sub["Intra_Class_Flip_Rate"] == p)]
        agg = psub.groupby(["Strategy", "Budget_Fraction"])["Task3_Drifted_Region_Acc"].agg(["mean", "std"]).reset_index()

        for color, (strat, label) in zip(palette, STRATEGY_LABELS.items()):
            s_agg = agg[agg["Strategy"] == strat].sort_values("Budget_Fraction")
            x = s_agg["Budget_Fraction"] * 100.0
            y = s_agg["mean"]
            yerr = s_agg["std"].fillna(0.0)
            ax.plot(x, y, marker="o", markersize=4, linewidth=1.6, label=label, color=color)
            ax.fill_between(x, y - yerr, y + yerr, alpha=0.12, color=color)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Active Budget $B$ (%)")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Drifted-Region Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14), frameon=False)
    plt.tight_layout()
    plt.savefig(out_prefix + ".pdf")
    plt.savefig(out_prefix + ".png")
    plt.close(fig)


# ------------------------------------------------------------------------------
# 3. Total Drift: Stability-Plasticity Table + Stream Mean Curves
# ------------------------------------------------------------------------------
def make_total_drift_table(
    df: pd.DataFrame,
    out_path: str,
    budget: float = 0.10,
    strategy: str = "bagged_medoids_threshold_ranked",
) -> None:
    sub = df[
        (df["Budget_Fraction"] == budget)
        & (df["Strategy"] == strategy)
        & (df["Num_Drifted_Classes"] == 2)
        & (df["Intra_Class_Flip_Rate"] == 0.5)
    ]
    agg = (
        sub.groupby(["Dataset", "Loss", "Lambda_KD", "Gamma_Replay"])
        .agg(
            T1_m=("Task1_Retention", "mean"), T1_s=("Task1_Retention", "std"),
            T3_m=("Task3_Recovery", "mean"), T3_s=("Task3_Recovery", "std"),
            Dr_m=("Task3_Drifted_Region_Acc", "mean"), Dr_s=("Task3_Drifted_Region_Acc", "std"),
            SM_m=("Stream_Mean", "mean"), SM_s=("Stream_Mean", "std"),
        )
        .reset_index()
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Total drift stability--plasticity trade-off (2 drifted classes, $p=0.5$, budget $B={int(budget*100)}\\%$, {STRATEGY_LABELS[strategy]}). Best Stream Mean per dataset in \\textbf{{bold}}.}}",
        r"\label{tab:total_drift}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Dataset & Loss & $(\lambda_{\text{KD}}, \gamma_{\text{rep}})$ & Task 1 Ret. (\%) & Task 3 Rec. (\%) & Drifted Reg. (\%) & Stream Mean (\%) \\",
        r"\midrule",
    ]

    ds_order = ["Coloured_MNIST_Total", "Electricity_Total", "Covertype_Total"]
    for i, ds in enumerate(ds_order):
        dsub = agg[agg["Dataset"] == ds].sort_values(["Loss", "Lambda_KD", "Gamma_Replay"])
        best_sm = dsub["SM_m"].max()
        for idx, (_, r) in enumerate(dsub.iterrows()):
            ds_col = f"\\multirow{{{len(dsub)}}}{{*}}{{{DATASET_LABELS[ds]}}}" if idx == 0 else ""
            lines.append(
                f"{ds_col} & {LOSS_LABELS[r['Loss']]} & ({r['Lambda_KD']:.2f}, {r['Gamma_Replay']:.1f}) & "
                f"{fmt_mean_std(r['T1_m'], r['T1_s'])} & "
                f"{fmt_mean_std(r['T3_m'], r['T3_s'])} & "
                f"{fmt_mean_std(r['Dr_m'], r['Dr_s'])} & "
                f"{fmt_mean_std(r['SM_m'], r['SM_s'], bold=np.isclose(r['SM_m'], best_sm))} \\\\"
            )
        if i < len(ds_order) - 1:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_total_drift_stream_mean(
    df: pd.DataFrame,
    out_prefix: str,
    loss: str = "prop",
    l_kd: float = 0.05,
    g_rep: float = 0.5,
    max_budget: float = 0.20,
) -> None:
    sub = df[
        (df["Loss"] == loss)
        & (df["Lambda_KD"] == l_kd)
        & (df["Gamma_Replay"] == g_rep)
        & (df["Num_Drifted_Classes"] == 2)
        & (df["Intra_Class_Flip_Rate"] == 0.5)
        & (df["Budget_Fraction"] <= max_budget)
    ]
    ds_order = ["Coloured_MNIST_Total", "Electricity_Total", "Covertype_Total"]
    palette = sns.color_palette("colorblind", len(STRATEGY_LABELS))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, ds in zip(axes, ds_order):
        dsub = sub[sub["Dataset"] == ds]
        agg = dsub.groupby(["Strategy", "Budget_Fraction"])["Stream_Mean"].agg(["mean", "std"]).reset_index()

        for color, (strat, label) in zip(palette, STRATEGY_LABELS.items()):
            s_agg = agg[agg["Strategy"] == strat].sort_values("Budget_Fraction")
            x = s_agg["Budget_Fraction"] * 100.0
            y = s_agg["mean"]
            yerr = s_agg["std"].fillna(0.0)
            ax.plot(x, y, marker="s", markersize=4, linewidth=1.6, label=label, color=color)
            ax.fill_between(x, y - yerr, y + yerr, alpha=0.12, color=color)

        ax.set_title(DATASET_LABELS[ds], fontweight="bold")
        ax.set_xlabel("Active Budget $B$ (%)")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Stream Mean Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14), frameon=False)
    plt.tight_layout()
    plt.savefig(out_prefix + ".pdf")
    plt.savefig(out_prefix + ".png")
    plt.close(fig)


# ------------------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    vdf = pd.read_csv(os.path.join(RESULTS_DIR, "exp_virtual_drift_results.csv"))
    rdf = broadcast_zero_budget(pd.read_csv(os.path.join(RESULTS_DIR, "exp_real_drift_varying_results.csv")))
    tdf = broadcast_zero_budget(pd.read_csv(os.path.join(RESULTS_DIR, "exp_total_drift_varying_results.csv")))

    make_virtual_drift_table(vdf, os.path.join(OUT_TABLES, "tab_virtual_drift.tex"))
    plot_virtual_heatmaps(vdf, os.path.join(OUT_FIGS, "fig_virtual_heatmaps"))

    make_real_drift_table(rdf, os.path.join(OUT_TABLES, "tab_real_drift.tex"))
    plot_real_drift_curves(rdf, os.path.join(OUT_FIGS, "fig_real_drift_curves"))

    make_total_drift_table(tdf, os.path.join(OUT_TABLES, "tab_total_drift.tex"))
    plot_total_drift_stream_mean(tdf, os.path.join(OUT_FIGS, "fig_total_drift_stream_mean"))

    print("All tables and figures saved to ./paper_assets/")