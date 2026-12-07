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

def is_close(series: pd.Series, val: float, atol: float = 1e-9) -> pd.Series:
    return np.isclose(series.astype(float), val, atol=atol)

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

from typing import Dict, List, Optional, Sequence, Tuple

SHORT_STRATEGY_LABELS = {
    "random": "UR",
    "global_medoids": "GM",
    "bagged_medoids_naive": "BM-N",
    "bagged_medoids_ranked": "BM-R",
    "bagged_medoids_threshold": "BM-T",
    "bagged_medoids_threshold_ranked": "BM-TR",
}


def _detect_overall_acc_col(df: pd.DataFrame) -> Optional[str]:
    """Auto-detect overall Task 3 accuracy column in real-drift CSVs if present."""
    for col in ("Task3_Overall_Acc", "Task3_Acc", "Task3_All_Acc", "Task3_Recovery"):
        if col in df.columns:
            return col
    return None


def _dedup_zero_rows(zero_df: pd.DataFrame) -> pd.DataFrame:
    """Keep a single strategy copy of broadcast B=0 rows so sample std uses true seed count."""
    if zero_df.empty or "Strategy" not in zero_df.columns:
        return zero_df
    first_strat = zero_df["Strategy"].iloc[0]
    return zero_df[zero_df["Strategy"] == first_strat].copy()


# ------------------------------------------------------------------------------
# 4. Appendix E: Complete Real & Total Drift Sweep Tables
# ------------------------------------------------------------------------------
def make_appendix_e_real_tables(
    df: pd.DataFrame,
    out_dir: str,
    budgets: Sequence[float] = (0.02, 0.04, 0.10, 0.20),
    include_overall_if_present: bool = True,
) -> List[Tuple[str, str]]:
    """
    Export full Pure Real Drift intensity & spread sweep tables per (Dataset, Loss).
    Returns a list of (filename, section_title) for auto-building appendix_E_tables.tex.
    """
    overall_col = _detect_overall_acc_col(df) if include_overall_if_present else None
    exported: List[Tuple[str, str]] = []

    regime_order = [
        ("Intensity_Sweep_2_Classes", 2, 0.1, r"Intensity: 2 cls, $p=0.10$"),
        ("Intensity_Sweep_2_Classes", 2, 0.2, r"Intensity: 2 cls, $p=0.20$"),
        ("Intensity_Sweep_2_Classes", 2, 0.5, r"Intensity: 2 cls, $p=0.50$"),
        ("Intensity_Sweep_2_Classes", 2, 1.0, r"Intensity: 2 cls, $p=1.00$"),
        ("Spread_Sweep_20pct_Rate", 4, 0.2, r"Spread: 4 cls, $p=0.20$"),
        ("Spread_Sweep_20pct_Rate", 6, 0.2, r"Spread: 6 cls, $p=0.20$"),
        ("Spread_Sweep_20pct_Rate", 8, 0.2, r"Spread: 8 cls, $p=0.20$"),
        ("Spread_Sweep_20pct_Rate", 10, 0.2, r"Spread: 10 cls, $p=0.20$"),
    ]

    datasets = [d for d in ("Coloured_MNIST_Real", "Standard_MNIST_Real") if d in df["Dataset"].unique()]
    if not datasets:
        datasets = sorted(df["Dataset"].unique())

    losses = [l for l in ("prop", "ul") if l in df["Loss"].unique()]

    for ds in datasets:
        for loss in losses:
            sub = df[(df["Dataset"] == ds) & (df["Loss"] == loss)]
            if sub.empty:
                continue

            avail_budgets = [
                b for b in budgets
                if is_close(sub["Budget_Fraction"], b).any()
            ]
            if not avail_budgets:
                continue

            avail_regimes = [
                (reg, k, p, label) for reg, k, p, label in regime_order
                if not sub[
                    (sub["Drift_Regime"] == reg)
                    & (sub["Num_Drifted_Classes"] == k)
                    & is_close(sub["Intra_Class_Flip_Rate"], p)
                ].empty
            ]
            if not avail_regimes:
                continue

            cols_per_budget = 2 if overall_col else 1
            total_cols = 1 + len(avail_budgets) * cols_per_budget
            ds_label = DATASET_LABELS.get(ds, ds.replace("_", " "))
            ds_slug = ds.lower().replace("_real", "")
            fname = f"tab_appE_real_{ds_slug}_{loss}.tex"
            tab_label = f"tab:appE_real_{ds_slug}_{loss}"

            lines = [
                r"\begin{table*}[p]",
                r"\centering",
                f"\\caption{{Complete pure real drift sweep on {ds_label} under {LOSS_LABELS[loss]} ($\\lambda_{{\\text{{KD}}}}=0$, mean $\\pm$ std over 3 seeds). Passive ($B=0\\%$) baselines are reported in each regime header; best active strategy per column is in \\textbf{{bold}}.}}",
                f"\\label{{{tab_label}}}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{3.5pt}",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{l" + "c" * (total_cols - 1) + "}",
                r"\toprule",
            ]

            if overall_col:
                b_headers = " & ".join(
                    f"\\multicolumn{{2}}{{c}}{{$B={int(round(b * 100))}\\%$}}"
                    for b in avail_budgets
                )
                cmidrules = " ".join(
                    f"\\cmidrule(lr){{{2 + 2 * idx}-{3 + 2 * idx}}}"
                    for idx in range(len(avail_budgets))
                )
                sub_headers = " & ".join([r"All (\%) & Drift (\%)"] * len(avail_budgets))
                lines.append(f"Strat. & {b_headers} \\\\")
                lines.append(cmidrules)
                lines.append(f" & {sub_headers} \\\\")
            else:
                b_headers = " & ".join(
                    f"$B={int(round(b * 100))}\\%$ Drift (\\%)" for b in avail_budgets
                )
                lines.append(f"Strat. & {b_headers} \\\\")

            lines.append(r"\midrule")

            for r_idx, (reg, k, p, reg_label) in enumerate(avail_regimes):
                rsub = sub[
                    (sub["Drift_Regime"] == reg)
                    & (sub["Num_Drifted_Classes"] == k)
                    & is_close(sub["Intra_Class_Flip_Rate"], p)
                ]

                # Deduplicated passive B=0% baseline for the regime banner
                zsub = _dedup_zero_rows(rsub[is_close(rsub["Budget_Fraction"], 0.0)])
                passive_parts = []
                if not zsub.empty:
                    if overall_col:
                        passive_parts.append(
                            f"All {fmt_mean_std(zsub[overall_col].mean(), zsub[overall_col].std())}"
                        )
                    passive_parts.append(
                        f"Drift {fmt_mean_std(zsub['Task3_Drifted_Region_Acc'].mean(), zsub['Task3_Drifted_Region_Acc'].std())}"
                    )
                passive_str = f" \\textit{{(Passive $B=0\\%$: {', '.join(passive_parts)})}}" if passive_parts else ""
                lines.append(f"\\multicolumn{{{total_cols}}}{{l}}{{\\textbf{{{reg_label}}}{passive_str}}} \\\\")

                # Precompute aggregated stats and column-wise maxima per budget
                budget_stats = {}
                for b in avail_budgets:
                    bsub = rsub[is_close(rsub["Budget_Fraction"], b)]
                    agg_spec = {
                        "Dr_m": ("Task3_Drifted_Region_Acc", "mean"),
                        "Dr_s": ("Task3_Drifted_Region_Acc", "std"),
                    }
                    if overall_col:
                        agg_spec["All_m"] = (overall_col, "mean")
                        agg_spec["All_s"] = (overall_col, "std")
                    bagg = bsub.groupby("Strategy").agg(**agg_spec)
                    budget_stats[b] = bagg

                for strat, slabel in SHORT_STRATEGY_LABELS.items():
                    cells = [slabel]
                    for b in avail_budgets:
                        bagg = budget_stats[b]
                        if strat not in bagg.index:
                            cells.extend(["---"] * cols_per_budget)
                            continue
                        row = bagg.loc[strat]
                        if overall_col:
                            best_all = bagg["All_m"].max()
                            cells.append(
                                fmt_mean_std(row["All_m"], row["All_s"], bold=np.isclose(row["All_m"], best_all))
                            )
                        best_dr = bagg["Dr_m"].max()
                        cells.append(
                            fmt_mean_std(row["Dr_m"], row["Dr_s"], bold=np.isclose(row["Dr_m"], best_dr))
                        )
                    lines.append(" & ".join(cells) + r" \\")

                if r_idx < len(avail_regimes) - 1:
                    lines.append(r"\midrule")

            lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
            out_path = os.path.join(out_dir, fname)
            with open(out_path, "w") as f:
                f.write("\n".join(lines) + "\n")

            exported.append((fname, f"Pure Real Drift Sweep: {ds_label} ({LOSS_LABELS[loss]})"))

    return exported


def make_appendix_e_total_tables(
    df: pd.DataFrame,
    out_dir: str,
    budgets: Sequence[float] = (0.02, 0.10),
    num_drifted_classes: int = 2,
    flip_rates: Optional[Sequence[float]] = None,
) -> List[Tuple[str, str]]:
    """
    Export full Concurrent Total Drift strategy comparison tables for both L_prop and L_UL
    across Coloured MNIST, ELEC2, and Covertype. Uses gamma_rep=0.0 for L_UL on Coloured MNIST
    (K_rep < C rank constraint) and falls back cleanly if a config is absent.
    """
    exported: List[Tuple[str, str]] = []
    ds_order = [
        d for d in ("Coloured_MNIST_Total", "Electricity_Total", "Covertype_Total")
        if d in df["Dataset"].unique()
    ]
    losses = [l for l in ("prop", "ul") if l in df["Loss"].unique()]

    # Paper's canonical (lambda_KD, gamma_rep) per (loss, dataset)
    preferred_cfg: Dict[Tuple[str, str], Tuple[float, float]] = {
        ("prop", "Coloured_MNIST_Total"): (0.05, 0.5),
        ("prop", "Electricity_Total"):    (0.05, 0.5),
        ("prop", "Covertype_Total"):      (0.05, 0.5),
        ("ul",   "Coloured_MNIST_Total"): (0.05, 0.0),
        ("ul",   "Electricity_Total"):    (0.05, 0.5),
        ("ul",   "Covertype_Total"):      (0.05, 0.5),
    }

    base_sub = df[df["Num_Drifted_Classes"] == num_drifted_classes]
    if flip_rates is None:
        flip_rates = sorted(base_sub["Intra_Class_Flip_Rate"].dropna().unique())

    for loss in losses:
        for p in flip_rates:
            sub_lp = base_sub[(base_sub["Loss"] == loss) & is_close(base_sub["Intra_Class_Flip_Rate"], p)]
            if sub_lp.empty:
                continue

            p_tag = f"p{int(round(p * 100)):03d}"
            fname = f"tab_appE_total_{loss}_{p_tag}.tex"
            tab_label = f"tab:appE_total_{loss}_{p_tag}"

            lines = [
                r"\begin{table*}[p]",
                r"\centering",
                f"\\caption{{Complete concurrent total concept drift comparison under {LOSS_LABELS[loss]} ({num_drifted_classes} drifted classes, $p={p:.2f}$, mean $\\pm$ std over 3 seeds). Regularisation weights $(\\lambda_{{\\text{{KD}}}}, \\gamma_{{\\text{{rep}}}})$ are shown in each dataset header. Best active strategy per dataset and budget is in \\textbf{{bold}}.}}",
                f"\\label{{{tab_label}}}",
                r"\footnotesize",
                r"\setlength{\tabcolsep}{4.5pt}",
                r"\resizebox{\textwidth}{!}{%",
                r"\begin{tabular}{llcccc}",
                r"\toprule",
                r"Strat. & $B$ & Task 1 Ret. (\%) & Task 3 Rec. (\%) & Drifted Reg. (\%) & Stream Mean (\%) \\",
                r"\midrule",
            ]

            wrote_any_ds = False
            for ds_idx, ds in enumerate(ds_order):
                dsub = sub_lp[sub_lp["Dataset"] == ds]
                if dsub.empty:
                    continue

                # Select preferred (lambda_KD, gamma_rep) or fall back to highest-mean config
                l_pref, g_pref = preferred_cfg.get((loss, ds), (0.05, 0.5))
                cfg_sub = dsub[is_close(dsub["Lambda_KD"], l_pref) & is_close(dsub["Gamma_Replay"], g_pref)]
                if cfg_sub.empty:
                    best_pair = (
                        dsub.groupby(["Lambda_KD", "Gamma_Replay"])["Stream_Mean"]
                        .mean()
                        .idxmax()
                    )
                    l_pref, g_pref = float(best_pair[0]), float(best_pair[1])
                    cfg_sub = dsub[is_close(dsub["Lambda_KD"], l_pref) & is_close(dsub["Gamma_Replay"], g_pref)]
                    print(f"[Appendix E] Fallback config ({l_pref}, {g_pref}) used for {ds} / {loss} / p={p}")

                if wrote_any_ds:
                    lines.append(r"\midrule")
                wrote_any_ds = True

                lines.append(
                    f"\\multicolumn{{6}}{{l}}{{\\textbf{{{DATASET_LABELS[ds]}}} "
                    f"($\\lambda_{{\\text{{KD}}}}={l_pref:.2f}, \\gamma_{{\\text{{rep}}}}={g_pref:.1f}$)}} \\\\"
                )

                # Passive B=0% baseline row (deduplicated)
                zsub = _dedup_zero_rows(cfg_sub[is_close(cfg_sub["Budget_Fraction"], 0.0)])
                if not zsub.empty:
                    lines.append(
                        f"Passive & 0\\% & "
                        f"{fmt_mean_std(zsub['Task1_Retention'].mean(), zsub['Task1_Retention'].std())} & "
                        f"{fmt_mean_std(zsub['Task3_Recovery'].mean(), zsub['Task3_Recovery'].std())} & "
                        f"{fmt_mean_std(zsub['Task3_Drifted_Region_Acc'].mean(), zsub['Task3_Drifted_Region_Acc'].std())} & "
                        f"{fmt_mean_std(zsub['Stream_Mean'].mean(), zsub['Stream_Mean'].std())} \\\\"
                    )

                avail_budgets = [b for b in budgets if is_close(cfg_sub["Budget_Fraction"], b).any()]
                for b_idx, b in enumerate(avail_budgets):
                    if b_idx > 0 or not zsub.empty:
                        lines.append(r"\cmidrule(lr){1-6}")
                    bsub = cfg_sub[is_close(cfg_sub["Budget_Fraction"], b)]
                    agg = bsub.groupby("Strategy").agg(
                        T1_m=("Task1_Retention", "mean"), T1_s=("Task1_Retention", "std"),
                        T3_m=("Task3_Recovery", "mean"), T3_s=("Task3_Recovery", "std"),
                        Dr_m=("Task3_Drifted_Region_Acc", "mean"), Dr_s=("Task3_Drifted_Region_Acc", "std"),
                        SM_m=("Stream_Mean", "mean"), SM_s=("Stream_Mean", "std"),
                    )
                    best_t1 = agg["T1_m"].max()
                    best_t3 = agg["T3_m"].max()
                    best_dr = agg["Dr_m"].max()
                    best_sm = agg["SM_m"].max()
                    b_str = f"{int(round(b * 100))}\\%"

                    for strat, slabel in SHORT_STRATEGY_LABELS.items():
                        if strat not in agg.index:
                            continue
                        r = agg.loc[strat]
                        lines.append(
                            f"{slabel} & {b_str} & "
                            f"{fmt_mean_std(r['T1_m'], r['T1_s'], bold=np.isclose(r['T1_m'], best_t1))} & "
                            f"{fmt_mean_std(r['T3_m'], r['T3_s'], bold=np.isclose(r['T3_m'], best_t3))} & "
                            f"{fmt_mean_std(r['Dr_m'], r['Dr_s'], bold=np.isclose(r['Dr_m'], best_dr))} & "
                            f"{fmt_mean_std(r['SM_m'], r['SM_s'], bold=np.isclose(r['SM_m'], best_sm))} \\\\"
                        )

            if not wrote_any_ds:
                continue

            lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
            out_path = os.path.join(out_dir, fname)
            with open(out_path, "w") as f:
                f.write("\n".join(lines) + "\n")

            exported.append((fname, f"Total Concept Drift Sweep ({LOSS_LABELS[loss]}, $p={p:.2f}$)"))

    return exported


def write_appendix_e_wrapper(
    exported_tables: Sequence[Tuple[str, str]],
    out_dir: str,
    latex_table_dir: str = "paper_assets/tables",
) -> None:
    """Write a single LaTeX wrapper file that \\inputs all generated Appendix E tables."""
    lines = [
        "% Auto-generated by generate_figures.py — include in Appendix E via \\input{...}",
        r"\subsection{Complete Real and Total Concept Drift Results}",
        r"Below we report full per-budget and per-loss sweeps supporting Sections~6.2 and~6.3.",
        "",
    ]
    for fname, title in exported_tables:
        stem = os.path.splitext(fname)[0]
        lines.append(f"% {title}")
        lines.append(f"\\input{{{latex_table_dir}/{stem}}}")
        lines.append("")

    with open(os.path.join(out_dir, "appendix_E_tables.tex"), "w") as f:
        f.write("\n".join(lines))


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

    # Appendix E complete sweep tables
    app_e_tables = []
    app_e_tables += make_appendix_e_real_tables(
        rdf, OUT_TABLES, budgets=(0.02, 0.04, 0.10, 0.20)
    )
    app_e_tables += make_appendix_e_total_tables(
        tdf, OUT_TABLES, budgets=(0.02, 0.10)
    )
    write_appendix_e_wrapper(app_e_tables, OUT_TABLES)

    print(f"Exported {len(app_e_tables)} Appendix E tables (+ appendix_E_tables.tex).")