"""
plot.py: Automated search and publication-quality figure generation
for Continual Learning from Label Proportions (LLP) benchmarks.
"""

import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------------------------------
# Publication Style Configuration (ICML / NeurIPS / ECML compliant)
# -------------------------------------------------------------------------
plt.style.use('seaborn-v0_8-paper' if 'seaborn-v0_8-paper' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'lines.linewidth': 2.0,
    'lines.markersize': 6,
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

OUTPUT_DIR = Path("./figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Dynamic File Discovery
# -------------------------------------------------------------------------
def find_results_file(pattern_name):
    """Recursively searches for results CSV files across root and subfolders."""
    matches = glob.glob(f"**/{pattern_name}", recursive=True)
    if not matches:
        matches = glob.glob(f"**/results/{pattern_name}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not locate '{pattern_name}' in the current directory or ./results/")
    print(f"[Found] {pattern_name} -> {matches[0]}")
    return matches[0]

# -------------------------------------------------------------------------
# 1. Virtual Drift Plot
# -------------------------------------------------------------------------
def plot_virtual_drift(filepath):
    df_v = pd.read_csv(filepath)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    
    datasets_v = ['Coloured_MNIST_Virtual', 'Electricity_Virtual', 'Covertype_Virtual']
    titles_v = ['Coloured MNIST (Virtual)', 'Electricity ELEC2 (Virtual)', 'Covertype (Virtual)']
    palette = {0.0: '#1f77b4', 0.5: '#ff7f0e', 1.0: '#2ca02c'}
    markers = {0.0: 'o', 0.5: 's', 1.0: '^'}

    for idx, (d_name, title) in enumerate(zip(datasets_v, titles_v)):
        ax = axes[idx]
        sub = df_v[(df_v['Dataset'] == d_name) & (df_v['Loss'] == 'prop')]
        if sub.empty:
            continue
        
        # Baselines
        oracle_sub = df_v[(df_v['Dataset'] == d_name) & (df_v['Method'] == 'Oracle_Joint')]
        spec_sub = df_v[(df_v['Dataset'] == d_name) & (df_v['Method'] == 'Specialised_Per_Task')]
        
        if not oracle_sub.empty:
            oracle_val = oracle_sub['Stream_Mean'].mean()
            ax.axhline(oracle_val, color='black', linestyle='--', linewidth=1.5, label=f'Oracle ({oracle_val:.1f}%)')
        if not spec_sub.empty:
            spec_val = spec_sub['Stream_Mean'].mean()
            ax.axhline(spec_val, color='gray', linestyle=':', linewidth=1.5, label=f'Specialised ({spec_val:.1f}%)')
        
        agg = sub[sub['Method'] == 'LLP_Virtual_Continual'].groupby(['Lambda_KD', 'Gamma_Replay'])['Stream_Mean'].agg(['mean', 'std']).reset_index()
        for g in sorted(agg['Gamma_Replay'].unique()):
            g_data = agg[agg['Gamma_Replay'] == g].sort_values('Lambda_KD')
            ax.plot(g_data['Lambda_KD'], g_data['mean'], marker=markers.get(g, 'o'), color=palette.get(g, '#1f77b4'), label=f'Replay $\\gamma={g}$')
            ax.fill_between(g_data['Lambda_KD'], g_data['mean'] - g_data['std'], g_data['mean'] + g_data['std'], color=palette.get(g, '#1f77b4'), alpha=0.15)
            
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(r'Distillation Weight ($\lambda_{\mathrm{KD}}$)')
        if idx == 0:
            ax.set_ylabel('Stream Mean Accuracy (%)')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(frameon=True, loc='lower right' if idx == 0 else 'best')

    plt.suptitle(r'Virtual Drift Regularisation Sweep ($\mathcal{L}_{\mathrm{prop}}$)', fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig_virtual_drift.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig_virtual_drift.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] {OUTPUT_DIR}/fig_virtual_drift.[pdf/png]")

# -------------------------------------------------------------------------
# 2. Real Drift Plot
# -------------------------------------------------------------------------
def plot_real_drift(filepath):
    df_r = pd.read_csv(filepath)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey='row')
    
    datasets_r = ['Standard_MNIST_Real', 'Coloured_MNIST_Real']
    losses_r = ['prop', 'ul']
    loss_labels = {
        'prop': r'$\mathcal{L}_{\mathrm{prop}}$ (Proportion Matching)', 
        'ul': r'$\mathcal{L}_{\mathrm{UL}}$ (Surrogate-Set Classification)'
    }
    strat_meta = {
        'rebagged_discrepancy_medoids': {'label': 'Proposed: Rebagged Discrepancy Medoids', 'color': '#1f77b4', 'marker': 'o'},
        'global_medoids': {'label': 'Global Medoids (No Rebagging)', 'color': '#2ca02c', 'marker': 's'},
        'random': {'label': 'Uniform Random', 'color': '#7f7f7f', 'marker': '^'}
    }

    for row_idx, l in enumerate(losses_r):
        for col_idx, d_name in enumerate(datasets_r):
            ax = axes[row_idx, col_idx]
            sub = df_r[(df_r['Dataset'] == d_name) & (df_r['Loss'] == l)]
            if sub.empty:
                continue
            
            b0_rows = sub[sub['Budget_Fraction'] == 0.0]
            b0_val = b0_rows['Task3_Recovery_Acc'].mean() if not b0_rows.empty else 0.0
            
            for strat in ['rebagged_discrepancy_medoids', 'global_medoids', 'random']:
                strat_sub = sub[sub['Strategy'] == strat].groupby('Budget_Fraction')['Task3_Recovery_Acc'].agg(['mean', 'std'])
                if 0.0 not in strat_sub.index and b0_val > 0.0:
                    strat_sub.loc[0.0] = [b0_val, 0.0]
                    strat_sub = strat_sub.sort_index()
                    
                budgets_pct = strat_sub.index * 100
                meta = strat_meta[strat]
                ax.plot(budgets_pct, strat_sub['mean'], label=meta['label'], color=meta['color'], marker=meta['marker'])
                ax.fill_between(budgets_pct, strat_sub['mean'] - strat_sub['std'], strat_sub['mean'] + strat_sub['std'], color=meta['color'], alpha=0.15)
                
            d_display = 'Standard MNIST' if 'Standard' in d_name else 'Coloured MNIST'
            ax.set_title(f'{d_display} — {loss_labels[l]}', fontweight='bold')
            ax.set_xlabel('Active Label Budget (%)')
            if col_idx == 0:
                ax.set_ylabel('Task 3 Recovery Accuracy (%)')
            ax.set_xticks([0, 1, 5, 10, 25, 50, 100])
            ax.grid(True, linestyle='--', alpha=0.5)
            if row_idx == 0 and col_idx == 0:
                ax.legend(frameon=True, loc='lower right')

    plt.suptitle('Pure Real Drift — Active Prototype Querying Recovery Curves', fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig_real_drift.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig_real_drift.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] {OUTPUT_DIR}/fig_real_drift.[pdf/png]")

# -------------------------------------------------------------------------
# 3. Total Drift Plot & Pareto Tradeoff
# -------------------------------------------------------------------------
def plot_total_drift(filepath):
    df_t = pd.read_csv(filepath)
    
    # Panel 3A: Task 3 Recovery across Datasets
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    datasets_t = ['Coloured_MNIST_Total', 'Electricity_Total', 'Covertype_Total']
    titles_t = ['Coloured MNIST (Total Drift)', 'Electricity ELEC2 (Total Drift)', 'Covertype (Total Drift)']
    strat_meta = {
        'rebagged_discrepancy_medoids': {'label': 'Proposed: Rebagged Discrepancy Medoids', 'color': '#1f77b4', 'marker': 'o'},
        'global_medoids': {'label': 'Global Medoids (No Rebagging)', 'color': '#2ca02c', 'marker': 's'},
        'random': {'label': 'Uniform Random', 'color': '#7f7f7f', 'marker': '^'}
    }

    for idx, (d_name, title) in enumerate(zip(datasets_t, titles_t)):
        ax = axes[idx]
        sub = df_t[(df_t['Dataset'] == d_name) & (df_t['Loss'] == 'prop') & (df_t['Lambda_KD'] == 0.05) & (df_t['Gamma_Replay'] == 0.5)]
        if sub.empty:
            continue
        
        b0_rows = sub[sub['Budget_Fraction'] == 0.0]
        b0_val = b0_rows['Task3_Recovery'].mean() if not b0_rows.empty else 0.0
        
        for strat in ['rebagged_discrepancy_medoids', 'global_medoids', 'random']:
            strat_sub = sub[sub['Strategy'] == strat].groupby('Budget_Fraction')['Task3_Recovery'].agg(['mean', 'std'])
            if 0.0 not in strat_sub.index and b0_val > 0.0:
                strat_sub.loc[0.0] = [b0_val, 0.0]
                strat_sub = strat_sub.sort_index()
                
            budgets_pct = strat_sub.index * 100
            meta = strat_meta[strat]
            ax.plot(budgets_pct, strat_sub['mean'], label=meta['label'], color=meta['color'], marker=meta['marker'])
            ax.fill_between(budgets_pct, strat_sub['mean'] - strat_sub['std'], strat_sub['mean'] + strat_sub['std'], color=meta['color'], alpha=0.15)
            
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Active Label Budget (%)')
        if idx == 0:
            ax.set_ylabel('Task 3 Adaptation Acc (%)')
        ax.set_xticks([0, 2, 10, 50])
        ax.grid(True, linestyle='--', alpha=0.5)
        if idx == 0:
            ax.legend(frameon=True, loc='upper left')

    plt.suptitle(r'Total Drift — Adaptation to Concurrent Shifts ($\mathcal{L}_{\mathrm{prop}}, \lambda_{\mathrm{KD}}=0.05, \gamma_{\mathrm{replay}}=0.5$)', fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig_total_drift.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig_total_drift.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] {OUTPUT_DIR}/fig_total_drift.[pdf/png]")

    # Panel 3B: Stability vs. Plasticity Pareto Frontier
    fig, ax = plt.subplots(figsize=(7, 5))
    sub_mnist = df_t[(df_t['Dataset'] == 'Coloured_MNIST_Total') & (df_t['Loss'] == 'prop') & (df_t['Strategy'] == 'rebagged_discrepancy_medoids')]
    
    if not sub_mnist.empty:
        configs = [
            (0.01, 0.0, r'Low KD, No Replay ($\lambda=0.01, \gamma=0$)', '#d62728', 'x'),
            (0.01, 0.5, r'Low KD, Replay ($\lambda=0.01, \gamma=0.5$)', '#ff7f0e', 's'),
            (0.05, 0.0, r'High KD, No Replay ($\lambda=0.05, \gamma=0$)', '#1f77b4', '^'),
            (0.05, 0.5, r'High KD, Replay ($\lambda=0.05, \gamma=0.5$)', '#2ca02c', 'o'),
        ]
        for l_kd, g_rep, label, col, m in configs:
            c_data = sub_mnist[(sub_mnist['Lambda_KD'] == l_kd) & (sub_mnist['Gamma_Replay'] == g_rep)].groupby('Budget_Fraction')[['Task1_Retention', 'Task3_Recovery']].mean().sort_index()
            ax.plot(c_data['Task3_Recovery'], c_data['Task1_Retention'], label=label, color=col, marker=m, linewidth=2)
            for b_val, row in c_data.iterrows():
                ax.annotate(f"{int(b_val*100)}%", (row['Task3_Recovery'], row['Task1_Retention']), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=8)

        ax.set_title("Stability vs. Plasticity Frontier (Coloured MNIST)", fontweight='bold')
        ax.set_xlabel("Plasticity: Task 3 Recovery Accuracy (%)")
        ax.set_ylabel("Stability: Task 1 Retention Accuracy (%)")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(frameon=True, fontsize=9)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'fig_stability_plasticity.pdf', bbox_inches='tight')
        plt.savefig(OUTPUT_DIR / 'fig_stability_plasticity.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[Saved] {OUTPUT_DIR}/fig_stability_plasticity.[pdf/png]")

# -------------------------------------------------------------------------
# Main Execution Pipeline
# -------------------------------------------------------------------------
def main():
    print("Searching for benchmark CSV results...\n")
    try:
        v_file = find_results_file("exp_virtual_drift_results.csv")
        plot_virtual_drift(v_file)
    except Exception as e:
        print(f"[Skipping Virtual Drift] {e}")

    try:
        r_file = find_results_file("exp_real_drift_results.csv")
        plot_real_drift(r_file)
    except Exception as e:
        print(f"[Skipping Real Drift] {e}")

    try:
        t_file = find_results_file("exp_total_drift_results.csv")
        plot_total_drift(t_file)
    except Exception as e:
        print(f"[Skipping Total Drift] {e}")

    print(f"\nAll publication plots successfully generated and saved in: {OUTPUT_DIR.resolve()}/")

if __name__ == "__main__":
    main()