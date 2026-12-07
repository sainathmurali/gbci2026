import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
import os

# Configuration
INPUT_FILE = 'results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv'
OUTPUT_DIR = 'plots/comparisons/combined_broadband'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Aesthetic Mapping
METRICS_INFO = {
    'left-rest': {'label': 'Distinctiveness (Left-Rest)', 'color': '#bcbd22', 'marker': 's'},
    'right-rest': {'label': 'Distinctiveness (Right-Rest)', 'color': '#17becf', 'marker': '^'},
    'left-right': {'label': 'Distinctiveness (Left-Right)', 'color': '#7f7f7f', 'marker': 'o'},
    'stability_left': {'label': 'Stability (Left)', 'color': '#ff9896', 'marker': 'd'},
    'stability_right': {'label': 'Stability (Right)', 'color': '#e377c2', 'marker': 'p'}
}

METRIC_GROUPS = [
    ['left-rest', 'right-rest'],
    ['left-right'],
    ['stability_left', 'stability_right']
]

CATEGORIES = ['Improved', 'No Improvement', 'Worsened']
RUNS = [1, 2, 3, 4, 5]

def create_plot(df_band, mode='absolute'):
    """
    Creates a 3x3 side-by-side plot with shaded SEM bands.
    modes: 'absolute', 'zscore', 'relative_change', 'delta_run1'
    """
    display_name = mode.replace('_', ' ').capitalize()
    if mode == 'delta_run1': display_name = "Within-Subject Delta (Run - Run 1)"
    if mode == 'relative_change': display_name = "Percentage Change from Run 1 (%)"
    
    print(f"Generating {display_name} Plot...")
    
    # 3 categories (cols) x 3 groups (rows)
    fig, axes = plt.subplots(3, 3, figsize=(30, 22), sharex=True, sharey='row')
    plt.subplots_adjust(wspace=0.1, hspace=0.1)

    # Set background style
    plt.style.use('seaborn-v0_8-whitegrid')

    for col_idx, cat in enumerate(CATEGORIES):
        df_cat = df_band[df_band['Category'] == cat]
        
        for row_idx, group in enumerate(METRIC_GROUPS):
            ax = axes[row_idx, col_idx]
            
            for metric in group:
                df_metric = df_cat[df_cat['metric'] == metric].copy()
                if df_metric.empty: continue
                
                # --- DATA PROCESSING ---
                if mode in ['relative_change', 'delta_run1']:
                    # Within-subject normalization
                    processed_data = []
                    for subject in df_metric['Subject'].unique():
                        subj_df = df_metric[df_metric['Subject'] == subject].sort_values('Run')
                        if 1 not in subj_df['Run'].values: continue
                        
                        val_run1 = subj_df[subj_df['Run'] == 1]['Metric_Value'].values[0]
                        if mode == 'relative_change':
                            if abs(val_run1) < 1e-9: continue
                            subj_df['Plot_Value'] = 100 * (subj_df['Metric_Value'] - val_run1) / abs(val_run1)
                        else: # delta_run1
                            subj_df['Plot_Value'] = subj_df['Metric_Value'] - val_run1
                        processed_data.append(subj_df)
                    
                    if not processed_data: continue
                    df_plot_tmp = pd.concat(processed_data)
                    stats = df_plot_tmp.groupby('Run')['Plot_Value'].agg(['median', 'sem'])
                
                elif mode == 'zscore':
                    # Trend-based z-score (Original Methodology requested earlier)
                    medians = df_metric.groupby('Run')['Metric_Value'].median()
                    sems = df_metric.groupby('Run')['Metric_Value'].sem().fillna(0)
                    m_mu, m_std = medians.mean(), medians.std(ddof=0)
                    if m_std == 0: m_std = 1
                    stats = pd.DataFrame({
                        'median': (medians - m_mu) / m_std,
                        'sem': sems / m_std
                    })
                else: # absolute
                    stats = df_metric.groupby('Run')['Metric_Value'].agg(['median', 'sem'])
                
                y_vals = stats['median']
                y_errs = stats['sem'].fillna(0)
                
                # --- PLOT LINE ---
                ax.plot(
                    y_vals.index, y_vals.values,
                    linestyle='-', marker=METRICS_INFO[metric]['marker'],
                    color=METRICS_INFO[metric]['color'], label=METRICS_INFO[metric]['label'],
                    linewidth=5, markersize=14, zorder=3
                )
                
                # --- PLOT SHADED SEM BAND ---
                ax.fill_between(
                    y_vals.index, 
                    y_vals.values - y_errs.values,
                    y_vals.values + y_errs.values,
                    color=METRICS_INFO[metric]['color'],
                    alpha=0.2, zorder=2
                )

            # Formatting
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.tick_params(axis='both', which='major', labelsize=40)
            
            if mode != 'absolute':
                ax.axhline(0, color='black', linestyle='--', linewidth=2, alpha=0.5, zorder=1)

            # Add Column Headers (only top row)
            if row_idx == 0:
                ax.text(0.5, 1.1, cat, transform=ax.transAxes, 
                        fontsize=40, fontweight='bold', ha='center', va='bottom')

            # Add Row Labels (Y-labels for first column to clarify units)
            if col_idx == 0:
                if mode == 'relative_change':
                    ax.set_ylabel("% Change from Run 1", fontsize=32)
                elif mode == 'delta_run1':
                    ax.set_ylabel("Δ Metric (unitless)", fontsize=32)
                elif mode == 'zscore':
                    ax.set_ylabel("Z-Score (Trend)", fontsize=32)
                else:
                    ax.set_ylabel("Absolute Value", fontsize=32)

    # Global X-label
    for ax in axes[2, :]:
        ax.set_xticks(RUNS)
        ax.set_xlabel("Experiment Run", fontsize=40)

    # Build Unified Legend
    legend_elements = []
    for m_list in METRIC_GROUPS:
        for m in m_list:
            info = METRICS_INFO[m]
            legend_elements.append(Line2D([0], [0], color=info['color'], marker=info['marker'], 
                                          label=info['label'], markersize=18, linewidth=5))

    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.18), 
               ncol=3, fontsize=40, frameon=True)

    output_path = os.path.join(OUTPUT_DIR, f'broadband_trends_side_by_side_{mode}_final.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Plot saved to {output_path}")

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    print(f"Loading data from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df_band = df[df['band'] == 'broadband'].copy()
    
    # Generate all variations
    for mode in ['absolute', 'zscore', 'relative_change', 'delta_run1']:
        create_plot(df_band, mode=mode)

if __name__ == "__main__":
    main()
