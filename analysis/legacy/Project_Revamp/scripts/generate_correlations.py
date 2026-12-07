
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import os
import argparse
from matplotlib.patches import Patch

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

def calculate_correlations_and_plot(df, plots_dir):
    """
    Calculates spearman correlations and generates scatter plots.
    Returns a list of results dictionaries.
    """
    all_results = []
    
    unique_bands = df['band'].unique()
    unique_metrics = df['metric'].unique()
    
    scatter_dir = os.path.join(plots_dir, 'scatter_plots')
    os.makedirs(scatter_dir, exist_ok=True)
    
    print(f"Generating scatter plots in {scatter_dir}...")
    
    for band in unique_bands:
        for metric in unique_metrics:
            # Filter data
            df_subset = df[(df['band'] == band) & (df['metric'] == metric)]
            
            if df_subset.empty: continue
            
            runs = sorted(df_subset['Run'].unique())
            
            for run in runs:
                df_run = df_subset[df_subset['Run'] == run].copy()
                
                # --- Outlier Removal (Consistent with LME/Slope) ---
                # Remove observations where |Z| > 2.0
                n_before = len(df_run)
                df_run_filtered = df_run[np.abs(df_run['Metric_Value']) <= 2.0].copy()
                
                # Safety: Ensure we don't drop subjects if it's the only run they have
                # Or for Spearman, we need N >= 3 total for the run.
                # If filtering makes the entire run < 3, we restore the least-extreme points
                if len(df_run_filtered) < 3 and len(df_run) >= 3:
                     # Restore the whole run if it's small, to maintain N
                     df_run_filtered = df_run
                
                df_run = df_run_filtered
                if len(df_run) < 3: continue
                
                # --- All Subjects Analysis ---
                r, p = spearmanr(df_run['Metric_Value'], df_run['Y_Reported_Performance'])
                
                all_results.append({
                    'band': band,
                    'metric': metric,
                    'run': run,
                    'analysis_type': 'All Subjects',
                    'category': 'All',
                    'r_value': r,
                    'p_value': p,
                    'n': len(df_run)
                })
                
                # Plot All Subjects
                plt.figure(figsize=(8, 6))
                sns.regplot(x='Metric_Value', y='Y_Reported_Performance', data=df_run,
                            scatter_kws={'alpha': 0.7}, line_kws={'color': 'red'})
                plt.title(f"{metric} vs Reported Accuracy ({band}) - Run {run}\nAll: r={r:.3f}, p={p:.3f}")
                plt.xlabel(metric)
                plt.ylabel("Reported Performance")
                plt.tight_layout()
                plt.savefig(os.path.join(scatter_dir, f"scatter_all_{band}_{metric}_run{run}.png"))
                plt.close()
                
                # --- Categorized Analysis ---
                categories = df_run['Category'].unique()
                
                # Plot Categorized
                try:
                    g = sns.lmplot(x='Metric_Value', y='Y_Reported_Performance', hue='Category', 
                                data=df_run, height=6, aspect=1.2, scatter_kws={'alpha': 0.7})
                    
                    # Store stats per category and add to plot
                    stats_text = []
                    
                    for cat in categories:
                        df_cat = df_run[df_run['Category'] == cat]
                        if len(df_cat) >= 3:
                            r_c, p_c = spearmanr(df_cat['Metric_Value'], df_cat['Y_Reported_Performance'])
                            all_results.append({
                                'band': band,
                                'metric': metric,
                                'run': run,
                                'analysis_type': 'Categorized',
                                'category': cat,
                                'r_value': r_c,
                                'p_value': p_c,
                                'n': len(df_cat)
                            })
                            stats_text.append(f"{cat}: r={r_c:.2f}")
                        else:
                             stats_text.append(f"{cat}: n<3")
                    
                    g.ax.set_title(f"{metric} vs Reported Accuracy ({band}) - Run {run}\nCategorized")
                    plt.savefig(os.path.join(scatter_dir, f"scatter_cat_{band}_{metric}_run{run}.png"))
                    plt.close()
                except Exception as e:
                    print(f"Error plotting categorized for {band} {metric} run {run}: {e}")
                    plt.close()

    return pd.DataFrame(all_results)

def get_significance(p):
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return ''

def plot_summary_bars(df_results, plots_dir):
    """
    Generates summary bar plots of R-values.
    """
    summary_dir = os.path.join(plots_dir, 'summary_bars')
    os.makedirs(summary_dir, exist_ok=True)
    
    print(f"Generating summary bar plots in {summary_dir}...")
    
    bands_order = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband', 'best']
    # Filter bands that actually exist in results
    existing_bands = [b for b in bands_order if b in df_results['band'].unique()]
    
    metrics = df_results['metric'].unique()
    runs = sorted(df_results['run'].unique())
    run_colors = [plt.colormaps['viridis'](i/len(runs)) for i in range(len(runs))]
    
    for metric in metrics:
        # 1. All Subjects Summary
        df_all = df_results[(df_results['analysis_type'] == 'All Subjects') & (df_results['metric'] == metric)]
        
        if not df_all.empty:
            plt.figure(figsize=(10, 6))
            ax = plt.gca()
            
            x_pos = np.arange(len(existing_bands))
            width = 0.15
            
            for i, run in enumerate(runs):
                r_vals = []
                p_vals = []
                for band in existing_bands:
                    row = df_all[(df_all['band'] == band) & (df_all['run'] == run)]
                    if not row.empty:
                        r_vals.append(row['r_value'].values[0])
                        p_vals.append(row['p_value'].values[0])
                    else:
                        r_vals.append(0)
                        p_vals.append(1.0)
                
                # Offset bars
                offset = (i - len(runs)/2 + 0.5) * width
                bars = ax.bar(x_pos + offset, r_vals, width, label=f'Run {run}', color=run_colors[i], edgecolor='black')
                
                # Stars
                for rect, p in zip(bars, p_vals):
                    sig = get_significance(p)
                    if sig:
                        h = rect.get_height()
                        # Clean placement
                        y_pos = h + 0.02 if h >= 0 else h - 0.05
                        va = 'bottom' if h >= 0 else 'top'
                        ax.text(rect.get_x() + rect.get_width()/2, y_pos, sig, ha='center', va=va, fontsize=10, fontweight='bold')

            ax.set_xticks(x_pos)
            ax.set_xticklabels([b.title() for b in existing_bands])
            ax.set_ylabel("Spearman's r")
            ax.set_title(f"Correlation Summary: {metric} (All Subjects)")
            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_ylim(-1.0, 1.0)
            ax.legend(title='Run')
            plt.tight_layout()
            plt.savefig(os.path.join(summary_dir, f"summary_all_{metric}.png"))
            plt.close()

        # 2. Categorized Summary
        df_cat = df_results[(df_results['analysis_type'] == 'Categorized') & (df_results['metric'] == metric)]
        if df_cat.empty: continue
        
        categories = ['Improved', 'No Improvement', 'Worsened']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
        plt.subplots_adjust(wspace=0.1)
        
        legend_patches = [Patch(facecolor=run_colors[i], edgecolor='black', label=f'Run {runs[i]}') for i in range(len(runs))]
        
        for idx, cat in enumerate(categories):
            ax = axes[idx]
            df_c = df_cat[df_cat['category'] == cat]
            
            x_pos = np.arange(len(existing_bands))
            
            for i, run in enumerate(runs):
                r_vals = []
                p_vals = []
                for band in existing_bands:
                    row = df_c[(df_c['band'] == band) & (df_c['run'] == run)]
                    if not row.empty:
                        r_vals.append(row['r_value'].values[0])
                        p_vals.append(row['p_value'].values[0])
                    else:
                        r_vals.append(0)
                        p_vals.append(1.0)
                
                offset = (i - len(runs)/2 + 0.5) * width
                bars = ax.bar(x_pos + offset, r_vals, width, color=run_colors[i], edgecolor='black')
                
                for rect, p in zip(bars, p_vals):
                    sig = get_significance(p)
                    if sig:
                        h = rect.get_height()
                        y_pos = h + 0.02 if h >= 0 else h - 0.05
                        va = 'bottom' if h >= 0 else 'top'
                        ax.text(rect.get_x() + rect.get_width()/2, y_pos, sig, ha='center', va=va, fontsize=9, fontweight='bold')
            
            ax.set_xticks(x_pos)
            ax.set_xticklabels([b.title() for b in existing_bands], rotation=45)
            ax.set_title(cat)
            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_ylim(-1.0, 1.0)
            if idx == 0:
                ax.set_ylabel("Spearman's r")
                ax.legend(handles=legend_patches, title="Run")

        fig.suptitle(f"Correlation Summary: {metric} (Categorized)", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(summary_dir, f"summary_cat_{metric}.png"))
        plt.close()

def plot_consolidated_summary(df_results, plots_dir):
    """
    Generates a single 5-row plot consolidating all metrics for 'All Subjects'.
    """
    print("Generating consolidated summary plot...")
    summary_dir = os.path.join(plots_dir, 'summary_bars')
    os.makedirs(summary_dir, exist_ok=True)
    
    # Validation: Ensure we strictly follow the 5 metrics requested
    metrics_desired = ['left-rest', 'right-rest', 'left-right', 'stability_left', 'stability_right']
    existing_metrics_in_data = df_results['metric'].unique()
    
    metrics_to_plot = [m for m in metrics_desired if m in existing_metrics_in_data]
    
    if not metrics_to_plot:
        print("Warning: No matching metrics found for consolidated plot.")
        return

    bands_order = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband']
    # User requested to remove 'best'
    
    existing_bands = [b for b in bands_order if b in df_results['band'].unique()]
    
    runs = sorted(df_results['run'].unique())
    run_colors = [plt.colormaps['viridis'](i/len(runs)) for i in range(len(runs))]
    
    # 5 rows, 1 column. Share X to save space.
    fig, axes = plt.subplots(nrows=len(metrics_to_plot), ncols=1, figsize=(10, 14), sharex=True, sharey=True)
    
    # Clean up layout
    plt.subplots_adjust(hspace=0.2) # Minimum whitespace between rows
    
    width = 0.15
    x_pos = np.arange(len(existing_bands))
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx] if len(metrics_to_plot) > 1 else axes
        
        # Get data for 'All Subjects'
        df_all = df_results[(df_results['analysis_type'] == 'All Subjects') & (df_results['metric'] == metric)]
        
        for i, run in enumerate(runs):
            r_vals = []
            p_vals = []
            for band in existing_bands:
                row = df_all[(df_all['band'] == band) & (df_all['run'] == run)]
                if not row.empty:
                    r_vals.append(row['r_value'].values[0])
                    p_vals.append(row['p_value'].values[0])
                else:
                    r_vals.append(0)
                    p_vals.append(1.0)
            
            offset = (i - len(runs)/2 + 0.5) * width
            bars = ax.bar(x_pos + offset, r_vals, width, label=f'Run {run}', color=run_colors[i], edgecolor='black', linewidth=0.5)
            
            # Add stars for significance
            for rect, p in zip(bars, p_vals):
                sig = get_significance(p)
                if sig:
                    h = rect.get_height()
                    y_pos = h + 0.05 if h >= 0 else h - 0.15 
                    va = 'bottom' if h >= 0 else 'top'
                    ax.text(rect.get_x() + rect.get_width()/2, y_pos, sig, ha='center', va=va, fontsize=14, fontweight='bold')

        # Formatting per subplot
        ax.set_ylabel("Spearman's r", fontsize=16)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylim(-0.6, 0.8)
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
        
        ax.set_title(f"{metric}", fontsize=18, pad=4, loc='right', fontstyle='italic')
        
        # Hide x-labels for all but bottom
        if idx < len(metrics_to_plot) - 1:
            ax.tick_params(labelbottom=False, labelsize=16)
        else:
            ax.tick_params(labelsize=16)

    # X-Axis Labels on bottom
    axes[-1].set_xticks(x_pos)
    axes[-1].set_xticklabels([b.title() for b in existing_bands], fontsize=18)
    
    # Legend
    handles = [Patch(facecolor=run_colors[i], edgecolor='black', label=f'Run {runs[i]}') for i in range(len(runs))]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=16)
    
    fig.suptitle("Correlation Summary (All Subjects)", fontsize=24, y=1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "summary_consolidated_all_metrics.png"), bbox_inches='tight')
    plt.close()
    print("Consolidated summary plot generated.")

def plot_consolidated_category_summary(df_results, plots_dir):
    """
    Generates a single 5x3 plot consolidating all metrics for 'Categorized' analysis.
    Rows: Metrics
    Cols: Categories
    """
    print("Generating consolidated CATEGORY summary plot...")
    summary_dir = os.path.join(plots_dir, 'summary_bars')
    os.makedirs(summary_dir, exist_ok=True)
    
    # Metrics and Bands
    metrics_desired = ['left-rest', 'right-rest', 'left-right', 'stability_left', 'stability_right']
    existing_metrics_in_data = df_results['metric'].unique()
    metrics_to_plot = [m for m in metrics_desired if m in existing_metrics_in_data]
    
    if not metrics_to_plot:
        print("Warning: No matching metrics found for consolidated category plot.")
        return

    bands_order = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband']
    existing_bands = [b for b in bands_order if b in df_results['band'].unique()]
    
    categories = ['Improved', 'No Improvement', 'Worsened']
    runs = sorted(df_results['run'].unique())
    run_colors = [plt.colormaps['viridis'](i/len(runs)) for i in range(len(runs))]
    
    # 5 rows, 3 columns. Share X and Y to save space and allow comparison.
    fig, axes = plt.subplots(nrows=len(metrics_to_plot), ncols=3, figsize=(18, 16), sharex=True, sharey=True)
    
    plt.subplots_adjust(hspace=0.2, wspace=0.1)
    
    width = 0.15
    x_pos = np.arange(len(existing_bands))
    
    for row_idx, metric in enumerate(metrics_to_plot):
        # Filter for this metric and Categorized analysis
        df_met = df_results[(df_results['analysis_type'] == 'Categorized') & (df_results['metric'] == metric)]
        
        for col_idx, cat in enumerate(categories):
            ax = axes[row_idx, col_idx]
            
            # Filter for category
            df_cat = df_met[df_met['category'] == cat]
            
            for i, run in enumerate(runs):
                r_vals = []
                p_vals = []
                for band in existing_bands:
                    row = df_cat[(df_cat['band'] == band) & (df_cat['run'] == run)]
                    if not row.empty:
                        r_vals.append(row['r_value'].values[0])
                        p_vals.append(row['p_value'].values[0])
                    else:
                        r_vals.append(0)
                        p_vals.append(1.0)
                
                offset = (i - len(runs)/2 + 0.5) * width
                bars = ax.bar(x_pos + offset, r_vals, width, label=f'Run {run}', color=run_colors[i], edgecolor='black', linewidth=0.5)
                
                # Significance stars
                for rect, p in zip(bars, p_vals):
                    sig = get_significance(p)
                    if sig:
                        h = rect.get_height()
                        y_pos = h + 0.05 if h >= 0 else h - 0.15 
                        va = 'bottom' if h >= 0 else 'top'
                        ax.text(rect.get_x() + rect.get_width()/2, y_pos, sig, ha='center', va=va, fontsize=12, fontweight='bold')

            # Formatting
            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_ylim(-1.0, 1.0) # Wider range for categories which might fluctuate more
            ax.grid(True, axis='y', linestyle='--', alpha=0.6)
            
            # Y-Label only on first column
            if col_idx == 0:
                ax.set_ylabel("Spearman's r", fontsize=16)
                # Metric Name as Row Label (left of plot)
                ax.annotate(metric, xy=(-0.25, 0.5), xycoords='axes fraction', 
                            fontsize=18, fontweight='bold', ha='right', va='center', rotation=90)
            
            # Title only on first row (Category Names)
            if row_idx == 0:
                ax.set_title(cat, fontsize=18, fontweight='bold', pad=10)
            
            # X-Labels only on last row
            if row_idx == len(metrics_to_plot) - 1:
                ax.set_xticks(x_pos)
                ax.set_xticklabels([b.title() for b in existing_bands], fontsize=16, rotation=45)
                ax.tick_params(labelsize=16)
            else:
                ax.tick_params(labelbottom=False, labelsize=16)

    # Legend
    handles = [Patch(facecolor=run_colors[i], edgecolor='black', label=f'Run {runs[i]}') for i in range(len(runs))]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=16)
    
    fig.suptitle("Correlation Summary (Categorized)", fontsize=24, y=1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(summary_dir, "summary_consolidated_category_metrics.png"), bbox_inches='tight')
    plt.close()
    print("Consolidated CATEGORY summary plot generated.")

    print("Consolidated CATEGORY summary plot generated.")

def plot_correlation_heatmap_all(df_results, plots_dir):
    """
    Generates a consolidated heatmap for 'All Subjects' (5 rows = 5 metrics).
    X-axis: Bands
    Y-axis: Runs
    Color: Correlation Coefficient (r)
    """
    print("Generating consolidated ALL heatmap...")
    heatmap_dir = os.path.join(plots_dir, 'heatmaps')
    os.makedirs(heatmap_dir, exist_ok=True)
    
    metrics_desired = ['left-rest', 'right-rest', 'left-right', 'stability_left', 'stability_right']
    existing_metrics = df_results['metric'].unique()
    metrics_to_plot = [m for m in metrics_desired if m in existing_metrics]
    
    if not metrics_to_plot: return

    bands_order = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband']
    existing_bands = [b for b in bands_order if b in df_results['band'].unique()]
    
    runs = sorted(df_results['run'].unique())
    
    # Setup Figure
    fig, axes = plt.subplots(nrows=len(metrics_to_plot), ncols=1, figsize=(10, 16), sharex=True)
    plt.subplots_adjust(hspace=0.3)
    
    # Diverging Colormap
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx] if len(metrics_to_plot) > 1 else axes
        
        # Prepare Data for Heatmap (Runs x Bands)
        r_matrix = np.zeros((len(runs), len(existing_bands)))
        p_matrix = np.ones((len(runs), len(existing_bands)))
        
        df_all = df_results[(df_results['analysis_type'] == 'All Subjects') & (df_results['metric'] == metric)]
        
        for i_r, run in enumerate(runs):
            for i_b, band in enumerate(existing_bands):
                row = df_all[(df_all['band'] == band) & (df_all['run'] == run)]
                if not row.empty:
                    r_matrix[i_r, i_b] = row['r_value'].values[0]
                    p_matrix[i_r, i_b] = row['p_value'].values[0]
        
        # Plot Heatmap
        sns.heatmap(r_matrix, annot=False, fmt=".2f", cmap=cmap, vmin=-0.8, vmax=0.8, center=0,
                    ax=ax, cbar=idx==0, cbar_kws={'label': "Spearman's r", 'location': 'top', 'pad': 0.1} if idx==0 else None)
        
        
        # Add Significance Stars
        for i_r in range(len(runs)):
            for i_b in range(len(existing_bands)):
                sig = get_significance(p_matrix[i_r, i_b])
                if sig:
                    ax.text(i_b + 0.5, i_r + 0.5, sig, ha='center', va='center', color='black', fontsize=20, fontweight='bold')

        
        # Labels and Titles
        ax.set_title(metric, fontsize=18, fontweight='bold', loc='left')
        ax.set_yticks(np.arange(len(runs)) + 0.5)
        ax.set_yticklabels([f"Run {r}" for r in runs], fontsize=14, rotation=0)
        
        if idx == len(metrics_to_plot) - 1:
            ax.set_xticks(np.arange(len(existing_bands)) + 0.5)
            ax.set_xticklabels([b.title() for b in existing_bands], fontsize=16, rotation=45)
        else:
            ax.set_xticks([])

    plt.suptitle("Correlation Heatmap (All Subjects)", fontsize=24, y=0.99)
    plt.tight_layout()
    # Adjust layout to make room for suptitle and cbar
    plt.subplots_adjust(top=0.92)
    plt.savefig(os.path.join(heatmap_dir, "heatmap_consolidated_all_metrics.png"), bbox_inches='tight', dpi=300)
    plt.close()
    print("Consolidated ALL heatmap generated.")

def plot_correlation_heatmap_category(df_results, plots_dir):
    """
    Generates a consolidated heatmap for 'Categorized' (5 rows x 3 cols).
    """
    print("Generating consolidated CATEGORY heatmap...")
    heatmap_dir = os.path.join(plots_dir, 'heatmaps')
    os.makedirs(heatmap_dir, exist_ok=True)
    
    metrics_desired = ['left-rest', 'right-rest', 'left-right', 'stability_left', 'stability_right']
    existing_metrics = df_results['metric'].unique()
    metrics_to_plot = [m for m in metrics_desired if m in existing_metrics]
    
    if not metrics_to_plot: return

    bands_order = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband']
    existing_bands = [b for b in bands_order if b in df_results['band'].unique()]
    
    categories = ['Improved', 'No Improvement', 'Worsened']
    runs = sorted(df_results['run'].unique())
    
    
    # 5 rows x 3 cols
    fig, axes = plt.subplots(nrows=len(metrics_to_plot), ncols=3, figsize=(20, 18), sharex=True, sharey=True)
    
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    
    # Create a dummy ScalarMappable for the shared colorbar
    norm = plt.Normalize(-0.8, 0.8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    
    for row_idx, metric in enumerate(metrics_to_plot):
        df_met = df_results[(df_results['analysis_type'] == 'Categorized') & (df_results['metric'] == metric)]
        
        for col_idx, cat in enumerate(categories):
            ax = axes[row_idx, col_idx]
            df_cat = df_met[df_met['category'] == cat]
            
            r_matrix = np.zeros((len(runs), len(existing_bands)))
            p_matrix = np.ones((len(runs), len(existing_bands)))
            
            for i_r, run in enumerate(runs):
                for i_b, band in enumerate(existing_bands):
                    row = df_cat[(df_cat['band'] == band) & (df_cat['run'] == run)]
                    if not row.empty:
                        r_matrix[i_r, i_b] = row['r_value'].values[0]
                        p_matrix[i_r, i_b] = row['p_value'].values[0]
            
            # Plot Heatmap WITHOUT colorbar in individual plots
            sns.heatmap(r_matrix, annot=False, fmt=".2f", cmap=cmap, vmin=-0.8, vmax=0.8, center=0,
                        ax=ax, cbar=False)
            
            # Add Stars only (no values as per previous instruction)
            for i_r in range(len(runs)):
                for i_b in range(len(existing_bands)):
                    sig = get_significance(p_matrix[i_r, i_b])
                    if sig:
                        ax.text(i_b + 0.5, i_r + 0.5, sig, ha='center', va='center', color='black', fontsize=20, fontweight='bold')

            # Titles / Labels
            if row_idx == 0:
                ax.set_title(cat, fontsize=18, fontweight='bold', pad=10)
            
            if col_idx == 0:
                # Metric Label on left
                ax.set_ylabel(metric, fontsize=16, fontweight='bold')
                ax.set_yticks(np.arange(len(runs)) + 0.5)
                ax.set_yticklabels([f"Run {r}" for r in runs], fontsize=14, rotation=0)
            
            if row_idx == len(metrics_to_plot) - 1:
                ax.set_xticks(np.arange(len(existing_bands)) + 0.5)
                ax.set_xticklabels([b.title() for b in existing_bands], fontsize=16, rotation=45)
            else:
                ax.set_xticks([])

    # Add Shared Colorbar at the top
    # Adjust subplots to make room at the top (increase top margin)
    plt.subplots_adjust(top=0.88, hspace=0.1, wspace=0.1)
    
    # Create axes for colorbar: [left, bottom, width, height] in figure coordinates
    # Moved higher to 0.94 to avoid overlap with titles
    cbar_ax = fig.add_axes([0.3, 0.94, 0.4, 0.015]) 
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label("Spearman's r", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    plt.suptitle("Correlation Heatmap (Categorized)", fontsize=24, y=0.99)
    plt.savefig(os.path.join(heatmap_dir, "heatmap_consolidated_category_metrics.png"), bbox_inches='tight', dpi=300)
    plt.close()
    print("Consolidated CATEGORY heatmap generated.")

def main():
    parser = argparse.ArgumentParser(description="Generate correlation plots and stats.")
    parser.add_argument('--method', required=True, help="Pipeline method name (e.g., epoched_rest)")
    args = parser.parse_args()
    
    results_dir = f"results/{args.method}"
    plots_dir = f"plots/{args.method}/correlations" # Separate subdir for organization
    input_file = os.path.join(results_dir, "complete_dataset_with_behavioral_and_fits.csv")
    stats_file = os.path.join(results_dir, "correlation_stats.csv")
    
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} not found.")
        return 
    
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    print("Calculating correlations and generating scatter plots...")
    df_results = calculate_correlations_and_plot(df, plots_dir)
    
    print(f"Saving statistics to {stats_file}...")
    df_results.to_csv(stats_file, index=False)
    
    print("Generating summary bar plots...")
    plot_summary_bars(df_results, plots_dir)
    plot_consolidated_summary(df_results, plots_dir)
    plot_consolidated_category_summary(df_results, plots_dir)
    
    print("Generating heatmaps...")
    plot_correlation_heatmap_all(df_results, plots_dir)
    plot_correlation_heatmap_category(df_results, plots_dir)
    
    print("Done.")

if __name__ == "__main__":
    main()
