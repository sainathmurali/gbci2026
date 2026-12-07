
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, zscore
from matplotlib.lines import Line2D
import os

# Configuration
RESULTS_DIR = 'results'
OUTPUT_DIR = 'plots/comparisons'
os.makedirs(OUTPUT_DIR, exist_ok=True)

METHODS = {
    'Full_Rest': 'full_rest',
    'Epoched_Rest': 'epoched_rest',
    'Trialwise_Rest': 'trialwise_rest'
}

BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband']
METRICS_INFO = {
    'left-right': {'label': 'Distinctiveness (Left-Right)', 'color': '#7f7f7f', 'marker': '-o'},
    'left-rest': {'label': 'Distinctiveness (Left-Rest)', 'color': '#bcbd22', 'marker': '-s'},
    'right-rest': {'label': 'Distinctiveness (Right-Rest)', 'color': '#17becf', 'marker': '-^'},
    'stability_left': {'label': 'Stability (Left)', 'color': '#ff9896', 'marker': '-d'},
    'stability_right': {'label': 'Stability (Right)', 'color': '#e377c2', 'marker': '-p'}
}

def load_method_dataset(method_key):
    path = os.path.join(RESULTS_DIR, METHODS[method_key], 'complete_dataset_with_behavioral_and_fits.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    print(f"Warning: Dataset for {method_key} not found at {path}")
    return None

def load_method_stats(method_key):
    path = os.path.join(RESULTS_DIR, METHODS[method_key], 'correlation_stats.csv')
    if os.path.exists(path):
        df = pd.read_csv(path)
        df['Method'] = method_key.replace('_', ' ') # Format for plot
        return df
    print(f"Warning: Stats for {method_key} not found at {path}")
    return None

# --- 1. Generate Compare 3 Methods Bar Charts ---
def generate_compare_3_methods():
    print("Generating 'compare_3_methods' plots...")
    dfs = []
    for m in METHODS:
        df = load_method_stats(m)
        if df is not None:
             # Filter for 'All Subjects' analysis
             df = df[df['analysis_type'] == 'All Subjects']
             dfs.append(df)
    
    if not dfs: return

    df_all = pd.concat(dfs, ignore_index=True)
    
    metrics_of_interest = ['left-rest', 'right-rest']
    
    for metric in metrics_of_interest:
        df_plot = df_all[df_all['metric'] == metric]
        if df_plot.empty: continue
        
        plt.figure(figsize=(14, 6))
        sns.barplot(data=df_plot, x='band', y='r_value', hue='Method', order=BANDS, errorbar='sd', palette='Set2')
        plt.title(f"Correlation with Performance: {metric} (Mean ± SD across runs)", fontsize=16)
        plt.axhline(0, color='k', linewidth=0.5)
        plt.ylim(-0.2, 0.8)
        plt.xlabel("Frequency Band")
        plt.ylabel("Spearman R")
        
        filename = f"compare_3_methods_{metric}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, filename), bbox_inches='tight')
        plt.close()
        print(f"Saved {filename}")

# --- 2. Generate Epoched vs Full Comparison Scatters ---
def generate_epoched_comparisons():
    print("Generating 'compare_epoched' plots...")
    df_full = load_method_dataset('Full_Rest')
    df_epoch = load_method_dataset('Epoched_Rest')
    
    if df_full is None or df_epoch is None: return
    
    # Filter for left-rest
    metric = 'left-rest'
    df_full = df_full[df_full['metric'] == metric].rename(columns={'Metric_Value': 'Full_Rest'})
    df_epoch = df_epoch[df_epoch['metric'] == metric].rename(columns={'Metric_Value': 'Epoched_Rest'})
    
    # Merge
    merged = pd.merge(df_full, df_epoch, on=['Subject', 'Run', 'band'], how='inner')
    
    for band in ['beta', 'delta', 'gamma']: # Bands mentioned in walkthrough
        subset = merged[merged['band'] == band]
        if subset.empty: continue
        
        corr, _ = spearmanr(subset['Full_Rest'], subset['Epoched_Rest'])
        
        plt.figure(figsize=(6, 6))
        sns.scatterplot(data=subset, x='Full_Rest', y='Epoched_Rest', alpha=0.6)
        
        # Add diagonal line
        lims = [
            np.min([plt.xlim(), plt.ylim()]),  # min of both axes
            np.max([plt.xlim(), plt.ylim()]),  # max of both axes
        ]
        plt.plot(lims, lims, 'k-', alpha=0.75, zorder=0)
        
        plt.title(f"{band.capitalize()} Band Comparison\nEpoched vs Full Rest (R={corr:.3f})")
        plt.xlabel("Full Rest (Global Covariance)")
        plt.ylabel("Epoched Rest (Mean of Epochs)")
        
        filename = f"compare_epoched_{band}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, filename), bbox_inches='tight')
        plt.close()
        print(f"Saved {filename}")

# --- 3. Generate Metric Trends Across Runs (Absolute, MinMax, ZScore) ---
def generate_metric_trends():
    print("Generating 'plot_Method_Band_Category' plots (Absolute, MinMax, ZScore)...")
    
    categories = ['Improved', 'No Improvement', 'Worsened']
    RUNS = range(1, 6)
    
    metrics_groups = {
        'top': ['left-rest', 'right-rest'],
        'middle': ['left-right'],
        'bottom': ['stability_left', 'stability_right']
    }
    
    # Plot modes
    MODES = ['absolute', 'minmax', 'zscore']

    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('seaborn-whitegrid')

    for method_key in METHODS:
        df = load_method_dataset(method_key)
        if df is None: continue
        
        for band in BANDS:
            df_band = df[df['band'] == band]
            if df_band.empty: continue
            
            for cat in categories:
                df_cat = df_band[df_band['Category'] == cat]
                if df_cat.empty: continue
                
                # Compute median for each metric per run
                medians = df_cat.groupby(['Run', 'metric'])['Metric_Value'].median().unstack()
                
                if medians.empty: continue
                
                # Loop through the 3 modes
                for mode in MODES:
                    
                    # Prepare Data based on Mode
                    if mode == 'minmax':
                         # Scale each column 0-1
                         plot_data = medians.copy()
                         for col in plot_data.columns:
                             min_val = plot_data[col].min()
                             max_val = plot_data[col].max()
                             rng = max_val - min_val
                             if rng != 0:
                                 plot_data[col] = (plot_data[col] - min_val) / rng
                             else:
                                 plot_data[col] = plot_data[col] - min_val + 0.5
                         ylabel = 'Normalized Value (0=Min, 1=Max)'
                         ylim = (-0.1, 1.1)

                    elif mode == 'zscore':
                         plot_data = medians.apply(zscore)
                         ylabel = 'Z-Scored Value'
                         ylim = None # Let it auto-scale
                    
                    else: # absolute
                         plot_data = medians.copy()
                         ylabel = 'Absolute Metric Value'
                         ylim = None

                    # Setup Figure
                    fig, (ax_top, ax_middle, ax_bottom) = plt.subplots(
                        3, 1, 
                        sharex=True, 
                        figsize=(10, 12), # Taller for 3 panels transparently
                        gridspec_kw={'height_ratios': [1, 1, 1]}
                    )
                    fig.subplots_adjust(hspace=0.2) # More space
                    
                    # Helper to plot group
                    def plot_group(ax, group_metrics):
                        for m in group_metrics:
                            if m in plot_data.columns:
                                data = plot_data[m]
                                ax.plot(
                                    data.index, 
                                    data, 
                                    METRICS_INFO[m]['marker'], 
                                    color=METRICS_INFO[m]['color'], 
                                    label=METRICS_INFO[m]['label'],
                                    linewidth=2.5,
                                    markersize=8
                                )
                    
                    plot_group(ax_top, metrics_groups['top'])
                    plot_group(ax_middle, metrics_groups['middle'])
                    plot_group(ax_bottom, metrics_groups['bottom'])
                    
                    # Axis Styling
                    for ax in [ax_top, ax_middle, ax_bottom]:
                        if ylim: ax.set_ylim(ylim)
                        ax.tick_params(axis='both', which='major', labelsize=18)
                        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

                    # Spines for separation
                    ax_top.spines['bottom'].set_visible(False)
                    ax_middle.spines['top'].set_visible(False)
                    ax_middle.spines['bottom'].set_visible(False)
                    ax_bottom.spines['top'].set_visible(False)
                    
                    ax_top.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
                    ax_middle.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
                    
                    # Diagonal "Break" Lines
                    d = 0.01
                    kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False)
                    ax_top.plot((-d, +d), (-d, +d), **kwargs)
                    ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)
                    
                    kwargs.update(transform=ax_middle.transAxes)
                    ax_middle.plot((-d, +d), (0, 0), **kwargs)
                    ax_middle.plot((1 - d, 1 + d), (0, 0), **kwargs)
                    ax_middle.plot((-d, +d), (1, 1), **kwargs)
                    ax_middle.plot((1 - d, 1 + d), (1, 1), **kwargs)
                    
                    kwargs.update(transform=ax_bottom.transAxes)
                    ax_bottom.plot((-d, +d), (1, 1), **kwargs)
                    ax_bottom.plot((1 - d, 1 + d), (1, 1), **kwargs)
                    
                    # Labels and Titles
                    fig.suptitle(f'{method_key.replace("_", " ")}: Median Metrics ({band.capitalize()}) - {cat}', fontsize=26, y=0.95)
                    ax_bottom.set_xlabel('Run', fontsize=20)
                    ax_bottom.set_xticks(RUNS)
                    
                    # Unified Figure Y-Label
                    fig.supylabel(ylabel, fontsize=20)
                    
                    # Custom Legend - OUTSIDE, SMALL, 25% width
                    legend_elements = []
                    unique_metrics = set(metrics_groups['top'] + metrics_groups['middle'] + metrics_groups['bottom'])
                    for m in unique_metrics:
                         if m in plot_data.columns:
                             info = METRICS_INFO[m]
                             legend_elements.append(Line2D([0], [0], color=info['color'], marker=info['marker'][-1], label=info['label']))
                    
                    if legend_elements:
                         # Place on top axe, but anchored outside
                         ax_top.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=14, frameon=True)

                    filename = f"plot_{method_key}_{band}_{cat.replace(' ', '_')}_{mode}.png"
                    plt.savefig(os.path.join(OUTPUT_DIR, filename), bbox_inches='tight')
                    plt.close()

    print("Comparison plots (Absolute, MinMax, ZScore) generated.")

# --- 4. Generate Average BCI Performance Trend ---
def generate_performance_trend_plot():
    print("Generating 'average_performance_by_trend' plot...")
    
    # Load one dataset (behavioral data is same in all)
    df = load_method_dataset('Full_Rest')
    if df is None: return

    # We need unique Subject-Run pairs because the dataset has multiple rows per subject-run (for each band/metric)
    # Extract relevant columns
    df_beh = df[['Subject', 'Run', 'Y_Reported_Performance', 'Category']].drop_duplicates()
    
    # Create "Run 1", "Run 2" labels for plotting to match example
    df_beh['Run_Label'] = df_beh['Run'].apply(lambda x: f"Run {x}")
    
    # Plotting
    plt.figure(figsize=(14, 8))
    
    # Style like the user's example
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except:
        plt.style.use('seaborn-whitegrid')

    custom_palette = {
        'Improved': 'green',
        'No Improvement': 'red',
        'Worsened': '#067BA3' # Teal-ish blue
    }
    
    sns.lineplot(
        data=df_beh,
        x='Run', 
        y='Y_Reported_Performance',
        hue='Category',
        hue_order=['Improved', 'No Improvement', 'Worsened'],
        palette=custom_palette,
        linewidth=3,
        marker='o',
        markersize=8,
        errorbar='se' # Standard Error shading
    )
    
    plt.title('Average BCI Performance by Learning Trend', fontsize=26, pad=20)
    plt.xlabel('Experiment Run', fontsize=20)
    plt.ylabel('BCI Performance (%)', fontsize=20)
    
    # Set x-ticks to be "Run 1", "Run 2"...
    plt.xticks(ticks=range(1, 6), labels=[f"Run {i}" for i in range(1, 6)], fontsize=16)
    plt.yticks(fontsize=16)
    
    plt.legend(title='Performance Trend', fontsize=16, title_fontsize=18, loc='upper right')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    
    filename = "average_performance_by_trend.png"
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()
    print(f"Saved {filename}")

# --- 5. Generate Z-Scored Metrics Plot ---
def generate_zscore_plots():
    print("Generating 'zscore_metrics' plots...")
    categories = ['Improved', 'No Improvement', 'Worsened']
    
    # Load dataset (using Full_Rest as representative, or maybe we should do for all?)
    # User asked for "like this for the revamp code". Let's do for Full_Rest first as it's the primary one.
    method_key = 'Full_Rest'
    df = load_method_dataset(method_key)
    if df is None: return

    for band in BANDS:
        df_band = df[df['band'] == band]
        if df_band.empty: continue
        
        for cat in categories:
            df_cat = df_band[df_band['Category'] == cat]
            if df_cat.empty: continue
            
            # Calculate Median per Run per Metric
            # Index=Run, Columns=Metric
            medians = df_cat.groupby(['Run', 'metric'])['Metric_Value'].median().unstack()
            
            if medians.empty: continue

            # Z-Score across runs (columns=metrics)
            # We want to see how each metric evolves relative to its own mean/std over the 5 runs
            zscored_data = medians.apply(zscore)
            
            # Plotting
            plt.figure(figsize=(12, 7))
            
            for metric, info in METRICS_INFO.items():
                if metric in zscored_data.columns:
                    plt.plot(
                        zscored_data.index, 
                        zscored_data[metric], 
                        marker=info['marker'][-1], # Check if marker has '-' prefix
                        linestyle='-',
                        color=info['color'],
                        label=info['label']
                    )
            
            plt.title(f'Z-Scored Metrics Across Runs ({band.capitalize()}) - Category: {cat}', fontsize=26, pad=20)
            plt.xlabel('Run', fontsize=20)
            plt.ylabel('Z-Scored Value', fontsize=20)
            plt.axhline(0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            plt.xticks(range(1, 6), fontsize=16)
            plt.yticks(fontsize=16)
            
            # Legacy legend position
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=16)
            plt.tight_layout()
            
            filename = f"zscore_metrics_{band}_{cat.replace(' ', '_')}.png"
            plt.savefig(os.path.join(OUTPUT_DIR, filename))
            plt.close()
            # print(f"Saved {filename}")

    print("Z-score plots generated.")

# --- 6. Generate All Subjects Trend Plots (Absolute, MinMax, ZScore) ---
def generate_all_subjects_trends():
    print("Generating 'all_subjects_trends' plots for all methods...")
    
    for method_key, method_val in METHODS.items():
        df = load_method_dataset(method_key)
        if df is None: continue

        # Output directory
        output_dir = os.path.join('plots', method_val, 'all_subjects_trends')
        os.makedirs(output_dir, exist_ok=True)
    
    RUNS = range(1, 6)
    metrics_groups = {
        'top': ['left-rest', 'right-rest'],
        'middle': ['left-right'],
        'bottom': ['stability_left', 'stability_right']
    }
    MODES = ['absolute', 'minmax', 'zscore']

    for band in BANDS:
        df_band = df[df['band'] == band]
        if df_band.empty: continue
        
        # Calculate Median per Run per Metric (ALL SUBJECTS)
        medians = df_band.groupby(['Run', 'metric'])['Metric_Value'].median().unstack()
        if medians.empty: continue

        for mode in MODES:
            # Prepare Data
            if mode == 'minmax':
                 plot_data = medians.copy()
                 for col in plot_data.columns:
                     min_val = plot_data[col].min()
                     max_val = plot_data[col].max()
                     rng = max_val - min_val
                     if rng != 0:
                         plot_data[col] = (plot_data[col] - min_val) / rng
                     else:
                         plot_data[col] = plot_data[col] - min_val + 0.5
                 ylabel = 'Normalized Value (0=Min, 1=Max)'
                 ylim = (-0.1, 1.1)

            elif mode == 'zscore':
                 plot_data = medians.apply(zscore)
                 ylabel = 'Z-Scored Value'
                 ylim = None
            
            else: # absolute
                 plot_data = medians.copy()
                 ylabel = 'Absolute Metric Value'
                 ylim = None

            # Setup Figure (3 Subplots)
            fig, (ax_top, ax_middle, ax_bottom) = plt.subplots(
                3, 1, 
                sharex=True, 
                figsize=(10, 12), 
                gridspec_kw={'height_ratios': [1, 1, 1]}
            )
            fig.subplots_adjust(hspace=0.2)
            
            # Helper to plot group
            def plot_group(ax, group_metrics):
                for m in group_metrics:
                    if m in plot_data.columns:
                        data = plot_data[m]
                        ax.plot(
                            data.index, 
                            data, 
                            METRICS_INFO[m]['marker'], 
                            color=METRICS_INFO[m]['color'], 
                            label=METRICS_INFO[m]['label'],
                            linewidth=3,
                            markersize=8
                        )
            
            plot_group(ax_top, metrics_groups['top'])
            plot_group(ax_middle, metrics_groups['middle'])
            plot_group(ax_bottom, metrics_groups['bottom'])
            
            # Axis Styling
            for ax in [ax_top, ax_middle, ax_bottom]:
                if ylim: ax.set_ylim(ylim)
                ax.tick_params(axis='both', which='major', labelsize=18)
                ax.grid(True, which='both', linestyle='--', linewidth=0.5)

            # Spines/Breaks
            ax_top.spines['bottom'].set_visible(False)
            ax_middle.spines['top'].set_visible(False)
            ax_middle.spines['bottom'].set_visible(False)
            ax_bottom.spines['top'].set_visible(False)
            
            ax_top.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            ax_middle.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            
            d = 0.01
            kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False)
            ax_top.plot((-d, +d), (-d, +d), **kwargs)
            ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)
            
            kwargs.update(transform=ax_middle.transAxes)
            ax_middle.plot((-d, +d), (0, 0), **kwargs)
            ax_middle.plot((1 - d, 1 + d), (0, 0), **kwargs)
            ax_middle.plot((-d, +d), (1, 1), **kwargs)
            ax_middle.plot((1 - d, 1 + d), (1, 1), **kwargs)
            
            kwargs.update(transform=ax_bottom.transAxes)
            ax_bottom.plot((-d, +d), (1, 1), **kwargs)
            ax_bottom.plot((1 - d, 1 + d), (1, 1), **kwargs)
            
            # Titles/Labels
            fig.suptitle(f'All Subjects: Median Metrics ({band.capitalize()})', fontsize=26, y=0.95)
            ax_bottom.set_xlabel('Run', fontsize=20)
            ax_bottom.set_xticks(RUNS)
            
            fig.supylabel(ylabel, fontsize=20)
            
            # Legend Outside
            legend_elements = []
            unique_metrics = set(metrics_groups['top'] + metrics_groups['middle'] + metrics_groups['bottom'])
            for m in unique_metrics:
                 if m in plot_data.columns:
                     info = METRICS_INFO[m]
                     legend_elements.append(Line2D([0], [0], color=info['color'], marker=info['marker'][-1], label=info['label']))
            
            if legend_elements:
                 ax_top.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=14, frameon=True)
            
            filename = f"all_subjects_{band}_{mode}.png"
            plt.savefig(os.path.join(output_dir, filename), bbox_inches='tight')
            plt.close()
            # print(f"Saved {method_val}/{filename}")

    print(f"All-subjects trend plots generated.")

    print(f"All-subjects trend plots generated in {output_dir}")

if __name__ == "__main__":
    generate_compare_3_methods()
    generate_epoched_comparisons()
    generate_metric_trends()
    generate_performance_trend_plot()
    generate_all_subjects_trends()
