import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
from scipy import stats
from statsmodels.stats.multitest import multipletests

# Set style to match previous plots
plt.style.use('seaborn-v0_8-whitegrid')

def load_behavioral_data(filepath):
    """
    Load and clean behavioral data from Excel.
    Returns TWO DataFrames:
    1. df_perf: Subject, Run, Y_Reported_Performance
    2. df_ease: Subject, Run, Ease_of_Imagination
    """
    print(f"Loading behavioral data from {filepath}...")
    try:
        df = pd.read_excel(filepath, header=None, sheet_name='Sheet1')
        
        # Find header row (contains 's1')
        header_row_idx = df[df.eq('s1').any(axis=1)].index[0]
        headers = df.iloc[header_row_idx]
        
        # Find rows with 'BCI performance' (Exact same logic as generate_complete_dataset.py)
        # Matches "BCI perfroma?nce|BCI performance", "BCI performance (accuracy)..."
        perf_rows = df[df[1].str.contains("BCI perfroma?nce|BCI performance", na=False, case=False, regex=True)]
        
        # Legacy/Correct logic: indices 1 to 6 (Run 1-5, skipping baseline at idx 0)
        # Verify row indices first
        if len(perf_rows) >= 6:
            # PERFORMANCE ROWS
            perf_data_rows = perf_rows.iloc[1:6]
            
            # EASE ROWS: Exactly 2 rows before each performance row
            # User confirmed: "the row indices are exactly 2 before bci performance"
            ease_indices = perf_data_rows.index - 2
            ease_data_rows = df.loc[ease_indices]
            
        else:
             print(f"Warning: Found fewer than 6 performance rows ({len(perf_rows)}). Check file format.")
             return None, None

        # Extract subject columns
        start_col = headers[headers == 's1'].index[0]
        subject_headers = headers[start_col:].tolist()
        
        # Helper to clean and melt
        def extract_and_melt(data_rows, value_name):
            data = data_rows.iloc[:, start_col:].copy()
            data.columns = subject_headers
            data['Run'] = range(1, 6)
            melted = data.melt(id_vars='Run', var_name='Subject', value_name=value_name)
            
            # Normalize Subject names: s1 -> S01
            melted['Subject'] = melted['Subject'].astype(str).str.replace('s', '', case=False).str.zfill(2)
            melted['Subject'] = 'S' + melted['Subject']
            
            # Exclude Blacklist
            BLACKLIST = ['S17', 'S34'] 
            melted = melted[~melted['Subject'].isin(BLACKLIST)]
            
            # Convert to numeric
            melted[value_name] = pd.to_numeric(melted[value_name], errors='coerce')
            return melted.dropna()

        df_perf = extract_and_melt(perf_data_rows, 'Y_Reported_Performance')
        df_ease = extract_and_melt(ease_data_rows, 'Ease_of_Imagination')
        
        return df_perf, df_ease
        
    except Exception as e:
        print(f"Error loading behavioral data: {e}")
        return None, None

def calculate_categories(df_perf):
    """
    Calculate Slope and Category for each subject based on PERFORMANCE.
    """
    results = []
    for subject, group in df_perf.groupby('Subject'):
        if len(group) < 2: continue
        slope, intercept = np.polyfit(group['Run'], group['Y_Reported_Performance'], 1)
        
        epsilon = 1e-9
        if slope > (1.0 + epsilon):
            cat = 'Improved'
        elif slope < (-1.0 - epsilon):
            cat = 'Worsened'
        else:
            cat = 'Unchanged'
        results.append({'Subject': subject, 'Category': cat})
        
    return pd.DataFrame(results)

def plot_ease_trends(df_merged, output_path):
    """
    Plots the average 'Ease of Imagination' score by category across runs.
    """
    print("Generating Ease of Imagination trend plot...")
    
    plt.figure(figsize=(10, 6))
    
    palette = {
        'Improved': 'green',
        'Unchanged': 'red',
        'Worsened': '#1f77b4'
    }
    
    sns.lineplot(
        data=df_merged,
        x='Run',
        y='Ease_of_Imagination',
        hue='Category',
        style='Category',
        hue_order=['Worsened', 'Unchanged', 'Improved'],
        markers=True,
        dashes=False,
        palette=palette,
        linewidth=2.5,
        estimator=np.median,
        errorbar=None,
        legend=False 
    )
    
    plt.title("Median Ease of Motor Imagery Trend", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Experiment Run", fontsize=14)
    plt.ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
    plt.xticks(ticks=[1,2,3,4,5], labels=[f"Run {i}" for i in range(1,6)], fontsize=20)
    plt.yticks(ticks=[1, 2, 3, 4, 5], fontsize=20)
    plt.ylim(0.5, 5.5)
    # plt.gca().invert_yaxis() # REMOVED: User wants 1 at bottom, 5 at top
    plt.grid(True, linestyle='--', alpha=0.5)
    
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Ease plot saved to {output_path}")

def plot_performance_trends(df_merged, output_path):
    """
    Plots the average Reported BCI Performance trend.
    """
    print("Generating Performance trend plot...")
    plt.figure(figsize=(10, 6))
    palette = {'Improved': 'green', 'Unchanged': 'red', 'Worsened': '#1f77b4'}
    
    sns.lineplot(
        data=df_merged,
        x='Run',
        y='Y_Reported_Performance',
        hue='Category',
        style='Category',
        hue_order=['Worsened', 'Unchanged', 'Improved'],
        markers={'Worsened': 'o', 'Unchanged': 's', 'Improved': 'X'},
        ms=10,
        dashes=False,
        palette=palette,
        linewidth=2.5,
        errorbar=('ci', 95),
        legend=True
    )
    
    plt.title("Average Reported BCI Performance Trend", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Experiment Run", fontsize=14)
    plt.ylabel("Reported Performance (%)", fontsize=14)
    plt.xticks(ticks=[1,2,3,4,5], labels=[f"Run {i}" for i in range(1,6)], fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Performance plot saved to {output_path}")

def plot_ease_trends_iqr(df_merged, output_path):
    """
    Plots the median 'Ease of Imagination' score with IQR shaded band by category across runs.
    """
    print("Generating Ease of Imagination IQR trend plot...")
    plt.figure(figsize=(10, 6))
    palette = {'Improved': 'green', 'Unchanged': 'red', 'Worsened': '#1f77b4'}
    
    sns.lineplot(
        data=df_merged,
        x='Run',
        y='Ease_of_Imagination',
        hue='Category',
        style='Category',
        hue_order=['Worsened', 'Unchanged', 'Improved'],
        markers={'Worsened': 'o', 'Unchanged': 's', 'Improved': 'X'},
        ms=10,
        dashes=False,
        palette=palette,
        linewidth=2.5,
        estimator=np.median,
        errorbar=('pi', 50),
        legend=True
    )
    
    plt.title("Median Ease of Motor Imagery Trend (with IQR)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Experiment Run", fontsize=14)
    plt.ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
    plt.xticks(ticks=[1,2,3,4,5], labels=[f"Run {i}" for i in range(1,6)], fontsize=20)
    plt.yticks(ticks=[1, 2, 3, 4, 5], fontsize=20)
    plt.ylim(0.5, 5.5)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Ease IQR plot saved to {output_path}")

def plot_ease_trends_iqr_individual(df_merged, output_dir):
    """
    Plots the median 'Ease of Imagination' score with IQR shaded band for each category separately.
    """
    palette = {'Improved': 'green', 'Unchanged': 'red', 'Worsened': '#1f77b4'}
    for cat in ['Improved', 'Unchanged', 'Worsened']:
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        output_path = os.path.join(output_dir, f"questionnaire_ease_trend_iqr_{cat.replace(' ', '_')}.png")
        print(f"Generating standalone Ease IQR plot for {cat}...")
        
        plt.figure(figsize=(10, 6))
        sns.lineplot(
            data=df_cat,
            x='Run',
            y='Ease_of_Imagination',
            color=palette[cat],
            marker='o',
            linewidth=2.5,
            estimator=np.median,
            errorbar=('pi', 50),
            legend=False
        )
        
        plt.title(f"Median Ease of Motor Imagery Trend (with IQR) - {cat}", fontsize=16, fontweight='bold', pad=15)
        plt.xlabel("Experiment Run", fontsize=14)
        plt.ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
        plt.xticks(ticks=[1,2,3,4,5], labels=[f"Run {i}" for i in range(1,6)], fontsize=20)
        plt.yticks(ticks=[1, 2, 3, 4, 5], fontsize=20)
        plt.ylim(0.5, 5.5)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"Saved standalone cohort plot to {output_path}")

def plot_ease_spaghetti(df_merged, output_path, output_dir):
    """
    Plots individual subject trajectories (faint spaghetti lines) with the thick group median line overlaid,
    using a side-by-side 1x3 subplot layout, plus individual standalone figures per cohort.
    """
    print("Generating Ease of Imagination spaghetti plots...")
    categories = ['Improved', 'Unchanged', 'Worsened']
    palette = {'Improved': 'green', 'Unchanged': 'red', 'Worsened': '#1f77b4'}
    
    # 1. Composite 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for idx, cat in enumerate(categories):
        ax = axes[idx]
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        # Plot individual subjects
        for subject, group in df_cat.groupby('Subject'):
            ax.plot(group['Run'], group['Ease_of_Imagination'], color='gray', alpha=0.15, linewidth=1.0)
            ax.scatter(group['Run'], group['Ease_of_Imagination'], color='gray', alpha=0.15, s=25, zorder=2)
            
        # Group median
        medians = df_cat.groupby('Run')['Ease_of_Imagination'].median().reset_index()
        ax.plot(medians['Run'], medians['Ease_of_Imagination'], color=palette[cat], linewidth=4.0, marker='o', markersize=10, zorder=5)
        
        ax.set_title(f"{cat} (N={df_cat['Subject'].nunique()})", fontsize=18, fontweight='bold', pad=12)
        ax.set_xlabel("Experiment Run", fontsize=16)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14)
        ax.tick_params(axis='y', labelsize=16)
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(True, linestyle='--', alpha=0.5)
        
    axes[0].set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=16)
    plt.suptitle("Individual Subject Trajectories & Cohort Median Ease Trend", fontsize=22, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Composite spaghetti plot saved to {output_path}")
    
    # 2. Standalone individual figures
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        indiv_path = os.path.join(output_dir, f"questionnaire_ease_spaghetti_{cat.replace(' ', '_')}.png")
        plt.figure(figsize=(10, 6))
        for subject, group in df_cat.groupby('Subject'):
            plt.plot(group['Run'], group['Ease_of_Imagination'], color='gray', alpha=0.15, linewidth=1.0)
            plt.scatter(group['Run'], group['Ease_of_Imagination'], color='gray', alpha=0.15, s=25, zorder=2)
            
        medians = df_cat.groupby('Run')['Ease_of_Imagination'].median().reset_index()
        plt.plot(medians['Run'], medians['Ease_of_Imagination'], color=palette[cat], linewidth=4.0, marker='o', markersize=10, zorder=5)
        
        plt.title(f"Subject Trajectories & Median Ease Trend - {cat}", fontsize=16, fontweight='bold', pad=15)
        plt.xlabel("Experiment Run", fontsize=14)
        plt.ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
        plt.xticks(ticks=range(1, 6), labels=[f"Run {i}" for i in range(1, 6)], fontsize=20)
        plt.yticks(ticks=[1, 2, 3, 4, 5], fontsize=20)
        plt.ylim(0.5, 5.5)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(indiv_path, dpi=300)
        plt.close()

def plot_ease_heatmap(df_merged, output_path, output_dir):
    """
    Plots a heatmap of response distributions (percentage of subjects per run giving each Likert score 1-5),
    using a side-by-side 1x3 composite layout, plus individual standalone heatmaps per cohort.
    """
    print("Generating Ease of Imagination response distribution heatmaps...")
    categories = ['Improved', 'Unchanged', 'Worsened']
    cmaps = {'Improved': 'Greens', 'Unchanged': 'Reds', 'Worsened': 'Blues'}
    
    # 1. Composite 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)
    for idx, cat in enumerate(categories):
        ax = axes[idx]
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        dist_matrix = pd.DataFrame(0.0, index=[5, 4, 3, 2, 1], columns=[1, 2, 3, 4, 5])
        
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            for score in range(1, 6):
                if score in counts:
                    dist_matrix.loc[score, run] = (counts[score] / n_subjects) * 100.0
                    
        sns.heatmap(
            dist_matrix,
            ax=ax,
            cmap=cmaps[cat],
            annot=True,
            fmt=".0f",
            annot_kws={"size": 16, "weight": "bold"},
            cbar=True,
            cbar_kws={"label": "Subjects (%)" if idx == 2 else ""},
            vmin=0,
            vmax=100,
            linewidths=1.0,
            linecolor='white'
        )
        
        ax.set_title(f"{cat} (N={n_subjects})", fontsize=18, fontweight='bold', pad=12)
        ax.set_xlabel("Experiment Run", fontsize=16)
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14, rotation=0)
        ax.tick_params(axis='y', labelsize=16, rotation=0)
        
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=14)
        if idx == 2:
            cbar.set_label("Subjects (%)", size=16, weight="bold")
            
    axes[0].set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=16)
    plt.suptitle("Response Distribution Heatmap (% of Cohort per Run)", fontsize=22, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Composite heatmap plot saved to {output_path}")
    
    # 2. Standalone individual heatmaps
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        dist_matrix = pd.DataFrame(0.0, index=[5, 4, 3, 2, 1], columns=[1, 2, 3, 4, 5])
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            for score in range(1, 6):
                if score in counts:
                    dist_matrix.loc[score, run] = (counts[score] / n_subjects) * 100.0
                    
        indiv_path = os.path.join(output_dir, f"questionnaire_ease_heatmap_{cat.replace(' ', '_')}.png")
        plt.figure(figsize=(8, 6))
        ax = plt.gca()
        sns.heatmap(
            dist_matrix,
            ax=ax,
            cmap=cmaps[cat],
            annot=True,
            fmt=".0f",
            annot_kws={"size": 16, "weight": "bold"},
            cbar=True,
            cbar_kws={"label": "Subjects (%)"},
            vmin=0,
            vmax=100,
            linewidths=1.0,
            linecolor='white'
        )
        ax.set_title(f"Response Distribution Heatmap - {cat}", fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("Experiment Run", fontsize=14)
        ax.set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14, rotation=0)
        ax.tick_params(axis='y', labelsize=14, rotation=0)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label("Subjects (%)", size=14, weight="bold")
        plt.tight_layout()
        plt.savefig(indiv_path, dpi=300)
        plt.close()

def plot_ease_bubble(df_merged, output_path, output_dir):
    """
    Plots a proportional bubble plot where the bubble area is proportional to the percentage of subjects per run.
    """
    print("Generating Proportional Bubble plots...")
    categories = ['Improved', 'Unchanged', 'Worsened']
    palette = {'Improved': 'green', 'Unchanged': 'red', 'Worsened': '#1f77b4'}
    
    # 1. Composite 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for idx, cat in enumerate(categories):
        ax = axes[idx]
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            for score in range(1, 6):
                if score in counts:
                    pct = (counts[score] / n_subjects) * 100.0
                    ax.scatter(run, score, s=pct * 25.0, color=palette[cat], alpha=0.6, edgecolors='white', linewidth=1.5)
                    if pct >= 5.0:
                        ax.text(run, score, f"{pct:.0f}%", ha='center', va='center', fontsize=10, fontweight='bold', color='black' if pct < 40 else 'white')
                        
        ax.set_title(f"{cat} (N={n_subjects})", fontsize=18, fontweight='bold', pad=12)
        ax.set_xlabel("Experiment Run", fontsize=16)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14)
        ax.tick_params(axis='y', labelsize=16)
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(True, linestyle='--', alpha=0.5)
        
    axes[0].set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=16)
    plt.suptitle("Proportional Response Density (Bubble Area $\propto$ % of Subjects)", fontsize=22, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Composite bubble plot saved to {output_path}")
    
    # 2. Standalone individual bubble plots
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        indiv_path = os.path.join(output_dir, f"questionnaire_ease_bubble_{cat.replace(' ', '_')}.png")
        plt.figure(figsize=(10, 6))
        ax = plt.gca()
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            for score in range(1, 6):
                if score in counts:
                    pct = (counts[score] / n_subjects) * 100.0
                    ax.scatter(run, score, s=pct * 30.0, color=palette[cat], alpha=0.6, edgecolors='white', linewidth=1.5)
                    if pct >= 5.0:
                        ax.text(run, score, f"{pct:.0f}%", ha='center', va='center', fontsize=11, fontweight='bold', color='black' if pct < 40 else 'white')
                        
        ax.set_title(f"Proportional Response Density - {cat}", fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("Experiment Run", fontsize=14)
        ax.set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14)
        ax.tick_params(axis='y', labelsize=14)
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(indiv_path, dpi=300)
        plt.close()

def plot_ease_diverging_bars(df_merged, output_path, output_dir):
    """
    Plots a publication-quality Diverging Stacked Bar Chart centered on the neutral baseline (Score 3),
    stacked vertically across cohorts.
    """
    print("Generating Diverging Stacked Bar charts...")
    categories = ['Improved', 'Unchanged', 'Worsened']
    score_colors = {
        1: '#1a9641', # Very Easy
        2: '#a6d96a', # Easy
        3: '#aaaaaa', # Neutral (darker gray for visible contrast)
        4: '#fdae61', # Difficult
        5: '#d7191c'  # Very Difficult
    }
    score_labels = {
        1: '1 — Very Easy',
        2: '2 — Easy',
        3: '3 — Neutral',
        4: '4 — Difficult',
        5: '5 — Very Difficult'
    }
    
    # Calculate DI for plots
    di_trends = {}
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        group_dis = []
        for run in range(1, 6):
            run_data = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            n_45 = len(run_data[run_data.isin([4, 5])])
            n_12 = len(run_data[run_data.isin([1, 2])])
            n_run = len(run_data)
            di = (n_45 - n_12) / n_run if n_run > 0 else 0
            group_dis.append(di)
        di_trends[cat] = group_dis

    # 1. Composite figure with GridSpec (Half-Half Space)
    fig = plt.figure(figsize=(14, 6.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1], hspace=0.38, wspace=0.25, top=0.76)
    
    axes_bar = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    ax_di = fig.add_subplot(gs[:, 1])
    
    # Aesthetic mapping for DI plot (matches reference plot style)
    cat_mapping = {
        'Improved': {'color': 'green', 'marker': 'X'},
        'Unchanged': {'color': 'red', 'marker': 's'},
        'Worsened': {'color': '#1f77b4', 'marker': 'o'}
    }
    
    for idx, cat in enumerate(categories):
        ax = axes_bar[idx]
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        
        for run in range(1, 6):
            run_data = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_data.value_counts()
            pcts = {s: (counts.get(s, 0) / n_subjects) * 100.0 for s in range(1, 6)}
            
            left_start = -pcts[3] / 2.0
            ax.barh(run, pcts[3], left=left_start, color=score_colors[3], height=0.5, edgecolor='white', linewidth=0.5)
            ax.barh(run, pcts[2], left=left_start - pcts[2], color=score_colors[2], height=0.5, edgecolor='white', linewidth=0.5)
            ax.barh(run, pcts[1], left=left_start - pcts[2] - pcts[1], color=score_colors[1], height=0.5, edgecolor='white', linewidth=0.5)
            
            right_start = pcts[3] / 2.0
            ax.barh(run, pcts[4], left=right_start, color=score_colors[4], height=0.5, edgecolor='white', linewidth=0.5)
            ax.barh(run, pcts[5], left=right_start + pcts[4], color=score_colors[5], height=0.5, edgecolor='white', linewidth=0.5)
            
        ax.set_title(f"{cat} (N={n_subjects})", fontsize=22, fontweight='bold', pad=4)
        ax.set_xlim(-100, 100)
        xticks = [-100, -50, 0, 50, 100]
        ax.set_xticks(xticks)
        if idx == 2:
            ax.set_xticklabels([f"{abs(x)}%" for x in xticks], fontsize=18)
        else:
            ax.set_xticklabels([])
        ax.axvline(0, color='black', linewidth=1.0, linestyle='--')
        ax.grid(True, axis='x', linestyle='--', alpha=0.5)
        
        ax.set_yticks(range(1, 6))
        ax.set_yticklabels([f"Run {i}" for i in range(1, 6)], fontsize=18)
        ax.invert_yaxis()
        
    axes_bar[2].set_xlabel("Subjects (%)", fontsize=20, labelpad=32)
    
    # DI Line Plot
    for cat in categories:
        ax_di.plot(range(1, 6), di_trends[cat], color=cat_mapping[cat]['color'], 
                   marker=cat_mapping[cat]['marker'], linewidth=3, markersize=10, 
                   label=cat, clip_on=False)
        # Fit slope for DI
        m_di, _ = np.polyfit(range(1, 6), di_trends[cat], 1)
        # Annotation for DI slope
        ax_di.text(5.1, di_trends[cat][-1], f"$m_{{DI}}$={m_di:.2f}", 
                   color=cat_mapping[cat]['color'], va='center', fontsize=16, fontweight='bold')

    ax_di.set_title("Difficulty Index ($DI$) Trend", fontsize=24, fontweight='bold', pad=15)
    ax_di.set_xlabel("Experiment Run", fontsize=20)
    ax_di.set_ylabel("Normalized Difficulty Index", fontsize=20)
    ax_di.set_xticks(range(1, 6))
    ax_di.tick_params(axis='both', which='major', labelsize=18)
    ax_di.set_xlim(0.8, 5.6)
    ax_di.set_ylim(-1.1, 1.1)
    ax_di.axhline(0, color='black', linewidth=1.5, linestyle='--')
    ax_di.grid(True, linestyle='--', alpha=0.7)
    
    
    
    # Directional annotations for bars close to xticks with a small gap
    axes_bar[2].text(0.25, -0.25, "Easier Imagery", transform=axes_bar[2].transAxes, ha='center', va='top', fontsize=17, fontstyle='italic', fontweight='bold', color='#1a9641')
    axes_bar[2].text(0.75, -0.25, "More Difficult Imagery", transform=axes_bar[2].transAxes, ha='center', va='top', fontsize=17, fontstyle='italic', fontweight='bold', color='#d7191c')
    
    # Score Legend (Formatted into 2 lines, increased font size, placed above the left column)
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=score_colors[s], label=score_labels[s], edgecolor='white') for s in [1, 2, 3, 4, 5]]
    leg = axes_bar[0].legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, 1.12), ncol=3, fontsize=19, frameon=False, title="MI Ease Score", columnspacing=0.3, handletextpad=0.1, labelspacing=0.1, handlelength=0.7, handleheight=0.7)
    plt.setp(leg.get_title(), fontsize=20, fontweight='bold')
    
    plt.suptitle("Longitudinal Distribution and Difficulty Adaptation Index", fontsize=28, fontweight='bold', y=1.08)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Composite diverging bars saved to {output_path}")
    
    # 2. Standalone individual diverging bar charts
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        indiv_path = os.path.join(output_dir, f"questionnaire_ease_diverging_{cat.replace(' ', '_')}.png")
        fig, ax = plt.subplots(figsize=(10, 5))
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            pcts = {s: (counts.get(s, 0) / n_subjects) * 100.0 for s in range(1, 6)}
            
            left_start = -pcts[3] / 2.0
            ax.barh(run, pcts[3], left=left_start, color=score_colors[3], height=0.45, edgecolor='white', linewidth=0.5)
            ax.barh(run, pcts[2], left=left_start - pcts[2], color=score_colors[2], height=0.45, edgecolor='white', linewidth=0.5)
            ax.barh(run, pcts[1], left=left_start - pcts[2] - pcts[1], color=score_colors[1], height=0.45, edgecolor='white', linewidth=0.5)
            
            right_start = pcts[3] / 2.0
            ax.barh(run, pcts[4], left=right_start, color=score_colors[4], height=0.45, edgecolor='white', linewidth=0.5)
            ax.barh(run, pcts[5], left=right_start + pcts[4], color=score_colors[5], height=0.45, edgecolor='white', linewidth=0.5)
            
        ax.set_title(f"Reported Motor Imagery Ease Distribution - {cat}", fontsize=18, fontweight='bold', pad=15)
        ax.set_xlabel("Subjects (%)", fontsize=16)
        ax.set_xlim(-100, 100)
        xticks = [-100, -50, 0, 50, 100]
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{abs(x)}%" for x in xticks], fontsize=16)
        ax.axvline(0, color='black', linewidth=1.0, linestyle='--')
        ax.set_yticks(range(1, 6))
        ax.set_yticklabels([f"Run {i}" for i in range(1, 6)], fontsize=16)
        ax.invert_yaxis()
        ax.grid(True, axis='x', linestyle='--', alpha=0.5)
        
        # Add subtle directional annotations under the bottom x-axis
        ax.text(0.25, -0.28, "Easier Imagery", transform=ax.transAxes, ha='center', va='top', fontsize=13, fontstyle='italic', fontweight='bold', color='#1a9641')
        ax.text(0.75, -0.28, "More Difficult Imagery", transform=ax.transAxes, ha='center', va='top', fontsize=13, fontstyle='italic', fontweight='bold', color='#d7191c')
        
        leg = ax.legend(handles=legend_patches, loc='upper center', bbox_to_anchor=(0.5, -0.38), 
                        ncol=3, fontsize=15, frameon=False, title="MI Ease Score")
        plt.setp(leg.get_title(), fontsize=17, fontweight='bold')
        plt.tight_layout()
        plt.savefig(indiv_path, dpi=300, bbox_inches='tight')
        plt.close()

def plot_ease_alluvial(df_merged, output_path, output_dir):
    """
    Plots an Alluvial / Stream Transition flow diagram showing smooth individual transition pathways.
    """
    print("Generating Alluvial stream flow diagrams...")
    categories = ['Improved', 'Unchanged', 'Worsened']
    palette = {'Improved': 'green', 'Unchanged': 'red', 'Worsened': '#1f77b4'}
    
    def get_sigmoid_curve(x1, y1, x2, y2, n_points=50):
        x = np.linspace(x1, x2, n_points)
        t = (x - x1) / (x2 - x1)
        y = y1 + (y2 - y1) * (3 * t**2 - 2 * t**3)
        return x, y

    # 1. Composite 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for idx, cat in enumerate(categories):
        ax = axes[idx]
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        
        for subject, group in df_cat.groupby('Subject'):
            group = group.sort_values('Run')
            runs = group['Run'].values
            scores = group['Ease_of_Imagination'].values
            
            sub_hash = sum(ord(c) for c in str(subject))
            np.random.seed(sub_hash)
            score_jitter = scores + np.random.uniform(-0.15, 0.15, size=len(scores))
            
            for r_i in range(len(runs) - 1):
                x_curve, y_curve = get_sigmoid_curve(runs[r_i], score_jitter[r_i], runs[r_i+1], score_jitter[r_i+1])
                ax.plot(x_curve, y_curve, color=palette[cat], alpha=0.2, linewidth=1.5)
                
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            for score in range(1, 6):
                if score in counts:
                    pct = (counts[score] / n_subjects) * 100.0
                    ax.scatter(run, score, s=pct * 15.0, color=palette[cat], alpha=0.9, edgecolors='white', zorder=5)
                    
        ax.set_title(f"{cat} (N={n_subjects})", fontsize=18, fontweight='bold', pad=12)
        ax.set_xlabel("Experiment Run", fontsize=16)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14)
        ax.tick_params(axis='y', labelsize=16)
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(True, linestyle='--', alpha=0.5)
        
    axes[0].set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=16)
    plt.suptitle("Alluvial Transition Trajectories (Smooth State Migration Streams)", fontsize=22, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Composite alluvial plot saved to {output_path}")
    
    # 2. Standalone individual alluvial charts
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        if df_cat.empty: continue
        
        n_subjects = df_cat['Subject'].nunique()
        indiv_path = os.path.join(output_dir, f"questionnaire_ease_alluvial_{cat.replace(' ', '_')}.png")
        plt.figure(figsize=(10, 6))
        ax = plt.gca()
        
        for subject, group in df_cat.groupby('Subject'):
            group = group.sort_values('Run')
            runs = group['Run'].values
            scores = group['Ease_of_Imagination'].values
            sub_hash = sum(ord(c) for c in str(subject))
            np.random.seed(sub_hash)
            score_jitter = scores + np.random.uniform(-0.15, 0.15, size=len(scores))
            
            for r_i in range(len(runs) - 1):
                x_curve, y_curve = get_sigmoid_curve(runs[r_i], score_jitter[r_i], runs[r_i+1], score_jitter[r_i+1])
                ax.plot(x_curve, y_curve, color=palette[cat], alpha=0.2, linewidth=1.5)
                
        for run in range(1, 6):
            run_scores = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            counts = run_scores.value_counts()
            for score in range(1, 6):
                if score in counts:
                    pct = (counts[score] / n_subjects) * 100.0
                    ax.scatter(run, score, s=pct * 20.0, color=palette[cat], alpha=0.9, edgecolors='white', zorder=5)
                    
        ax.set_title(f"Alluvial Transition Trajectories - {cat}", fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("Experiment Run", fontsize=14)
        ax.set_ylabel("Ease Score (1=Easy, 5=Difficult)", fontsize=14)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=14)
        ax.tick_params(axis='y', labelsize=14)
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(indiv_path, dpi=300)
        plt.close()

def main():
    dataset_dir = "data/dataset"
    behavioral_file = os.path.join(dataset_dir, "Questionnaire_results_of_52_subjects.xlsx")
    
    output_dir = "plots/comparisons/questionnaire"
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(behavioral_file):
        print(f"Error: File {behavioral_file} not found.")
        return
        
    # 1. Load Data
    df_perf, df_ease = load_behavioral_data(behavioral_file)
    if df_perf is None or df_ease is None: return
    
    # 2. Categorize based on PERFORMANCE
    df_cats = calculate_categories(df_perf)
    
    # 3. Merge Category
    df_merged_ease = df_ease.merge(df_cats, on='Subject', how='inner')
    df_merged_perf = df_perf.merge(df_cats, on='Subject', how='inner')
    
    # 4. Generate Plots
    plot_ease_trends(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_trend.png"))
    plot_ease_trends_iqr(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_trend_iqr.png"))
    plot_ease_trends_iqr_individual(df_merged_ease, output_dir)
    
    # New versions
    plot_ease_spaghetti(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_spaghetti_composite.png"), output_dir)
    plot_ease_heatmap(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_heatmap_composite.png"), output_dir)
    
    # Advanced versions
    plot_ease_bubble(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_bubble_composite.png"), output_dir)
    plot_ease_diverging_bars(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_diverging_composite.png"), output_dir)
    plot_ease_alluvial(df_merged_ease, os.path.join(output_dir, "questionnaire_ease_alluvial_composite.png"), output_dir)
    
    plot_performance_trends(df_merged_perf, os.path.join(output_dir, "questionnaire_performance_trend_verification.png"))

if __name__ == "__main__":
    main()
