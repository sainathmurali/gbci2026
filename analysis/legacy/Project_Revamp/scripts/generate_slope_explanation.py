import pandas as pd
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import linregress, kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
import re

# Set global plotting aesthetics (moderate baseline)
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 20
})

def parse_args():
    parser = argparse.ArgumentParser(description='Generate slope-based explanation analysis.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    return parser.parse_args()

def add_stat_annotation(ax, p_val, x1, x2, y, h):
    """Adds significance brackets to the plot."""
    if p_val < 0.05:
        stars = "*" if p_val < 0.05 else "**" # Simple star logic
        if p_val < 0.01: stars = "**"
        if p_val < 0.001: stars = "***"
        
        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=2.0, c='black')
        # Centering vertically naturally brings the high-hanging asterisk down closer to the bracket line
        ax.text((x1+x2)*.5, y+h + (h * 0.3), stars, ha='center', va='center', color='black', fontsize=28, fontweight='bold')

def permutation_kruskal(group_data, n_perms=5000):
    """Calculates an empirical p-value for Kruskal-Wallis using label permutation."""
    obs_h, _ = kruskal(*group_data)
    
    # Flatten data and labels for shuffling
    all_values = np.concatenate(group_data)
    group_indices = []
    curr = 0
    for g in group_data:
        group_indices.append(np.arange(curr, curr + len(g)))
        curr += len(g)
        
    perm_hs = []
    for _ in range(n_perms):
        shuffled = np.random.permutation(all_values)
        new_groups = [shuffled[idx] for idx in group_indices]
        h_perm, _ = kruskal(*new_groups)
        perm_hs.append(h_perm)
    
    perm_hs = np.array(perm_hs)
    p_perm = (np.sum(perm_hs >= obs_h) + 1) / (n_perms + 1)
    return obs_h, p_perm

def extract_metric_slopes(original_df):
    """
    Calculates the slope of each (Metric x Band) combination across runs for each subject.
    Standardizes and removes outliers consistent with LME analysis.
    """
    bands = original_df['band'].dropna().unique()
    metrics = original_df['metric'].dropna().unique()
    subjects = original_df['Subject'].unique()
    
    # --- Global Standardization and Outlier Removal ---
    # We must operate on the whole band to get the same Z-scores as LME
    df = original_df.copy()
    scaler = StandardScaler()
    for band in bands:
        mask = df['band'] == band
        if not df[df['band'] == band].empty:
            df.loc[mask, 'Metric_Value'] = scaler.fit_transform(df.loc[mask, ['Metric_Value']])
    
    # Outlier removal (consistent with LME script)
    initial_len = len(df)
    df = df[df['Metric_Value'].abs() <= 2.0]
    print(f"Removed {initial_len - len(df)} rows as outliers (z > 2.0).")
    # ---------------------------------------------------
    
    slope_data = []
    
    print(f"Extracting slopes for {len(subjects)} subjects across {len(metrics)} metrics and {len(bands)} bands...")
    
    for sub in subjects:
        sub_df = df[df['Subject'] == sub]
        if sub_df.empty: continue
        
        # Category is constant for subject
        cat = sub_df['Category'].iloc[0]
        performance_slope = sub_df['Slope'].iloc[0]
        
        sub_entry = {
            'Subject': sub,
            'Category': cat,
            'Performance_Slope': performance_slope
        }
        
        for metric in metrics:
            for band in bands:
                combo_df = sub_df[(sub_df['metric'] == metric) & (sub_df['band'] == band)]
                
                # Clean name for column safety
                safe_band = re.sub(r'[^A-Za-z0-9_]+', '_', band)
                safe_metric = re.sub(r'[^A-Za-z0-9_]+', '_', metric)
                col_name = f"{safe_metric}_{safe_band}"
                
                # Filter subjects with insufficient points after outlier removal
                if len(combo_df) < 2:
                    # Fallback to the raw, unfiltered data for this specific calculation
                    # (Standardized but no outliers removed)
                    raw_df = original_df[(original_df['Subject'] == sub) & (original_df['metric'] == metric) & (original_df['band'] == band)].copy()
                    
                    # Also standardize this raw slice using the global scaler
                    mask = original_df['band'] == band
                    global_mean = original_df.loc[mask, 'Metric_Value'].mean()
                    global_std = original_df.loc[mask, 'Metric_Value'].std()
                    raw_df['Metric_Value'] = (raw_df['Metric_Value'] - global_mean) / global_std
                    
                    if len(raw_df) < 2:
                        sub_entry[col_name] = 0.0 # Truly missing data
                        continue
                    combo_df = raw_df
                
                # Sort by Run
                combo_df = combo_df.sort_values('Run')
                
                # Calculate slope using np.polyfit (matches behavioral logic)
                slope, intercept = np.polyfit(combo_df['Run'], combo_df['Metric_Value'], 1)
                
                if np.isnan(slope): slope = 0.0
                
                sub_entry[col_name] = slope
                
        slope_data.append(sub_entry)
        
    df_out = pd.DataFrame(slope_data)
    
    # Final safety check to ensure absolutely no missing features
    feature_cols = [c for c in df_out.columns if c not in ['Subject', 'Category', 'Performance_Slope']]
    
    # Filter out 'best_freq_band' to focus on standard physiological bands
    feature_cols = [c for c in feature_cols if 'best_freq_band' not in c]
    df_out = df_out[['Subject', 'Category', 'Performance_Slope'] + feature_cols]
    
    df_out[feature_cols] = df_out[feature_cols].fillna(0.0)
    
    return df_out

def main():
    args = parse_args()
    method = args.method
    
    input_file = f"results/{method}/complete_dataset_with_behavioral_and_fits.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    output_dir = f"results/{method}/explanation"
    plot_dir = f"plots/{method}/explanation"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # 1. Extract Slopes
    slopes_df = extract_metric_slopes(df)
    slopes_df.to_csv(os.path.join(output_dir, "subject_metric_slopes.csv"), index=False)
    
    # Identify feature columns (everything except metadata)
    metadata_cols = ['Subject', 'Category', 'Performance_Slope']
    feature_cols = [c for c in slopes_df.columns if c not in metadata_cols]
    
    # 2. Statistical Testing (Omnibus Kruskal-Wallis)
    stats_results = []
    categories = slopes_df['Category'].unique()
    
    if len(categories) < 2:
        print("Not enough categories for statistical comparison.")
        return

    for col in feature_cols:
        group_data = [slopes_df[slopes_df['Category'] == cat][col].dropna() for cat in categories]
        group_data = [g for g in group_data if len(g) > 0]
        
        if len(group_data) < 2: continue
        
        # Omnibus Test (Standard + Permutation)
        h_stat, p_val = kruskal(*group_data)
        _, p_perm = permutation_kruskal(group_data, n_perms=5000)
        
        means = slopes_df.groupby('Category', observed=True)[col].mean().to_dict()
        
        res = {
            'Feature': col,
            'H_Statistic': h_stat,
            'P_Value': p_val,
            'P_Permuted': p_perm
        }
        for cat, val in means.items():
            res[f'Mean_{cat}'] = val
            
        # --- Post-hoc Testing (Mann-Whitney U) ---
        pairwise_p = {}
        # Prioritize permuted p-value for triggering post-hoc
        if p_perm < 0.05 and len(categories) == 3:
            # Pairwise combinations
            pairs = [('Improved', 'No Improvement'), ('Improved', 'Worsened'), ('No Improvement', 'Worsened')]
            raw_ps = []
            valid_pairs = []
            
            for c1, c2 in pairs:
                d1 = slopes_df[slopes_df['Category'] == c1][col].dropna()
                d2 = slopes_df[slopes_df['Category'] == c2][col].dropna()
                if len(d1) > 0 and len(d2) > 0:
                    _, p_pair = mannwhitneyu(d1, d2, alternative='two-sided')
                    raw_ps.append(p_pair)
                    valid_pairs.append((c1, c2))
            
            if raw_ps:
                # Holm correction within this specific feature's pairwise tests
                _, corrected_ps, _, _ = multipletests(raw_ps, method='holm')
                for i, (c1, c2) in enumerate(valid_pairs):
                    pair_name = f"p_{c1[0]}_vs_{c2[0]}" # Short name: p_I_vs_N, p_I_vs_W, etc.
                    res[pair_name] = corrected_ps[i]
        
        stats_results.append(res)
        
    stats_df = pd.DataFrame(stats_results)
    
    # --- 3. One-vs-Rest (OVR) Signature Analysis ---
    
    ovr_results = []
    for cat in categories:
        group = slopes_df[slopes_df['Category'] == cat]
        rest = slopes_df[slopes_df['Category'] != cat]
        
        for col in feature_cols:
            g_vals = group[col].dropna()
            r_vals = rest[col].dropna()
            if len(g_vals) < 2 or len(r_vals) < 2: continue
            
            # Mann-Whitney U (p-value)
            u_stat, p_val = mannwhitneyu(g_vals, r_vals, alternative='two-sided')
            
            # Cohen's d (Effect Size)
            # d = (mean1 - mean2) / pooled_std
            m1, m2 = g_vals.mean(), r_vals.mean()
            s1, s2 = g_vals.std(), r_vals.std()
            n1, n2 = len(g_vals), len(r_vals)
            
            # Pooled standard deviation
            pooled_std = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
            if pooled_std == 0: d = 0
            else: d = (m1 - m2) / pooled_std
            
            ovr_results.append({
                'Category': cat,
                'Feature': col,
                'p_value_ovr': p_val,
                'Cohens_d': d,
                'Group_Mean': m1,
                'Rest_Mean': m2
            })
            
    ovr_df = pd.DataFrame(ovr_results)
    ovr_df.to_csv(os.path.join(output_dir, "metric_slope_signatures_ovr.csv"), index=False)

    # 4. Visualization: Heatmap of Profiles
    profile_df = slopes_df.groupby('Category', observed=True)[feature_cols].mean()
    
    # Transpose for better column-width fit in a 2-sided paper
    profile_df_t = profile_df.T
    
    # Sort features by variance to put most discriminative at the top
    variances = profile_df_t.var(axis=1)
    profile_df_t = profile_df_t.loc[variances.sort_values(ascending=False).index]
    
    # Use compact figsize tall instead of wide
    plt.figure(figsize=(8, 12))
    sns.heatmap(profile_df_t, cmap='RdBu_r', center=0, annot=False, 
                cbar_kws={'label': 'Average Slope', 'shrink': 0.8})
    plt.title(f"Neural Adaptation Profiles ({method})", pad=20, fontsize=16)
    plt.xlabel("Category", fontsize=14)
    plt.ylabel("Metric x Band", fontsize=14)
    
    # Let seaborn handle labels, just rotate
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "category_slope_profiles_heatmap.png"), dpi=300)
    plt.close()

    # 5. Visualization: Category Signatures (OVR Effect Size)
    cat_order = ['Improved', 'Unchanged', 'Worsened']
    slopes_df['Category'] = slopes_df['Category'].replace('No Improvement', 'Unchanged')
    categories = slopes_df['Category'].unique()
    plot_cats = [c for c in cat_order if c in categories]
    
    fig, axes = plt.subplots(1, len(plot_cats), figsize=(6 * len(plot_cats), 8))
    if len(plot_cats) == 1: axes = [axes]
    
    for i, cat in enumerate(plot_cats):
        cat_sig = ovr_df[ovr_df['Category'] == cat].copy()
        # Sort by absolute effect size
        cat_sig['abs_d'] = cat_sig['Cohens_d'].abs()
        top_sig = cat_sig.sort_values('abs_d', ascending=False).head(10)
        
        sns.barplot(data=top_sig, x='Cohens_d', y='Feature', ax=axes[i], palette='coolwarm')
        axes[i].set_title(f"Signature: {cat}\n(Top 10 Metrics)", fontsize=18, pad=15)
        axes[i].set_xlabel("Cohen's d", fontsize=16)
        axes[i].tick_params(labelsize=14)
        axes[i].axvline(0, color='black', lw=1)
        axes[i].grid(True, axis='x', linestyle='--', alpha=0.7)

    plt.suptitle(f"Discriminative Neural Signatures (OVR Analysis - {method})", fontsize=22, y=1.04)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "category_signatures_ovr.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # 6. Detailed Significant Comparison Bar Plot (Omnibus)
    if not stats_df.empty:
        stats_df = stats_df.sort_values('P_Permuted')
        stats_df.to_csv(os.path.join(output_dir, "metric_slope_statistics.csv"), index=False)
        
        # Plot all significant features based on robust permutation test
        sig_mask = stats_df['P_Permuted'] < 0.05
        if sig_mask.any():
            top_features = stats_df[sig_mask]['Feature'].tolist()
        else:
            top_features = stats_df.head(6)['Feature'].tolist()
        
        n_feat = len(top_features)
        n_cols = 3
        n_rows = (n_feat + n_cols - 1) // n_cols
        
        # Custom Palette to match summary plots
        cat_palette = {
            'Improved': '#81C784',
            'Unchanged': '#E57373',
            'Worsened': '#64B5F6'
        }
        
        # Temporarily increase fonts for this specific plot
        with plt.rc_context({
            'font.size': 32,
            'axes.titlesize': 36,
            'axes.labelsize': 32,
            'xtick.labelsize': 28,
            'ytick.labelsize': 28
        }):
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(26, 8 * n_rows))
            if n_feat == 1: axes = np.array([axes])
            axes = axes.flatten()
            
            available_cats = [cat for cat in cat_order if cat in categories]
            
            for i, feat in enumerate(top_features):
                if i >= len(axes): break
                sns.barplot(data=slopes_df, x='Category', y=feat, ax=axes[i], order=available_cats, 
                            palette=cat_palette, hue='Category', legend=False, capsize=0.15, err_kws={'linewidth': 2.5})
                
                # Display Permuted P-value in title
                p_omnibus = stats_df[stats_df['Feature'] == feat]['P_Permuted'].values[0]
                axes[i].set_title(f"{feat}\n(p={p_omnibus:.4f})", fontsize=34, pad=10)
                axes[i].set_ylabel("Slope", fontsize=32)
                axes[i].set_xlabel("Category", fontsize=32)
                axes[i].axhline(0, color='black', linestyle='--', alpha=0.5)
                
                # --- Add Pairwise Brackets ---
                # Calculate max bar height (mean + SE/SD) to position brackets accurately
                means = slopes_df.groupby('Category', observed=True)[feat].mean()
                # Simple approximation of SE for bracket placement
                errors = slopes_df.groupby('Category', observed=True)[feat].sem()
                y_upper = (means + errors).max()
                y_lower = (means - errors).min()
                y_range_bars = y_upper - (min(0, y_lower)) # Range for visualization padding
                
                # Mapping category to index
                cat_to_idx = {cat: idx for idx, cat in enumerate(available_cats)}
                
                # Pairwise p-values from row
                row = stats_df.iloc[i]
                comparisons = [
                    ('Improved', 'Unchanged', 'p_I_vs_N'),
                    ('Improved', 'Worsened', 'p_I_vs_W'),
                    ('Unchanged', 'Worsened', 'p_N_vs_W')
                ]
                
                bracket_lvl = 1
                for c1, c2, p_col in comparisons:
                    if p_col in row and not pd.isna(row[p_col]) and row[p_col] < 0.05:
                        if c1 in cat_to_idx and c2 in cat_to_idx:
                            idx1, idx2 = cat_to_idx[c1], cat_to_idx[c2]
                            # Use a fraction of the bar-range for tighter placement
                            h_bracket = y_upper + (y_range_bars * 0.1 * bracket_lvl)
                            add_stat_annotation(axes[i], row[p_col], idx1, idx2, h_bracket, y_range_bars * 0.03)
                            bracket_lvl += 1
                        
                # Tighten y-limits but add enough top-padding so star doesn't hit the border
                axes[i].set_ylim(min(y_lower * 1.5, -0.01), y_upper + (y_range_bars * 0.25 * bracket_lvl))
                        
        # Remove empty subplots
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.suptitle(f"Divergent Neural Trends ({method})", y=1.05, fontsize=42)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "significant_metric_slopes_annotated.png"), dpi=300, bbox_inches='tight')
        plt.close()

    print(f"\nAnalysis complete. Results saved to {output_dir} and plots to {plot_dir}")

if __name__ == "__main__":
    main()
