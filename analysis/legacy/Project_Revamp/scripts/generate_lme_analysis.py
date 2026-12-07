import pandas as pd
import numpy as np
import os
import argparse
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
from scipy.stats import linregress

# --- Set larger global font sizes for all plots ---
plt.rcParams.update({
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.titlesize': 22,
    'legend.fontsize': 12
})

def parse_args():
    parser = argparse.ArgumentParser(description='Run Linear Mixed Effects analysis.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    parser.add_argument('--exclude_best_band', action='store_true',
                        help='Exclude the best_freq_band from the analysis.')
    parser.add_argument('--no_scaler', action='store_true',
                        help='Do not apply standard scaler to the metrics.')
    parser.add_argument('--no_category', action='store_true',
                        help='Run a single global model without Category stratification/effects.')
    parser.add_argument('--combined', action='store_true',
                        help='Run a single unified model with Category as a 3-way interaction factor.')
    return parser.parse_args()

def select_features_by_vif(X, threshold=5.0, add_constant=False):
    """Iteratively removes features with a VIF above the threshold."""
    features = list(X.columns)
    if len(features) <= 1:
        return features
    
    while True:
        # Filter features with zero variance (constant)
        variances = X[features].var()
        constant_features = variances[variances == 0].index.tolist()
        if constant_features:
            print(f"Warning: Removing constant features before VIF: {constant_features}")
            for cf in constant_features:
                features.remove(cf)
        
        if len(features) <= 1:
            return features
            
        vif_data = pd.DataFrame()
        vif_data["feature"] = features
        try:
            if add_constant:
                X_data = sm.add_constant(X[features], has_constant='add')
                vif_data["VIF"] = [variance_inflation_factor(X_data.values, i + 1) for i in range(len(features))]
            else:
                # MATCH NOTEBOOK Cell 16: No constant
                vif_data["VIF"] = [variance_inflation_factor(X[features].values, i) for i in range(len(features))]
        except Exception as e:
            print(f"Error calculating VIF for {features}: {e}")
            return features
        
        max_vif = vif_data['VIF'].max()
        if max_vif > threshold and len(features) > 1:
            feature_to_remove = vif_data.sort_values('VIF', ascending=False)['feature'].iloc[0]
            features.remove(feature_to_remove)
        else:
            break
    return features

def annotate_plot_with_stars_stratified(ax, lme_results, band, all_runs):
    """Annotates a plot with stars for significant main effects/interactions from stratified LMM results."""
    p_values = lme_results.pvalues
    
    # Run 1 effect is just the main effect of the band in this stratified model
    term_run1 = band
    if term_run1 in p_values and p_values[term_run1] < 0.05:
        ax.text('Run 1', 1.02, '*', ha='center', va='bottom', fontsize=24, color='red', weight='bold', transform=ax.get_xaxis_transform())

    # Check for significance at Runs > 1 (Run 2, Run 3, etc. interactions)
    for i, run_name in enumerate(all_runs):
        if i == 0: continue
            
        term = f"{band}:C(Run)[T.{run_name}]"
        if term in p_values and p_values[term] < 0.05:
            ax.text(run_name, 0.98, '*', ha='center', va='top', fontsize=24, color='red', weight='bold', transform=ax.get_xaxis_transform())

def annotate_plot_with_stars_combined(ax, lme_results, band, cat, all_runs):
    """
    Annotates a plot with stars for significant effects from a unified Category-factor model.
    Robust to term ordering in statsmodels output.
    """
    p_values = lme_results.pvalues
    baseline_cat = 'No Improvement'
    
    # Logic for stars depends on which category we are plotting
    if cat == baseline_cat:
        # For baseline, we look for Band:Run interactions (Run > 1)
        # Note: Original code skipped Run 1 for baseline in its annotation logic.
        for run_name in all_runs:
            if run_name == 'Run 1': continue
            
            term = f"{band}:C(Run)[T.{run_name}]"
            if term in p_values and p_values[term] < 0.05:
                ax.text(run_name, 0.98, '*', ha='center', va='top', fontsize=24, color='red', weight='bold', transform=ax.get_xaxis_transform())
    else:
        # Interaction with Category
        cat_term = f"C(Category)[T.{cat}]"
        
        # Interaction Band:Category at Run 1
        term_run1 = f"{band}:{cat_term}"
        # Check both orders just in case
        term_run1_alt = f"{cat_term}:{band}"
        p_val_run1 = p_values.get(term_run1, p_values.get(term_run1_alt))
        
        if p_val_run1 is not None and p_val_run1 < 0.05:
            ax.text('Run 1', 0.98, '*', ha='center', va='top', fontsize=24, color='red', weight='bold', transform=ax.get_xaxis_transform())

        # Interaction Band:Run:Category for Run > 1
        for run_name in all_runs:
            if run_name == 'Run 1': continue
            
            t1 = f"{band}:C(Run)[T.{run_name}]:{cat_term}"
            t2 = f"{band}:{cat_term}:C(Run)[T.{run_name}]"
            t3 = f"C(Run)[T.{run_name}]:{band}:{cat_term}"
            # Add more perms if needed, but these are most common
            p_val = p_values.get(t1, p_values.get(t2, p_values.get(t3)))
            
            if p_val is not None and p_val < 0.05:
                ax.text(run_name, 0.98, '*', ha='center', va='top', fontsize=24, color='red', weight='bold', transform=ax.get_xaxis_transform())

def main():
    args = parse_args()
    method = args.method
    
    input_file = f"results/{method}/complete_dataset_with_behavioral_and_fits.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    output_results_dir = f"results/{method}/lme"
    output_plots_dir = f"plots/{method}/lme"
    os.makedirs(output_results_dir, exist_ok=True)
    os.makedirs(output_plots_dir, exist_ok=True)

    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Clean band names for formula safety
    df['band_safe'] = df['band'].apply(lambda x: f"F_{re.sub(r'[^A-Za-z0-9_]+', '_', x)}")
    
    # Process each unique metric (e.g., left-right, stability_left, etc.)
    unique_metrics = df['metric'].unique()
    
    for metric_name in unique_metrics:
        print(f"\nProcessing metric: {metric_name}")
        metric_df = df[df['metric'] == metric_name].copy()
        
        # Pivot to wide format: columns are bands
        pivot_df = metric_df.pivot(index=['Subject', 'Run', 'Category', 'Y_Reported_Performance'], 
                                   columns='band_safe', values='Metric_Value').reset_index()
        
        # Rename performance column for easier formula use
        pivot_df = pivot_df.rename(columns={'Y_Reported_Performance': 'bci_performance'})
        
        # Standardize metric (band) columns
        band_cols = [c for c in pivot_df.columns if c.startswith('F_')]
        if args.exclude_best_band and 'F_best_freq_band' in band_cols:
            print("Excluding F_best_freq_band as requested.")
            band_cols.remove('F_best_freq_band')
            
        pivot_df = pivot_df.dropna(subset=band_cols + ['bci_performance'])
        
        if pivot_df.empty:
            continue

        if not args.no_scaler:
            scaler = StandardScaler()
            pivot_df[band_cols] = scaler.fit_transform(pivot_df[band_cols])
        else:
            print(f"Skipping standard scaler for {metric_name} as requested.")
        
        # Outlier removal (abs > 2)
        # We ensure at least 1 observation per subject is kept to prevent subject loss
        outlier_mask = (np.abs(pivot_df[band_cols]) > 2).any(axis=1)
        subjects_pre = set(pivot_df['Subject'].unique())
        pivot_df_filtered = pivot_df[~outlier_mask].copy()
        subjects_post = set(pivot_df_filtered['Subject'].unique())
        
        missing = subjects_pre - subjects_post
        if missing:
            print(f"Restoring {len(missing)} subjects that would have been dropped by outlier filtering for {metric_name}")
            for sub in missing:
                sub_data = pivot_df[pivot_df['Subject'] == sub]
                # Restore the observation with the minimum maximum absolute deviation (Z-equivalent if not scaled)
                best_row_idx = sub_data[band_cols].abs().max(axis=1).idxmin()
                pivot_df_filtered = pd.concat([pivot_df_filtered, pivot_df.loc[[best_row_idx]]])
        
        pivot_df = pivot_df_filtered.sort_values(['Subject', 'Run']).copy()
        
        scale_type = "Unscaled" if args.no_scaler else "Z-Scored"
        print(f"Final observation count for {metric_name} ({scale_type}): {len(pivot_df)} (Subjects: {len(pivot_df['Subject'].unique())})")
        
        if pivot_df.empty:
            continue

        # VIF Selection (Match Cell 16: NO constant for Single-Band parity)
        final_bands_unordered = select_features_by_vif(pivot_df[band_cols], threshold=5.0, add_constant=False)
        
        # Force specific order for visual consistency with original results
        desired_order = ['F_alpha', 'F_gamma', 'F_broadband', 'F_best_freq_band']
        final_bands = [b for b in desired_order if b in final_bands_unordered]
        # Append any others that might be relevant if VIF allowed them
        final_bands += [b for b in final_bands_unordered if b not in final_bands]
        
        print(f"Bands remaining after VIF selection (ordered): {final_bands}")
        
        if not final_bands:
            continue

        if not args.no_category:
            baseline_cat = 'No Improvement'
            cat_order = [baseline_cat, 'Improved', 'Worsened']
            pivot_df = pivot_df[pivot_df['Category'].isin(cat_order)].copy()
            pivot_df['Category'] = pd.Categorical(pivot_df['Category'], categories=cat_order, ordered=True)
            plot_cats = cat_order
        else:
            print(f"Running in Global mode (no Category).")
            plot_cats = ['Global']
        
        run_labels = [f"Run {i}" for i in range(1, 6)]
        pivot_df['Run'] = pd.Categorical(pivot_df['Run'].apply(lambda x: f"Run {x}" if isinstance(x, int) else x), 
                                             categories=run_labels, ordered=True)
        
        # Set visual style
        sns.set_theme(style="whitegrid")
        plt.rcParams.update({'font.size': 12})
        
        num_bands = len(final_bands)
        num_rows = len(plot_cats)
        
        fig, axes = plt.subplots(num_rows, num_bands, figsize=(5*num_bands, 4*num_rows), 
                                 sharex=True, sharey='row', squeeze=False)
        title_type = "Global" if args.no_category else "Stratified"
        fig.suptitle(f"{title_type} LME Analysis: {metric_name} ({method})", fontsize=16, y=1.02)
        
        global_model_result = None
        if args.no_category or args.combined:
            # Fit one global model for all subjects
            if args.no_category:
                formula = f"bci_performance ~ ({' + '.join(final_bands)}) * C(Run)"
            else:
                # Combined model with Category as a factor
                # EXACT NOTEBOOK FORMULA: (bands) * Category * Run
                formula = f"bci_performance ~ ({' + '.join(final_bands)}) * C(Category) * C(Run)"
                
            try:
                n_groups = len(pivot_df['Subject'].unique())
                n_obs = len(pivot_df)
                mode_str = "Global" if args.no_category else "Combined"
                print(f"Fitting {mode_str} model: N={n_groups} subjects, {n_obs} observations")
                model = smf.mixedlm(formula, pivot_df, groups=pivot_df["Subject"])
                global_model_result = model.fit(method='powell')
                
                # Save summary
                suffix = "_no_best_band" if args.exclude_best_band else ""
                scaler_suffix = "_no_scaler" if args.no_scaler else ""
                summary_type = "global" if args.no_category else "combined"
                summary_path = os.path.join(output_results_dir, f"{metric_name.replace('-', '_')}_lme_summary_{summary_type}{suffix}{scaler_suffix}.csv")
                with open(summary_path, 'w') as f:
                    f.write(global_model_result.summary().as_text())
            except Exception as e:
                print(f"Failed to fit {mode_str} model for {metric_name}: {e}")

        for r, cat in enumerate(plot_cats):
            if args.no_category or args.combined:
                cat_data = pivot_df[pivot_df['Category'] == cat] if args.combined else pivot_df
                model_result = global_model_result
            else:
                cat_data = pivot_df[pivot_df['Category'] == cat]
                model_result = None
                if cat_data.empty: continue
                
                # Fit Stratified LME
                formula = f"bci_performance ~ ({' + '.join(final_bands)}) * C(Run)"
                try:
                    n_groups = len(cat_data['Subject'].unique())
                    n_obs = len(cat_data)
                    print(f"Fitting model for {cat}: N={n_groups} subjects, {n_obs} observations")
                    model = smf.mixedlm(formula, cat_data, groups=cat_data["Subject"])
                    model_result = model.fit(method='powell')
                    
                    # Save summary
                    suffix = "_no_best_band" if args.exclude_best_band else ""
                    scaler_suffix = "_no_scaler" if args.no_scaler else ""
                    summary_path = os.path.join(output_results_dir, f"{metric_name.replace('-', '_')}_lme_summary_{cat.replace(' ', '_')}{suffix}{scaler_suffix}.csv")
                    with open(summary_path, 'w') as f:
                        f.write(model_result.summary().as_text())
                except Exception as e:
                    print(f"Failed to fit model for {metric_name} - {cat}: {e}")

            for c, band in enumerate(final_bands):
                ax = axes[r, c]
                
                # Plot standardized metric
                sns.lineplot(data=cat_data, x='Run', y=band, ax=ax, marker='o', label='Metric', color='steelblue', errorbar='ci')
                y_label = "Metric Value" if args.no_scaler else "Std. Metric"
                ax.set_ylabel(y_label if c==0 else "")
                ax.set_xlabel("")
                
                # Plot performance on secondary axis
                ax2 = ax.twinx()
                sns.lineplot(data=cat_data, x='Run', y='bci_performance', ax=ax2, marker='o', color='black', label='Perf', errorbar='ci')
                ax2.set_ylabel("BCI Perf (%)" if c==num_bands-1 else "")
                ax2.set_yticklabels([]) if c != num_bands-1 else None
                ax2.set_ylim(40, 80)
                ax2.grid(False)
                
                if r == 0:
                    title = band[2:].capitalize()
                    if title == 'Best': title = 'Best_freq_band'
                    ax.set_title(title, fontsize=14, pad=10)
                    
                if c == 0:
                    label = "Global" if args.no_category else cat
                    ax.annotate(label, xy=(0, 0.5), xytext=(-ax.yaxis.labelpad - 70, 0),
                                xycoords=ax.yaxis.label, textcoords='offset points',
                                size='large', ha='right', va='center', weight='bold')

                # Significance stars
                if model_result is not None:
                    if args.combined:
                        annotate_plot_with_stars_combined(ax, model_result, band, cat, run_labels)
                    else:
                        annotate_plot_with_stars_stratified(ax, model_result, band, run_labels)

        plt.tight_layout()
        suffix = "_no_best_band" if args.exclude_best_band else ""
        scaler_suffix = "_no_scaler" if args.no_scaler else ""
        if args.no_category:
            category_suffix = "_no_category"
        elif args.combined:
            category_suffix = "_combined"
        else:
            category_suffix = "_stratified"
            
        plot_path = os.path.join(output_plots_dir, f"{metric_name.replace('-', '_')}_lme_faceted{category_suffix}{suffix}{scaler_suffix}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    main()
