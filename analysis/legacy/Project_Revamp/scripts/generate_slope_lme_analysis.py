import pandas as pd
import numpy as np
import os
import argparse
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import re

# --- Set larger global font sizes ---
plt.rcParams.update({
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.titlesize': 20,
    'legend.fontsize': 12
})

def parse_args():
    parser = argparse.ArgumentParser(description='Run Slope-Based Regression Analysis.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    return parser.parse_args()

def select_features_by_vif(X, threshold=5.0):
    """Iteratively removes features with a VIF above the threshold."""
    features = list(X.columns)
    if len(features) <= 1:
        return features
    
    while True:
        vif_data = pd.DataFrame()
        vif_data["feature"] = features
        # Add constant for VIF calculation stability with OLS
        X_data = sm.add_constant(X[features], has_constant='add')
        # Skip the constant (index 0) when extracting VIF values
        vif_data["VIF"] = [variance_inflation_factor(X_data.values, i) for i in range(1, len(features)+1)]
        
        max_vif = vif_data['VIF'].max()
        if max_vif > threshold and len(features) > 1:
            feature_to_remove = vif_data.sort_values('VIF', ascending=False)['feature'].iloc[0]
            features.remove(feature_to_remove)
        else:
            break
    return features

def fit_and_plot_forest(df, metric_prefix, cat_order, method, output_results_dir, output_plots_dir):
    """Fits OLS models for a specific metric group and plots coefficients."""
    # Find all slope columns that belong to this metric prefix
    # e.g., if metric_prefix is 'left_rest', find 'left_rest_alpha', 'left_rest_beta', etc.
    pred_cols = [c for c in df.columns if c.startswith(f"{metric_prefix}_")]
    
    # Exclude best band from generalized structural predictors if requested by user convention
    if f"{metric_prefix}_best_freq_band" in pred_cols:
        pred_cols.remove(f"{metric_prefix}_best_freq_band")
        
    if not pred_cols:
        return
        
    print(f"\n--- Modeling Metric Group: {metric_prefix} ---")
    
    # Setup Forest Plot Figure
    fig, axes = plt.subplots(1, len(cat_order), figsize=(6 * len(cat_order), 6), sharex=True, sharey=True)
    if len(cat_order) == 1: axes = [axes]
    
    results_list = []
    
    for i, cat in enumerate(cat_order):
        cat_df = df[df['Category'] == cat].copy()
        
        # We need at least 5 subjects to fit a meaningful multi-variable regression
        if len(cat_df) < 5:
            axes[i].set_title(f"{cat}\n(N={len(cat_df)}, Insufficient Data)")
            axes[i].axis('off')
            continue
            
        # Standardize predictors for this specific cohort to get comparable Beta coefficients
        scaler = StandardScaler()
        cat_df[pred_cols] = scaler.fit_transform(cat_df[pred_cols])
        
        # 1. VIF Selection
        final_preds = select_features_by_vif(cat_df[pred_cols], threshold=5.0)
        
        if not final_preds:
            continue
            
        print(f"[{cat} - N={len(cat_df)}] Selected Predictors: {final_preds}")
        
        # 2. OLS Regression
        X = sm.add_constant(cat_df[final_preds])
        y = cat_df['Performance_Slope']
        
        model = sm.OLS(y, X).fit()
        
        # Save Text Summary
        summary_path = os.path.join(output_results_dir, f"{metric_prefix}_regression_summary_{cat.replace(' ', '_')}.csv")
        with open(summary_path, 'w') as f:
            f.write(model.summary().as_text())
            
        # Extract Coefficients and CIs for plotting
        params = model.params.drop('const')
        conf_int = model.conf_int().drop('const')
        pvals = model.pvalues.drop('const')
        
        # Build plotting dataframe
        plot_df = pd.DataFrame({
            'Predictor': [p.replace(f"{metric_prefix}_", "") for p in params.index],
            'Coef': params.values,
            'CI_Lower': conf_int[0].values,
            'CI_Upper': conf_int[1].values,
            'P_Value': pvals.values
        })
        
        # Save to overall results
        for _, row in plot_df.iterrows():
            results_list.append({
                'Metric_Group': metric_prefix,
                'Category': cat,
                'Band': row['Predictor'],
                'Beta_Coef': row['Coef'],
                'CI_Lower': row['CI_Lower'],
                'CI_Upper': row['CI_Upper'],
                'P_Value': row['P_Value']
            })
            
        # 3. Forest Plot inside the correct axes
        ax = axes[i]
        
        # Sort by absolute coefficient size for visual hierarchy
        plot_df['abs_coef'] = plot_df['Coef'].abs()
        plot_df = plot_df.sort_values('Coef', ascending=True)
        
        y_pos = np.arange(len(plot_df))
        ax.errorbar(plot_df['Coef'], y_pos, 
                    xerr=[plot_df['Coef'] - plot_df['CI_Lower'], plot_df['CI_Upper'] - plot_df['Coef']],
                    fmt='o', color='black', capsize=5, capthick=2, elinewidth=2, markersize=8)
        
        ax.axvline(0, color='red', linestyle='--', alpha=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(plot_df['Predictor'])
        ax.set_title(f"{cat} (N={len(cat_df)})\nR-squared: {model.rsquared:.2f}")
        ax.set_xlabel("Beta Coefficient\n(Effect on Performance Slope)")
        if i == 0:
            ax.set_ylabel("Neural Metric Slope\n(Specific Frequency Band)")
            
        # Determine specific colors for significant (p < 0.05) vs non-significant
        for j, pval in enumerate(plot_df['P_Value']):
            if pval < 0.05:
                ax.get_yticklabels()[j].set_color('red')
                ax.get_yticklabels()[j].set_weight('bold')
                
    plt.suptitle(f"Predictors of Performance Slope: {metric_prefix}\n({method})", fontsize=20, y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(output_plots_dir, f"{metric_prefix}_slope_regression_forest.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    return results_list

def main():
    args = parse_args()
    method = args.method
    
    input_file = f"results/{method}/explanation/subject_metric_slopes.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Ensure explanation script ran successfully.")
        return

    output_results_dir = f"results/{method}/slope_regression"
    output_plots_dir = f"plots/{method}/slope_regression"
    os.makedirs(output_results_dir, exist_ok=True)
    os.makedirs(output_plots_dir, exist_ok=True)

    print(f"Loading slope data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Identify distinct metric prefixes (e.g., 'left_rest', 'stability_left')
    feature_cols = [c for c in df.columns if c not in ['Subject', 'Category', 'Performance_Slope']]
    
    # Extract unique prefixes by splitting on the known bands. 
    # Example feature: left_rest_alpha -> prefix: left_rest
    bands = ['_alpha', '_beta', '_gamma', '_delta', '_theta', '_broadband', '_best_freq_band']
    unique_prefixes = set()
    for f in feature_cols:
        for b in bands:
            if f.endswith(b):
                unique_prefixes.add(f.replace(b, ""))
                
    cat_order = ['Improved', 'No Improvement', 'Worsened']
    all_results = []
    
    for prefix in unique_prefixes:
        res = fit_and_plot_forest(df, prefix, cat_order, method, output_results_dir, output_plots_dir)
        if res:
            all_results.extend(res)
            
    # Compile total results and save
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(os.path.join(output_results_dir, "all_metric_regression_coefficients.csv"), index=False)
        
        # Plot "Top Drivers" across all metrics/bands
        sig_df = results_df[results_df['P_Value'] < 0.05].copy()
        
        if not sig_df.empty:
            print(f"\nFound {len(sig_df)} statistically significant predictors across all models.")
            sig_df['abs_beta'] = sig_df['Beta_Coef'].abs()
            top_drivers = sig_df.sort_values('abs_beta', ascending=False).head(15)
            
            plt.figure(figsize=(12, 8))
            
            # Create a combined name for y-axis
            top_drivers['Full_Feature'] = top_drivers['Metric_Group'] + "\n[" + top_drivers['Band'] + "]"
            
            sns.barplot(data=top_drivers, x='Beta_Coef', y='Full_Feature', hue='Category', dodge=False, palette='coolwarm')
            plt.axvline(0, color='black', linestyle='--')
            plt.title(f"Top 15 Significant Predictors of Behavioral Performance Slope\n({method})", fontsize=18)
            plt.xlabel("Beta Coefficient (Magnitude of Impact)")
            plt.ylabel("Predictor Metric & Band")
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            plt.legend(title="Cohort Specificity")
            plt.tight_layout()
            plt.savefig(os.path.join(output_plots_dir, "top_predictive_regressions.png"), dpi=300)
            plt.close()
            
    print(f"\nAnalysis complete. Results and plots saved to {output_results_dir} and {output_plots_dir}.")

if __name__ == "__main__":
    main()
