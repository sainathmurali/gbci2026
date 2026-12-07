import pandas as pd
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import permutation_test_score, LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
import warnings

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
    parser = argparse.ArgumentParser(description='Continuous regression of performance slope using neural slopes.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    parser.add_argument('--n_perms', type=int, default=1000, help='Number of permutations.')
    return parser.parse_args()

def main():
    args = parse_args()
    method = args.method
    n_perms = args.n_perms
    
    input_file = f"results/{method}/explanation/subject_metric_slopes.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please run generate_slope_explanation.py first.")
        return

    output_dir = f"results/{method}/regression_perm"
    plot_dir = f"plots/{method}/regression_perm"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print(f"Loading slope data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Identify metadata and feature columns
    metadata_cols = ['Subject', 'Category', 'Performance_Slope']
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    
    # Extract features and labels
    X = df[feature_cols].values
    y = df['Performance_Slope'].values
    
    # 1. Define Model Pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", ElasticNetCV(cv=5, random_state=42, max_iter=10000))
    ])
    
    print(f"Fitting Elastic Net Regression and running {n_perms} permutations...")
    
    # 2. Permutation Test
    # We use R^2 as the scoring metric
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Using 5-fold CV for the permutation test to match the internal CV of ElasticNetCV
        score, perm_scores, pvalue = permutation_test_score(
            model, X, y, scoring="r2", cv=5, n_permutations=n_perms, n_jobs=-1, random_state=42
        )
    
    print(f"\n--- Regression Results ({method}) ---")
    print(f"Empirical R^2 Score: {score:.4f}")
    print(f"Permutation p-value: {pvalue:.4f}")
    
    # 3. Fit Final Model for Interpretation
    model.fit(X, y)
    y_pred = model.predict(X)
    
    mse = mean_squared_error(y, y_pred)
    train_r2 = r2_score(y, y_pred)
    
    # Save Text Results
    with open(os.path.join(output_dir, "regression_results.txt"), "w") as f:
        f.write(f"Method: {method}\n")
        f.write(f"Empirical R2 (CV): {score:.4f}\n")
        f.write(f"Permutation p-value: {pvalue:.4f}\n")
        f.write(f"Final Model Train R2: {train_r2:.4f}\n")
        f.write(f"Final Model Train MSE: {mse:.4f}\n")
        f.write(f"L1 Ratio: {model.named_steps['reg'].l1_ratio_}\n")
        f.write(f"Alpha: {model.named_steps['reg'].alpha_}\n")

    # --- Visualizations ---
    
    # A. Predicted vs Actual
    plt.figure(figsize=(8, 8))
    sns.regplot(x=y, y=y_pred, scatter_kws={'alpha':0.6, 's':100}, line_kws={'color':'red', 'linestyle':'--'})
    plt.xlabel("True Performance Slope", fontsize=14)
    plt.ylabel("Predicted Performance Slope", fontsize=14)
    plt.title(f"Elastic Net Prediction: Predicted vs Actual\n(R2: {score:.2f}, p={pvalue:.3f})", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "predicted_vs_actual.png"), dpi=300)
    plt.close()
    
    # B. Permutation Distribution
    plt.figure(figsize=(10, 6))
    plt.hist(perm_scores, bins=30, alpha=0.7, color='gray', edgecolor='black', label='Permuted Scores')
    plt.axvline(score, color='red', linestyle='--', linewidth=2, label=f'True Score (R2={score:.2f})')
    plt.title(f"Permutation Test Distribution ({n_perms} perms)\np-value: {pvalue:.4f}", fontsize=16)
    plt.xlabel("R2 Score", fontsize=14)
    plt.ylabel("Frequency", fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "permutation_distribution.png"), dpi=300)
    plt.close()
    
    # C. Feature Importance (Coefficients)
    coefs = model.named_steps['reg'].coef_
    coef_df = pd.DataFrame({'Feature': feature_cols, 'Coefficient': coefs})
    coef_df['abs_coef'] = coef_df['Coefficient'].abs()
    top_coefs = coef_df[coef_df['abs_coef'] > 0].sort_values('abs_coef', ascending=False).head(20)
    
    if not top_coefs.empty:
        plt.figure(figsize=(12, 10))
        sns.barplot(data=top_coefs, x='Coefficient', y='Feature', palette='vlag')
        plt.axvline(0, color='black', linestyle='-', linewidth=0.8)
        plt.title(f"Top 20 Neural Slope Predictors (Elastic Net Coefficients)\n{method}", fontsize=18)
        plt.xlabel("Coefficient Value", fontsize=14)
        plt.ylabel("Feature (Metric x Band)", fontsize=14)
        plt.grid(True, axis='x', linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "feature_importance.png"), dpi=300)
        plt.close()
    
    coef_df.to_csv(os.path.join(output_dir, "regression_coefficients.csv"), index=False)
    
    print(f"\nResults and plots saved to {output_dir} and {plot_dir}")

if __name__ == "__main__":
    main()
