import pandas as pd
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import permutation_test_score
from sklearn.metrics import r2_score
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
    parser = argparse.ArgumentParser(description='Refined regression of performance slope using PCA and feature selection.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    parser.add_argument('--n_perms', type=int, default=1000, help='Number of permutations.')
    return parser.parse_args()

def run_strategy(X, y, name, output_dir, plot_dir, n_perms, method):
    """Fits ElasticNetCV and runs permutation test for a given feature set."""
    print(f"\n--- Strategy: {name} ({method}) ---")
    
    # 1. Define Model Pipeline
    # PCA is handled outside for Strategy A, but we always scale
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", ElasticNetCV(cv=5, random_state=42, max_iter=10000))
    ])
    
    # 2. Permutation Test
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score, perm_scores, pvalue = permutation_test_score(
            model, X, y, scoring="r2", cv=5, n_permutations=n_perms, n_jobs=-1, random_state=42
        )
    
    print(f"Empirical R^2 Score: {score:.4f}")
    print(f"Permutation p-value: {pvalue:.4f}")
    
    # 3. Fit Final Model
    model.fit(X, y)
    y_pred = model.predict(X)
    
    # --- Visualization ---
    
    # A. Predicted vs Actual
    plt.figure(figsize=(8, 8))
    sns.regplot(x=y, y=y_pred, scatter_kws={'alpha':0.6, 's':100}, line_kws={'color':'red', 'linestyle':'--'})
    plt.xlabel("True Performance Slope")
    plt.ylabel("Predicted Performance Slope")
    plt.title(f"{name} Prediction: Predicted vs Actual\n(R2: {score:.2f}, p={pvalue:.3f})")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{name.lower()}_predicted_vs_actual.png"), dpi=300)
    plt.close()
    
    # B. Permutation Distribution
    plt.figure(figsize=(10, 6))
    plt.hist(perm_scores, bins=30, alpha=0.7, color='gray', edgecolor='black', label='Permuted Scores')
    plt.axvline(score, color='red', linestyle='--', linewidth=2, label=f'True Score (R2={score:.2f})')
    plt.title(f"{name} Permutation Distribution ({n_perms} perms)\np-value: {pvalue:.4f}")
    plt.xlabel("R2 Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{name.lower()}_permutation_distribution.png"), dpi=300)
    plt.close()
    
    return {
        'Strategy': name,
        'R2': score,
        'p-value': pvalue
    }

def main():
    args = parse_args()
    method = args.method
    n_perms = args.n_perms
    
    input_file = f"results/{method}/explanation/subject_metric_slopes.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    output_dir = f"results/{method}/regression_refined"
    plot_dir = f"plots/{method}/regression_refined"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    df = pd.read_csv(input_file)
    metadata_cols = ['Subject', 'Category', 'Performance_Slope']
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    
    X_full = df[feature_cols].values
    y = df['Performance_Slope'].values
    
    all_results = []
    
    # --- Strategy A: PCA (Top 5 Components) ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)
    pca = PCA(n_components=5, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    res_pca = run_strategy(X_pca, y, "PCA_Bottleneck", output_dir, plot_dir, n_perms, method)
    all_results.append(res_pca)
    
    # --- Strategy B: Statistically Guided Selection ---
    # Based on previous Kruskal-Wallis/OVR findings
    # Format matches CSV: left_rest_alpha, stability_right_broadband, etc.
    kw_features = [
        'left_rest_alpha', 'stability_right_broadband', 'stability_left_broadband',
        'left_right_gamma', 'left_right_broadband', 'right_rest_alpha', 'stability_right_gamma'
    ]
    
    # Filter only if they exist in df (band naming might vary slightly in CSV)
    final_kw_features = [f for f in kw_features if f in df.columns]
    print(f"\nGuided Selection Features: {final_kw_features}")
    
    if final_kw_features:
        X_kw = df[final_kw_features].values
        res_kw = run_strategy(X_kw, y, "Guided_Selection", output_dir, plot_dir, n_perms, method)
        all_results.append(res_kw)
    
    # Save Results
    res_df = pd.DataFrame(all_results)
    res_df.to_csv(os.path.join(output_dir, "refined_regression_results.csv"), index=False)
    
    print(f"\nRefined analysis complete. Results saved to {output_dir}")

if __name__ == "__main__":
    main()
