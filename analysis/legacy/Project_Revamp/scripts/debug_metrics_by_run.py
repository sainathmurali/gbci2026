
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def debug_metrics_by_run(input_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Filter for broadband only, but keep all metrics
    df = df[df['band'] == 'broadband']
    
    metrics = df['metric'].unique()
    print(f"Found metrics: {metrics}")
    
    # Setup plot
    n_metrics = len(metrics)
    cols = 2
    rows = (n_metrics + 1) // cols
    plt.figure(figsize=(15, 6 * rows))
    
    for i, metric in enumerate(metrics):
        print(f"\nProcessing metric: {metric}")
        
        # Filter for specific metric
        metric_df = df[df['metric'] == metric].copy()
        
        # Pivot: Subject x Run
        # Check if we have multiple entries per run? No, should be unique per subject/run/band/metric
        pivoted = metric_df.pivot(index='Subject', columns='Run', values='Metric_Value')
        
        # Get Categories
        subject_categories = df[['Subject', 'Category']].drop_duplicates().set_index('Subject')
        data = pivoted.join(subject_categories, how='inner')
        
        # Drop rows with NaN if any (though typically full data)
        if data.isnull().values.any():
            print(f"Warning: Missing values in {metric}. Dropping missing subjects.")
            data = data.dropna()
            
        feature_cols = [c for c in data.columns if c != 'Category']
        X = data[feature_cols].values
        
        # PCA
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        print(f"Explained Variance Ratio ({metric}): {pca.explained_variance_ratio_}")
        
        # Plot
        plt.subplot(rows, cols, i+1)
        plot_scatter(X_pca, data['Category'], f"PCA on Runs ({metric})")
        
    output_path = 'results/clustering/metrics_by_run.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"\nSaved debug plot to {output_path}")

def plot_scatter(X, categories, title):
    colors = {'Improved': 'green', 'No Improvement': 'red', 'Worsened': 'blue'}
    markers = {'Improved': 'o', 'No Improvement': 'x', 'Worsened': '^'}
    
    for cat in ['Improved', 'No Improvement', 'Worsened']:
        mask = categories == cat
        if mask.sum() > 0:
            plt.scatter(X[mask, 0], X[mask, 1], c=colors[cat], marker=markers[cat], label=cat, alpha=0.7, edgecolors='k' if markers[cat] != 'x' else None)
    
    plt.title(title)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.legend()
    plt.grid(True, alpha=0.3)

if __name__ == "__main__":
    input_csv = 'results/full_rest/complete_dataset_with_behavioral_and_fits.csv'
    if len(sys.argv) > 1:
        input_csv = sys.argv[1]
    debug_metrics_by_run(input_csv)
