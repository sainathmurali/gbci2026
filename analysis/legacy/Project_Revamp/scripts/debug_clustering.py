
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def debug_clustering(input_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Filter
    filtered_df = df[
        (df['band'] == 'broadband') & 
        (df['metric'].isin(['left-rest', 'right-rest']))
    ].copy()
    
    print("\n--- Raw Data Stats ---")
    print(filtered_df.groupby('metric')['Metric_Value'].describe())
    
    # Pivot
    pivoted_df = filtered_df.groupby(['Subject', 'metric'])['Metric_Value'].mean().unstack()
    subject_categories = df[['Subject', 'Category']].drop_duplicates().set_index('Subject')
    data = pivoted_df.join(subject_categories, how='inner')
    
    print("\n--- Aggregated Data (Head) ---")
    print(data.head())
    
    print("\n--- Aggregated Data Stats by Category ---")
    print(data.groupby('Category')[['left-rest', 'right-rest']].describe())
    
    # Features
    X = data[['left-rest', 'right-rest']].values
    
    # Scenario 1: With Scaling
    print("\n--- Scenario 1: With StandardScaler ---")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    print("PCA Components (Eigenvectors):")
    print(pd.DataFrame(pca.components_, columns=['left-rest', 'right-rest'], index=['PC1', 'PC2']))
    print("\nExplained Variance Ratio:", pca.explained_variance_ratio_)
    
    # Plot Scenario 1
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plot_scatter(X_pca, data['Category'], "StandardScaler + PCA")
    
    # Scenario 2: Without Scaling
    print("\n--- Scenario 2: Without Scaling ---")
    pca_raw = PCA(n_components=2)
    X_pca_raw = pca_raw.fit_transform(X)
    
    print("PCA Components (Eigenvectors):")
    print(pd.DataFrame(pca_raw.components_, columns=['left-rest', 'right-rest'], index=['PC1', 'PC2']))
    
    plt.subplot(1, 2, 2)
    plot_scatter(X_pca_raw, data['Category'], "No Scaling + PCA")
    
    output_path = 'results/clustering/debug_comparison.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"\nSaved debug plot to {output_path}")

def plot_scatter(X, categories, title):
    colors = {'Improved': 'green', 'No Improvement': 'red', 'Worsened': 'blue'}
    markers = {'Improved': 'o', 'No Improvement': 'x', 'Worsened': '^'}
    
    for cat in ['Improved', 'No Improvement', 'Worsened']:
        mask = categories == cat
        plt.scatter(X[mask, 0], X[mask, 1], c=colors[cat], marker=markers[cat], label=cat, alpha=0.7)
    
    plt.title(title)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.legend()
    plt.grid(True)

if __name__ == "__main__":
    input_csv = 'results/full_rest/complete_dataset_with_behavioral_and_fits.csv'
    if len(sys.argv) > 1:
        input_csv = sys.argv[1]
    debug_clustering(input_csv)
