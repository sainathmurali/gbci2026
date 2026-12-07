
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
import os

def run_analysis(input_path, output_dir):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # We want ALL metrics, ALL bands, ALL runs.
    # Data is in long format: Subject, Run, band, metric, Metric_Value
    
    # 1. Filter relevant columns
    # We need: Subject, Run, band, metric, Metric_Value
    # We also keep Category for validation/plotting
    
    # Create a unique feature name for each combination
    df['Feature_Name'] = df['band'] + '_' + df['metric'] + '_Run' + df['Run'].astype(str)
    
    # 2. Pivot
    print("Pivoting data to wide format...")
    # Index: Subject, Columns: Feature_Name, Values: Metric_Value
    pivoted = df.pivot_table(index='Subject', columns='Feature_Name', values='Metric_Value')
    
    # Handle missing values if any (e.g. some subjects might miss a run)
    # For full_rest, we expect completeness.
    if pivoted.isnull().values.any():
        print(f"Warning: {pivoted.isnull().sum().sum()} missing values found. Imputing with column mean.")
        pivoted = pivoted.fillna(pivoted.mean())
        
    print(f"Feature matrix shape: {pivoted.shape}")
    
    # Get categories for validation
    categories = df[['Subject', 'Category']].drop_duplicates().set_index('Subject')
    # Align categories with pivoted index
    categories = categories.loc[pivoted.index]
    
    # 3. Standardization
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(pivoted.values)
    
    # 4. PCA
    print("Performing PCA (preserving 95% variance)...")
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Reduced shape: {X_pca.shape}")
    print(f"Number of components: {pca.n_components_}")
    
    # 5. Clustering
    print("Clustering (K-means, k=3)...")
    kmeans = KMeans(n_clusters=3, n_init=100, random_state=42)
    labels = kmeans.fit_predict(X_pca)
    
    # 6. Metrics
    sil = silhouette_score(X_pca, labels)
    ari = adjusted_rand_score(categories['Category'], labels)
    
    print(f"Silhouette Score: {sil:.4f}")
    print(f"Adjusted Rand Index: {ari:.4f}")
    
    # 7. Visualization
    # We plot the first 2 PCs from the reduction
    plt.figure(figsize=(10, 8))
    
    # Create DF for plotting
    plot_df = pd.DataFrame(X_pca[:, :2], columns=['PC1', 'PC2'], index=pivoted.index)
    plot_df['Category'] = categories['Category']
    plot_df['Cluster'] = labels
    
    # Decision Boundary (on first 2 PCs for visualization)
    # Note: K-means was trained on N components. We can't strictly draw boundaries on just 2 dims
    # unless we project/predict. But we can color the points.
    # To show meaningful regions, we can train a proxy classifier or just plot points.
    # Let's plot points for now with convex hulls or just standard scatter.
    
    # Scatter
    sns.scatterplot(data=plot_df, x='PC1', y='PC2', hue='Category', style='Cluster', 
                    palette={'Improved': 'limegreen', 'No Improvement': 'tomato', 'Worsened': 'dodgerblue'},
                    s=100, alpha=0.9)
    
    plt.title(f'Unsupervised Clustering (All Features)\nPCA (95% Var, {pca.n_components_} comps) -> K-Means\nARI={ari:.4f}, Sil={sil:.4f}')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, 'unsupervised_all_features_result.png')
    plt.savefig(out_file)
    print(f"Saved plot to {out_file}")

if __name__ == "__main__":
    run_analysis('results/full_rest/complete_dataset_with_behavioral_and_fits.csv', 'results/full_rest/clustering')
