
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.stats import linregress
import os

def run_analysis(input_path, output_dir):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # We want to calculate the SLOPE of each metric over runs for each subject
    # Feature: Slope of (Band + Metric) over Run
    
    # 1. Identify unique Band-Metric combinations
    bands = df['band'].unique()
    metrics = df['metric'].unique()
    subjects = df['Subject'].unique()
    
    print(f"Bands: {bands}")
    print(f"Metrics: {metrics}")
    
    features = []
    valid_subjects = []
    categories = []
    
    print("Calculating metric trajectories (slopes)...")
    
    for sub in subjects:
        sub_df = df[df['Subject'] == sub]
        
        # Check if subject has enough runs to calculate meaningful slope
        runs = sub_df['Run'].unique()
        if len(runs) < 3:
            # Skip subjects with too few runs for slope? Or allow 2?
            # Linregress works with 2 points but it is noisy.
            # Let's assume most have 5.
            if len(runs) < 2:
                print(f"Skipping {sub}: Not enough runs ({len(runs)})")
                continue
                
        # Get category (take first, as it should be constant)
        cat = sub_df['Category'].iloc[0]
        
        sub_features = []
        feature_names = []
        
        for band in bands:
            for metric in metrics:
                # Filter specific combo
                combo_df = sub_df[(sub_df['band'] == band) & (sub_df['metric'] == metric)]
                
                # Sort by run
                combo_df = combo_df.sort_values('Run')
                
                # We need x=Run, y=Metric_Value
                x = combo_df['Run'].values
                y = combo_df['Metric_Value'].values
                
                if len(x) < 2:
                    slope = 0 # Default to 0 change if insufficient data
                else:
                    # Calculate slope
                    res = linregress(x, y)
                    slope = res.slope
                    
                    # Handle NaNs (e.g. constant y or x)
                    if np.isnan(slope):
                        slope = 0
                        
                sub_features.append(slope)
                feature_names.append(f"{band}_{metric}_slope")
        
        features.append(sub_features)
        valid_subjects.append(sub)
        categories.append(cat)
        
    # Create Feature Matrix
    X = np.array(features)
    feature_names = feature_names # From last loop, should be same for all
    
    print(f"Feature matrix shape: {X.shape}")
    
    # 2. Standardization
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. PCA (for visualization and potential noise reduction)
    # Let's keep 95% variance primarily for visual checks
    print("Performing PCA (preserving 95% variance)...")
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Reduced shape: {X_pca.shape}")
    print(f"Number of components: {pca.n_components_}")
    
    # 4. Clustering
    print("Clustering (K-means, k=3)...")
    kmeans = KMeans(n_clusters=3, n_init=100, random_state=42)
    labels = kmeans.fit_predict(X_pca) # Clustering on PCA-reduced slopes
    
    # 5. Metrics
    sil = silhouette_score(X_pca, labels)
    ari = adjusted_rand_score(categories, labels)
    
    print(f"Silhouette Score: {sil:.4f}")
    print(f"Adjusted Rand Index: {ari:.4f}")
    
    # 6. Visualization
    plt.figure(figsize=(10, 8))
    
    # Create DF for plotting
    plot_df = pd.DataFrame(X_pca[:, :2], columns=['PC1', 'PC2'])
    plot_df['Subject'] = valid_subjects
    plot_df['Category'] = categories
    plot_df['Cluster'] = labels
    
    # Scatter
    sns.scatterplot(data=plot_df, x='PC1', y='PC2', hue='Category', style='Cluster', 
                    palette={'Improved': 'limegreen', 'No Improvement': 'tomato', 'Worsened': 'dodgerblue'},
                    s=100, alpha=0.9)
    
    plt.title(f'Metric Trajectory Clustering (Neural Adaptation)\nFeatures: Slopes of {len(bands)} Bands x {len(metrics)} Metrics\nARI={ari:.4f}, Sil={sil:.4f}')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, 'metric_trajectory_clustering_result.png')
    plt.savefig(out_file)
    print(f"Saved plot to {out_file}")
    
    # Save features for inspection
    feature_df = pd.DataFrame(X, columns=feature_names, index=valid_subjects)
    feature_df['Category'] = categories
    feature_csv = os.path.join(output_dir, 'trajectory_features.csv')
    feature_df.to_csv(feature_csv)
    print(f"Saved trajectory features to {feature_csv}")

if __name__ == "__main__":
    run_analysis('results/full_rest/complete_dataset_with_behavioral_and_fits.csv', 'results/full_rest/clustering')
