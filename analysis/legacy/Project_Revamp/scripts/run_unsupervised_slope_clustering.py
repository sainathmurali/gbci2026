import pandas as pd
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics import confusion_matrix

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
    parser = argparse.ArgumentParser(description='Unsupervised clustering of subject metric slopes.')
    parser.add_argument('--method', type=str, required=True, choices=['full_rest', 'epoched_rest', 'trialwise_rest'],
                        help='The rest method to analyze.')
    return parser.parse_args()

def main():
    args = parse_args()
    method = args.method
    
    input_file = f"results/{method}/explanation/subject_metric_slopes.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please run generate_slope_explanation.py first.")
        return

    output_dir = f"results/{method}/unsupervised_slopes"
    plot_dir = f"plots/{method}/unsupervised_slopes"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    print(f"Loading slope data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Identify metadata and feature columns
    metadata_cols = ['Subject', 'Category', 'Performance_Slope']
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    
    # Drop subjects with missing values (if any)
    initial_len = len(df)
    df = df.dropna(subset=feature_cols)
    if len(df) < initial_len:
        print(f"Dropped {initial_len - len(df)} subjects due to missing features.")

    if len(df) == 0:
        print("No data left for clustering.")
        return

    # Extract features and scale them
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # --- 1. Dimensionality Reduction (PCA) ---
    print(f"Applying PCA to reduce {len(feature_cols)} features...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    df['PCA1'] = X_pca[:, 0]
    df['PCA2'] = X_pca[:, 1]
    
    var_exp = pca.explained_variance_ratio_
    print(f"PCA explained variance: PC1={var_exp[0]:.2f}, PC2={var_exp[1]:.2f} (Total: {sum(var_exp):.2f})")
    
    # --- 2. K-Means Clustering ---
    # We expect 3 groups ideally based on behavioral categories
    n_clusters = 3
    print(f"Running K-Means (K={n_clusters})...")
    
    # Clustering on PCA components often yields more robust results with few samples
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_pca)
    
    # Map clusters intuitively based on Performance Slope to mimic True Categories
    # Highest performance average -> "Cluster_Improved"
    cluster_means = df.groupby('Cluster')['Performance_Slope'].mean().sort_values(ascending=False)
    mapping = {
        cluster_means.index[0]: 'K_Improved',
        cluster_means.index[1]: 'K_No_Improvement',
        cluster_means.index[2]: 'K_Worsened'
    }
    df['Mapped_Cluster'] = df['Cluster'].map(mapping)
    
    # --- 3. Evaluation ---
    ari = adjusted_rand_score(df['Category'], df['Mapped_Cluster'])
    sil_score = silhouette_score(X_pca, df['Cluster'])
    print(f"Adjusted Rand Index (Alignment with True Labels): {ari:.3f}")
    print(f"Silhouette Score (Cluster Quality): {sil_score:.3f}")
    
    # --- 4. Visualizations ---
    
    # A. Side-by-Side PCA Scatter Plot (True vs. K-Means)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Define color palettes for consistency
    true_palette = {'Improved': 'tab:green', 'No Improvement': 'tab:gray', 'Worsened': 'tab:red'}
    cluster_palette = {'K_Improved': 'tab:green', 'K_No_Improvement': 'tab:gray', 'K_Worsened': 'tab:red'}
    
    # Filter datasets to ignore missing categories if necessary
    cat_order = ['Improved', 'No Improvement', 'Worsened']
    df['Category'] = pd.Categorical(df['Category'], categories=cat_order, ordered=True)
    cluster_order = ['K_Improved', 'K_No_Improvement', 'K_Worsened']
    df['Mapped_Cluster'] = pd.Categorical(df['Mapped_Cluster'], categories=cluster_order, ordered=True)
    
    sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='Category', palette=true_palette, ax=axes[0], s=100, alpha=0.8)
    axes[0].set_title("True Behavioral Categories")
    axes[0].set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)")
    axes[0].grid(True, linestyle='--', alpha=0.6)
    
    sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='Mapped_Cluster', palette=cluster_palette, ax=axes[1], s=100, alpha=0.8)
    axes[1].set_title(f"Unsupervised K-Means Clusters\n(ARI: {ari:.2f}, Silhouette: {sil_score:.2f})")
    axes[1].set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)")
    axes[1].grid(True, linestyle='--', alpha=0.6)
    
    plt.suptitle(f"PCA Projection of Neural Slopes ({method})", fontsize=22, y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pca_kmeans_clusters.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # B. Confusion Matrix
    plt.figure(figsize=(8, 6))
    
    # Extract the string codes 
    y_true = df['Category'].astype(str)
    y_pred = df['Mapped_Cluster'].astype(str)
    
    # Map the true labels to have a K_ prefix locally just for the confusion_matrix 
    # to be able to compare apples to apples in the cluster_order space
    y_true_mapped = 'K_' + y_true.str.replace(' ', '_')
    
    cm = confusion_matrix(y_true_mapped, y_pred, labels=cluster_order)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=cluster_order, yticklabels=cat_order,
                annot_kws={'size': 16})
    plt.title(f"Pattern Match: True vs Unsupervised\n({method})", fontsize=16)
    plt.ylabel("True Behavioral Category")
    plt.xlabel("Unsupervised Neural Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "cluster_category_confusion.png"), dpi=300)
    plt.close()
    
    # Save results
    df.to_csv(os.path.join(output_dir, "subject_cluster_assignments.csv"), index=False)
    with open(os.path.join(output_dir, "clustering_metrics.txt"), "w") as f:
        f.write(f"Adjusted Rand Index: {ari:.4f}\n")
        f.write(f"Silhouette Score (PCA Space): {sil_score:.4f}\n")
        f.write(f"PCA Variance Explained: {sum(var_exp):.4f}\n")

    print(f"Results and plots saved to {output_dir} and {plot_dir}")

if __name__ == "__main__":
    main()
