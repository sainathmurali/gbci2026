
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def perform_clustering(df, n_clusters=3, random_state=42):
    """
    Performs K-means clustering on the provided dataframe.
    
    Args:
        df: Input DataFrame containing columns 'Subject', 'metric', 'band', 'Metric_Value', 'Category'.
        n_clusters: Number of clusters for K-means.
        random_state: Random state for reproducibility.
        
    Returns:
        dict: A dictionary containing:
            - 'pca_data': DataFrame with PC1, PC2, Subject, Category, Cluster.
            - 'kmeans_model': The fitted KMeans model.
            - 'pca_model': The fitted PCA model.
            - 'scaler': The fitted StandardScaler.
            - 'feature_columns': List of feature names used for clustering.
            - 'decision_boundary': A tuple (xx, yy, Z) for plotting decision boundaries.
    """
    from sklearn.metrics import silhouette_score, adjusted_rand_score

    # 1. Filter Data
    # Revert to 'broadband' and specific metrics for 2D clustering
    metrics_of_interest = ['left-rest', 'right-rest']
    filtered_df = df[
        (df['band'] == 'broadband') & 
        (df['metric'].isin(metrics_of_interest))
    ].copy()
    
    # 2. Reshape Data
    # aggregating by Subject and metric (taking mean if there are multiple runs per subject)
    pivoted_df = filtered_df.groupby(['Subject', 'metric'])['Metric_Value'].mean().unstack()
    
    # Ensure we have all columns
    missing_cols = [m for m in metrics_of_interest if m not in pivoted_df.columns]
    if missing_cols:
        raise ValueError(f"Data missing metrics for broadband: {missing_cols}")
        
    # Get categories (assuming category is constant per subject)
    subject_categories = df[['Subject', 'Category']].drop_duplicates().set_index('Subject')
    
    # Join features with category
    data_for_clustering = pivoted_df.join(subject_categories, how='inner')
    
    # 3. Standardization
    feature_cols = metrics_of_interest
    X = data_for_clustering[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. Clustering (Standard)
    # Reverting to standard K-means as per user request
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Compute Scores
    sil_score = silhouette_score(X_scaled, cluster_labels)
    # Mapping string categories to int for ARI is NOT strictly needed as ARI handles any labels,
    # but let's pass the raw strings.
    ari_score = adjusted_rand_score(data_for_clustering['Category'], cluster_labels)
    
    # 5. Dimensionality Reduction (PCA) -> 2D
    # Perform PCA for visualization alignment (and consistency with previous request for "PC1/PC2")
    # Even though input is 2D, PCA might rotate it to max variance axes.
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    
    # Prepare result dataframe
    result_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'], index=data_for_clustering.index)
    result_df['Category'] = data_for_clustering['Category']
    result_df['Cluster'] = cluster_labels
    result_df['Subject'] = data_for_clustering.index
    
    # 6. Generate Decision Boundary
    # Create meshgrid using PCA space
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # To predict, we need to transform back to scaled feature space?
    # NO. We clustered on X_scaled. 
    # Only if we cluster on PCA components would we predict on PCA components.
    # WAIT: Previous step (5D) clustered on PCA components.
    # This step (2D optimized) clusters on X_scaled features directly.
    # So to visualize decision boundary in PCA space, we must map PCA grid points -> Scaled Feature Space -> Predict
    
    mesh_points_pca = np.c_[xx.ravel(), yy.ravel()]
    mesh_points_scaled = pca.inverse_transform(mesh_points_pca)
    
    Z = kmeans.predict(mesh_points_scaled)
    Z = Z.reshape(xx.shape)

    return {
        'pca_data': result_df,
        'kmeans_model': kmeans,
        'pca_model': pca,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'decision_boundary': (xx, yy, Z),
        'scores': {'silhouette': sil_score, 'ari': ari_score}
    }

def perform_clustering_with_correlations(df, n_clusters=3, random_state=42):
    """
    Performs clustering using means and correlations with behavioral performance.
    
    Features:
    Features:
    1. Median Left-Rest
    2. Median Right-Rest
    3. Median Performance
    4. SpearmanCorr(Left-Rest, Performance)
    5. SpearmanCorr(Right-Rest, Performance)
    """
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from scipy.stats import pearsonr, spearmanr

    # 1. Filter Data (Broadband only)
    df_broadband = df[df['band'] == 'broadband'].copy()
    
    # We need to pivot to get runs as rows or lists per subject
    # Data is in long format: Subject, Run, Metric_Value, metric, ... Y_Reported_Performance
    
    subjects = df_broadband['Subject'].unique()
    features = []
    valid_subjects = []
    
    for sub in subjects:
        sub_df = df_broadband[df_broadband['Subject'] == sub]
        
        # Get vectors across runs
        # Ensure we sort by Run
        sub_df = sub_df.sort_values('Run')
        
        # We need specific metrics
        left_rest = sub_df[sub_df['metric'] == 'left-rest']
        right_rest = sub_df[sub_df['metric'] == 'right-rest']
        
        # Check if we have complete data (5 runs usually)
        if left_rest.empty or right_rest.empty:
            continue
            
        # Extract values
        # Performance is run-dependent (Y_Reported_Performance).
        l_runs = left_rest.set_index('Run')['Metric_Value']
        r_runs = right_rest.set_index('Run')['Metric_Value']
        p_runs = left_rest.set_index('Run')['Y_Reported_Performance'] # Performance is same for same run
        
        # Intersect indexes
        common_runs = l_runs.index.intersection(r_runs.index).intersection(p_runs.index)
        
        if len(common_runs) < 3: # Need at least 3 points for meaningful correlation
            continue
            
        vec_l = l_runs.loc[common_runs].values
        vec_r = r_runs.loc[common_runs].values
        vec_p = p_runs.loc[common_runs].values
        
        # Calculate features (Median)
        mean_l = np.median(vec_l)
        mean_r = np.median(vec_r)
        mean_p = np.median(vec_p)
        
        # Correlations (Spearman)
        if np.std(vec_l) == 0 or np.std(vec_p) == 0:
            corr_l = 0
        else:
            corr_l, _ = spearmanr(vec_l, vec_p)
            
        if np.std(vec_r) == 0 or np.std(vec_p) == 0:
            corr_r = 0
        else:
            corr_r, _ = spearmanr(vec_r, vec_p)
            
        features.append([mean_l, mean_r, mean_p, corr_l, corr_r])
        valid_subjects.append(sub)
        
    feature_cols = ['Median_Left', 'Median_Right', 'Median_Perf', 'Spearman_Left', 'Spearman_Right']
    X = np.array(features)
    
    # Create DataFrame for easy indexing
    data_for_clustering = pd.DataFrame(X, columns=feature_cols, index=valid_subjects)
    
    # Get Categories
    subject_categories = df[['Subject', 'Category']].drop_duplicates().set_index('Subject')
    data_for_clustering = data_for_clustering.join(subject_categories, how='inner')
    
    # Standardization
    X = data_for_clustering[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA -> 2D
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    
    # Clustering on PCA Components (User Request: "run once last with pca on clustering and keeping kmeans default parameters")
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X_pca)
    
    # Scores
    sil_score = silhouette_score(X_pca, cluster_labels) # Score on features used for clustering (PCA)
    ari_score = adjusted_rand_score(data_for_clustering['Category'], cluster_labels)
    
    # Reorder clusters to match categories for better visualization
    # Strategy: Assign each cluster to the category it is most populated by
    df_confusion = pd.DataFrame({'Category': data_for_clustering['Category'], 'Cluster': cluster_labels})
    confusion = df_confusion.groupby(['Cluster', 'Category']).size().unstack(fill_value=0)
    
    # Target order: Worsened (0), No Improvement (1), Improved (2)
    desired_order = ['Worsened', 'No Improvement', 'Improved']
    
    # Create mapping
    cluster_map = {}
    for cluster_id in range(n_clusters):
        if cluster_id in confusion.index:
            counts = confusion.loc[cluster_id]
            best_cat = counts.sort_values(ascending=False).index[0]
            cluster_map[cluster_id] = best_cat
        else:
             cluster_map[cluster_id] = 'Unknown'
             
    new_labels = np.zeros_like(cluster_labels)
    # We can't easily remap Z here because we need to re-predict Z using the reordered model? 
    # Or just remap Z values. Z values are just cluster IDs.
    
    map_trans = {}
    for old_id, cat in cluster_map.items():
        if cat in desired_order:
            new_id = desired_order.index(cat)
            map_trans[old_id] = new_id
        else:
            map_trans[old_id] = old_id
            
    for old_id, new_id in map_trans.items():
        new_labels[cluster_labels == old_id] = new_id

    # Update labels
    cluster_labels = new_labels

    # Result DF
    result_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'], index=data_for_clustering.index)
    result_df['Category'] = data_for_clustering['Category']
    result_df['Cluster'] = cluster_labels
    result_df['Subject'] = data_for_clustering.index
    
    # Decision Boundary
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    mesh_points_pca = np.c_[xx.ravel(), yy.ravel()]
    # Predict directly on PCA points since we clustered on PCA
    Z = kmeans.predict(mesh_points_pca)
    
    # Apply same remapping to Z
    Z_remapped = np.zeros_like(Z)
    for old_id, new_id in map_trans.items():
        Z_remapped[Z == old_id] = new_id
    Z = Z_remapped.reshape(xx.shape)
    
    return {
        'pca_data': result_df,
        'kmeans_model': kmeans,
        'pca_model': pca,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'decision_boundary': (xx, yy, Z),
        'scores': {'silhouette': sil_score, 'ari': ari_score},
        'clustering_data': data_for_clustering
    }
