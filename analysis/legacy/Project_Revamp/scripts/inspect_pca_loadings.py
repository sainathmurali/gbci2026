
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

# Ensure we can import from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def analyze_clustering_drivers(input_path):
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Re-implement feature calculation locally to inspect
    df_broadband = df[df['band'] == 'broadband'].copy()
    subjects = df_broadband['Subject'].unique()
    features = []
    valid_subjects = []
    categories = []
    
    for sub in subjects:
        sub_df = df_broadband[df_broadband['Subject'] == sub]
        sub_df = sub_df.sort_values('Run')
        
        left_rest = sub_df[sub_df['metric'] == 'left-rest']
        right_rest = sub_df[sub_df['metric'] == 'right-rest']
        
        if left_rest.empty or right_rest.empty:
            continue
            
        l_runs = left_rest.set_index('Run')['Metric_Value']
        r_runs = right_rest.set_index('Run')['Metric_Value']
        p_runs = left_rest.set_index('Run')['Y_Reported_Performance']
        
        common_runs = l_runs.index.intersection(r_runs.index).intersection(p_runs.index)
        if len(common_runs) < 3:
            continue
            
        vec_l = l_runs.loc[common_runs].values
        vec_r = r_runs.loc[common_runs].values
        vec_p = p_runs.loc[common_runs].values
        
        # Features
        med_l = np.median(vec_l)
        med_r = np.median(vec_r)
        med_p = np.median(vec_p)
        
        if np.std(vec_l) == 0 or np.std(vec_p) == 0: corr_l = 0
        else: corr_l, _ = spearmanr(vec_l, vec_p)
            
        if np.std(vec_r) == 0 or np.std(vec_p) == 0: corr_r = 0
        else: corr_r, _ = spearmanr(vec_r, vec_p)
        
        # Get category
        cat = sub_df['Category'].iloc[0]
        
        features.append([med_l, med_r, med_p, corr_l, corr_r])
        valid_subjects.append(sub)
        categories.append(cat)
        
    feature_cols = ['Median_Left', 'Median_Right', 'Median_Perf', 'Spearman_Left', 'Spearman_Right']
    X = np.array(features)
    y = np.array(categories)
    
    # 1. Inspect Feature Distributions by Category
    feat_df = pd.DataFrame(X, columns=feature_cols)
    feat_df['Category'] = y
    
    print("\n--- Feature Means by Category ---")
    pd.set_option('display.max_columns', None)
    print(feat_df.groupby('Category').mean())
    
    # Check Slope column
    print("\n--- Correlation with 'Slope' Column in CSV ---")
    # We need to map subjects back to Slope
    slope_map = df_broadband[['Subject', 'Slope']].drop_duplicates().set_index('Subject')['Slope']
    feat_df['Slope_CSV'] = feat_df.index.map(lambda i: slope_map.get(valid_subjects[i]))
    
    # Calculate correlation of our features with the Slope column
    print(feat_df.corr()['Slope_CSV'])

    # 2. PCA Loadings
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_scaled)
    
    print("\n--- PCA Loadings ---")
    loadings = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=feature_cols)
    print(loadings)
    
    print("\n--- Exact Variance Explained ---")
    print(pca.explained_variance_ratio_)

if __name__ == "__main__":
    analyze_clustering_drivers('results/full_rest/complete_dataset_with_behavioral_and_fits.csv')
