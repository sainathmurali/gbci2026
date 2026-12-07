import pandas as pd
import numpy as np
from scipy import stats
import os
from statsmodels.stats.multitest import multipletests

def load_behavioral_data(filepath):
    """
    Load and clean behavioral data from Excel.
    """
    print(f"Loading behavioral data from {filepath}...")
    try:
        df = pd.read_excel(filepath, header=None, sheet_name='Sheet1')
        
        # Find header row (contains 's1')
        header_row_idx = df[df.eq('s1').any(axis=1)].index[0]
        headers = df.iloc[header_row_idx]
        
        # Find rows with 'BCI performance'
        perf_rows = df[df[1].str.contains("BCI perfroma?nce|BCI performance", na=False, case=False, regex=True)]
        
        if len(perf_rows) >= 6:
            perf_data_rows = perf_rows.iloc[1:6]
            ease_indices = perf_data_rows.index - 2
            ease_data_rows = df.loc[ease_indices]
        else:
            print(f"Warning: Found fewer than 6 performance rows ({len(perf_rows)}).")
            return None, None

        start_col = headers[headers == 's1'].index[0]
        subject_headers = headers[start_col:].tolist()
        
        def extract_and_melt(data_rows, value_name):
            data = data_rows.iloc[:, start_col:].copy()
            data.columns = subject_headers
            data['Run'] = range(1, 6)
            melted = data.melt(id_vars='Run', var_name='Subject', value_name=value_name)
            
            melted['Subject'] = melted['Subject'].astype(str).str.replace('s', '', case=False).str.zfill(2)
            melted['Subject'] = 'S' + melted['Subject']
            
            BLACKLIST = ['S17', 'S34'] 
            melted = melted[~melted['Subject'].isin(BLACKLIST)]
            
            melted[value_name] = pd.to_numeric(melted[value_name], errors='coerce')
            return melted.dropna()

        df_perf = extract_and_melt(perf_data_rows, 'Y_Reported_Performance')
        df_ease = extract_and_melt(ease_data_rows, 'Ease_of_Imagination')
        
        return df_perf, df_ease
        
    except Exception as e:
        print(f"Error loading behavioral data: {e}")
        return None, None

def calculate_categories(df_perf):
    """
    Categorize subjects based on PERFORMANCE slope.
    """
    results = []
    for subject, group in df_perf.groupby('Subject'):
        if len(group) < 2: continue
        slope, intercept = np.polyfit(group['Run'], group['Y_Reported_Performance'], 1)
        
        epsilon = 1e-9
        if slope > (1.0 + epsilon):
            cat = 'Improved'
        elif slope < (-1.0 - epsilon):
            cat = 'Worsened'
        else:
            cat = 'No Improvement'
        results.append({'Subject': subject, 'Category': cat})
        
    return pd.DataFrame(results)

def perform_posthoc(df, value_col, group_col):
    """
    Pairwise Mann-Whitney U with Holm correction.
    """
    groups = df[group_col].unique()
    pairs = []
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            pairs.append((groups[i], groups[j]))
            
    p_values = []
    for g1, g2 in pairs:
        v1 = df[df[group_col] == g1][value_col]
        v2 = df[df[group_col] == g2][value_col]
        stat, p = stats.mannwhitneyu(v1, v2, alternative='two-sided')
        p_values.append(p)
        
    reject, p_corrected, _, _ = multipletests(p_values, method='holm')
    
    results = []
    for i, (g1, g2) in enumerate(pairs):
        results.append({
            'Comparison': f"{g1} vs {g2}",
            'p-value (raw)': p_values[i],
            'p-value (Holm)': p_corrected[i],
            'Significant': reject[i]
        })
    return pd.DataFrame(results)

def main():
    project_root = "/home/aryansudeep/Documents/MI-BCI Dataset/Project_Revamp"
    behavioral_file = os.path.join(project_root, "data/dataset/Questionnaire_results_of_52_subjects.xlsx")
    if not os.path.exists(behavioral_file):
        print(f"Error: {behavioral_file} not found.")
        return

    df_perf, df_ease = load_behavioral_data(behavioral_file)
    if df_perf is None or df_ease is None: return
    
    df_cats = calculate_categories(df_perf)
    df_merged = df_ease.merge(df_cats, on='Subject', how='inner')

    # Step 1: Convert to Centered Difficulty
    # Difficulty_centered = Likert - 3
    df_merged['Difficulty'] = df_merged['Ease_of_Imagination'] - 3

    # Step 2: Compute Subject-wise Metrics
    subject_stats = []
    for (subject, cat), group in df_merged.groupby(['Subject', 'Category']):
        runs = group['Run'].values
        diffs = group['Difficulty'].values
        
        # Analysis A: Slope (Perceptual Adaptation)
        slope, _ = np.polyfit(runs, diffs, 1)
        
        # Analysis B: Mean (Persistent Subjective State)
        mean_diff = np.mean(diffs)
        
        subject_stats.append({
            'Subject': subject,
            'Category': cat,
            'Difficulty_Slope': slope,
            'Mean_Difficulty': mean_diff
        })
    
    df_stats = pd.DataFrame(subject_stats)
    
    print("\n" + "="*50)
    print("ANALYSIS A: DIFFICULTY SLOPE (Perceptual Adaptation)")
    print("="*50)
    
    # Kruskal-Wallis
    # Order categories consistently
    cat_order = ['Improved', 'No Improvement', 'Worsened']
    groups = [df_stats[df_stats['Category'] == c]['Difficulty_Slope'] for c in cat_order]
    stat, p_kw = stats.kruskal(*groups)
    
    print(f"Kruskal-Wallis H-test: H={stat:.4f}, p={p_kw:.4f}")
    
    # Descriptives
    desc_slope = df_stats.groupby('Category')['Difficulty_Slope'].agg(['mean', 'std', 'median']).reindex(cat_order)
    print("\nDescriptive Statistics (Slope):")
    print(desc_slope)
    
    if p_kw < 0.05:
        print("\nSignificant Kruskal-Wallis. Performing Post-hoc Mann-Whitney U (Holm corrected):")
        posthoc_slope = perform_posthoc(df_stats, 'Difficulty_Slope', 'Category')
        print(posthoc_slope)
    else:
        print("\nKruskal-Wallis not significant for Difficulty Slope.")

    print("\n" + "="*50)
    print("ANALYSIS B: MEAN DIFFICULTY (Persistent Subjective State)")
    print("="*50)
    
    # Kruskal-Wallis
    groups_mean = [df_stats[df_stats['Category'] == c]['Mean_Difficulty'] for c in cat_order]
    stat_mean, p_kw_mean = stats.kruskal(*groups_mean)
    
    print(f"Kruskal-Wallis H-test: H={stat_mean:.4f}, p={p_kw_mean:.4f}")
    
    # Descriptives
    desc_mean = df_stats.groupby('Category')['Mean_Difficulty'].agg(['mean', 'std', 'median']).reindex(cat_order)
    print("\nDescriptive Statistics (Mean Difficulty):")
    print(desc_mean)
    
    if p_kw_mean < 0.05:
        print("\nSignificant Kruskal-Wallis. Performing Post-hoc Mann-Whitney U (Holm corrected):")
        posthoc_mean = perform_posthoc(df_stats, 'Mean_Difficulty', 'Category')
        print(posthoc_mean)
    else:
        print("\nKruskal-Wallis not significant for Mean Difficulty.")

    # Save results
    output_dir = os.path.join(project_root, "results/questionnaire")
    os.makedirs(output_dir, exist_ok=True)
    df_stats.to_csv(os.path.join(output_dir, "subject_questionnaire_metrics.csv"), index=False)
    
    # Save descriptive table
    summary_stats = pd.concat([desc_slope, desc_mean], keys=['Slope', 'Mean'], axis=1)
    summary_stats.to_csv(os.path.join(output_dir, "group_questionnaire_summary.csv"))
    
    print(f"\nResults saved to {output_dir}")

if __name__ == "__main__":
    main()
