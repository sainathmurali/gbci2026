import pandas as pd
import numpy as np
import os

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
            cat = 'Unchanged'
        results.append({'Subject': subject, 'Category': cat})
        
    return pd.DataFrame(results)

def main():
    project_root = "/home/aryansudeep/Documents/MI-BCI Dataset/Project_Revamp"
    behavioral_file = os.path.join(project_root, "data/dataset/Questionnaire_results_of_52_subjects.xlsx")
    
    df_perf, df_ease = load_behavioral_data(behavioral_file)
    if df_perf is None or df_ease is None: return
    
    df_cats = calculate_categories(df_perf)
    df_merged = df_ease.merge(df_cats, on='Subject', how='inner')
    
    categories = ['Improved', 'Unchanged', 'Worsened']
    runs = range(1, 6)
    
    di_results = []
    
    print("\n" + "="*60)
    print("DIFFICULTY INDEX (DI) ANALYSIS PER RUN AND GROUP")
    print("Formula: DI = (N_4,5 - N_1,2) / N")
    print("="*60)
    
    for cat in categories:
        df_cat = df_merged[df_merged['Category'] == cat]
        n_total = df_cat['Subject'].nunique()
        
        group_dis = []
        for run in runs:
            run_data = df_cat[df_cat['Run'] == run]['Ease_of_Imagination']
            n_45 = len(run_data[run_data.isin([4, 5])])
            n_12 = len(run_data[run_data.isin([1, 2])])
            n_run = len(run_data) # Total subjects in this run for this group
            
            di = (n_45 - n_12) / n_run if n_run > 0 else 0
            group_dis.append(di)
            
            di_results.append({
                'Category': cat,
                'Run': run,
                'N_4,5': n_45,
                'N_1,2': n_12,
                'N': n_run,
                'DI': di
            })
            
        # Fit slope across runs for this group
        slope, intercept = np.polyfit(list(runs), group_dis, 1)
        
        print(f"\nCohort: {cat} (N={n_total})")
        print(f"  DI per Run: {['{:.2f}'.format(x) for x in group_dis]}")
        print(f"  DI Slope:   {slope:.4f}")
        
    df_di = pd.DataFrame(di_results)
    output_dir = os.path.join(project_root, "results/questionnaire")
    os.makedirs(output_dir, exist_ok=True)
    df_di.to_csv(os.path.join(output_dir, "difficulty_index_results.csv"), index=False)
    print(f"\nFull DI table saved to {output_dir}")

if __name__ == "__main__":
    main()
