import pandas as pd
import numpy as np
import os
import argparse
from glob import glob

def load_behavioral_data(filepath):
    """
    Load and clean behavioral data from Excel.
    Returns DataFrame with columns: Subject, Run, Y_Reported_Performance
    """
    print(f"Loading behavioral data from {filepath}...")
    try:
        df = pd.read_excel(filepath, header=None, sheet_name='Sheet1')
        
        # Find header row (contains 's1')
        header_row_idx = df[df.eq('s1').any(axis=1)].index[0]
        headers = df.iloc[header_row_idx]
        
        # Find rows with 'BCI performance'
        # Matches "BCI perfromance", "BCI performance (accuracy)..."
        perf_rows = df[df[1].str.contains("BCI perfroma?nce|BCI performance", na=False, case=False, regex=True)]
        
        # Take first 5 runs (rows)
        # Assuming the rows come in order Run 1 to Run 5 (or more)
        # Use .iloc to get just the data rows (skipping descriptive headers if any mixed in)
        # In legacy script: all_bci_performance_rows.iloc[1:-1] was used for Run 1-5.
        # But looking at csv, Runs are 1-5.
        # Let's be robust: just take the first 5 rows found.
        if len(perf_rows) < 5:
             # Try stricter search if first failed to get enough
             perf_rows = df[df[1].str.contains(r"BCI performance \(accuracy\) expected\? \(%\)", na=False)]
             
        # In legacy script: all_bci_performance_rows.iloc[1:-1] was used for Run 1-5.
        # This means the FIRST row found is likely a header or description and should be skipped.
        # The legacy code takes indices 1, 2, 3, 4, 5 (up to -1 exclusive).
        # Let's replicate this exactly.
        
        if len(perf_rows) >= 6:
            # FIX: Reverting to legacy logic using iloc[1:6].
            # Row 18 is "Question 8" (Baseline/Expected?), while Rows 30+ are "Question 6" (Per-run).
            # Archive file confirms S01 slope is -2.0 (from [80, 70, 70, 70, 70]), not -3.0.
            perf_data = perf_rows.iloc[1:6] 
        else:
             # Fallback if fewer rows found
             print(f"Warning: Found only {len(perf_rows)} performance rows. Using all available after first.")
             perf_data = perf_rows.iloc[1:] if len(perf_rows) > 1 else perf_rows 

 
        
        # Extract subject columns
        # Find start of subjects (s1)
        start_col = headers[headers == 's1'].index[0]
        
 
        
        # Extract subject columns
        # Find start of subjects (s1)
        start_col = headers[headers == 's1'].index[0]
        
        # Subset data
        data = perf_data.iloc[:, start_col:].copy()
        data.columns = headers[start_col:].tolist()
        
        # Add Run column
        data['Run'] = range(1, 6) # Runs 1 to 5
        
        # Melt
        melted = data.melt(id_vars='Run', var_name='Subject', value_name='Y_Reported_Performance')
        
        # Normalize Subject names: s1 -> S01
        melted['Subject'] = melted['Subject'].astype(str).str.replace('s', '', case=False).str.zfill(2)
        melted['Subject'] = 'S' + melted['Subject']
        
        # --- EXCLUDE SUBJECTS MANUALLY REMOVED IN LEGACY ---
        # Notebook mentions: [16, 30, 31, 35, 45, 49]
        # And previously S17/S34 were mentioned.
        # Let's combine them into a consistent set of 'S' prefixed names.
        BAD_IDS = [16, 30, 31, 35, 45, 49]
        BLACKLIST = [f"S{str(i).zfill(2)}" for i in BAD_IDS]
        # Keep S17/S34 in the list if they are historically excluded as well.
        BLACKLIST.extend(['S17', 'S34'])
        
        melted = melted[~melted['Subject'].isin(BLACKLIST)]
        # ---------------------------------------------------
        
        # Convert performance to numeric
        melted['Y_Reported_Performance'] = pd.to_numeric(melted['Y_Reported_Performance'], errors='coerce')
        
        return melted.dropna()
        
    except Exception as e:
        print(f"Error loading behavioral data: {e}")
        return None

def calculate_fits(df_behavioral):
    """
    Calculate Slope and Category for each subject.
    Returns DataFrame: Subject, Slope, Category
    """
    results = []
    
    for subject, group in df_behavioral.groupby('Subject'):
        if len(group) < 2: continue
        
        # Polyfit Rank 1 (Linear)
        # x = Run, y = Performance
        slope, intercept = np.polyfit(group['Run'], group['Y_Reported_Performance'], 1)
        
        # Categorize
        # Use epsilon to handle floating point precision and match legacy behavior
        # Legacy treated -1.0 exactly as 'No Improvement' (likely due to < -1 check)
        # We enforce this with tolerance
        epsilon = 1e-9
        
        if slope > (1.0 + epsilon):
            cat = 'Improved'
        elif slope < (-1.0 - epsilon):
            cat = 'Worsened'
        else:
            cat = 'No Improvement'
            
        results.append({'Subject': subject, 'Slope': slope, 'Category': cat})
        
    return pd.DataFrame(results)

def melt_eeg_csv(filepath, metric, band):
    """
    Load wide-format EEG CSV and melt to long format.
    """
    try:
        df = pd.read_csv(filepath, index_col=0) # Index is Run 1, Run 2...
        
        # Melt
        # Index name might be empty or 'Run'
        df.index.name = 'Run_Index'
        df = df.reset_index()
        
        melted = df.melt(id_vars='Run_Index', var_name='Subject', value_name='Metric_Value')
        
        # Clean Run column: "Run 1" -> 1
        melted['Run'] = melted['Run_Index'].astype(str).str.extract(r'(\d+)').astype(int)
        
        melted['metric'] = metric
        melted['band'] = band
        
        return melted[['Subject', 'Run', 'Metric_Value', 'metric', 'band']]
        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Generate complete dataset CSV for a pipeline.")
    parser.add_argument('--method', required=True, help="Pipeline method name (e.g., epoched_rest)")
    args = parser.parse_args()
    
    results_dir = f"results/{args.method}"
    dataset_dir = "data/dataset"
    behavioral_file = os.path.join(dataset_dir, "Questionnaire_results_of_52_subjects.xlsx")
    output_file = os.path.join(results_dir, "complete_dataset_with_behavioral_and_fits.csv")
    
    if not os.path.exists(results_dir):
        print(f"Error: Results directory {results_dir} does not exist.")
        return
        
    if not os.path.exists(behavioral_file):
        print(f"Error: Behavioral file {behavioral_file} not found.")
        return
        
    # 1. Load Behavioral Data
    df_beh = load_behavioral_data(behavioral_file)
    if df_beh is None: return
    
    # 2. Calculate Fits
    df_fits = calculate_fits(df_beh)
    
    # 3. Merge Fits into Behavioral
    df_beh_fits = df_beh.merge(df_fits, on='Subject', how='left')
    
    # 4. Process EEG CSVs
    # Map filenames to metric names
    # distinct_lr_{band}.csv -> left-right
    # stability_left_{band}.csv -> stability_left
    
    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband', 'best_freq_band']
    metrics_map = {
        'distinct_lr': 'left-right',
        'distinct_lrest': 'left-rest',
        'distinct_rrest': 'right-rest',
        'stability_left': 'stability_left',
        'stability_right': 'stability_right'
    }
    
    eeg_dfs = []
    
    for band in bands:
        for prefix, metric_name in metrics_map.items():
            filename = f"{prefix}_{band}.csv"
            filepath = os.path.join(results_dir, filename)
            
            if os.path.exists(filepath):
                print(f"Processing {filename}...")
                df_eeg = melt_eeg_csv(filepath, metric_name, band)
                if df_eeg is not None:
                    eeg_dfs.append(df_eeg)
            else:
                # 'best' band files might correspond to 'best' band name, handled in list
                pass
                
    if not eeg_dfs:
        print("No EEG results found.")
        return
        
    df_eeg_all = pd.concat(eeg_dfs, ignore_index=True)
    
    # 5. Merge Everything
    # Inner join on Subject and Run
    final_df = df_eeg_all.merge(df_beh_fits, on=['Subject', 'Run'], how='inner')
    
    # 6. Save
    final_df.to_csv(output_file, index=False)
    print(f"\nSaved complete dataset to: {output_file}")
    print(f"Total Rows: {len(final_df)}")
    print(final_df.head())

if __name__ == "__main__":
    main()
