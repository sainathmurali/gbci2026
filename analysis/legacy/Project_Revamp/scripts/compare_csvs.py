
import pandas as pd
import numpy as np
import os
import sys
from scipy.stats import spearmanr

# File Pairs (Old, New)
PAIRS = [
    {
        'method': 'Epoched Rest',
        'old': '../Single_Band_Project_Epoched_Rest/complete_dataset_with_behavioral_and_fits.csv',
        'new': 'results/epoched_rest/complete_dataset_with_behavioral_and_fits.csv'
    },
    {
        'method': 'Full Rest',
        'old': '../Single_Band_Project/complete_dataset_with_behavioral_and_fits.csv',
        'new': 'results/full_rest/complete_dataset_with_behavioral_and_fits.csv'
    },
    {
        'method': 'Trialwise Rest',
        'old': '../Single_Band_Project_PreCueRest/complete_dataset_with_behavioral_and_fits.csv',
        'new': 'results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv'
    }
]

def load_csv(path):
    if not os.path.exists(path):
        print(f"Error: File not found {path}")
        return None
    return pd.read_csv(path)

def compare_datasets():
    print("Comparing Old vs New Datasets...")
    print(f"{'Method':<20} | {'Metric':<20} | {'Band':<10} | {'MAE':<10} | {'Corr':<10} | {'N':<5}")
    print("-" * 90)

    for pair in PAIRS:
        method = pair['method']
        df_old = load_csv(pair['old'])
        df_new = load_csv(pair['new'])
        
        if df_old is None or df_new is None:
            continue
            
        # Clean col names if needed
        # Expected columns: Subject, Run, Metric_Value, band, metric
        
        # Merge on Subject, Run, Band, Metric
        # Rename Value columns
        df_old = df_old.rename(columns={'Metric_Value': 'Value_Old'})
        df_new = df_new.rename(columns={'Metric_Value': 'Value_New'})
        
        # Select common columns for merge keys
        keys = ['Subject', 'Run', 'band', 'metric']
        
        # Ensure types match
        for k in keys:
            df_old[k] = df_old[k].astype(str)
            df_new[k] = df_new[k].astype(str)
            
        merged = pd.merge(df_old, df_new, on=keys, how='inner')
        
        if merged.empty:
            print(f"{method:<20} | NO COMMON DATA FOUND")
            continue
            
        # Analyze per Metric and Band
        metrics = merged['metric'].unique()
        bands = merged['band'].unique()
        
        for metric in metrics:
            for band in bands:
                subset = merged[(merged['metric'] == metric) & (merged['band'] == band)]
                if len(subset) < 5: continue
                
                old_vals = subset['Value_Old']
                new_vals = subset['Value_New']
                
                mae = (old_vals - new_vals).abs().mean()
                corr, _ = spearmanr(old_vals, new_vals)
                
                # Highlight significant deviations
                mae_str = f"{mae:.4f}"
                if mae > 1e-5: mae_str += " *"
                
                print(f"{method:<20} | {metric:<20} | {band:<10} | {mae_str:<10} | {corr:.4f}     | {len(subset)}")

if __name__ == "__main__":
    compare_datasets()
