
import numpy as np
import pandas as pd
from scipy.stats import zscore

def find_best_band_for_subject(subject_id, all_bands_results):
    """
    Find the best frequency band for a single subject based on the highest
    mean 'left-right' class distinctiveness across all runs.
    """
    best_band = None
    max_distinctiveness = -1
    subject_key = f"{subject_id}distinct"
    band_scores = {}

    for band_name, distinctdict in all_bands_results.items():
        if subject_key in distinctdict:
            subject_data = distinctdict[subject_key]
            run_distinctiveness = []
            
            for run_key, run_data in subject_data.items():
                if band_name in run_data:
                    metric_dict = run_data[band_name].get('metrics', {})
                    lr_distinct = metric_dict.get('left-right', np.nan)
                    if not np.isnan(lr_distinct):
                        run_distinctiveness.append(lr_distinct)
            
            if run_distinctiveness:
                avg_distinctiveness = np.mean(run_distinctiveness)
                band_scores[band_name] = avg_distinctiveness
                if avg_distinctiveness > max_distinctiveness:
                    max_distinctiveness = avg_distinctiveness
                    best_band = band_name
                    
    return best_band, max_distinctiveness, band_scores

def aggregate_band_data(all_bands_results, band_name, subjects, runs=range(1, 6)):
    """Aggregate metrics for a specific band across all subjects and runs."""
    distinctdict = all_bands_results.get(band_name, {})
    if not distinctdict:
        return None

    # Initialize data structures
    metrics = {
        'distinct_lr': np.full((len(runs), len(subjects)), np.nan),
        'distinct_lrest': np.full((len(runs), len(subjects)), np.nan),
        'distinct_rrest': np.full((len(runs), len(subjects)), np.nan),
        'stability_left': np.full((len(runs), len(subjects)), np.nan),
        'stability_right': np.full((len(runs), len(subjects)), np.nan)
    }

    for idx, h in enumerate(subjects):
        k = f"{h}distinct" # Key format s1distinct vs 1distinct? original used integer
        # Check logic: single_band.py used f'{i}distinct' where i is int. 
        # But wait, utils.py puts 's01'. We should be consistent.
        # Original script: distinct_key = f'{i}distinct' (line 488).
        
        distinct_data = distinctdict.get(k, {})
        
        for i, run in enumerate(runs):
            run_str = str(run)
            if run_str in distinct_data and band_name in distinct_data[run_str]:
                vals = distinct_data[run_str][band_name]['metrics']
                metrics['distinct_lr'][i, idx] = vals.get('left-right', np.nan)
                metrics['distinct_lrest'][i, idx] = vals.get('left-rest', np.nan)
                metrics['distinct_rrest'][i, idx] = vals.get('right-rest', np.nan)
                metrics['stability_left'][i, idx] = vals.get('stability_left', np.nan)
                metrics['stability_right'][i, idx] = vals.get('stability_right', np.nan)

    return metrics

def calculate_zscores(metrics_df):
    """Calculate Z-scores of medians across runs."""
    medians = metrics_df.median(axis=1)
    return zscore(medians, nan_policy='omit')
