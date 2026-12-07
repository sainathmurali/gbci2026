
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import zscore
import os

from .analysis import find_best_band_for_subject
from .export import save_combined_spd_data

def run_post_processing(all_bands_results, subjects, band_freqs, method_name, plots_dir, results_dir):
    """
    Perform the final steps of the analysis pipeline:
    1. Find best frequency band per subject.
    2. Aggregate metrics and plot Z-scores for fixed bands.
    3. Aggregate metrics and plot Z-scores for best bands.
    4. Export SPD matrices for classification.
    """
    print("\n--- Starting Post-Processing ---")
    
    # Define runs based on assumptions or pass as arg (Standard assumed to be 1-6 usually, but varies)
    # In single_band.py, `runs` was defined earlier. Let's assume standard 1 to 6 or discover from data.
    # We'll discover max runs from data to be safe.
    max_run = 0
    for band_data in all_bands_results.values():
        for subj_data in band_data.values():
            for run_key in subj_data.keys():
                if run_key.isdigit():
                    max_run = max(max_run, int(run_key))
    if max_run == 0: max_run = 6 # Default fallback
    runs = list(range(1, max_run + 1))
    
    # 1. Find Best Frequency Band
    print("Finding best frequency band for each subject...")
    best_bands_per_subject = {}
    for subject_id in subjects:
        best_band, max_dist, _ = find_best_band_for_subject(subject_id, all_bands_results)
        if best_band:
            best_bands_per_subject[subject_id] = best_band
            print(f"Subject {subject_id}: Best band is {best_band} (Distinctiveness: {max_dist:.4f})")
        else:
            print(f"Subject {subject_id}: No best band found.")

    # Prepare output directories
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # 2. Fixed Band Aggregation & Plotting
    for band_name, distinctdict in all_bands_results.items():
        if not distinctdict: continue
        
        print(f"Aggregating for {band_name}...")
        
        # Init arrays [runs x subjects]
        d_lr = np.full((len(runs), len(subjects)), np.nan)
        d_lrest = np.full((len(runs), len(subjects)), np.nan)
        d_rrest = np.full((len(runs), len(subjects)), np.nan)
        s_l = np.full((len(runs), len(subjects)), np.nan)
        s_r = np.full((len(runs), len(subjects)), np.nan)
        
        for s_idx, subj_id in enumerate(subjects):
            key = f"{subj_id}distinct"
            subj_data = distinctdict.get(key, {})
            
            for r_idx, run in enumerate(runs):
                run_key = str(run)
                if run_key in subj_data and band_name in subj_data[run_key]:
                    m = subj_data[run_key][band_name]['metrics']
                    d_lr[r_idx, s_idx] = float(m.get('left-right', np.nan))
                    d_lrest[r_idx, s_idx] = float(m.get('left-rest', np.nan))
                    d_rrest[r_idx, s_idx] = float(m.get('right-rest', np.nan))
                    s_l[r_idx, s_idx] = float(m.get('stability_left', np.nan))
                    s_r[r_idx, s_idx] = float(m.get('stability_right', np.nan))
        
        # Save CSVs
        cols = [f'S{s:02d}' for s in subjects]
        idx_lbls = [f'Run {r}' for r in runs]
        
        pd.DataFrame(d_lr, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/distinct_lr_{band_name}.csv')
        pd.DataFrame(d_lrest, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/distinct_lrest_{band_name}.csv')
        pd.DataFrame(d_rrest, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/distinct_rrest_{band_name}.csv')
        pd.DataFrame(s_l, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/stability_left_{band_name}.csv')
        pd.DataFrame(s_r, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/stability_right_{band_name}.csv')

        # Z-Score Plotting
        med_lr = pd.DataFrame(d_lr).median(axis=1)
        med_lrest = pd.DataFrame(d_lrest).median(axis=1)
        med_rrest = pd.DataFrame(d_rrest).median(axis=1)
        med_sl = pd.DataFrame(s_l).median(axis=1)
        med_sr = pd.DataFrame(s_r).median(axis=1)
        
        z_lr = zscore(med_lr, nan_policy='omit')
        z_lrest = zscore(med_lrest, nan_policy='omit')
        z_rrest = zscore(med_rrest, nan_policy='omit')
        z_sl = zscore(med_sl, nan_policy='omit')
        z_sr = zscore(med_sr, nan_policy='omit')
        
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.figure(figsize=(12, 6))
        plt.plot(runs, z_lr, '-o', label='Left-Right', color='#7f7f7f')
        plt.plot(runs, z_lrest, '-s', label='Left-Rest', color='#bcbd22')
        plt.plot(runs, z_rrest, '-^', label='Right-Rest', color='#17becf')
        plt.plot(runs, z_sl, '-d', label='Stab Left', color='#ff9896')
        plt.plot(runs, z_sr, '-p', label='Stab Right', color='#e377c2')
        plt.title(f'Z-Scored Metrics Across Runs ({band_name})', fontsize=16)
        plt.xlabel('Run', fontsize=12)
        plt.ylabel('Z-Scored Value', fontsize=12)
        plt.xticks(runs)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f'{plots_dir}/zscore_plot_{band_name}.png')
        plt.close()

    # 3. Best Band Distribution Plot
    best_counts = pd.Series(best_bands_per_subject).value_counts().reindex(band_freqs.keys(), fill_value=0)
    plt.figure(figsize=(10,6))
    best_counts.plot(kind='bar')
    plt.title('Distribution of Best Frequency Bands')
    plt.savefig(f'{plots_dir}/best_band_distribution.png')
    plt.close()
    
    # 4. Best Band Aggregations & Plot
    b_lr = np.full((len(runs), len(subjects)), np.nan)
    b_lrest = np.full((len(runs), len(subjects)), np.nan)
    b_rrest = np.full((len(runs), len(subjects)), np.nan)
    b_sl = np.full((len(runs), len(subjects)), np.nan)
    b_sr = np.full((len(runs), len(subjects)), np.nan)
    
    for s_idx, subj_id in enumerate(subjects):
        best_band_name = best_bands_per_subject.get(subj_id)
        if not best_band_name: continue
        
        subj_data = all_bands_results.get(best_band_name, {}).get(f"{subj_id}distinct", {})
        
        for r_idx, run in enumerate(runs):
            run_key = str(run)
            if run_key in subj_data and best_band_name in subj_data[run_key]:
                 m = subj_data[run_key][best_band_name]['metrics']
                 b_lr[r_idx, s_idx] = float(m.get('left-right', np.nan))
                 b_lrest[r_idx, s_idx] = float(m.get('left-rest', np.nan))
                 b_rrest[r_idx, s_idx] = float(m.get('right-rest', np.nan))
                 b_sl[r_idx, s_idx] = float(m.get('stability_left', np.nan))
                 b_sr[r_idx, s_idx] = float(m.get('stability_right', np.nan))
                 
    # Plotting for best bands
    # Save CSVs
    cols = [f'S{s:02d}' for s in subjects]
    idx_lbls = [f'Run {r}' for r in runs]
    
    pd.DataFrame(b_lr, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/distinct_lr_best_freq_band.csv')
    pd.DataFrame(b_lrest, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/distinct_lrest_best_freq_band.csv')
    pd.DataFrame(b_rrest, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/distinct_rrest_best_freq_band.csv')
    pd.DataFrame(b_sl, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/stability_left_best_freq_band.csv')
    pd.DataFrame(b_sr, index=idx_lbls, columns=cols).to_csv(f'{results_dir}/stability_right_best_freq_band.csv')
    
    # Calculate medians and Z-scores
    med_b_lr = pd.DataFrame(b_lr).median(axis=1)
    med_b_lrest = pd.DataFrame(b_lrest).median(axis=1)
    med_b_rrest = pd.DataFrame(b_rrest).median(axis=1)
    med_b_sl = pd.DataFrame(b_sl).median(axis=1)
    med_b_sr = pd.DataFrame(b_sr).median(axis=1)
    
    z_b_lr = zscore(med_b_lr, nan_policy='omit')
    z_b_lrest = zscore(med_b_lrest, nan_policy='omit')
    z_b_rrest = zscore(med_b_rrest, nan_policy='omit')
    z_b_sl = zscore(med_b_sl, nan_policy='omit')
    z_b_sr = zscore(med_b_sr, nan_policy='omit')
    
    plt.figure(figsize=(12, 6))
    plt.plot(runs, z_b_lr, '-o', label='Left-Right', color='#7f7f7f')
    plt.plot(runs, z_b_lrest, '-s', label='Left-Rest', color='#bcbd22')
    plt.plot(runs, z_b_rrest, '-^', label='Right-Rest', color='#17becf')
    plt.plot(runs, z_b_sl, '-d', label='Stab Left', color='#ff9896')
    plt.plot(runs, z_b_sr, '-p', label='Stab Right', color='#e377c2')
    plt.title(f'Z-Scored Metrics Across Runs (Best Band Per Subject)', fontsize=16)
    plt.xlabel('Run', fontsize=12)
    plt.ylabel('Z-Scored Value', fontsize=12)
    plt.xticks(runs)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{plots_dir}/zscore_plot_best.png')
    plt.close()
    
    # 5. Export SPD
    save_combined_spd_data(all_bands_results, best_bands_per_subject, f'{results_dir}/combined_spd.pkl')
