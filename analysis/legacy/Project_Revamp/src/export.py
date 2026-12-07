
import os
import joblib
import numpy as np
from tqdm import tqdm

def save_combined_spd_data(all_bands_results, best_bands_per_subject, output_dir, output_filename='combined_spd_matrices.pkl'):
    """
    Extracts and saves SPD matrices from both fixed and best band analyses into a single file.
    """
    print(f"--- Preparing to save COMBINED SPD data ---")
    all_spd_data = []
    metric = 'EEGcov'

    # Fixed Bands
    for band_name, distinctdict in tqdm(all_bands_results.items(), desc="Fixed Bands"):
        for subject_key, subject_data in distinctdict.items():
            if 'distinct' not in subject_key: continue
            try:
                subject_id = int(subject_key.replace('distinct', ''))
            except ValueError:
                continue
                
            for run_num_str, run_data in subject_data.items():
                if band_name in run_data:
                    covs = run_data[band_name].get('covariances', {})
                    _extract_covs(covs, all_spd_data, subject_id, run_num_str, band_name, 'fixed')

    # Best Bands
    for subject_id, best_band in tqdm(best_bands_per_subject.items(), desc="Best Bands"):
        distinctdict = all_bands_results.get(best_band, {})
        subject_key = f"{subject_id}distinct"
        if subject_key in distinctdict:
            subject_data = distinctdict[subject_key]
            for run_num_str, run_data in subject_data.items():
                if best_band in run_data:
                    covs = run_data[best_band].get('covariances', {})
                    _extract_covs(covs, all_spd_data, subject_id, run_num_str, best_band, 'best')

    if all_spd_data:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, output_filename)
        joblib.dump(all_spd_data, save_path)
        print(f"Saved {len(all_spd_data)} matrices to {save_path}")
    else:
        print("No SPD data found.")

def _extract_covs(covs, list_out, sub_id, run, band, analysis_type):
    """Helper to extract covariances for left, right, rest."""
    for cond in ['left', 'right']:
        if covs.get(cond) is not None:
            for mat in covs[cond]:
                if isinstance(mat, np.ndarray):
                    list_out.append({
                        'subject': f'S{sub_id:02d}', 'run': int(run),
                        'condition': cond, 'freq_pair': band,
                        'metric': 'EEGcov', 'analysis_type': analysis_type,
                        'spd_matrix': mat
                    })
    
    # Rest might be 3D array or None
    rest_cov = covs.get('rest')
    if rest_cov is not None and rest_cov.ndim == 3:
        for mat in rest_cov:
             if isinstance(mat, np.ndarray):
                    list_out.append({
                        'subject': f'S{sub_id:02d}', 'run': int(run),
                        'condition': 'rest', 'freq_pair': band,
                        'metric': 'EEGcov', 'analysis_type': analysis_type,
                        'spd_matrix': mat
                    })
