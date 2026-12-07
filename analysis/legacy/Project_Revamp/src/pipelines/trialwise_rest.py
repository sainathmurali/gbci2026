
import numpy as np
import mne
from joblib import Parallel, delayed
from tqdm import tqdm

from ..utils import load_checkpoint, save_checkpoint
from ..features import filter_raw_for_band, EEGcov
from ..metrics import calculate_distinctiveness, calculate_stability

def run_trialwise_rest_analysis(subjects, n_jobs=2, method_ckpt_dir='data/checkpoints/trialwise_rest', shared_ckpt_dir='data/checkpoints'):
    """
    Run the analysis using Trialwise Rest strategy (Pre-Trial Baseline).
    """
    print("--- Starting Trialwise Rest Analysis ---")
    
    band_freqs = {
        'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
        'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
    }
    
    all_bands_results = {}
    
    for band_name in band_freqs.keys():
        print(f"\nProcessing band: {band_name}")
        merged_distinctdict = load_checkpoint(f'distinctdict_{band_name}.pkl', checkpoint_dir=method_ckpt_dir) or {}
        
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(process_subject_trialwise_rest)(i, band_name, shared_ckpt_dir)
            for i in tqdm(subjects, desc=f"Subjects ({band_name})")
        )
        
        new_data_count = 0
        for res in results:
            if res:
                subject_key, subject_data = res
                merged_distinctdict[subject_key] = subject_data
                new_data_count += 1
        
        all_bands_results[band_name] = merged_distinctdict
        save_checkpoint(merged_distinctdict, f'distinctdict_{band_name}.pkl', checkpoint_dir=method_ckpt_dir)
        print(f"Finished processing {new_data_count} subjects for {band_name}.")
        
    return all_bands_results

def process_subject_trialwise_rest(i, band_name, shared_ckpt_dir):
    """
    Process a single subject for a single band using Trialwise Rest logic.
    """
    # Load Preprocessed Data
    raw_data = load_checkpoint(f"raw_data_s{i:02d}.pkl", checkpoint_dir=shared_ckpt_dir)
    if raw_data is None: return None
    
    # Check keys
    # Check keys
    if 'l' not in raw_data or 'r' not in raw_data: return None
    
    # Load Mat for Events
    try:
        mat_path = f'data/dataset/s{i:02d}.mat'
        from scipy.io import loadmat
        matData = loadmat(mat_path)
    except: return None
    
    epoch_covs = {'left': [], 'right': [], 'rest': []}
    
    # Process both Left and Right runs
    # For Trialwise, 'rest' comes from EACH trial's pre-cue period
    
    for key_in_ckpt, cond_name in [('l', 'imagery_left'), ('r', 'imagery_right')]:
        condition = cond_name
        cond_key = cond_name.replace('imagery_', '')
        raw = raw_data[key_in_ckpt]
        try: raw_filtered = filter_raw_for_band(raw, band_name)
        except: return None
        
        col = condition + '_event'
        if col not in matData['eeg'][0,0].dtype.names:
             col = 'imagery_event'
        event_arr = matData['eeg'][0,0][col].flatten()
        events = np.array([[jx, 0, 1] for jx in range(len(event_arr)) if event_arr[jx] == 1])
        if len(events) == 0: return None
        
        # 1. Imagery Epochs: 0 to 3s
        ep_img = mne.Epochs(raw_filtered, events, {'stimulus': 1}, tmin=-1.99, tmax=5, baseline=(-0.5, -0.01), preload=True, verbose=False)
        ep_img.crop(0, 3)
        img_data = ep_img.get_data() # [N, C, T]
        
        # 2. Rest Epochs: -1.5 to 0s
        # Note: No baseline correction for rest itself, or maybe baseline to itself? 
        # Standard: No baseline for raw covariance calculation usually, or centering.
        # Original code used: tmin=-1.5, tmax=0, baseline=None
        ep_rest = mne.Epochs(raw_filtered, events, {'stimulus': 1}, tmin=-1.5, tmax=0, baseline=None, preload=True, verbose=False)
        rest_data = ep_rest.get_data()
        
        # Store all
        if cond_key == 'left':
            epoch_covs['left'] = img_data
            epoch_covs['rest_from_left'] = rest_data
        else:
            epoch_covs['right'] = img_data
            epoch_covs['rest_from_right'] = rest_data

    # Helper to convert to covs
    info = raw_data['l'].info
    def to_cov(data_arr):
        if len(data_arr) == 0: return None
        covs = []
        for trial in data_arr:
             raw_tmp = mne.io.RawArray(trial, info, verbose=False)
             cov = EEGcov(raw_tmp)
             covs.append(cov[0])
        return np.array(covs)

    merged_data = {}
    trials_per_run = 20
    n_total = len(epoch_covs['left'])
    n_runs = (n_total // trials_per_run) + (1 if n_total % trials_per_run != 0 else 0)
    
    # LIMIT RUNS TO 5 (User Request)
    if n_runs > 5:
        n_runs = 5

    for r in range(1, n_runs + 1):
        start = (r-1)*trials_per_run
        end = r*trials_per_run
        
        left_run = epoch_covs['left'][start:end]
        rest_l_run = epoch_covs.get('rest_from_left', [])[start:end]
        
        right_run = epoch_covs['right'][start:end] if 'right' in epoch_covs else []
        rest_r_run = epoch_covs.get('rest_from_right', [])[start:end]
        
        # Combine rest from both left and right runs? 
        # Or just compare Left vs Rest(Left) and Right vs Rest(Right)?
        # Original code likely pooled them or treated them per run.
        # Let's pool all available rest for this run window
        rest_pool = []
        if len(rest_l_run) > 0: rest_pool.append(rest_l_run)
        if len(rest_r_run) > 0: rest_pool.append(rest_r_run)
        
        if not rest_pool: continue
        rest_run_combined = np.concatenate(rest_pool, axis=0)
        
        left_spd = to_cov(left_run)
        right_spd = to_cov(right_run)
        rest_spd = to_cov(rest_run_combined)
        
        # Metrics
        distinct_lr = calculate_distinctiveness(left_spd, right_spd)
        distinct_lrest = calculate_distinctiveness(left_spd, rest_spd)
        distinct_rrest = calculate_distinctiveness(right_spd, rest_spd)
        
        stab_l = calculate_stability(left_spd)
        stab_r = calculate_stability(right_spd)
        
        merged_data[str(r)] = {
            band_name: {
                'metrics': {
                    'left-right': distinct_lr,
                    'left-rest': distinct_lrest,
                    'right-rest': distinct_rrest,
                    'stability_left': stab_l,
                    'stability_right': stab_r
                },
                'covariances': {
                    'left': left_spd,
                    'right': right_spd,
                    'rest': rest_spd
                }
            }
        }

    return f"{i}distinct", merged_data
