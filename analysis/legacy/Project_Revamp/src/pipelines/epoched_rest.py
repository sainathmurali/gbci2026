
import numpy as np
import mne
from joblib import Parallel, delayed
from tqdm import tqdm

# Relative imports from src packaging
from ..utils import load_checkpoint, save_checkpoint, validate_raw
from ..preprocessing import preprocess_raw
from ..features import epoch_data, filter_raw_for_band, EEGcov
from ..metrics import calculate_distinctiveness, calculate_stability

def run_epoched_rest_analysis(subjects, n_jobs=2, method_ckpt_dir='data/checkpoints/epoched_rest', shared_ckpt_dir='data/checkpoints'):
    """
    Run the analysis using Epoched Rest strategy.
    
    1. Preprocess data (or load checkpoints).
    2. Epoch Rest data into 3s chunks.
    3. Calculate Distinctiveness (L-R, L-Rest, R-Rest) and Stability.
    """
    print("--- Starting Epoched Rest Analysis ---")
    
    # 1. Preprocessing and loading is handled inside process_subject_epoched_rest
    # or by checking for existing checkpoints.
    
    band_freqs = {
        'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
        'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
    }
    
    all_bands_results = {}
    
    for band_name in band_freqs.keys():
        print(f"\nProcessing band: {band_name}")
        # Load existing results if available
        merged_distinctdict = load_checkpoint(f'distinctdict_{band_name}.pkl', checkpoint_dir=method_ckpt_dir) or {}
        
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(process_subject_epoched_rest)(i, band_name, shared_ckpt_dir)
            for i in tqdm(subjects, desc=f"Subjects ({band_name})")
        )
        
        new_data_count = 0
        for res in results:
            if res:
                subject_key, subject_data = res
                merged_distinctdict[subject_key] = subject_data
                new_data_count += 1
        
        all_bands_results[band_name] = merged_distinctdict
        # Save the complete, updated checkpoint for this *band*
        save_checkpoint(merged_distinctdict, f'distinctdict_{band_name}.pkl', checkpoint_dir=method_ckpt_dir)
        print(f"Finished processing {new_data_count} subjects for {band_name}.")
        
    return all_bands_results

def process_subject_epoched_rest(i, band_name, shared_ckpt_dir):
    """
    Process a single subject for a single band using Epoched Rest logic.
    """
    # Retrieve preprocessed data
    raw_data = load_checkpoint(f"raw_data_s{i:02d}.pkl", checkpoint_dir=shared_ckpt_dir)
    
    if raw_data is None:
        # If no checkpoint, we would typically run preprocessing here.
        # For this revamp, we assume checkpoints exist as migrated.
        print(f"Subject {i}: No raw data checkpoint found. Skipping.")
        return None

    distinct_run = {}
    
    # Check if necessary keys exist
    if 'l' not in raw_data or raw_data['l'] is None:
        return None
    if 'r' not in raw_data or raw_data['r'] is None:
        return None
    if 'rest' not in raw_data or raw_data['rest'] is None:
        return None
    
    # 1. Process Imagery (Left/Right)
    # Filter -> Epoch -> Covariance

    
    # We need to replicate the mat loading logic.
    # Assuming dataset is at Project_Revamp/data/dataset
    try:
        mat_path = f'data/dataset/s{i:02d}.mat'
        from scipy.io import loadmat
        matData = loadmat(mat_path)
    except FileNotFoundError:
        print(f"S{i}: .mat file not found at {mat_path}")
        return None
    except Exception as e:
        print(f"S{i}: Error loading .mat: {e}")
        return None

    epoch_covs = {}
    
    # Process Imagery
    # Map 'l' -> 'left', 'r' -> 'right'
    for key_in_ckpt, cond_name in [('l', 'imagery_left'), ('r', 'imagery_right')]:
        condition = cond_name
        cond_key = cond_name.replace('imagery_', '') # left, right
        raw = raw_data[key_in_ckpt]
        
        # Filter
        try:
            raw_filtered = filter_raw_for_band(raw, band_name)
        except:
             return None
        
        # Get Events
        col = condition + '_event'
        if col not in matData['eeg'][0,0].dtype.names:
             col = 'imagery_event'
        event_arr = matData['eeg'][0,0][col].flatten() # Assume standard structure
        events = np.array([[jx, 0, 1] for jx in range(len(event_arr)) if event_arr[jx] == 1])
        
        if len(events) == 0:
            return None
        
        # Epoch
        # 0 to 3s crop, baseline (-0.5, -0.01)

             
        # Create epochs with specific baseline and cropping logic
        
        epochs_obj = mne.Epochs(raw_filtered, events, {'stimulus': 1}, 
                               tmin=-1.99, tmax=5, baseline=(-0.5, -0.01), 
                               preload=True, verbose=False)
        epochs_obj.crop(tmin=0, tmax=3)
        data = epochs_obj.get_data()
        
        # Split into runs (20 trials per run)
        
        epoch_covs[cond_key] = data # Store numpy array for now [N, C, T]

    # 2. Process REST (Epoched)
    raw_rest = raw_data['rest']
    try:
        raw_rest_filtered = filter_raw_for_band(raw_rest, band_name)
    except: return None
    
    # 3s epochs, matching imagery count
    # Original logic: `mne.make_fixed_length_epochs(raw, duration=3.0)`
    epochs_rest_obj = mne.make_fixed_length_epochs(raw_rest_filtered, duration=3.0, preload=True, verbose=False)
    rest_data = epochs_rest_obj.get_data() # [N_rest, C, T]
    
    # 3. Covariance & Metrics per Run
    
    # Determine runs based on Imagery Left (primary driver)
    n_total = epoch_covs['left'].shape[0] if 'left' in epoch_covs else 0
    if n_total == 0:
        return None
    
    trials_per_run = 20
    n_runs = (n_total // trials_per_run) + (1 if n_total % trials_per_run != 0 else 0)
    
    # LIMIT RUNS TO 5 (User Request)
    if n_runs > 5:
        n_runs = 5
    
    merged_data = {}
    
    # --- FIX TO MATCH LEGACY BEHAVIOR ---
    # Legacy code only ever computed Rest epochs ONCE (key '1') 
    # and used the first 20 epochs for ALL imagery runs.
    # It did NOT slice rest data into Run 1, Run 2, etc.
    
    # Take first 20 epochs (or fewer if not available)
    # This matches: epoch_data = epoch_data[:20] in legacy
    fixed_rest_run = rest_data[:trials_per_run] 
    
    for r in range(1, n_runs + 1):
        start = (r-1)*trials_per_run
        end = r*trials_per_run
        
        # Extract run data
        left_run = epoch_covs['left'][start:end]
        right_run = epoch_covs['right'][start:end] if 'right' in epoch_covs else np.array([])
        
        # ALWAYS use the fixed set of first 20 rest epochs
        # This is what causes the deviation if we use dynamic slicing
        rest_run = fixed_rest_run
        

        
        if len(left_run) == 0: continue
        # Note: EEGcov expects Raw object in utils, checking implementation
        info = raw_data['l'].info # steal info
        
        def to_cov(data_arr):
            if len(data_arr) == 0: return None
            covs = []
            for trial in data_arr:
                 raw_tmp = mne.io.RawArray(trial, info, verbose=False)
                 cov = EEGcov(raw_tmp) # Returns [1, C, C]
                 covs.append(cov[0])
            return np.array(covs)
            
        left_spd = to_cov(left_run)
        right_spd = to_cov(right_run)
        rest_spd = to_cov(rest_run)
        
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
