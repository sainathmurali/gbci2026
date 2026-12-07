import numpy as np
import pandas as pd
import mne
from tqdm import tqdm
from pyriemann.estimation import Covariances
from pyriemann.classification import MDM
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut, cross_val_score
from scipy.stats import linregress
import os
import sys

# Add the project root to the python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_checkpoint

# Configuration
shared_ckpt_dir = 'data/checkpoints'
RESULTS_DIR = 'results/moabb_benchmark'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Define MDM pipeline
pipeline = make_pipeline(Covariances('oas'), MDM(metric='riemann'))

# Load behavioral data to get subjects and categories
df_behavioral = pd.read_csv('results/full_rest/complete_dataset_with_behavioral_and_fits.csv')
subjects_to_process = df_behavioral['Subject'].unique()

all_results = []
print(f"Calculating Run-wise MDM Broadband Accuracy for {len(subjects_to_process)} subjects...")

for subj_str in tqdm(subjects_to_process):
    subj_num = int(subj_str.replace("S", ""))
    category = df_behavioral[df_behavioral['Subject'] == subj_str]['Category'].iloc[0]
    
    # Load raw data
    raw_data = load_checkpoint(f"raw_data_s{subj_num:02d}.pkl", checkpoint_dir=shared_ckpt_dir)
    if raw_data is None or 'l' not in raw_data or 'r' not in raw_data:
        continue
        
    try:
        mat_path = f'data/dataset/s{subj_num:02d}.mat'
        from scipy.io import loadmat
        matData = loadmat(mat_path)
    except:
        continue
        
    # Reconstruct runs from events
    events_all = []
    for class_label, (ckpt_key, cond_name) in [(0, ('l', 'imagery_left')), (1, ('r', 'imagery_right'))]:
        col = cond_name + '_event'
        if col not in matData['eeg'][0,0].dtype.names:
             col = 'imagery_event'
        
        event_arr = matData['eeg'][0,0][col].flatten()
        events_idx = [jx for jx in range(len(event_arr)) if event_arr[jx] == 1]
        for idx in events_idx:
            events_all.append((idx, class_label, ckpt_key))
            
    # Sort chronologically
    events_all.sort(key=lambda x: x[0])
    
    trials_per_run = 40
    n_runs = min(5, len(events_all) // trials_per_run)
    
    if n_runs < 2:
        continue
        
    run_accs = []
    for r in range(n_runs):
        start_idx = r * trials_per_run
        end_idx = start_idx + trials_per_run
        run_events = events_all[start_idx:end_idx]
        
        X_parts = []
        y_parts = []
        
        for class_val in [0, 1]:
            class_events = [e for e in run_events if e[1] == class_val]
            if not class_events: continue
            
            ckpt_key = class_events[0][2]
            raw = raw_data[ckpt_key]
            
            # Broadband filter if not already (though ckpt should be raw)
            # We assume ckpt data is minimally preprocessed
            
            ev_mne = np.array([[idx, 0, 1] for idx, _, _ in class_events])
            epochs = mne.Epochs(raw, ev_mne, {'stimulus': 1}, tmin=-1.99, tmax=5, 
                               baseline=(-0.5, -0.01), preload=True, verbose=False)
            epochs.crop(tmin=0, tmax=3)
            X_parts.append(epochs.get_data())
            y_parts.extend([class_val] * len(class_events))
            
        if len(X_parts) < 2:
            run_accs.append(np.nan)
            continue
            
        X_run = np.concatenate(X_parts, axis=0)
        y_run = np.array(y_parts)
        
        if len(np.unique(y_run)) < 2:
            run_accs.append(np.nan)
            continue
            
        # LOOCV
        cv = LeaveOneOut()
        try:
            scores = cross_val_score(pipeline, X_run, y_run, cv=cv, n_jobs=1)
            run_accs.append(scores.mean())
        except:
            run_accs.append(np.nan)
            
    # Calculate Slope
    valid_accs = [a for a in run_accs if not np.isnan(a)]
    if len(valid_accs) >= 3:
        x = np.arange(1, len(valid_accs) + 1)
        slope, intercept, _, _, _ = linregress(x, valid_accs)
        mean_acc = np.mean(valid_accs)
        
        for r, acc in enumerate(run_accs):
            all_results.append({
                'Subject': subj_str,
                'Category': category,
                'Run': r + 1,
                'Accuracy': acc,
                'Accuracy_Slope': slope,
                'Mean_Accuracy': mean_acc
            })

df_out = pd.DataFrame(all_results)
df_out.dropna(subset=['Accuracy'], inplace=True)
df_out.to_csv(os.path.join(RESULTS_DIR, 'mdm_runwise_results.csv'), index=False)
print(f"Results saved to {RESULTS_DIR}/mdm_runwise_results.csv")
