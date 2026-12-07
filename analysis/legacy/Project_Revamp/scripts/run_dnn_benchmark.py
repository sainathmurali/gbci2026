import numpy as np
import pandas as pd
import mne
import torch
from torch import nn
from skorch.callbacks import EpochScoring, EarlyStopping
from skorch.dataset import Dataset
from braindecode import EEGClassifier
from braindecode.models import EEGNetv4, SSTDPN
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import os
import sys
import pickle

# Add the project root to the python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_checkpoint

# Configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

shared_ckpt_dir = 'data/checkpoints'
results_dir = 'results/moabb_benchmark'
os.makedirs(results_dir, exist_ok=True)

band_freqs = {
    'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
}

df_behavioral = pd.read_csv('results/full_rest/complete_dataset_with_behavioral_and_fits.csv')
subjects_to_process = df_behavioral['Subject'].unique()

# Parameters for models
n_chans = 64
n_outputs = 2 # Left vs Right
input_window_samples = 1536 # 3 seconds @ 512 Hz

def train_and_evaluate_dnn(X, y, model_name='EEGNet'):
    """
    Trains selected DNN using internal 5-fold CV.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores = []
    
    X = X.astype(np.float32)
    
    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Initialize selected model
        if model_name == 'EEGNet':
            model = EEGNetv4(
                n_chans=n_chans,
                n_outputs=n_outputs,
                n_times=input_window_samples,
                final_conv_length='auto',
            )
        elif model_name == 'SSTDPN':
            model = SSTDPN(
                n_chans=n_chans,
                n_outputs=n_outputs,
                n_times=input_window_samples,
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        clf = EEGClassifier(
            model,
            criterion=nn.NLLLoss,
            optimizer=torch.optim.AdamW,
            train_split=None,
            optimizer__lr=0.001,
            optimizer__weight_decay=0.01,
            batch_size=16,
            max_epochs=40,
            callbacks=[
                "accuracy",
            ],
            device=device,
            verbose=0
        )
        
        clf.fit(X_train, y_train.astype(np.int64))
        score = clf.score(X_test, y_test.astype(np.int64))
        fold_scores.append(score)
        
    return np.mean(fold_scores)

all_dnn_results = []
models_to_run = ['SSTDPN'] # Isolation to avoid re-running EEGNet

print(f"Running DNN Benchmark ({', '.join(models_to_run)}) on {len(subjects_to_process)} subjects...")

for subj_str in tqdm(subjects_to_process, desc="Subjects"):
    subj_num = int(subj_str.replace("S", ""))
    category = df_behavioral[df_behavioral['Subject'] == subj_str]['Category'].iloc[0]
    
    raw_data = load_checkpoint(f"raw_data_s{subj_num:02d}.pkl", checkpoint_dir=shared_ckpt_dir)
    if raw_data is None or 'l' not in raw_data or 'r' not in raw_data:
        continue
        
    for band_name, (l_freq, h_freq) in band_freqs.items():
        # Reconstruct X, y 
        X_list = []
        y_list = []
        
        for class_label, ckpt_key in [(0, 'l'), (1, 'r')]:
            raw = raw_data[ckpt_key].copy()
            if band_name != 'broadband':
                raw = raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', verbose=False)
            
            try:
                mat_path = f'data/dataset/s{subj_num:02d}.mat'
                from scipy.io import loadmat
                matData = loadmat(mat_path)
                cond_name = 'imagery_left' if ckpt_key == 'l' else 'imagery_right'
                col = cond_name + '_event'
                if col not in matData['eeg'][0,0].dtype.names: col = 'imagery_event'
                
                event_arr = matData['eeg'][0,0][col].flatten()
                events = np.array([[jx, 0, 1] for jx in range(len(event_arr)) if event_arr[jx] == 1])
                if len(events) == 0: continue
                
                epochs = mne.Epochs(raw, events, {'stimulus': 1}, 
                                    tmin=-1.99, tmax=5, baseline=(-0.5, -0.01), preload=True, verbose=False)
                epochs.crop(tmin=0, tmax=3)
                data = epochs.get_data()
                X_list.append(data)
                y_list.extend([class_label] * len(data))
            except: continue
                
        if len(X_list) < 2: continue
        X = np.concatenate(X_list, axis=0)
        y = np.array(y_list)
        
        for model_name in models_to_run:
            # Check if already in temp results to allow resume (optional but good)
            avg_acc = train_and_evaluate_dnn(X, y, model_name=model_name)
            
            all_dnn_results.append({
                'Subject': subj_str,
                'Category': category,
                'Band': band_name,
                'Pipeline': model_name,
                'Accuracy': avg_acc
            })
            
            # Interim save
            pd.DataFrame(all_dnn_results).to_csv(f'{results_dir}/dnn_results_sstdpn_temp.csv', index=False)

df_dnn = pd.DataFrame(all_dnn_results)
df_dnn.to_csv(f'{results_dir}/dnn_classification_results_sstdpn.csv', index=False)
print("\nDNN Benchmark (SSTDPN) complete. Results saved to dnn_classification_results_sstdpn.csv")
