import numpy as np
import pandas as pd
import mne
from tqdm import tqdm
from pyriemann.estimation import Covariances
from pyriemann.classification import MDM
from pyriemann.tangentspace import TangentSpace
from mne.decoding import CSP
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
import os
import sys

# Add the project root to the python path so 'src' can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import seaborn as sns
from src.utils import load_checkpoint

# Define pipelines
pipelines = {
    'MDM': make_pipeline(Covariances('oas'), MDM(metric='riemann')),
    'CSP+LDA': make_pipeline(Covariances('oas'), CSP(n_components=8), LinearDiscriminantAnalysis()),
    'CSP+SVM': make_pipeline(Covariances('oas'), CSP(n_components=8), SVC()),
    'TS+LR': make_pipeline(Covariances('oas'), TangentSpace(metric='riemann'), LogisticRegression()),
    'TS+SVM': make_pipeline(Covariances('oas'), TangentSpace(metric='riemann'), SVC())
}

shared_ckpt_dir = 'data/checkpoints'
band_freqs = {
    'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
}

df_behavioral = pd.read_csv('results/full_rest/complete_dataset_with_behavioral_and_fits.csv')
subjects_to_process = df_behavioral['Subject'].unique()

all_results = []
print(f"Evaluating {len(subjects_to_process)} subjects across {len(pipelines)} pipelines and {len(band_freqs)} frequency bands...")

for subj_str in tqdm(subjects_to_process, desc="Subjects"):
    subj_num = int(subj_str.replace("S", ""))
    category = df_behavioral[df_behavioral['Subject'] == subj_str]['Category'].iloc[0]
    
    raw_data = load_checkpoint(f"raw_data_s{subj_num:02d}.pkl", checkpoint_dir=shared_ckpt_dir)
    if raw_data is None or 'l' not in raw_data or 'r' not in raw_data:
        continue
        
    try:
        mat_path = f'data/dataset/s{subj_num:02d}.mat'
        from scipy.io import loadmat
        matData = loadmat(mat_path)
    except:
        continue
        
    for band_name, (l_freq, h_freq) in band_freqs.items():
        epochs_data = []
        labels = []
        
        for class_label, (ckpt_key, cond_name) in [(0, ('l', 'imagery_left')), (1, ('r', 'imagery_right'))]:
            raw = raw_data[ckpt_key].copy()
            
            # Bandpass Filter
            if band_name != 'broadband':
                raw = raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', verbose=False)
            
            col = cond_name + '_event'
            if col not in matData['eeg'][0,0].dtype.names:
                 col = 'imagery_event'
                    
            event_arr = matData['eeg'][0,0][col].flatten()
            events = np.array([[jx, 0, 1] for jx in range(len(event_arr)) if event_arr[jx] == 1])
            
            if len(events) == 0:
                continue
                
            epochs_obj = mne.Epochs(raw, events, {'stimulus': 1}, 
                                   tmin=-1.99, tmax=5, baseline=(-0.5, -0.01), 
                                   preload=True, verbose=False)
            epochs_obj.crop(tmin=0, tmax=3)
            data = epochs_obj.get_data()
            epochs_data.append(data)
            labels.extend([class_label] * len(data))
            
        if len(epochs_data) != 2:
            continue
            
        X = np.concatenate(epochs_data, axis=0) 
        y = np.array(labels) 
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for pipe_name, pipeline in pipelines.items():
            try:
                scores = cross_val_score(pipeline, X, y, cv=cv, n_jobs=1)
                all_results.append({
                    'Subject': subj_str,
                    'Category': category,
                    'Band': band_name,
                    'Pipeline': pipe_name,
                    'Accuracy': scores.mean()
                })
            except Exception as e:
                pass


df_results = pd.DataFrame(all_results)
os.makedirs('results/moabb_benchmark', exist_ok=True)
df_results.to_csv('results/moabb_benchmark/classification_results_all_bands.csv', index=False)
print("\nSaved multi-band classification results.")

# Standardized categorical palette to match Report_MD/fig6.png
cat_palette = {
    'Improved': 'green',
    'No Improvement': 'red',
    'Worsened': '#067BA3'
}
cat_order = ['Improved', 'Worsened', 'No Improvement']

# Generate Subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
axes = axes.flatten()

for i, band in enumerate(band_freqs.keys()):
    ax = axes[i]
    df_band = df_results[df_results['Band'] == band]
    sns.boxplot(data=df_band, x='Pipeline', y='Accuracy', hue='Category', 
                hue_order=cat_order, palette=cat_palette, ax=ax)
    ax.set_title(f'{band.capitalize()} Band')
    ax.axhline(0.5, ls='--', color='k')
    if i == 0:
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    else:
        ax.get_legend().remove()

plt.tight_layout()
os.makedirs('plots/comparisons', exist_ok=True)
plt.savefig('plots/comparisons/moabb_accuracy_boxplot_all_bands.png', dpi=300)
print("Saved comprehensive multi-band boxplot.")
