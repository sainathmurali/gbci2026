import numpy as np
import pandas as pd
import mne
from tqdm import tqdm
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_score
from scipy.stats import linregress
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_checkpoint

# Evaluate only the best performing pipeline to save time given LOOCV
pipeline = make_pipeline(Covariances('oas'), TangentSpace(metric='riemann'), SVC())
pipe_name = 'TS+SVM'

shared_ckpt_dir = 'data/checkpoints'
df_behavioral = pd.read_csv('results/full_rest/complete_dataset_with_behavioral_and_fits.csv')
subjects_to_process = df_behavioral['Subject'].unique()

all_results = []
print(f"Evaluating Algorithmic Slope (Run-wise LOOCV) for {len(subjects_to_process)} subjects...")

for subj_str in tqdm(subjects_to_process):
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
        
    # We need to preserve trial order (chonological runs). 
    # Left and Right trials were usually interleaved. Let's extract them sorted by time if possible.
    # We will assume every chronological chunk of 40 trials (20L, 20R) is a Run.
    
    events_all = []
    labels_all = []
    
    # 1. Extract and sort events to reconstruct Runs
    for class_label, (ckpt_key, cond_name) in [(0, ('l', 'imagery_left')), (1, ('r', 'imagery_right'))]:
        col = cond_name + '_event'
        if col not in matData['eeg'][0,0].dtype.names:
             col = 'imagery_event'
                
        event_arr = matData['eeg'][0,0][col].flatten()
        # Find exactly where the events happened to sort them chronologically
        events_idx = [jx for jx in range(len(event_arr)) if event_arr[jx] == 1]
        
        for idx in events_idx:
            events_all.append((idx, class_label, ckpt_key))
            
    # Sort by sample index (chronological time)
    events_all.sort(key=lambda x: x[0])
    
    if len(events_all) < 20: 
        continue
        
    # Group into Runs of ~40 trials
    trials_per_run_total = 40  
    n_runs = min(5, len(events_all) // trials_per_run_total)
    
    if n_runs < 2:
        continue
        
    run_accuracies = []
    
    for r in range(n_runs):
        start_idx = r * trials_per_run_total
        end_idx = start_idx + trials_per_run_total
        run_events_info = events_all[start_idx:end_idx]
        
        epochs_data = []
        labels = []
        
        # We must re-extract these specific epochs from the raw data
        # To avoid re-epoching single trials, we epoch all, then slice
        
        # Left
        e_l = [(idx, cl, k) for idx, cl, k in run_events_info if cl == 0]
        if e_l:
            raw_l = raw_data['l']
            ev_l = np.array([[idx, 0, 1] for idx, _, _ in e_l])
            ep_l = mne.Epochs(raw_l, ev_l, {'stimulus': 1}, tmin=-1.99, tmax=5, baseline=(-0.5, -0.01), preload=True, verbose=False).crop(tmin=0, tmax=3).get_data()
            epochs_data.append(ep_l)
            labels.extend([0] * len(ep_l))
            
        # Right
        e_r = [(idx, cl, k) for idx, cl, k in run_events_info if cl == 1]
        if e_r:
            raw_r = raw_data['r']
            ev_r = np.array([[idx, 0, 1] for idx, _, _ in e_r])
            ep_r = mne.Epochs(raw_r, ev_r, {'stimulus': 1}, tmin=-1.99, tmax=5, baseline=(-0.5, -0.01), preload=True, verbose=False).crop(tmin=0, tmax=3).get_data()
            epochs_data.append(ep_r)
            labels.extend([1] * len(ep_r))
            
        if len(epochs_data) != 2:
            run_accuracies.append(np.nan)
            continue
            
        X_run = np.concatenate(epochs_data, axis=0)
        y_run = np.array(labels)
        
        if len(np.unique(y_run)) < 2:
            run_accuracies.append(np.nan)
            continue
            
        # Leave One Out CV (since only ~40 trials per run)
        cv = LeaveOneOut()
        try:
            scores = cross_val_score(pipeline, X_run, y_run, cv=cv, n_jobs=1)
            run_accuracies.append(scores.mean())
        except:
            run_accuracies.append(np.nan)
            
    # Calculate Algorithmic Slope
    valid_accs = [a for a in run_accuracies if not np.isnan(a)]
    if len(valid_accs) >= 3:
        x = np.arange(1, len(valid_accs) + 1)
        slope, intercept, r_value, p_value, std_err = linregress(x, valid_accs)
        
        for r, acc in enumerate(run_accuracies):
            all_results.append({
                'Subject': subj_str,
                'Category': category,
                'Run': r + 1,
                'Accuracy': acc,
                'Algorithmic_Slope': slope
            })

df_algo = pd.DataFrame(all_results)
df_algo.dropna(inplace=True)

df_algo.to_csv('results/moabb_benchmark/algorithmic_slopes.csv', index=False)
out_dir = 'plots/comparisons'
os.makedirs(out_dir, exist_ok=True)

# Standardized categorical palette to match Report_MD/fig6.png
cat_palette = {
    'Improved': 'green',
    'No Improvement': 'red',
    'Worsened': '#067BA3'
}
cat_order = ['Improved', 'Worsened', 'No Improvement']

# Plot Algorithmic Slope Boxplot
plt.figure(figsize=(8, 6))
df_slope_unique = df_algo.drop_duplicates(subset=['Subject'])
sns.boxplot(data=df_slope_unique, x='Category', y='Algorithmic_Slope', order=cat_order, palette=cat_palette)
plt.axhline(0, ls='--', color='k')
plt.title(f'Algorithmic Learning Slopes ({pipe_name} LOOCV)')
plt.ylabel('Change in Classification Accuracy per Run (Slope)')
plt.tight_layout()
plt.savefig(f'{out_dir}/algorithmic_slope_boxplot.png', dpi=300)
plt.close()

# Plot line plots per category
sns.lmplot(data=df_algo, x='Run', y='Accuracy', hue='Subject', col='Category', 
           col_order=cat_order, palette='viridis', ci=None, height=4, aspect=1, 
           scatter_kws={'s': 10}, line_kws={'alpha':0.3})
plt.savefig(f'{out_dir}/algorithmic_run_trends_individual.png', dpi=300)
plt.close()

# Plot average accuracy trends plot
plt.figure(figsize=(8, 6))
sns.lineplot(data=df_algo, x='Run', y='Accuracy', hue='Category', 
             hue_order=cat_order, palette=cat_palette, marker='o', errorbar=('ci', 95))
plt.title('Average Classifier Accuracy Trend over Runs')
plt.xlabel('Run Number')
plt.ylabel('Leave-One-Out CV Accuracy')
plt.xticks([1, 2, 3, 4, 5])
plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(f'{out_dir}/algorithmic_accuracy_trend.png', dpi=300)
plt.close()

print(f"Algorithmic slopes saved successfully.")
