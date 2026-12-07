import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

out_dir = 'plots/comparisons'
results_dir = 'results/moabb_benchmark'
os.makedirs(out_dir, exist_ok=True)

subset_pipelines = ['MDM', 'CSP+LDA', 'TS+LR', 'EEGNet', 'SSTDPN']

# Standardized categorical palette to match Report_MD/fig6.png
cat_palette = {
    'Improved': 'green',
    'No Improvement': 'red',
    'Worsened': '#067BA3'
}
cat_order = ['Improved', 'Worsened', 'No Improvement']

# --- 1. Standard Broadband Boxplot Subset ---
df_bb = pd.read_csv(f'{results_dir}/classification_results.csv')

# Load and Merge DNN results (Broadband)
df_bb_combined = df_bb

# 1. EEGNet
dnn_eegnet = f'{results_dir}/dnn_classification_results_all_bands.csv'
if not os.path.exists(dnn_eegnet): dnn_eegnet = f'{results_dir}/dnn_classification_results.csv'
if os.path.exists(dnn_eegnet):
    df_eeg = pd.read_csv(dnn_eegnet)
    if 'Band' in df_eeg.columns: df_eeg = df_eeg[df_eeg['Band'] == 'broadband']
    df_bb_combined = pd.concat([df_bb_combined, df_eeg], ignore_index=True)

# 2. SSTDPN
dnn_sstdpn = f'{results_dir}/dnn_classification_results_sstdpn.csv'
if os.path.exists(dnn_sstdpn):
    df_sst = pd.read_csv(dnn_sstdpn)
    if 'Band' in df_sst.columns: df_sst = df_sst[df_sst['Band'] == 'broadband']
    df_bb_combined = pd.concat([df_bb_combined, df_sst], ignore_index=True)

df_bb_subset = df_bb_combined[df_bb_combined['Pipeline'].isin(subset_pipelines)]

plt.figure(figsize=(10, 6))
sns.boxplot(data=df_bb_subset, x='Pipeline', y='Accuracy', hue='Category', 
            hue_order=cat_order, palette=cat_palette, order=subset_pipelines)
plt.title('Classification Accuracy across Selected MOABB Pipelines (Broadband)')
plt.ylabel('Accuracy')
plt.xlabel('Pipeline')
plt.axhline(0.5, ls='--', color='k', label='Chance Level (50%)')
plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
plt.tight_layout()
plt.savefig(f'{out_dir}/moabb_accuracy_boxplot_subset.png', dpi=300)
plt.close()

# Also generate the "Full" version of Broadband Boxplot with consistent colors
plt.figure(figsize=(12, 7))
sns.boxplot(data=df_bb_combined, x='Pipeline', y='Accuracy', hue='Category', 
            hue_order=cat_order, palette=cat_palette)
plt.title('MOABB Classification Accuracy (Broadband)')
plt.axhline(0.5, ls='--', color='k')
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()
plt.savefig(f'{out_dir}/moabb_accuracy_boxplot.png', dpi=300)
plt.close()

# --- 2. All Bands Boxplot Subset ---
df_all = pd.read_csv(f'{results_dir}/classification_results_all_bands.csv')

# Load and Merge DNN results (Multi-band)
df_all_combined = df_all

# 1. EEGNet
dnn_eegnet_all = f'{results_dir}/dnn_classification_results_all_bands.csv'
if os.path.exists(dnn_eegnet_all):
    df_eeg_all = pd.read_csv(dnn_eegnet_all)
    df_all_combined = pd.concat([df_all_combined, df_eeg_all], ignore_index=True)

# 2. SSTDPN
dnn_sstdpn_all = f'{results_dir}/dnn_classification_results_sstdpn.csv'
if os.path.exists(dnn_sstdpn_all):
    df_sst_all = pd.read_csv(dnn_sstdpn_all)
    df_all_combined = pd.concat([df_all_combined, df_sst_all], ignore_index=True)

df_all_subset = df_all_combined[df_all_combined['Pipeline'].isin(subset_pipelines)]

band_freqs = {
    'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
axes = axes.flatten()

for i, band in enumerate(band_freqs.keys()):
    ax = axes[i]
    df_band = df_all_subset[df_all_subset['Band'] == band]
    sns.boxplot(data=df_band, x='Pipeline', y='Accuracy', hue='Category', 
                hue_order=cat_order, palette=cat_palette, ax=ax, order=subset_pipelines)
    ax.set_title(f'{band.capitalize()} Band')
    ax.axhline(0.5, ls='--', color='k')
    if i == 0:
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    else:
        ax.get_legend().remove()

plt.tight_layout()
plt.savefig(f'{out_dir}/moabb_accuracy_boxplot_all_bands_subset.png', dpi=300)
plt.close()

print("Subset plots generated successfully.")
