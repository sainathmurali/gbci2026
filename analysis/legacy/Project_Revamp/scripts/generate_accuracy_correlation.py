import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import scipy.stats as stats
import os

# 1. Load Data
try:
    df_results = pd.read_csv('results/moabb_benchmark/classification_results.csv')
    df_behavioral = pd.read_csv('results/full_rest/complete_dataset_with_behavioral_and_fits.csv')
except FileNotFoundError as e:
    print(f"Error loading data: {e}. Ensure you are running from Project_Revamp root.")
    exit(1)

# Ensure unique subjects in behavioral dataframe
df_behavioral_unique = df_behavioral.drop_duplicates(subset=['Subject'])[['Subject', 'Slope', 'Category']]

# 2. Merge Data
# Load and Merge DNN results if available (Broadband)
dnn_file = 'results/moabb_benchmark/dnn_classification_results.csv'
if os.path.exists(dnn_file):
    df_dnn = pd.read_csv(dnn_file)
    df_results_combined = pd.concat([df_results, df_dnn], ignore_index=True)
else:
    df_results_combined = df_results

df_merged = pd.merge(df_results_combined, df_behavioral_unique, on=['Subject', 'Category'], how='inner')

if df_merged.empty:
    print("Error: Merged dataframe is empty. Check Subject string match.")
    exit(1)

# 3. Setup Plotting Directory
out_dir = 'plots/comparisons'
os.makedirs(out_dir, exist_ok=True)

sns.set_theme(style="whitegrid")
pipelines = df_merged['Pipeline'].unique()

# Define standardized categorical palette to match Report_MD/fig6.png
cat_palette = {
    'Improved': 'green',
    'No Improvement': 'red',
    'Worsened': '#067BA3'
}
cat_order = ['Improved', 'Worsened', 'No Improvement']

# --- New: Individual Correlation Plot per Pipeline ---
for pipeline in pipelines:
    df_pipe = df_merged[df_merged['Pipeline'] == pipeline]
    
    if len(df_pipe) < 2: continue
    
    r_p, p_p = stats.pearsonr(df_pipe['Slope'], df_pipe['Accuracy'])
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_pipe, x='Slope', y='Accuracy', hue='Category', 
                    hue_order=cat_order, palette=cat_palette, alpha=0.8, s=60)
    sns.regplot(data=df_pipe, x='Slope', y='Accuracy', scatter=False, line_kws={"color": "blue"})
    
    plt.title(f'Correlation ({pipeline}): ML Accuracy vs Subjective Slope\n'
              f'Pearson r={r_p:.3f} (p={p_p:.3f})')
    plt.xlabel('Slope (Subjective Performance Trend)')
    plt.ylabel(f'Accuracy ({pipeline})')
    plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    safe_pipe_name = pipeline.replace('+', '_').replace(' ', '_')
    plt.savefig(f'{out_dir}/accuracy_vs_slope_{safe_pipe_name}.png', dpi=300)
    plt.close()
    
    print(f"Generated Pearson correlation plot for {pipeline}")

# --- Plot 1: Overall Correlation (Averaged across pipelines) ---
df_overall = df_merged.groupby(['Subject', 'Slope', 'Category'])['Accuracy'].mean().reset_index()

# Pearson Version
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df_overall, x='Slope', y='Accuracy', hue='Category', 
                hue_order=cat_order, palette=cat_palette, alpha=0.8, s=60)
sns.regplot(data=df_overall, x='Slope', y='Accuracy', scatter=False, line_kws={"color": "blue"})
r_p, p_p = stats.pearsonr(df_overall['Slope'], df_overall['Accuracy'])
plt.title(f'Overall Correlation (Pearson): ML Accuracy vs Subjective Slope\nr={r_p:.3f}, p={p_p:.3f}')
plt.xlabel('Slope (Subjective Performance Trend)')
plt.ylabel('Mean Classification Accuracy')
plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(f'{out_dir}/accuracy_vs_slope_overall_pearson.png', dpi=300)
plt.close()

# Update the generic "Overall" plot to be the Pearson version
import shutil
shutil.copy(f'{out_dir}/accuracy_vs_slope_overall_pearson.png', f'{out_dir}/accuracy_vs_slope_overall.png')

# --- Plot 2: Correlation by Category (using hue) ---
plt.figure(figsize=(10, 6))
sns.lmplot(data=df_overall, x='Slope', y='Accuracy', hue='Category', 
           hue_order=cat_order, palette=cat_palette, height=6, aspect=1.5, 
           scatter_kws={'alpha': 0.7})
plt.title('Correlation: Accuracy vs Subjective Slope (Grouped by Category)')
plt.xlabel('Slope (Subjective Performance Trend)')
plt.ylabel('Mean Classification Accuracy across Pipelines')
plt.tight_layout()
plt.savefig(f'{out_dir}/accuracy_vs_slope_by_category.png', dpi=300)
plt.close()

# --- Plot 3: Correlation grid by Pipeline ---
g = sns.lmplot(data=df_merged, x='Slope', y='Accuracy', col='Pipeline', col_wrap=3, 
               hue='Category', hue_order=cat_order, palette=cat_palette,
               height=4, aspect=1, scatter_kws={'alpha': 0.6})
g.fig.suptitle('Accuracy vs Slope Across Different Pipelines (Pearson)', y=1.02)
g.set_axis_labels('Subjective Slope', 'Accuracy')
plt.savefig(f'{out_dir}/accuracy_vs_slope_per_pipeline.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Correlation scripts generated successfully in {out_dir}/")
print(f"Overall Pearson: r={r_p:.3f}, p={p_p:.3f}")
