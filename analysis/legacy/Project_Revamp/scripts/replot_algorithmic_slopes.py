import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df_algo = pd.read_csv('results/moabb_benchmark/algorithmic_slopes.csv')
out_dir = 'plots/comparisons'
os.makedirs(out_dir, exist_ok=True)
pipe_name = 'TS+SVM'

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
sns.boxplot(data=df_slope_unique, x='Category', y='Algorithmic_Slope', 
            order=cat_order, palette=cat_palette)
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

print(f"Algorithm plots correctly redrawn from CSV with updated colors.")
