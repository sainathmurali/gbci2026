import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from scipy.stats import pearsonr

# Set style
sns.set_style("whitegrid")

# Paths
ACC_PATH = 'results/moabb_benchmark/classification_results.csv'
BEHAVIORAL_PATH = 'results/full_rest/complete_dataset_with_behavioral_and_fits.csv'
OUT_DIR = 'plots/comparisons'
os.makedirs(OUT_DIR, exist_ok=True)

# Load data
df_acc = pd.read_csv(ACC_PATH)
df_behavioral = pd.read_csv(BEHAVIORAL_PATH)

# Filter for MDM
df_mdm = df_acc[df_acc['Pipeline'] == 'MDM'].copy()

# Get behavioral slopes (unique per subject)
df_slopes = df_behavioral[['Subject', 'Slope', 'Category']].drop_duplicates()

# Merge
df_plot = pd.merge(df_mdm, df_slopes, on=['Subject', 'Category'])

# Aesthetics
FONT_SIZE = 32
plt.rcParams.update({
    'font.size': FONT_SIZE,
    'axes.labelsize': FONT_SIZE + 4,
    'axes.titlesize': FONT_SIZE + 8,
    'xtick.labelsize': FONT_SIZE,
    'ytick.labelsize': FONT_SIZE,
    'legend.fontsize': FONT_SIZE - 4,
    'legend.title_fontsize': FONT_SIZE
})

# Colors (Lighter versions for requested 'light' look)
cat_palette = {
    'Improved': '#81C784',        # Light Green
    'No Improvement': '#E57373',  # Light Red
    'Worsened': '#64B5F6'         # Light Blue
}
cat_order = ['Improved', 'Worsened', 'No Improvement']

# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))

# Panel A: Classification Accuracy per Category (Boxplot)
sns.boxplot(data=df_plot, x='Category', y='Accuracy', order=cat_order, palette=cat_palette, ax=ax1, width=0.6, showfliers=False)
sns.stripplot(data=df_plot, x='Category', y='Accuracy', order=cat_order, color='black', alpha=0.4, ax=ax1, size=10)
ax1.set_title('Classification Accuracy', pad=30)
ax1.set_ylabel('Accuracy')
ax1.set_xlabel('Category')
ax1.set_xticklabels([])  # Remove overlapping x-ticks
ax1.axhline(0.5, ls='--', color='gray', alpha=0.5)

# Panel B: Accuracy vs. Behavioral Slope with Shaded Regression Line
# Use regplot for the shaded band (CI)
sns.regplot(data=df_plot, x='Slope', y='Accuracy', scatter=False, ax=ax2, color='blue', line_kws={'linestyle':'-', 'linewidth':3, 'alpha':0.8}, ci=95)
# Use scatterplot for the group coloring
sns.scatterplot(data=df_plot, x='Slope', y='Accuracy', hue='Category', 
                hue_order=cat_order, palette=cat_palette, s=300, ax=ax2, alpha=0.9, edgecolor='w', linewidth=2)

# Stats for title matching image 1
r, p = pearsonr(df_plot['Slope'], df_plot['Accuracy'])
ax2.set_title(f'Accuracy vs. Behavioral Slope\nPearson r={r:.3f} (p={p:.3f})', pad=25)
ax2.set_xlabel('Slope (Behavioral Performance Trend)')
ax2.set_ylabel('Accuracy')
ax2.legend(title='Category', loc='upper left', bbox_to_anchor=(1.02, 1))

plt.tight_layout()
out_path = os.path.join(OUT_DIR, 'mdm_broadband_summary.png')
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"MDM Broadband Summary plot saved to {out_path}")
