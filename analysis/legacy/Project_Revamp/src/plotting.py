
import matplotlib.pyplot as plt
import os

def plot_zscores(runs, zscores, band_name, output_dir):
    """Plot Z-scored metrics across runs."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(14, 8))
    
    # Unpack dictionary of zscores
    # Expected keys: lr, lrest, rrest, stab_l, stab_r
    plt.plot(runs, zscores['lr'], '-o', label='Distinctiveness (Left-Right)', color='#7f7f7f')
    plt.plot(runs, zscores['lrest'], '-s', label='Distinctiveness (Left-Rest)', color='#bcbd22')
    plt.plot(runs, zscores['rrest'], '-^', label='Distinctiveness (Right-Rest)', color='#17becf')
    plt.plot(runs, zscores['stab_l'], '-d', label='Stability (Left)', color='#ff9896')
    plt.plot(runs, zscores['stab_r'], '-p', label='Stability (Right)', color='#e377c2')

    plt.title(f'Z-Scored Metrics Across Runs ({band_name.capitalize()})', fontsize=16)
    plt.xlabel('Run', fontsize=12)
    plt.ylabel('Z-Scored Value', fontsize=12)
    plt.xticks(runs)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    filename = f'all_metrics_zscore_plot_{band_name}.png'
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()

def plot_clustering_results(clustering_results, output_path):
    """
    Plots the results of K-means clustering with PCA visualization.
    
    Args:
        clustering_results: dict returned by perform_clustering
        output_path: Path to save the plot
    """
    import matplotlib.colors as mcolors
    
    pca_data = clustering_results['pca_data']
    xx, yy, Z = clustering_results['decision_boundary']
    
    plt.figure(figsize=(10, 8))
    
    # 1. Plot Decision Boundary
    # Create distinct colormap for regions
    # matching the image: Blue (left data), Red (bottom data), Green (right data) approx
    # Pastel colors for background
    cmap_boundary = mcolors.ListedColormap(['#dbe9f6', '#f2dcdb', '#d9f0d3']) # Light Blue, Light Red, Light Green
    # We might need to map clusters to specific colors if the order is random.
    # For now, let's use a standard pastel cmap and see.
    plt.imshow(Z, interpolation='bicubic',  # Image shows smooth gradient-like transitions
               extent=(xx.min(), xx.max(), yy.min(), yy.max()),
               cmap='RdBu', alpha=0.3, aspect='auto', origin='lower')
               
    # Actually, to get the smooth 3-color gradient look from likelihoods/distance would be better,
    # but hard assignments with imshow/contourf is standard for k-means boundaries.
    # Let's use contourf for cleaner boundaries if Z is discrete
    plt.contourf(xx, yy, Z, cmap=plt.cm.Pastel1, alpha=0.5)

    # 2. Plot Data Points
    # Categories: 'Improved', 'No Improvement', 'Worsened'
    # Symbols: Triangle (Worsened?), Circle (Improved?), Cross (No Imp?)
    # Colors: Blue (Worsened), Green (Improved), Red (No Imp)
    
    category_style = {
        'Improved': {'marker': 'o', 'color': '#32cd32', 'label': 'Improved'},   # Green Circle
        'No Improvement': {'marker': 'x', 'color': '#ff4500', 'label': 'No Improvement'}, # Red Cross
        'Worsened': {'marker': '^', 'color': '#1e90ff', 'label': 'Worsened'}   # Blue Triangle
    }
    
    for category, style in category_style.items():
        subset = pca_data[pca_data['Category'] == category]
        plt.scatter(subset['PC1'], subset['PC2'], 
                    c=style['color'], marker=style['marker'], label=style['label'], s=100, edgecolors='k' if style['marker']!='x' else None, linewidths=1.5 if style['marker']=='x' else 0.5)
        
        # Add labels
        for idx, row in subset.iterrows():
            plt.text(row['PC1']+0.05, row['PC2']+0.05, category, fontsize=8)

    plt.xlabel('PC1', fontsize=16)
    plt.ylabel('PC2', fontsize=16)
    plt.title('Performance Metrics', fontsize=20)
    
    # Custom legend
    plt.legend(title='Category', loc='upper right', frameon=True)
    
    plt.grid(False) # Clean look
    
    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(True) # Image has a box
    ax.spines['right'].set_visible(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
