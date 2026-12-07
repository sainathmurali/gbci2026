
import sys
import os
import pandas as pd
import argparse

# Ensure we can import from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.clustering_analysis import perform_clustering_with_correlations
from src.plotting import plot_clustering_results

def main():
    parser = argparse.ArgumentParser(description="Run Correlation Clustering on MI-BCI results.")
    parser.add_argument('--input', type=str, 
                        default='results/full_rest/complete_dataset_with_behavioral_and_fits.csv',
                        help='Path to input CSV file')
    parser.add_argument('--output_dir', type=str, default='results/full_rest/clustering',
                        help='Directory to save results')
    parser.add_argument('--n_clusters', type=int, default=3,
                        help='Number of clusters for K-means')
    
    args = parser.parse_args()
    
    input_path = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output_dir)
    
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    
    print(f"Performing Correlation Clustering (n_clusters={args.n_clusters})...")
    try:
        clustering_results = perform_clustering_with_correlations(df, n_clusters=args.n_clusters)
        
        if 'scores' in clustering_results:
            scores = clustering_results['scores']
            print(f"Clustering Quality:")
            print(f"  Silhouette Score: {scores['silhouette']:.4f}")
            print(f"  Adjusted Rand Index: {scores['ari']:.4f}")
            
        if 'clustering_data' in clustering_results:
            csv_path = os.path.join(output_dir, 'clustering_features.csv')
            print(f"Saving clustering data to {csv_path}...")
            clustering_results['clustering_data'].to_csv(csv_path)
            
        output_plot_path = os.path.join(output_dir, 'kmeans_correlation_result.png')
        print(f"Plotting results to {output_plot_path}...")
        plot_clustering_results(clustering_results, output_plot_path)
        
    except ValueError as e:
        print(f"Error during clustering: {e}")
        return
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return

    print("Done.")

if __name__ == "__main__":
    main()
