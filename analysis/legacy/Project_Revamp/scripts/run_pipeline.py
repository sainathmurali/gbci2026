
import argparse
import sys
import os

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipelines.epoched_rest import run_epoched_rest_analysis
from src.pipelines.full_rest import run_full_rest_analysis
from src.pipelines.trialwise_rest import run_trialwise_rest_analysis

from src.post_processing import run_post_processing

def main():
    parser = argparse.ArgumentParser(description="Run MI-BCI Analysis Pipeline")
    parser.add_argument('--method', type=str, required=True, 
                        choices=['epoched_rest', 'full_rest', 'trialwise_rest'],
                        help='Analysis method to run')
    parser.add_argument('--subjects', type=str, default='all', 
                        help='List of subjects to process (e.g. "1,2,3") or "all"')
    parser.add_argument('--n_jobs', type=int, default=1, 
                        help='Number of parallel jobs')
    
    args = parser.parse_args()
    
    # Parse subjects
    if args.subjects == 'all':
        subjects = [i for i in range(1, 53) if i not in [16,30,31,35,45,49]]
    else:
        subjects = [int(s) for s in args.subjects.split(',')]
        
    print(f"Running {args.method} for {len(subjects)} subjects with {args.n_jobs} jobs...")
    
    # Define directories
    method_ckpt_dir = os.path.join('data', 'checkpoints', args.method)
    shared_ckpt_dir = os.path.join('data', 'checkpoints')
    plots_dir = os.path.join('plots', args.method)
    results_dir = os.path.join('results', args.method)
    
    print(f"Checkpoints: {method_ckpt_dir}")
    print(f"Shared Checkpoints: {shared_ckpt_dir}")
    print(f"Plots: {plots_dir}")
    print(f"Results: {results_dir}")

    band_freqs = {
        'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
        'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
    }

    results = {}
    if args.method == 'epoched_rest':
        results = run_epoched_rest_analysis(subjects, n_jobs=args.n_jobs, method_ckpt_dir=method_ckpt_dir, shared_ckpt_dir=shared_ckpt_dir)
    elif args.method == 'full_rest':
        results = run_full_rest_analysis(subjects, n_jobs=args.n_jobs, method_ckpt_dir=method_ckpt_dir, shared_ckpt_dir=shared_ckpt_dir)
    elif args.method == 'trialwise_rest':
        results = run_trialwise_rest_analysis(subjects, n_jobs=args.n_jobs, method_ckpt_dir=method_ckpt_dir, shared_ckpt_dir=shared_ckpt_dir)
    
    
    # Run Post Processing
    if results:
        run_post_processing(results, subjects, band_freqs, args.method, plots_dir=plots_dir, results_dir=results_dir)

if __name__ == "__main__":
    main()
