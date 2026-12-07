import os
import sys
import argparse
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
warnings.filterwarnings('ignore')

import pandas as pd
from src.pipelines.criticality import run_criticality_analysis


def parse_args():
    p = argparse.ArgumentParser(description='Compute criticality markers per subject/run/state.')
    p.add_argument('--subjects', type=str, default=None,
                   help='Comma-separated subject numbers (default: the 44-subject analysis cohort).')
    p.add_argument('--n_jobs', type=int, default=8)
    p.add_argument('--force', action='store_true', help='Recompute subjects that already have output.')
    return p.parse_args()


def main():
    args = parse_args()
    if args.subjects:
        subjects = [int(s) for s in args.subjects.split(',')]
    else:
        cohort = pd.read_csv('results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv')
        subjects = sorted(int(s[1:]) for s in cohort['Subject'].unique())
    print(f'Processing {len(subjects)} subjects with n_jobs={args.n_jobs}')
    run_criticality_analysis(subjects, n_jobs=args.n_jobs, force=args.force)


if __name__ == '__main__':
    main()
