#!/usr/bin/env python
"""Reproduce Figures 1–6 analyses from released derived tables, without raw EEG.

From the repository root: python analysis/reproduce.py --output analysis/results
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'gbci2026-matplotlib'))
import numpy as np
import pandas as pd
from gbci.legacy_slopes import extract_metric_slopes
from gbci.paper import (validate_runwise, behavioral_summary, trajectory_summary, correlations,
                        effects, group_statistics, classifier_summary)
from gbci.plotting import plot_figures

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/derived')
    p.add_argument('--output', type=Path, default=ROOT/'results')
    p.add_argument('--permutations', type=int, default=5000)
    p.add_argument('--seed', type=int, default=105)
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args()
    data_dir, out = args.input.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(data_dir/'runwise_metrics.csv')
    fixed = validate_runwise(raw)
    questionnaire = pd.read_csv(data_dir/'questionnaire.csv')
    slopes = extract_metric_slopes(raw)
    published = pd.read_csv(data_dir/'published_subject_slopes.csv')
    a, b = (d.set_index('Subject').sort_index() for d in (slopes, published))
    columns = [c for c in a if c not in ('Category', 'Performance_Slope')]
    slope_error = float(np.abs(a[columns]-b[columns]).to_numpy().max())
    if not np.allclose(a[columns], b[columns], rtol=1e-10, atol=1e-12):
        raise ValueError(f'Saved slope parity failed: {slope_error}')
    behavior = behavioral_summary(questionnaire, raw)
    trajectory = trajectory_summary(fixed)
    corr = correlations(raw)
    ovr = effects(slopes)
    saved_ovr = pd.read_csv(data_dir/'published_ovr_effects.csv')
    ov = ovr.merge(saved_ovr, on=['Category', 'Feature'], suffixes=('', '_saved'), validate='one_to_one')
    effect_error = float(abs(ov.Cohens_d-ov.Cohens_d_saved).max())
    if len(ov) != 90 or effect_error > 1e-10:
        raise ValueError(f'Saved OVR parity failed: {effect_error}')
    saved_corr = pd.read_csv(data_dir/'published_correlations.csv')
    old = saved_corr.assign(Category=saved_corr.category.where(saved_corr.category != 'All', 'All'))
    cc = corr[corr.Filtering == 'legacy_raw_abs2'].merge(old, on=['band', 'metric', 'run', 'Category'], validate='one_to_one')
    corr_error = float(abs(cc.rho-cc.r_value).max())
    if len(cc) != 700 or corr_error > 1e-10 or not np.array_equal(cc.N, cc.n):
        raise ValueError(f'Saved correlation parity failed: {corr_error}, {len(cc)} cells')
    groups = group_statistics(slopes, args.permutations, args.seed)
    mdm, info = classifier_summary(pd.read_csv(data_dir/'classifier_results.csv'), raw)
    if not np.isclose(info['Pearson_r'], .321142775, atol=1e-6):
        raise ValueError('Figure 6 correlation does not match the paper')
    tables = dict(fig1_behavior=behavior, fig2_trajectories=trajectory, fig3_correlations=corr,
                  fig4_group_statistics=groups, fig5_ovr_effects=ovr, fig6_mdm_subjects=mdm,
                  subject_slopes=slopes)
    for name, table in tables.items():
        table.to_csv(out/(name+'.csv'), index=False, float_format='%.17g')
    (out/'fig6_mdm_statistics.json').write_text(json.dumps(info, indent=2)+'\n')
    if not args.no_plots:
        plot_figures(out, tables, pd.read_csv(data_dir/'published_group_statistics.csv'))
    audit = dict(subjects=44, group_counts=raw.drop_duplicates('Subject').Category.value_counts().to_dict(),
                 fixed_bands=6, metrics=5, tested_slope_features=30,
                 max_saved_slope_error=slope_error, max_saved_effect_error=effect_error,
                 historical_correlation_cells_verified=len(cc), max_saved_correlation_error=corr_error,
                 MDM_r=info['Pearson_r'], MDM_p=info['Pearson_p'],
                 permutations=args.permutations, seed=args.seed,
                 permutation_note='Historical random seed was not recorded; new seeded Monte Carlo p-values can differ from the published snapshot.',
                 raw_eeg_reprocessed=False, classifier_retrained=False,
                 packages={k:importlib.metadata.version(k) for k in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'matplotlib', 'statsmodels')},
                 inputs={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(data_dir.glob('*.csv'))})
    (out/'reproduction_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    print(json.dumps(audit, indent=2))
    print('Results:', out)


if __name__ == '__main__':
    main()
