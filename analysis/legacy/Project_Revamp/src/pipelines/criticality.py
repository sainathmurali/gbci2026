"""
Criticality-marker pipeline (per subject, per run, per state).

States (all computed on the same preprocessed data as the Riemannian metrics):
    rest          : pre-cue baseline, -1.5 s .. 0 s of every imagery trial (trialwise-rest)
    task          : motor-imagery window, 0 .. 3 s of every imagery trial
    rest_session  : separate eyes-open resting recording (one value per subject, Run = 0)

Runs follow the trialwise-rest pipeline exactly: run r = trials 20(r-1)..20r-1 of the left
stream plus the same trials of the right stream (<= 5 runs, ~40 epochs per run).

Signals are band-passed 1-40 Hz (as in Settgast et al.) and decimated to 256 Hz.
Output is a long table: Subject, Run, State, ROI, Marker, Value.
"""
import os
import numpy as np
import pandas as pd
import mne
from scipy.io import loadmat

from ..utils import load_checkpoint
from .. import criticality as cr

TRIALS_PER_RUN = 20
MAX_RUNS = 5
MIN_EPOCHS_PER_STREAM = 15


def _epochs_for_stream(raw, events):
    """Epoch like the imagery pipeline (-1.99..5 s), then crop the two analysis windows.
    Returns rest (E, C, 384) and task (E, C, 768) arrays at 256 Hz."""
    raw_f = raw.copy().filter(cr.FMIN, cr.FMAX, fir_design='firwin', verbose=False)
    ep = mne.Epochs(raw_f, events, {'stimulus': 1}, tmin=-1.99, tmax=5, baseline=None,
                    preload=True, verbose=False)
    rest = ep.copy().crop(-1.5, 0, include_tmax=False).get_data()[:, :, ::2]
    task = ep.copy().crop(0, 3, include_tmax=False).get_data()[:, :, ::2]
    return rest, task


def _block_rows(block, ch_names, subject, run, state):
    """All criticality markers for one block of epochs (E, C, T) -> list of row dicts."""
    roi_idx = [ch_names.index(c) for c in cr.SENSORIMOTOR_ROI if c in ch_names]
    rows = []

    def add(marker, value, roi='global'):
        rows.append({'Subject': subject, 'Run': run, 'State': state, 'ROI': roi,
                     'Marker': marker, 'Value': float(value)})

    # --- neuronal avalanches (array-level, primary setting + sensitivity thresholds)
    m = cr.avalanche_markers(block, dt=cr.DEFAULT_DT, thr=cr.DEFAULT_THR)
    for k in ('sigma', 'alpha', 'tau'):
        add(k, m[k])
    for k in ('event_rate', 'frac_active_bins', 'n_avalanches'):
        add(f'diag_{k}', m[k])
    for k, v in cr.multiscale_markers(block, thr=cr.DEFAULT_THR).items():
        add(k, v)
    for thr in cr.SENSITIVITY_THRS:
        ms = cr.avalanche_markers(block, dt=cr.DEFAULT_DT, thr=thr)
        for k in ('sigma', 'alpha', 'tau'):
            add(f'{k}_thr{thr:g}', ms[k])

    # --- spectral / complexity markers (channel-wise -> global mean and sensorimotor ROI)
    for k, v in cr.spectral_markers(block).items():
        add(k, np.nanmean(v), 'global')
        if roi_idx:
            add(k, np.nanmean(v[roi_idx]), 'SM')
    return rows


def process_subject_criticality(i, shared_ckpt_dir='data/checkpoints', dataset_dir='data/dataset'):
    """Compute all blocks for subject i. Returns a DataFrame (or None on failure)."""
    raw_data = load_checkpoint(f"raw_data_s{i:02d}.pkl", checkpoint_dir=shared_ckpt_dir)
    if raw_data is None or 'l' not in raw_data or 'r' not in raw_data:
        return None
    subject = f"S{i:02d}"
    mat = loadmat(os.path.join(dataset_dir, f's{i:02d}.mat'))
    eeg = mat['eeg'][0, 0]
    col = 'imagery_event'                      # same event vector the other pipelines use
    event_arr = eeg[col].flatten()
    events = np.array([[j, 0, 1] for j in range(len(event_arr)) if event_arr[j] == 1])
    if len(events) == 0:
        return None

    ch_names = list(raw_data['l'].ch_names)
    rest_l, task_l = _epochs_for_stream(raw_data['l'], events)
    rest_r, task_r = _epochs_for_stream(raw_data['r'], events)

    rows = []
    n_runs = min(MAX_RUNS, int(np.ceil(len(task_l) / TRIALS_PER_RUN)))
    for run in range(1, n_runs + 1):
        sl = slice((run - 1) * TRIALS_PER_RUN, run * TRIALS_PER_RUN)
        if len(task_l[sl]) < MIN_EPOCHS_PER_STREAM or len(task_r[sl]) < MIN_EPOCHS_PER_STREAM:
            continue
        for state, (a, b) in (('rest', (rest_l, rest_r)), ('task', (task_l, task_r))):
            block = np.concatenate([a[sl], b[sl]], axis=0)
            rows += _block_rows(block, ch_names, subject, run, state)

    # separate resting recording: 60 s (skip first 3 s) -> 20 non-overlapping 3 s epochs
    if 'rest' in raw_data:
        rr = raw_data['rest'].copy().filter(cr.FMIN, cr.FMAX, fir_design='firwin', verbose=False)
        d = rr.get_data()
        start = int(3 * rr.info['sfreq'])
        n = int(3 * rr.info['sfreq'])
        n_ep = min(20, (d.shape[1] - start) // n)
        if n_ep >= 10:
            blk = np.stack([d[:, start + k * n: start + (k + 1) * n] for k in range(n_ep)])[:, :, ::2]
            rows += _block_rows(blk, ch_names, subject, 0, 'rest_session')

    return pd.DataFrame(rows)


def run_criticality_analysis(subjects, n_jobs=8, out_dir='results/criticality',
                             shared_ckpt_dir='data/checkpoints', force=False):
    """Process subjects in parallel; each subject is saved to its own CSV (resumable)."""
    from joblib import Parallel, delayed
    os.makedirs(os.path.join(out_dir, 'subjects'), exist_ok=True)

    def _one(i):
        path = os.path.join(out_dir, 'subjects', f's{i:02d}.csv')
        if os.path.exists(path) and not force:
            return i, 'cached'
        df = process_subject_criticality(i, shared_ckpt_dir=shared_ckpt_dir)
        if df is None or df.empty:
            return i, 'failed'
        df.to_csv(path, index=False)
        return i, 'done'

    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(i) for i in subjects)
    print('Status:', dict(res))
    files = [os.path.join(out_dir, 'subjects', f's{i:02d}.csv') for i in subjects]
    df = pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)], ignore_index=True)
    df.to_csv(os.path.join(out_dir, 'criticality_markers_long.csv'), index=False)
    print(f'Saved {len(df)} rows for {df.Subject.nunique()} subjects.')
    return df
