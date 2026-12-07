#!/usr/bin/env python
"""Corrected offline preprocessing, separate from the historical paper snapshots."""
import argparse
import json
from pathlib import Path
from scipy.io import loadmat
from gbci.preprocessing import preprocess_calibration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mat', type=Path, required=True)
    p.add_argument('--subject', required=True, help='For example S01')
    p.add_argument('--input-unit', choices=('V','uV'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--streams', nargs='+', choices=('left','right','rest'), default=['left','right'])
    args = p.parse_args()
    eeg = loadmat(args.mat, simplify_cells=True)['eeg']
    args.output.mkdir(parents=True, exist_ok=True)
    for label in args.streams:
        key = 'rest' if label == 'rest' else 'imagery_'+label
        raw, _, _, record = preprocess_calibration(eeg[key],float(eeg['srate']),args.input_unit)
        path = args.output/f'{args.subject.upper()}_{label}_raw.fif'
        raw.save(path, fmt='double', overwrite=False)
        path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__ == '__main__':
    main()
