#!/usr/bin/env python
"""Compute run-level metrics from preprocessed FIF and the public MAT cue markers."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from gbci.eeg import epochs_for_subject
from gbci.metrics import oas_covariances, five_runwise_metrics
from gbci.paper import BANDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--preprocessed', type=Path, required=True)
    p.add_argument('--subjects', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args(); rows=[]
    for subject in args.subjects:
        subject=subject.upper()
        for band in BANDS:
            epochs=epochs_for_subject(subject,args.dataset,args.preprocessed,band)
            covs={c:(oas_covariances(x),oas_covariances(r)) for c,(x,r) in epochs.items()}
            if min(len(covs[c][0]) for c in covs)<100:
                raise ValueError('Paper reproduction requires five complete 20-trial runs per class')
            for run in range(1,6):
                sl=slice((run-1)*20,run*20)
                values=five_runwise_metrics(covs['left'][0][sl],covs['right'][0][sl],
                                            np.concatenate([covs['left'][1][sl],covs['right'][1][sl]]))
                rows.extend(dict(Subject=subject,Run=run,band=band,metric=k,Metric_Value=v) for k,v in values.items())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False,float_format='%.17g')


if __name__=='__main__':
    main()
