#!/usr/bin/env python
"""Retrain the paper's OAS→MDM, five-fold within-subject classifier from FIF EEG."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_score
from gbci.eeg import epochs_for_subject


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--preprocessed', type=Path, required=True)
    p.add_argument('--subjects', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args();rows=[]
    for subject in args.subjects:
        epochs=epochs_for_subject(subject.upper(),args.dataset,args.preprocessed)
        x=np.concatenate([epochs[c][0] for c in ('left','right')])
        y=np.concatenate([np.full(len(epochs[c][0]),i) for i,c in enumerate(('left','right'))])
        model=make_pipeline(Covariances(estimator='oas'),MDM(metric='riemann'))
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        scores=cross_val_score(model,x,y,cv=cv,n_jobs=1,error_score='raise')
        rows.append(dict(Subject=subject.upper(),Pipeline='MDM',Accuracy=scores.mean(),
                         Trials=len(x),FoldScores=';'.join(format(s,'.17g') for s in scores)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False,float_format='%.17g')


if __name__=='__main__':
    main()
