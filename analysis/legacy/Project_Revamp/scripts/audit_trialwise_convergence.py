#!/usr/bin/env python
"""Numerical sensitivity of sampled 64-channel means to iteration limits.

This audits convergence warnings without changing the project-matching estimator.
The sampled queue-like groups are fixed in advance, not selected for agreement.
"""
import argparse
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance, distance_riemann
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results/trialwise_feedback');args=p.parse_args()
    rows=[]
    with threadpool_limits(limits=1):
        for band in ('delta','theta','alpha','beta','gamma','broadband'):
            data=joblib.load(ROOT/f'data/checkpoints/trialwise_rest/distinctdict_{band}.pkl')
            for sub in (1,7,21):
                c=data[f'{sub}distinct']['1'][band]['covariances']
                for cls,start,n in (('left',0,5),('left',5,5),('right',0,5),('rest',0,10),('rest',20,10)):
                    x=c[cls][start:start+n]
                    with warnings.catch_warnings(record=True) as w50:
                        warnings.simplefilter('always');a=mean_riemann(x,maxiter=50)
                    with warnings.catch_warnings(record=True) as w200:
                        warnings.simplefilter('always');b=mean_riemann(x,maxiter=200)
                    pa,pb=[float(np.mean(distance(x,m,metric='riemann'))) for m in (a,b)]
                    rows.append({'Subject':f'S{sub:02d}','band':band,'class':cls,'start':start,'n':n,
                                 'warnings_50':len(w50),'warnings_200':len(w200),
                                 'mean_distance_50_to_200':float(distance_riemann(a,b)),
                                 'dispersion_relative_difference':abs(pa-pb)/pb})
            print(band,flush=True)
            del data
    args.output.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(args.output/'numerical_convergence_audit.csv',index=False)
    print(pd.DataFrame(rows).groupby('band')[['warnings_50','warnings_200','mean_distance_50_to_200','dispersion_relative_difference']].max().to_string())

if __name__=='__main__':main()
