#!/usr/bin/env python
"""Replay all five trial-wise metrics, then compare with the existing run analysis.

Run from any directory. Existing covariance checkpoints are the default source;
--rebuild-covariances repeats epoching/OAS estimation from preprocessed EEG and
MAT event markers using the project's established pipeline, without overwriting it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from src.trialwise_feedback import FeedbackConfig, TrialwiseFeedback, METRICS

BANDS = ('delta','theta','alpha','beta','gamma','broadband')


def replay(subject, band, data, config, seed, out, overwrite):
    dest = out / 'subjects' / f'{subject}_{band}_seed{seed}.csv'
    done = dest.with_suffix('.json')
    signature = {'config':vars(config), 'seed':seed, 'subject':subject, 'band':band,
                 'algorithm_sha256':hashlib.sha256((ROOT/'src/trialwise_feedback.py').read_bytes()).hexdigest()}
    signature['input_sha256'] = hashlib.sha256(b''.join(
        np.ascontiguousarray(data[str(r)][band]['covariances'][c]).tobytes()
        for r in range(1,6) for c in ('left','right','rest'))).hexdigest()
    if dest.exists() and done.exists() and not overwrite:
        meta = json.loads(done.read_text())
        if all(meta.get(k) == v for k,v in signature.items()):
            return str(dest)
    begin = time.time()
    rows, blocks = [], []
    engine = TrialwiseFeedback(config)
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(subject[1:])]))
    previous = previous_modified = None
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for run in range(1,6):
            item = data[str(run)][band]
            covs = item['covariances']
            nl,nr = len(covs['left']),len(covs['right'])
            if (nl,nr,len(covs['rest'])) != (20,20,40):
                raise ValueError(f'{subject} {band} run {run}: expected 20 L/20 R/40 paired rest')
            # Source rest is [all left pre-cues, all right pre-cues]. Preserve pairing.
            order = np.array(['left']*nl + ['right']*nr)
            rng.shuffle(order)
            seen = {'left':0,'right':0}
            engine.start_block()
            for trial,c in enumerate(order,1):
                i = seen[c]
                seen[c] += 1
                rest_i = i if c == 'left' else nl+i
                values, diagnostic = engine.update(c,covs[c][i],covs['rest'][rest_i])
                row = {'Subject':subject,'band':band,'Run':run,'Trial':trial,
                       'Class':c,'ClassTrial':i+1,'OrderSeed':seed,'Calibration':run==1,
                       'left_seen':seen['left'],'right_seen':seen['right'], **diagnostic}
                for metric,value in values.items():
                    row[metric] = value
                    row['reward_'+metric] = value - previous[metric] if previous else np.nan
                    row['reward_modified_'+metric] = value - previous_modified[metric] if previous_modified else np.nan
                rows.append(row)
            raw, modified = engine.end_block()
            for metric in METRICS:
                # Audit ordinary block formula against the saved project metric.
                stored = float(item['metrics'][metric])
                reconstructed = raw[metric] * (2 if 'stability' not in metric else 1)
                if not np.isclose(stored,reconstructed,rtol=2e-6,atol=1e-8):
                    raise ValueError(f'Baseline parity failed: {subject}/{band}/{run}/{metric}: {stored} != {reconstructed}')
                blocks.append({'Subject':subject,'band':band,'Run':run,'metric':metric,
                               'static':raw[metric],'static_modified':modified[metric],
                               'stored_project':stored,'parity_abs_error':abs(stored-reconstructed)})
            previous, previous_modified = raw,modified
    pd.DataFrame(rows).to_csv(dest,index=False)
    pd.DataFrame(blocks).to_csv(dest.with_name(dest.stem+'_blocks.csv'),index=False)
    signature.update({'seconds':time.time()-begin,'warnings':len(caught),
                      'warning_messages':sorted(set(str(w.message) for w in caught))})
    done.write_text(json.dumps(signature,indent=2))
    return str(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subjects',default='all',help='all = the existing 44-subject behavioural cohort; or S01,S02')
    p.add_argument('--bands',default=','.join(BANDS))
    p.add_argument('--seeds',default='0,1',help='Simulated between-class order sensitivity')
    p.add_argument('--n-jobs',type=int,default=12)
    p.add_argument('--alpha-mean',type=float,default=.9)
    p.add_argument('--alpha-dispersion',type=float,default=.9)
    p.add_argument('--queue',type=int,default=5)
    p.add_argument('--rest-queue',type=int,default=10)
    p.add_argument('--subset',type=int,default=5)
    p.add_argument('--output',type=Path,default=ROOT/'results/trialwise_feedback')
    p.add_argument('--rebuild-covariances',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--skip-analysis',action='store_true')
    p.add_argument('--skip-paper-analysis',action='store_true',help='Skip the complete GBCIC Figures 1–6 comparison')
    args=p.parse_args()
    args.output=args.output.resolve(); (args.output/'subjects').mkdir(parents=True,exist_ok=True)
    cohort=pd.read_csv(ROOT/'results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv')
    subjects=sorted(cohort.Subject.unique()) if args.subjects=='all' else [s.strip().upper() if s.strip().upper().startswith('S') else f'S{int(s):02d}' for s in args.subjects.split(',')]
    if not set(subjects)<=set(cohort.Subject): raise ValueError('Subjects must belong to the behavioural cohort')
    bands=args.bands.split(','); seeds=list(map(int,args.seeds.split(',')))
    if not set(bands)<=set(BANDS): raise ValueError('Unknown band')
    cfg=FeedbackConfig(args.alpha_mean,args.alpha_dispersion,args.queue,args.rest_queue,args.subset)
    manifest={'subjects':subjects,'bands':bands,'seeds':seeds,'config':vars(cfg),
              'input':'preprocessed EEG rebuilt' if args.rebuild_covariances else 'existing trialwise_rest covariance checkpoints',
              'windows':'imagery [0,3] s; paired pre-cue [-1.5,0] s; existing zero-phase filtering',
              'ordering':'seeded simulated interleaving; class-internal chronology preserved; true interclass order unavailable',
              'calibration_run':1,'primary_runs':[2,3,4,5],'paper_distinctiveness_scale':1,'project_distinctiveness_scale':2,
              'python':sys.version,'numpy':np.__version__}
    import scipy,pyriemann
    manifest.update({'scipy':scipy.__version__,'pyriemann':pyriemann.__version__})
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for band in bands:
        print(f'Band {band}: {len(subjects)} subjects x {len(seeds)} order seeds',flush=True)
        if args.rebuild_covariances:
            # Established epoching pipeline reads paths relative to ROOT.
            os.chdir(ROOT)
            from src.pipelines.trialwise_rest import process_subject_trialwise_rest
            with parallel_config(backend='loky',inner_max_num_threads=1):
                pairs=Parallel(n_jobs=args.n_jobs)(delayed(process_subject_trialwise_rest)(int(s[1:]),band,str(ROOT/'data/checkpoints')) for s in subjects)
            if any(x is None for x in pairs): raise RuntimeError('Covariance rebuild failed')
            data=dict(pairs)
        else:
            data=joblib.load(ROOT/f'data/checkpoints/trialwise_rest/distinctdict_{band}.pkl')
        with parallel_config(backend='loky',inner_max_num_threads=1):
            Parallel(n_jobs=args.n_jobs,verbose=5)(delayed(replay)(s,band,data[f'{int(s[1:])}distinct'],cfg,seed,args.output,args.overwrite) for s in subjects for seed in seeds)
        del data
    if not args.skip_analysis:
        from analyze_trialwise_feedback import analyze
        analyze(args.output)
        if not args.skip_paper_analysis and len(subjects)==44 and set(bands)==set(BANDS):
            from analyze_gbcic_trialwise_results import analyze_paper_results
            analyze_paper_results(args.output)

if __name__=='__main__':main()
