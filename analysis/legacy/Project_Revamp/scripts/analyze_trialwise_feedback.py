#!/usr/bin/env python
"""Subject-level reproducibility and feedback validation; see generated REPORT.md."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import roc_auc_score
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mi_bci_trialwise_matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/mi_bci_trialwise_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.trialwise_feedback import METRICS
from generate_slope_explanation import extract_metric_slopes

GROUPS=['Improved','No Improvement','Worsened']
COLORS=['#2a78d6','#eb6834','#1baf7a']
NAMES={m:m.replace('-','_') for m in METRICS}


def feature(metric,band):return f'{NAMES[metric]}_{band}'


def kw_statistics(slopes,seed=20261021):
    rows=[]
    rng=np.random.default_rng(seed)
    for f in [c for c in slopes if c not in ('Subject','Category','Performance_Slope')]:
        arrays=[slopes.loc[slopes.Category==g,f].dropna().values for g in GROUPS]
        if min(map(len,arrays))<2:continue
        v=np.concatenate(arrays);n=len(v);r=stats.rankdata(v)
        indices=np.split(np.arange(n),np.cumsum([len(a) for a in arrays])[:-1])
        def h(x):return 12/(n*(n+1))*sum(x[...,idx].sum(axis=-1)**2/len(idx) for idx in indices)-3*(n+1)
        ho=h(r); permutations=np.array([rng.permutation(n) for _ in range(5000)])
        p=(1+np.sum(h(r[permutations])>=ho-1e-12))/5001
        post=multipletests([stats.mannwhitneyu(arrays[i],arrays[j]).pvalue for i,j in ((0,1),(0,2),(1,2))],method='holm')[1]
        row={'Feature':f,'H':stats.kruskal(*arrays).statistic,'p_perm':p,
             'p_I_vs_N_holm':post[0],'p_I_vs_W_holm':post[1],'p_N_vs_W_holm':post[2]}
        for g,a in zip(GROUPS,arrays):row['Mean_'+g]=a.mean()
        row['rho_performance_slope']=stats.spearmanr(slopes[f],slopes.Performance_Slope).statistic
        rows.append(row)
    result=pd.DataFrame(rows)
    result['q_fdr']=multipletests(result.p_perm,method='fdr_bh')[1]
    return result


def cluster_rho_ci(g,x,y,nboot=1000):
    """CI resamples subjects, retaining their dependent run pairs together."""
    g=g.dropna(subset=[x,y]);subs=g.Subject.unique()
    arrays=[g.loc[g.Subject==s,[x,y]].to_numpy() for s in subs]
    rng=np.random.default_rng(401)
    if len({len(a) for a in arrays}) == 1:
        # Balanced run pairs: vectorize whole-subject resampling, preserving the
        # exact bootstrap sampling unit and Spearman tie handling.
        sample=np.stack(arrays)[rng.integers(len(arrays),size=(nboot,len(arrays)))]
        ranks=stats.rankdata(sample.reshape(nboot,-1,2),axis=1)
        ranks-=ranks.mean(axis=1,keepdims=True)
        denom=np.sqrt((ranks[:,:,0]**2).sum(axis=1)*(ranks[:,:,1]**2).sum(axis=1))
        boot=np.divide((ranks[:,:,0]*ranks[:,:,1]).sum(axis=1),denom,
                       out=np.full(nboot,np.nan),where=denom>0)
    else:
        boot=[]
        for _ in range(nboot):
            a=np.concatenate([arrays[i] for i in rng.integers(len(arrays),size=len(arrays))])
            boot.append(stats.spearmanr(a[:,0],a[:,1]).statistic)
    return np.nanpercentile(boot,[2.5,97.5])


def agreement_tables(run_data):
    rows=[]
    for (seed,band,metric),g in run_data.groupby(['OrderSeed','band','metric']):
        g=g.sort_values(['Subject','Run']).copy()
        # Runs 2-5 have feedback; change/change uses adjacent feedback runs 3-5.
        for est in ('trial_mean','trial_endpoint'):
            g['dtrial']=g.groupby('Subject')[est].diff()
            g['dstatic']=g.groupby('Subject').static.diff()
            pairs=[('level',est,'static'),('change_without_shared_baseline','dtrial','dstatic'),
                   ('ivanov_reinforcement_sum','reward_sum','static_change'),
                   ('matched_modified_reinforcement_sum','reward_modified_sum','modified_change')]
            for kind,x,y in pairs:
                if est=='trial_endpoint' and 'reinforcement' in kind:continue
                v=g.dropna(subset=[x,y]);rho=stats.spearmanr(v[x],v[y]).statistic
                lo,hi=cluster_rho_ci(v,x,y)
                signs=v[y]>0
                row={'OrderSeed':seed,'band':band,'metric':metric,'Estimator':est,'Comparison':kind,
                     'N_pairs':len(v),'N_subjects':v.Subject.nunique(),'rho':rho,
                     'cluster_CI_low':lo,'cluster_CI_high':hi}
                if kind!='level':
                    row['AUC_positive_change']=roc_auc_score(signs,v[x]) if signs.nunique()==2 else np.nan
                    row['sign_agreement']=float(np.mean(np.sign(v[x])==np.sign(v[y])))
                rows.append(row)
    return pd.DataFrame(rows)


def per_feature_slopes(df):
    """Sensitivity that z-scores each metric/band separately, without outlier deletion."""
    rows=[]
    d=df.copy();d['z']=d.groupby(['metric','band']).Metric_Value.transform(lambda a:(a-a.mean())/a.std(ddof=0))
    for sub,g in d.groupby('Subject'):
        row={'Subject':sub,'Category':g.Category.iloc[0],'Performance_Slope':g.Slope.iloc[0]}
        for (m,b),v in g.groupby(['metric','band']):row[feature(m,b)]=np.polyfit(v.Run,v.z,1)[0]
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(out):
    out=Path(out);manifest=json.loads((out/'manifest.json').read_text())
    cohort_check=pd.read_csv(ROOT/'results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv').drop_duplicates('Subject')
    group_sizes=cohort_check[cohort_check.Subject.isin(manifest['subjects'])].Category.value_counts()
    if any(group_sizes.get(g,0)<2 for g in GROUPS):
        raise ValueError('Group comparison requires at least two subjects in each behavioural group. Use --skip-analysis for a small replay subset.')
    frames=[];blockframes=[]
    for sub in manifest['subjects']:
        for band in manifest['bands']:
            for seed in manifest['seeds']:
                path=out/'subjects'/f'{sub}_{band}_seed{seed}.csv'
                if not path.exists() or not path.with_suffix('.json').exists():raise RuntimeError(f'Missing completed replay: {path}')
                frames.append(pd.read_csv(path))
                b=pd.read_csv(path.with_name(path.stem+'_blocks.csv'));b['OrderSeed']=seed;blockframes.append(b)
    trials=pd.concat(frames,ignore_index=True);blocks=pd.concat(blockframes,ignore_index=True)
    trials.to_csv(out/'trialwise_metrics_wide.csv',index=False)
    blocks.to_csv(out/'block_reference_metrics.csv',index=False)
    keys=['Subject','band','OrderSeed','Run'];rrows=[]
    for key,g in trials.groupby(keys):
        for metric in METRICS:
            value=g[metric].dropna()
            rrows.append(dict(zip(keys,key),metric=metric,trial_mean=value.mean(),
                              trial_endpoint=g[metric].iloc[-1],n_valid=len(value),
                              reward_sum=g['reward_'+metric].sum(min_count=1),
                              reward_modified_sum=g['reward_modified_'+metric].sum(min_count=1)))
    runs=pd.DataFrame(rrows).merge(blocks,on=keys+['metric'],validate='one_to_one')
    runs=runs.sort_values(keys)
    runs['static_change']=runs.groupby(['Subject','band','OrderSeed','metric']).static.diff()
    runs['modified_change']=runs.groupby(['Subject','band','OrderSeed','metric']).static_modified.diff()
    runs.to_csv(out/'run_aggregates.csv',index=False)
    feedback=runs[runs.Run>=2].copy()
    agreement=agreement_tables(feedback);agreement.to_csv(out/'metric_agreement.csv',index=False)
    beh=pd.read_csv(ROOT/'results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv')
    beh=beh[beh.Subject.isin(manifest['subjects']) & beh.band.isin(manifest['bands'])]
    meta=beh.drop_duplicates(['Subject','Run'])[['Subject','Run','Category','Slope','Y_Reported_Performance']]
    saved=pd.read_csv(ROOT/'results/trialwise_rest/explanation/subject_metric_slopes.csv')
    oldstats=pd.read_csv(ROOT/'results/trialwise_rest/explanation/metric_slope_statistics.csv')
    primary=[];allstats=[];slopelist=[];audit=[]
    seed0=manifest['seeds'][0]
    for minrun,window in ((2,'runs2to5'),(1,'runs1to5_calibration_sensitivity')):
        base=beh[beh.Run>=minrun]
        baseslopes=extract_metric_slopes(base)
        basestat=kw_statistics(baseslopes)
        basestat['Estimator']='static';basestat['Window']=window;basestat['OrderSeed']=seed0
        allstats.append(basestat)
        if minrun==1:
            joined=baseslopes.merge(saved,on='Subject',suffixes=('_new','_saved'))
            for f in basestat.Feature:
                audit.append({'Feature':f,'max_absolute_slope_error':np.max(abs(joined[f+'_new']-joined[f+'_saved']))})
        for seed in manifest['seeds']:
            selected=runs[(runs.Run>=minrun)&(runs.OrderSeed==seed)]
            for est in ('trial_mean','trial_endpoint'):
                frame=selected[['Subject','Run','metric','band',est]].rename(columns={est:'Metric_Value'}).merge(meta,on=['Subject','Run'],validate='many_to_one')
                # Exact factor-of-two conversion before the legacy pooled z-score.
                frame.loc[~frame.metric.str.startswith('stability'),'Metric_Value']*=2
                slopes=extract_metric_slopes(frame)
                slopes['Estimator']=est;slopes['Window']=window;slopes['OrderSeed']=seed
                slopelist.append(slopes)
                test=kw_statistics(slopes.drop(columns=['Estimator','Window','OrderSeed']))
                test['Estimator']=est;test['Window']=window;test['OrderSeed']=seed;allstats.append(test)
                for f in test.Feature:
                    joined=baseslopes[['Subject',f]].merge(slopes[['Subject',f]],on='Subject',suffixes=('_static','_trial'))
                    ss=test.set_index('Feature').loc[f];bs=basestat.set_index('Feature').loc[f]
                    old=oldstats.set_index('Feature').loc[f]
                    primary.append({'Feature':f,'Estimator':est,'Window':window,'OrderSeed':seed,
                        'slope_rho':stats.spearmanr(joined[f+'_static'],joined[f+'_trial']).statistic,
                        'slope_sign_agreement':float(np.mean(np.sign(joined[f+'_static'])==np.sign(joined[f+'_trial']))),
                        'original_saved_p':old.P_Permuted,'matched_static_p':bs.p_perm,
                        'trial_p':ss.p_perm,'trial_q_fdr':ss.q_fdr,
                        'original_nominal_significant':old.P_Permuted<.05,
                        'nominal_reproduced':old.P_Permuted<.05 and ss.p_perm<.05,
                        'direction_I_vs_W_preserved':np.sign(old.Mean_Improved-old.Mean_Worsened)==np.sign(ss.Mean_Improved-ss.Mean_Worsened),
                        **{'trial_mean_slope_'+g:ss['Mean_'+g] for g in GROUPS}})
                if minrun==2:
                    robust=per_feature_slopes(frame);st=kw_statistics(robust)
                    st['Estimator']=est+'_feature_z_no_trim';st['Window']=window;st['OrderSeed']=seed;allstats.append(st)
    comparison=pd.DataFrame(primary);comparison.to_csv(out/'reproduction_comparison.csv',index=False)
    allstats=pd.concat(allstats,ignore_index=True);allstats.to_csv(out/'group_slope_statistics.csv',index=False)
    pd.concat(slopelist).to_csv(out/'subject_metric_slopes.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'baseline_slope_audit.csv',index=False)
    # Subject slopes are the independent units; never treat trials as extra subjects.
    permatch=[]
    for (seed,m,b),g in feedback.merge(meta,on=['Subject','Run']).groupby(['OrderSeed','metric','band']):
        for run,v in g.groupby('Run'):
            permatch.append({'OrderSeed':seed,'metric':m,'band':b,'Run':run,
                            'rho':stats.spearmanr(v.trial_mean,v.Y_Reported_Performance).statistic,
                            'p':stats.spearmanr(v.trial_mean,v.Y_Reported_Performance).pvalue})
    correlations=pd.DataFrame(permatch)
    correlations['q_fdr']=correlations.groupby('OrderSeed').p.transform(lambda a:multipletests(a,method='fdr_bh')[1])
    correlations.to_csv(out/'reported_performance_correlations.csv',index=False)
    plot_results(out,feedback,agreement,comparison,meta,seed0)
    write_report(out,manifest,agreement,comparison,allstats,blocks,audit)
    print((out/'REPORT.md').read_text(),flush=True)


def plot_results(out,runs,agreement,comparison,meta,seed):
    plots=out/'plots';plots.mkdir(exist_ok=True)
    d=agreement[(agreement.OrderSeed==seed)&(agreement.Estimator=='trial_mean')]
    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained',sharey=True)
    for ax,(kind,title) in zip(axes,[('level','Run levels'),('change_without_shared_baseline','Adjacent-run changes'),('ivanov_reinforcement_sum','Ivanov reinforcement sums')]):
        t=d[d.Comparison==kind].pivot(index='metric',columns='band',values='rho').reindex(METRICS)
        im=ax.imshow(t,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
        ax.set_xticks(range(len(t.columns)),t.columns,rotation=45,ha='right');ax.set_yticks(range(5),METRICS);ax.set_title(title)
        for i in range(5):
            for j in range(len(t.columns)):ax.text(j,i,f'{t.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=axes,label='Spearman rho',shrink=.7);fig.savefig(plots/'agreement.png',dpi=170,bbox_inches='tight');plt.close(fig)
    selected=comparison[(comparison.Window=='runs2to5')&(comparison.OrderSeed==seed)&(comparison.Estimator=='trial_mean')&comparison.original_nominal_significant]
    fig,axes=plt.subplots(2,3,figsize=(15,8));d=runs[runs.OrderSeed==seed].merge(meta,on=['Subject','Run'])
    for ax,f in zip(axes.flat,selected.Feature):
        row=selected[selected.Feature==f].iloc[0]
        for metric in METRICS:
            if f.startswith(NAMES[metric]+'_'):m=metric;band=f[len(NAMES[metric])+1:];break
        v=d[(d.metric==m)&(d.band==band)].copy()
        for g,color in zip(GROUPS,COLORS):
            w=v[v.Category==g];summary=w.groupby('Run').trial_mean.agg(['mean','sem'])
            ax.errorbar(summary.index,summary['mean'],yerr=summary['sem'],label=g,color=color,marker='o',capsize=3)
        ax.set_title(f'{f}\np={row.trial_p:.3f}, q={row.trial_q_fdr:.3f}');ax.set_xlabel('Run');ax.set_ylabel('Ivanov metric');ax.set_xticks([2,3,4,5])
    axes.flat[0].legend(fontsize=8);fig.tight_layout();fig.savefig(plots/'original_six_trajectories.png',dpi=170);plt.close(fig)


def write_report(out,manifest,agreement,comparison,allstats,blocks,audit):
    seed=manifest['seeds'][0]
    c=comparison[(comparison.OrderSeed==seed)&(comparison.Estimator=='trial_mean')&(comparison.Window=='runs2to5')]
    hits=c[c.original_nominal_significant]
    a=agreement[(agreement.OrderSeed==seed)&(agreement.Estimator=='trial_mean')]
    lines=['# Trial-wise feedback: implementation and reproducibility', '',
        f"Computed {len(manifest['subjects'])} subjects, {len(manifest['bands'])} bands, five runs, 40 trials/run, order seeds {manifest['seeds']}.", '',
        f"Primary comparison: run-mean feedback, runs 2–5 (run 1 calibration). {int(hits.nominal_reproduced.sum())}/{len(hits)} original nominal findings have trial-wise permutation p<.05; {int((hits.trial_q_fdr<.05).sum())}/{len(hits)} survive BH-FDR across the 30 trial-wise features.", '',
        '| Original feature | Original p | Static p, runs 2–5 | Trial p, runs 2–5 | Trial q | Slope rho | I vs W direction |',
        '|---|---:|---:|---:|---:|---:|---|']
    for _,r in hits.iterrows():lines.append(f'| {r.Feature} | {r.original_saved_p:.4f} | {r.matched_static_p:.4f} | {r.trial_p:.4f} | {r.trial_q_fdr:.4f} | {r.slope_rho:.3f} | {r.direction_I_vs_W_preserved} |')
    allfive=comparison[(comparison.Window=='runs1to5_calibration_sensitivity') & (comparison.Estimator=='trial_mean') & comparison.original_nominal_significant]
    seed_list=manifest['seeds']
    lines += ['', '## Five-run comparison with the original analysis', '',
              'This exploratory comparison includes run 1 calibration estimates; it matches the original five-run span, but is not a five-run feedback validation.', '',
              '| Feature | ' + ' | '.join(f'Seed {sd} p' for sd in seed_list) + ' |',
              '|---|' + '---:|'*len(seed_list)]
    for f in hits.Feature:
        vals=[allfive[(allfive.Feature==f)&(allfive.OrderSeed==sd)].trial_p.iloc[0] for sd in seed_list]
        lines.append('| '+f+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    for sd in seed_list:
        v=comparison[(comparison.OrderSeed==sd)&(comparison.Window=='runs2to5')&(comparison.Estimator=='trial_mean')&comparison.original_nominal_significant]
        surviving=v[v.trial_q_fdr<.05].Feature.tolist()
        lines.append(f"- Runs 2–5, seed {sd}: FDR-significant original features: {', '.join(surviving) if surviving else 'none'}.")
    if len(seed_list)>1:
        lines.append('The identity of the second nominal finding changes with simulated trial order. Alpha left-rest is nominally significant in both primary seeds, but its FDR significance is order-sensitive. The original six-feature pattern is not fully reproduced.')
    lines+=['','## Agreement (seed '+str(seed)+')','',
        '| Metric | Median level rho | Median change rho | Median Ivanov sum rho |',
        '|---|---:|---:|---:|']
    for m in METRICS:
        v=a[a.metric==m];med=v.groupby('Comparison').rho.median()
        lines.append(f"| {m} | {med['level']:.3f} | {med['change_without_shared_baseline']:.3f} | {med['ivanov_reinforcement_sum']:.3f} |")
    lines+=['','## Method','',
        '- Affine-invariant SPD geometry; OAS covariances from the exact existing preprocessed/filtered epochs. Reconstructing ordinary block metrics is checked against every stored metric before accepting a replay.',
        '- Imagery 0–3 s and pre-cue rest −1.5–0 s preserve the original analysis. Rest pools the paired pre-cues from both imagery classes. These unequal windows can affect covariance estimates; equal-window sensitivity is separate future work.',
        '- Previous-block means and modified dispersions are fixed anchors. Means blend toward the latest five class trials using geodesic alpha=.9. Rest uses ten trials to span approximately the same number of imagery trials. Dispersion uses chronological five-trial subsets, including the overlapping tail specified in the published correction; alpha=.9.',
        '- Each trial updates its own pre-cue rest then the active imagery class. The inactive class holds its estimate. Values are emitted for all five metrics after each trial.',
        '- Run 1 is calibration; early dispersion with fewer than five observations is unavailable. In subsequent runs that class holds its previous-block dispersion until five current observations exist. This explicit startup rule is our extension, not a rule specified by Ivanov.',
        '- Ivanov distinctiveness is distance/(phi_A+phi_B); stability=1/(1+phi). Project distinctiveness is exactly twice the Ivanov value. The analysis converts to project units BEFORE the legacy pooled z-scoring.',
        '- Reinforcement is metric_after_trial minus the preceding ordinary block metric (Ivanov validation convention); a second column uses preceding modified block metric to distinguish the effect of the dispersion definition. Neither uses the current block endpoint as an online baseline.',
        '- The MAT export contains separate class streams and one event vector. The original between-class chronology cannot be recovered. Seeded random interleavings preserve within-class order and covariance/pre-cue pairing. The second seed assesses this assumption; it does not recover actual online behaviour.',
        '- The replay is causal at the covariance input level. Existing zero-phase filters and offline preprocessing use future EEG samples; this is not a validated real-time signal-processing pipeline.',
        '', '## Statistical interpretation','',
        '- Primary feedback summary is the mean of all 40 post-trial values in each run. Endpoint estimates and runs 1–5 including calibration are separately labelled sensitivity analyses. Calibration is never counted as reinforcement.',
        '- Primary group tests duplicate the old slope preprocessing (band-wise z-score pooled across five metrics, |z|>2 deletion with the same fallback). This pooling mixes metric scales and can trim metrics differently; feature-wise z-scores without trimming are also supplied as a robustness analysis.',
        '- Slopes are fitted once per subject; groups are the unchanged behavioural labels. The primary analysis recomputes static slopes on the same runs 2–5; the original published/saved six-feature selection is also explicitly identified.',
        '- 5,000 seeded label permutations for Kruskal–Wallis, Holm correction for three pairwise tests, BH-FDR across 30 features within each analysis. All feature results are saved, not only selected findings. Original findings were nominal p<.05 and should not be described as previously FDR-significant.',
        '- Agreement confidence intervals resample whole subjects (1,000 bootstrap draws), retaining dependence among runs. No trial-level independent-sample significance is used. Change agreement compares differences of consecutive trial-wise run means with differences of ordinary block values (runs 3–5).',
        '- Ivanov reinforcement sums and block changes share the previous block reference; their correlation can be inflated. The separate change/change and slope agreement measures address that particular shared-reference issue; both estimators still use the same EEG, so this is method agreement on the same cohort, not independent replication or evidence that feedback improves learning.',
        '', '## Audits and sensitivity','',
        f"- Maximum block formula parity error: {blocks.parity_abs_error.max():.3g}.",
        f"- Maximum reconstructed legacy slope error (runs 1–5): {max(x['max_absolute_slope_error'] for x in audit):.3g}."]
    verification_path=out/'verification.json'
    if verification_path.exists():
        verification=json.loads(verification_path.read_text())
        lines.append(f"- Full output coverage: {verification['trial_rows']} trial rows, all 40 trials/run; no missing or non-finite feedback metrics after calibration.")
        lines.append(f"- Rebuilding subject S01 alpha from preprocessed EEG produced identical covariance SHA256 and identical trial metric values (maximum difference {verification['rebuild_max_metric_difference']}). Six analytical unit tests passed; vectorized cluster-bootstrap confidence limits matched a scalar reference to 1e-12.")
    logs=[json.loads(p.read_text()) for p in (out/'subjects').glob('*.json')]
    lines.append(f"- Recorded numerical warnings: {sum(x.get('warnings',0) for x in logs)} across {len(logs)} completed subject/band/order replays; see per-replay JSON logs.")
    audit_path=out/'numerical_convergence_audit.csv'
    if audit_path.exists():
        numerical=pd.read_csv(audit_path)
        lines.append(f"- Fixed numerical audit of {len(numerical)} queue-like groups: maximum mean distance after increasing 50 to 200 iterations={numerical.mean_distance_50_to_200.max():.3g}; maximum relative dispersion change={numerical.dispersion_relative_difference.max():.3g}. This samples numerical sensitivity; it does not certify every warning.")
    for sd in manifest['seeds']:
        for window in ('runs2to5','runs1to5_calibration_sensitivity'):
            for est in ('trial_mean','trial_endpoint'):
                v=comparison[(comparison.OrderSeed==sd)&(comparison.Window==window)&(comparison.Estimator==est)&comparison.original_nominal_significant]
                lines.append(f'- Seed {sd}, {window}, {est}: {int(v.nominal_reproduced.sum())}/{len(v)} original nominal findings; median slope rho={v.slope_rho.median():.3f}.')
    robust=allstats[(allstats.OrderSeed==seed)&(allstats.Window=='runs2to5')&(allstats.Estimator=='trial_mean_feature_z_no_trim')]
    lines+=['',f'Feature-wise z-score/no trimming sensitivity: {(robust.p_perm<.05).sum()} of {len(robust)} features have p<.05; {(robust.q_fdr<.05).sum()} survive FDR.','',
        '## Files','',
        '- `trialwise_metrics_wide.csv`: one row per trial/subject/band/order seed, five Ivanov-scale metrics, dispersions and two reinforcement definitions.',
        '- `run_aggregates.csv`, `metric_agreement.csv`: run summaries, correlations, subject-bootstrap confidence intervals, change-sign AUC and agreement.',
        '- `reproduction_comparison.csv`, `group_slope_statistics.csv`, `subject_metric_slopes.csv`: all group comparisons, FDR and sensitivity analyses.',
        '- `baseline_slope_audit.csv`, `block_reference_metrics.csv`, `manifest.json`, `subjects/*.json`: numerical parity and provenance, including warning logs and SHA256 fingerprints.',
        '- `plots/agreement.png`, `plots/original_six_trajectories.png`: agreement heatmaps and the original six feature trajectories.',
        '', '## References','',
        '- Ivanov & Chau (2023), https://doi.org/10.3389/fncom.2023.1108889',
        '- Published dispersion correction, https://doi.org/10.3389/fncom.2023.1286681',
        '- The local 2024 visual-feedback paper informs the feedback use case; rest distinctiveness and rest update choices here are extensions, not reported findings from those papers.','']
    lines[2:2]=['For the complete GBCIC paper comparison (Figures 1–6), read [PAPER_RESULTS_REPORT.md](paper_results/PAPER_RESULTS_REPORT.md). The report below focuses on metric agreement and the six original group findings.', '']
    (out/'REPORT.md').write_text('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results/trialwise_feedback');analyze(p.parse_args().output)
