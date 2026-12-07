#!/usr/bin/env python
"""Reanalyse every empirical result in GBCIC2026_paper__105.pdf (Figures 1–6).

Uses the completed trialwise_feedback replay; no EEG replay is required. The
paper-matched five-run comparison includes calibration and is labelled as such.
The separate runs 2–5 comparison tests feedback after calibration. Group labels,
questionnaire values and the original classifier predictions are held fixed.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR','/tmp/mi_bci_trialwise_matplotlib')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/mi_bci_trialwise_cache')
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.trialwise_feedback import METRICS
from generate_slope_explanation import extract_metric_slopes
from calculate_difficulty_index import load_behavioral_data, calculate_categories

BANDS=['delta','theta','alpha','beta','gamma','broadband']
GROUPS=['Improved','No Improvement','Worsened']
DISPLAY={'No Improvement':'Unchanged'}
COLORS=['#2a78d6','#eb6834','#1baf7a']
CASE=['Source','Estimator','OrderSeed','Window']
KEYS=['Subject','Run','metric','band']
ORIGINAL_SIX=['left_rest_alpha','stability_right_broadband','stability_left_broadband',
              'left_right_gamma','left_right_broadband','right_rest_alpha']


def tag(frame,source,estimator,seed,window):
    return frame.assign(Source=source,Estimator=estimator,OrderSeed=seed,Window=window)


def add_fdr(frame,p='p',group=CASE):
    frame=frame.copy();frame['q_fdr']=np.nan
    for _,g in frame.groupby(group):
        use=g.index[np.isfinite(g[p])]
        frame.loc[use,'q_fdr']=multipletests(frame.loc[use,p],method='fdr_bh')[1]
    return frame


def build_datasets(out):
    manifest=json.loads((out/'manifest.json').read_text())
    original=pd.read_csv(ROOT/'results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv')
    original=original[original.Subject.isin(manifest['subjects']) & original.band.isin(manifest['bands'])]
    meta=original.drop_duplicates(['Subject','Run'])[['Subject','Run','Category','Slope','Y_Reported_Performance']]
    runs=pd.read_csv(out/'run_aggregates.csv')
    datasets=[];slopes=[]
    trialslopes=pd.read_csv(out/'subject_metric_slopes.csv')
    for minimum,window in ((1,'runs1to5_calibration_sensitivity'),(2,'runs2to5')):
        base=original[original.Run>=minimum].copy()
        datasets.append(tag(base,'Static','static',-1,window))
        slopes.append(tag(extract_metric_slopes(base),'Static','static',-1,window))
        for seed in manifest['seeds']:
            selected=runs[(runs.Run>=minimum)&(runs.OrderSeed==seed)]
            for estimator in ('trial_mean','trial_endpoint'):
                frame=selected[KEYS+[estimator]].rename(columns={estimator:'Metric_Value'}).merge(meta,on=['Subject','Run'],validate='many_to_one')
                frame.loc[~frame.metric.str.startswith('stability'),'Metric_Value']*=2
                datasets.append(tag(frame,'Trialwise',estimator,seed,window))
                s=trialslopes[(trialslopes.OrderSeed==seed)&(trialslopes.Window==window)&(trialslopes.Estimator==estimator)].copy()
                s['Source']='Trialwise';slopes.append(s)
    return pd.concat(datasets,ignore_index=True),pd.concat(slopes,ignore_index=True),meta,manifest


def bootstrap_median_ci(values,rng,nboot=2000):
    v=np.asarray(values);boot=np.median(rng.choice(v,size=(nboot,len(v))),axis=1)
    return np.percentile(boot,[2.5,97.5])


def trajectory_tables(data):
    """Figure 2: median of within-subject change, SEM across subject changes."""
    d=data[data.band=='broadband'].sort_values(CASE+['Subject','metric','Run']).copy()
    d['baseline']=d.groupby(CASE+['Subject','metric']).Metric_Value.transform('first')
    d['delta']=d.Metric_Value-d.baseline
    summary=d.groupby(CASE+['Category','metric','Run']).delta.agg(Median='median',SEM='sem',Mean='mean',N='size').reset_index()
    rows=[];rng=np.random.default_rng(105)
    for key,g in d.groupby(CASE+['Category','metric']):
        end=g[g.Run==5];low,high=bootstrap_median_ci(end.delta,rng)
        med=g.groupby('Run').delta.median()
        rows.append(dict(zip(CASE+['Category','metric'],key),Delta5_median=end.delta.median(),
                         Delta5_CI_low=low,Delta5_CI_high=high,
                         Median_trajectory_slope=np.polyfit(med.index,med.values,1)[0]))
    endpoints=pd.DataFrame(rows)
    baseline=endpoints[endpoints.Source=='Static'].drop(columns=['Source','Estimator','OrderSeed']).rename(
        columns={c:'Static_'+c for c in endpoints.columns if c not in CASE+['Category','metric']})
    compared=endpoints[endpoints.Source=='Trialwise'].merge(baseline,on=['Window','Category','metric'],validate='many_to_one')
    compared['Endpoint_direction_preserved']=np.sign(compared.Delta5_median)==np.sign(compared.Static_Delta5_median)
    compared['Trajectory_direction_preserved']=np.sign(compared.Median_trajectory_slope)==np.sign(compared.Static_Median_trajectory_slope)
    return summary,endpoints,compared


def correlations(data):
    """Figure 3 reconstruction plus an explicitly untrimmed sensitivity.

    The old code tests abs(raw metric)<=2, despite labelling this a z-score rule.
    Apply it in project units for exact reconstruction; never silently reinterpret it.
    """
    rows=[]
    for key,g in data.groupby(CASE+['band','metric','Run']):
        for filtering in ('legacy_raw_abs2','untrimmed'):
            use=g[g.Metric_Value.abs()<=2] if filtering=='legacy_raw_abs2' else g
            if len(use)<3:use=g
            for category in ['All']+GROUPS:
                v=use if category=='All' else use[use.Category==category]
                if len(v)<3:continue
                r,p=stats.spearmanr(v.Metric_Value,v.Y_Reported_Performance)
                rows.append(dict(zip(CASE+['band','metric','Run'],key),Filtering=filtering,
                                 Category=category,rho=r,p=p,N=len(v)))
    result=add_fdr(pd.DataFrame(rows),group=CASE+['Filtering'])
    # q across all cohorts/bands/metrics/runs per condition; also within-cohort q.
    result['q_within_cohort']=np.nan
    for _,g in result.groupby(CASE+['Filtering','Category']):
        use=g.index[np.isfinite(g.p)];result.loc[use,'q_within_cohort']=multipletests(g.loc[use,'p'],method='fdr_bh')[1]
    old=result[result.Source=='Static'].drop(columns=['Source','Estimator','OrderSeed']).rename(
        columns={c:'Static_'+c for c in ('rho','p','N','q_fdr','q_within_cohort')})
    comp=result[result.Source=='Trialwise'].merge(old,on=['Window','band','metric','Run','Filtering','Category'],validate='many_to_one')
    comp['Same_sign']=np.sign(comp.rho)==np.sign(comp.Static_rho)
    comp['Original_nominal']=comp.Static_p<.05
    comp['Nominal_retained_same_sign']=comp.Original_nominal & (comp.p<.05) & comp.Same_sign
    comparisons=[]
    for key,g in comp.groupby(CASE+['Filtering','Category']):
        significant=g[g.Original_nominal]
        comparisons.append(dict(zip(CASE+['Filtering','Category'],key),N_cells=len(g),
            Pattern_rho=stats.spearmanr(g.rho,g.Static_rho).statistic,
            Median_absolute_rho_difference=np.median(abs(g.rho-g.Static_rho)),
            Same_sign_fraction=g.Same_sign.mean(),Original_nominal_cells=len(significant),
            Retained_nominal_cells=int(g.Nominal_retained_same_sign.sum()),
            New_nominal_cells=int((g.p<.05).sum()),FDR_cells=int((g.q_fdr<.05).sum())))
    # Descriptive tests of the narrative about increasing beta/gamma correlations
    # and lower-frequency vs higher-frequency associations in each group.
    trends=[]
    r=result[result.band!='broadband'].copy()
    r['Frequency_group']=np.where(r.band.isin(['delta','theta','alpha']),'low_delta_theta_alpha','high_beta_gamma')
    for key,g in r.groupby(CASE+['Filtering','Category','Frequency_group']):
        byrun=g.groupby('Run').rho.mean();ab=g.groupby('Run').rho.apply(lambda x:abs(x).mean())
        trends.append(dict(zip(CASE+['Filtering','Category','Frequency_group'],key),
            Mean_rho=g.rho.mean(),Mean_abs_rho=abs(g.rho).mean(),Nominal_fraction=(g.p<.05).mean(),
            Mean_rho_run_slope=np.polyfit(byrun.index,byrun.values,1)[0],
            Mean_abs_rho_run_slope=np.polyfit(ab.index,ab.values,1)[0]))
    return result,comp,pd.DataFrame(comparisons),pd.DataFrame(trends)


def cohen_d(a,b):
    a=np.asarray(a);b=np.asarray(b)
    den=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return (a.mean()-b.mean())/den if den>0 else 0.


def effect_sizes(slopes,nboot=2000):
    """Figure 5: all 90 signed OVR effect sizes and rank comparisons."""
    rows=[];rng=np.random.default_rng(505)
    features=[c for c in slopes if c not in CASE+['Subject','Category','Performance_Slope']]
    for key,g in slopes.groupby(CASE):
        for category in GROUPS:
            target=g[g.Category==category];other=g[g.Category!=category]
            for f in features:
                a=target[f].dropna().to_numpy();b=other[f].dropna().to_numpy()
                ba=rng.choice(a,size=(nboot,len(a)));bb=rng.choice(b,size=(nboot,len(b)))
                den=np.sqrt(((len(a)-1)*ba.var(axis=1,ddof=1)+(len(b)-1)*bb.var(axis=1,ddof=1))/(len(a)+len(b)-2))
                boots=np.divide(ba.mean(axis=1)-bb.mean(axis=1),den,out=np.zeros(nboot),where=den>0)
                lo,hi=np.percentile(boots,[2.5,97.5])
                rows.append(dict(zip(CASE,key),Category=category,Feature=f,Cohens_d=cohen_d(a,b),
                                 CI_low=lo,CI_high=hi,p=stats.mannwhitneyu(a,b).pvalue,
                                 Group_Mean=a.mean(),Rest_Mean=b.mean(),N_group=len(a),N_rest=len(b)))
    effects=add_fdr(pd.DataFrame(rows))
    effects['Abs_d']=abs(effects.Cohens_d)
    effects['Rank']=effects.groupby(CASE+['Category']).Abs_d.rank(ascending=False,method='first')
    static=effects[effects.Source=='Static'].drop(columns=['Source','Estimator','OrderSeed']).rename(
        columns={c:'Static_'+c for c in effects.columns if c not in CASE+['Category','Feature']})
    comp=effects[effects.Source=='Trialwise'].merge(static,on=['Window','Category','Feature'],validate='many_to_one')
    comp['Same_effect_direction']=np.sign(comp.Cohens_d)==np.sign(comp.Static_Cohens_d)
    summaries=[]
    for key,g in comp.groupby(CASE+['Category']):
        oldtop=set(g.loc[g.Static_Rank<=10,'Feature']);newtop=set(g.loc[g.Rank<=10,'Feature'])
        summaries.append(dict(zip(CASE+['Category'],key),
            Effect_pattern_rho=stats.spearmanr(g.Cohens_d,g.Static_Cohens_d).statistic,
            Same_direction_fraction=g.Same_effect_direction.mean(),Top10_overlap=len(oldtop&newtop),
            Original_top10_same_sign=int(g[g.Static_Rank<=10].Same_effect_direction.sum())))
    return effects,comp,pd.DataFrame(summaries)


def behavioral_controls(meta,paper_dir):
    """Figure 1: verify both the published questionnaire cohort and matched 44."""
    perf,ease=load_behavioral_data(ROOT/'data/dataset/Questionnaire_results_of_52_subjects.xlsx')
    if perf is None:raise RuntimeError('Questionnaire workbook could not be read')
    categories=calculate_categories(perf).replace({'Category':{'Unchanged':'No Improvement'}})
    check=meta.merge(perf,on=['Subject','Run'],suffixes=('','_workbook'),validate='one_to_one')
    if len(check)!=len(meta) or not np.allclose(check.Y_Reported_Performance,check.Y_Reported_Performance_workbook):
        raise ValueError('Behavioural workbook and neural-analysis cohort disagree')
    for sub,g in meta.groupby('Subject'):
        slope=np.polyfit(g.Run,g.Y_Reported_Performance,1)[0]
        if not np.isclose(slope,g.Slope.iloc[0],atol=1e-9):raise ValueError(f'Behavioural slope mismatch: {sub}')
        calculated='Improved' if slope>1+1e-9 else 'Worsened' if slope< -1-1e-9 else 'No Improvement'
        if calculated!=g.Category.iloc[0]:raise ValueError(f'Category mismatch: {sub}')
    rows=[];individual=[]
    for cohort in ('published_questionnaire','matched_neural'):
        labels=categories if cohort=='published_questionnaire' else meta.drop_duplicates('Subject')[['Subject','Category']]
        d=perf.merge(labels,on='Subject').merge(ease,on=['Subject','Run'],validate='one_to_one')
        d['Cohort']=cohort;individual.append(d)
        for (cat,run),g in d.groupby(['Category','Run']):
            difficult=int(g.Ease_of_Imagination.isin([4,5]).sum());easy=int(g.Ease_of_Imagination.isin([1,2]).sum())
            rows.append({'Cohort':cohort,'Category':cat,'Run':run,'N':len(g),
                         'Mean_performance':g.Y_Reported_Performance.mean(),'SEM_performance':g.Y_Reported_Performance.sem(),
                         'N_difficult':difficult,'N_easy':easy,'DI':(difficult-easy)/len(g),
                         **{f'N_rating_{rating}':int((g.Ease_of_Imagination==rating).sum()) for rating in range(1,6)}})
    result=pd.DataFrame(rows);result.to_csv(paper_dir/'fig1_behavioral_and_DI.csv',index=False)
    pd.concat(individual).to_csv(paper_dir/'fig1_questionnaire_individual.csv',index=False)
    return result


def classifier_control(meta,paper_dir):
    """Figure 6: recalculate summary statistics from unchanged original CV outputs."""
    saved=pd.read_csv(ROOT/'results/moabb_benchmark/classification_results.csv')
    d=saved[saved.Pipeline=='MDM'][['Subject','Accuracy']].merge(meta.drop_duplicates('Subject')[['Subject','Category','Slope']],on='Subject',validate='one_to_one')
    if len(d)!=meta.Subject.nunique():raise ValueError('Incomplete MDM benchmark')
    r,p=stats.pearsonr(d.Slope,d.Accuracy)
    rng=np.random.default_rng(606);idx=rng.integers(len(d),size=(4000,len(d)))
    x=d.Slope.to_numpy()[idx];y=d.Accuracy.to_numpy()[idx]
    x=x-x.mean(axis=1,keepdims=True);y=y-y.mean(axis=1,keepdims=True)
    boots=(x*y).sum(axis=1)/np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    a=[d.loc[d.Category==g,'Accuracy'].values for g in GROUPS]
    tests=[stats.mannwhitneyu(a[i],a[j]).pvalue for i,j in ((0,1),(0,2),(1,2))]
    h,kwp=stats.kruskal(*a)
    info={'N':len(d),'Pearson_r':float(r),'Pearson_p':float(p),
          'Pearson_bootstrap_CI':list(np.percentile(boots,[2.5,97.5])),
          'median_accuracy':d.groupby('Category').Accuracy.median().to_dict(),
          'KW_H':float(h),'KW_p':float(kwp),'pairwise_Holm_p':dict(zip(['I_vs_U','I_vs_W','U_vs_W'],map(float,multipletests(tests,method='holm')[1]))),
          'saved_cv_accuracies_reused':True,'classifier_retrained':False,
          'unchanged_reason':'Metric feedback summaries are not inputs to the original MDM benchmark; labels, EEG and CV outputs are unchanged.'}
    d.to_csv(paper_dir/'fig6_MDM_subject_results.csv',index=False)
    (paper_dir/'fig6_MDM_statistics.json').write_text(json.dumps(info,indent=2))
    return d,info


def audit_baseline(corr,effects,paper_dir):
    c=corr[(corr.Source=='Static')&(corr.Window=='runs1to5_calibration_sensitivity')&(corr.Filtering=='legacy_raw_abs2')].rename(columns={'Run':'run','Category':'category'})
    saved=pd.read_csv(ROOT/'results/trialwise_rest/correlation_stats.csv')
    c=c.merge(saved,on=['band','metric','run','category'],validate='one_to_one')
    o=effects[(effects.Source=='Static')&(effects.Window=='runs1to5_calibration_sensitivity')]
    o=o.merge(pd.read_csv(ROOT/'results/trialwise_rest/explanation/metric_slope_signatures_ovr.csv'),on=['Category','Feature'],suffixes=('','_saved'),validate='one_to_one')
    audit={'correlation_cells_verified':len(c),'max_correlation_error':float(abs(c.rho-c.r_value).max()),
           'max_correlation_n_error':int(abs(c.N-c.n).max()),'OVR_effects_verified':len(o),
           'max_OVR_d_error':float(abs(o.Cohens_d-o.Cohens_d_saved).max())}
    if audit['max_correlation_error']>1e-10 or audit['max_correlation_n_error'] or audit['max_OVR_d_error']>1e-10:
        raise ValueError(f'Original figure reconstruction failed: {audit}')
    (paper_dir/'baseline_reconstruction_audit.json').write_text(json.dumps(audit,indent=2))
    return audit


def select_case(d,source='Trialwise',seed=0,window='runs1to5_calibration_sensitivity',estimator='trial_mean'):
    return d[(d.Source==source)&(d.Window==window)&((d.OrderSeed==seed)&(d.Estimator==estimator) if source=='Trialwise' else True)]


def plot_all(paper_dir,behavior,trajectories,corr,slopes,effects,mdm,mdm_info,seed,stats_table):
    plots=paper_dir/'plots';plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8})
    # Figure 1: cohort consistency and difficulty.
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for j,cohort in enumerate(('published_questionnaire','matched_neural')):
        for cat,color in zip(GROUPS,COLORS):
            v=behavior[(behavior.Cohort==cohort)&(behavior.Category==cat)].sort_values('Run')
            label=f'{DISPLAY.get(cat,cat)} (n={v.N.iloc[0]})'
            axes[0,j].errorbar(v.Run,v.Mean_performance,yerr=v.SEM_performance,label=label,color=color,marker='o',capsize=2)
            axes[1,j].plot(v.Run,v.DI,label=label,color=color,marker='o')
        axes[0,j].set_title(cohort.replace('_',' ').title());axes[0,j].set_ylabel('Expected performance (%)');axes[0,j].legend()
        axes[1,j].set_ylabel('Difficulty index');axes[1,j].set_xlabel('Run');axes[1,j].axhline(0,color='gray',lw=.7)
    fig.savefig(plots/'fig1_behavior_and_difficulty.png',dpi=170);plt.close(fig)
    # Figure 1B: every five-category difficulty distribution, both cohorts.
    fig,axes=plt.subplots(3,2,figsize=(13,10),layout='constrained',sharex=True)
    rating_colors=['#218c74','#a3cb38','#bdc3c7','#f6b93b','#e55039']
    for i,cat in enumerate(GROUPS):
        for j,cohort in enumerate(('published_questionnaire','matched_neural')):
            v=behavior[(behavior.Cohort==cohort)&(behavior.Category==cat)].sort_values('Run')
            ax=axes[i,j];left=np.zeros(len(v))
            for rating,color in zip(range(1,6),rating_colors):
                width=100*v[f'N_rating_{rating}'].to_numpy()/v.N.to_numpy()
                ax.barh(v.Run,width,left=left,color=color,label=str(rating));left+=width
            ax.set_title(f'{DISPLAY.get(cat,cat)}; {cohort}; n={v.N.iloc[0]}')
            ax.set_yticks(range(1,6));ax.invert_yaxis();ax.set_ylabel('Run');ax.set_xlabel('Subjects (%)')
    axes[0,0].legend(title='Difficulty rating: 1 easiest, 5 hardest',ncol=5,fontsize=8)
    fig.savefig(plots/'fig1_difficulty_distributions.png',dpi=170);plt.close(fig)
    # Figure 2: old/new within-subject delta trajectories, matching the paper's median/SEM.
    metric_groups=[['left-rest','right-rest'],['left-right'],['stability_left','stability_right']]
    for window,baseline_run,filename in [('runs1to5_calibration_sensitivity',1,'fig2_broadband_delta_comparison.png'), ('runs2to5',2,'fig2_broadband_after_calibration.png')]:
        fig,axes=plt.subplots(3,3,figsize=(15,10),layout='constrained',sharex=True)
        colors={'left-rest':'#218c74','right-rest':'#d35400','left-right':'#2c3e50','stability_left':'#8e44ad','stability_right':'#2980b9'}
        for col,cat in enumerate(GROUPS):
            for row,metrics in enumerate(metric_groups):
                ax=axes[row,col]
                for source,style in (('Static','--'),('Trialwise','-')):
                    d=select_case(trajectories,source,seed,window=window)
                    for m in metrics:
                        v=d[(d.Category==cat)&(d.metric==m)].sort_values('Run')
                        ax.plot(v.Run,v.Median,style,marker='o' if source=='Trialwise' else None,color=colors[m],label=f'{m}: {source}')
                        if source=='Trialwise':ax.fill_between(v.Run,v.Median-v.SEM,v.Median+v.SEM,color=colors[m],alpha=.12)
                ax.axhline(0,color='gray',lw=.5);ax.set_xticks(range(1,6));ax.legend(fontsize=7)
                if row==0:ax.set_title(DISPLAY.get(cat,cat))
                if col==0:ax.set_ylabel(f'Change from run {baseline_run}')
                if row==2:ax.set_xlabel('Run')
        fig.suptitle(f'Figure 2 comparison: broadband; dashed static, solid trial-wise mean; baseline run {baseline_run}')
        fig.savefig(plots/filename,dpi=170);plt.close(fig)
    # Figure 3: all four cohorts, old and new, all 150 heatmap cells each.
    fig,axes=plt.subplots(4,2,figsize=(13,20),layout='constrained',sharex=True)
    rowindex=pd.MultiIndex.from_product([METRICS,range(1,6)],names=['metric','Run'])
    for i,cat in enumerate(['All']+GROUPS):
        for j,source in enumerate(('Static','Trialwise')):
            d=select_case(corr,source,seed);d=d[(d.Category==cat)&(d.Filtering=='legacy_raw_abs2')]
            r=d.pivot(index=['metric','Run'],columns='band',values='rho').reindex(index=rowindex,columns=BANDS)
            p=d.pivot(index=['metric','Run'],columns='band',values='p').reindex(index=rowindex,columns=BANDS)
            ax=axes[i,j];im=ax.imshow(r,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
            ax.set_title(f'{DISPLAY.get(cat,cat)} — {source}');ax.set_xticks(range(6),BANDS,rotation=35,ha='right')
            ax.set_yticks(range(25),[f'{m} / {run}' for m,run in rowindex])
            for k in range(25):
                for l in range(6):
                    star='**' if p.iloc[k,l]<.01 else '*' if p.iloc[k,l]<.05 else ''
                    if star:ax.text(l,k,star,ha='center',va='center',fontsize=9)
            for y in (4.5,9.5,14.5,19.5):ax.axhline(y,color='white',lw=1.5)
    fig.colorbar(im,ax=axes,label='Spearman rho',shrink=.4);fig.savefig(plots/'fig3_correlations_comparison.png',dpi=150);plt.close(fig)
    # Figure 4: original six features with both sets of group slopes, same five runs.
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    for ax,f in zip(axes.flat,ORIGINAL_SIX):
        for source,offset,alpha in (('Static',-.17,.4),('Trialwise',.17,1)):
            d=select_case(slopes,source,seed)
            means=d.groupby('Category')[f].mean().reindex(GROUPS);sem=d.groupby('Category')[f].sem().reindex(GROUPS)
            ax.bar(np.arange(3)+offset,means,yerr=sem,width=.32,color=COLORS,alpha=alpha,label=source,capsize=2)
        test=stats_table[(stats_table.Estimator=='trial_mean')&(stats_table.OrderSeed==seed)&(stats_table.Window=='runs1to5_calibration_sensitivity')&(stats_table.Feature==f)].iloc[0]
        ax.set_title(f'{f}\ntrial p={test.p_perm:.4f}, q={test.q_fdr:.3f}');ax.set_xticks(range(3),['Improved','Unchanged','Worsened'],rotation=15);ax.axhline(0,color='gray',lw=.5);ax.set_ylabel('Standardized slope')
    axes.flat[0].legend();fig.savefig(plots/'fig4_slope_comparison.png',dpi=170);plt.close(fig)
    # Figure 5: independent top-ten selection in each condition, signed Cohen's d.
    fig,axes=plt.subplots(3,2,figsize=(16,16),layout='constrained')
    for i,cat in enumerate(GROUPS):
        for j,source in enumerate(('Static','Trialwise')):
            d=select_case(effects,source,seed);v=d[d.Category==cat].sort_values('Abs_d',ascending=False).head(10).iloc[::-1]
            ax=axes[i,j];ax.barh(v.Feature,v.Cohens_d,color=np.where(v.Cohens_d>=0,'#2a78d6','#eb6834'));ax.axvline(0,color='black',lw=.7)
            ax.set_title(f'{DISPLAY.get(cat,cat)} — {source}');ax.set_xlabel("Cohen's d")
    fig.savefig(plots/'fig5_OVR_signatures_comparison.png',dpi=170);plt.close(fig)
    # Figure 6: unchanged classifier control, not an independent trial-wise validation.
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');rng=np.random.default_rng(6)
    axes[0].boxplot([mdm.loc[mdm.Category==g,'Accuracy'] for g in GROUPS],tick_labels=[DISPLAY.get(g,g) for g in GROUPS])
    for i,(cat,color) in enumerate(zip(GROUPS,COLORS)):
        g=mdm[mdm.Category==cat];axes[0].scatter(i+1+rng.uniform(-.08,.08,len(g)),g.Accuracy,color=color,s=22)
        axes[1].scatter(g.Slope,g.Accuracy,label=DISPLAY.get(cat,cat),color=color)
    xx=np.linspace(mdm.Slope.min(),mdm.Slope.max(),100);coef=np.polyfit(mdm.Slope,mdm.Accuracy,1);axes[1].plot(xx,np.polyval(coef,xx),color='gray')
    axes[0].set_ylabel('MDM accuracy');axes[0].set_title('Unchanged original classifier outputs');axes[1].set_title(f"Pearson r={mdm_info['Pearson_r']:.3f}, p={mdm_info['Pearson_p']:.4f}")
    axes[1].set_xlabel('Behavioral learning slope');axes[1].set_ylabel('MDM accuracy');axes[1].legend();fig.savefig(plots/'fig6_MDM_control.png',dpi=170);plt.close(fig)


def write_report(paper_dir,manifest,behavior,mdm_info,audit,traj_compare,corr_compare,trends,ovr_compare,effects,reproduction,groupstats):
    seeds=manifest['seeds'];seed=seeds[0];win='runs1to5_calibration_sensitivity'
    main=lambda d:d[(d.OrderSeed==seed)&(d.Window==win)&(d.Estimator=='trial_mean')]
    lines=['# GBCIC 2026 paper: complete trial-wise result comparison','',
        'This report covers every empirical result in `Literature/GBCIC2026_paper__105.pdf`, Figures 1–6 and their associated Results/Discussion claims. It supersedes interpreting the earlier six-feature check as a test of the whole paper.','',
        f"EEG cohort: {len(manifest['subjects'])} subjects; six bands; five metrics. Trial-wise outputs use the already completed replay with order seeds {seeds}. Unless both seeds are shown, main tables and plots use seed {seed} and trial-wise run means.",'',
        'The direct paper comparison uses run means across runs 1–5, including calibration estimates in run 1. Feedback-only runs 2–5 and endpoint estimates are also calculated and labelled in every table. The five-run comparison cannot be called five runs of post-calibration feedback.','',
        '| Figure | Result being checked | Treatment |','|---|---|---|',
        '| 1 | Expected performance, imagery difficulty distributions and difficulty index | Reconstructed original questionnaire cohort and matched EEG cohort; invariant to metric method |',
        '| 2 | Broadband changes relative to each subject’s run 1 | Recomputed trial-wise mean/endpoint trajectories, group medians, SEM, direction agreement and endpoint bootstrap intervals |',
        '| 3 | Spearman performance correlations across bands, runs, all subjects and each group | Recomputed every heatmap cell, nominal/FDR significance, spectral patterns and descriptive run trends |',
        '| 4 | Neural slopes, six omnibus findings and Holm pairwise contrasts | Existing seeded group tests reused; all contrasts compared, not only omnibus significance |',
        '| 5 | OVR Cohen’s d and top-ten group signatures | All 90 signed effects recomputed per condition, bootstrap intervals and rank/overlap comparison |',
        '| 6 | MDM group accuracies and accuracy–learning slope correlation | Summary statistics recomputed from original unchanged CV outputs; classifier not retrained |','',
        '## Figure 1 — behavior and difficulty','',
        'The published Figure 1B labels Improved N=15, Unchanged N=22 and Worsened N=12 (49 subjects). The neural cohort instead has 13, 20 and 11 (44 subjects). The workbook reconstruction matches the published group counts. This is a cohort inconsistency in the original presentation, not an effect of trial-wise metric calculation.','',
        '| Cohort | Group | N | Performance run 1 | Performance run 5 | DI run 1 | DI run 5 |','|---|---|---:|---:|---:|---:|---:|']
    for (cohort,cat),g in behavior.groupby(['Cohort','Category']):
        first=g[g.Run==1].iloc[0];last=g[g.Run==5].iloc[0]
        lines.append(f'| {cohort} | {DISPLAY.get(cat,cat)} | {first.N} | {first.Mean_performance:.2f}% | {last.Mean_performance:.2f}% | {first.DI:.3f} | {last.DI:.3f} |')
    lines+=['','Difficulty is reconstructed as (number of ratings 4–5 minus number of ratings 1–2)/N; the full five-category distributions are in `fig1_behavioral_and_DI.csv`. The workbook values, behavioral slopes and group labels were checked against the neural-analysis table. These inputs remain unchanged under trial-wise metrics.','',
            '## Figure 2 — broadband adaptation trajectories','',
            'The comparison follows the paper’s plotted statistic: each subject’s metric minus its own first-run value, then the group median; shading is SEM across subjects. Direction preservation below concerns the run-5 median change and is descriptive, not a new significance test.','',
            '| Group | Metric | Static median delta | Trial median delta | Same direction | Trial endpoint-delta 95% CI |','|---|---|---:|---:|---|---|']
    t=main(traj_compare)
    for _,r in t.iterrows():lines.append(f'| {DISPLAY.get(r.Category,r.Category)} | {r.metric} | {r.Static_Delta5_median:.4f} | {r.Delta5_median:.4f} | {r.Endpoint_direction_preserved} | [{r.Delta5_CI_low:.4f}, {r.Delta5_CI_high:.4f}] |')
    lines.append(f"\nSeed {seed}: {t.Endpoint_direction_preserved.sum()}/{len(t)} group–metric endpoint directions match the static analysis.")
    feedback_all=traj_compare[(traj_compare.Window=='runs2to5')&(traj_compare.Estimator=='trial_mean')]
    improved_positive={sd:int((g.Delta5_median>0).sum()) for sd,g in feedback_all[feedback_all.Category=='Improved'].groupby('OrderSeed')}
    lines += ['', 'Calibration sensitivity for Figure 2: after excluding calibration and measuring change from run 2, the number of positive Improved-group median changes is '+', '.join(f'seed {sd}: {count}/5' for sd,count in improved_positive.items())+'. Run 1 uses a different startup estimator; five-run distinctiveness changes cannot be interpreted as a clean test of neural adaptation alone. The analysis cannot isolate all causes of that difference.', '',
              '| Group | Metric | Static run 5 minus run 2 | Trial run 5 minus run 2 | Same direction |',
              '|---|---|---:|---:|---|']
    feedback=traj_compare[(traj_compare.Window=='runs2to5')&(traj_compare.OrderSeed==seed)&(traj_compare.Estimator=='trial_mean')]
    for _,r in feedback.iterrows():
        lines.append(f'| {DISPLAY.get(r.Category,r.Category)} | {r.metric} | {r.Static_Delta5_median:.4f} | {r.Delta5_median:.4f} | {r.Endpoint_direction_preserved} |')
    lines.append('Both endpoint directions and OLS slopes of the median trajectory are supplied in `fig2_direction_comparison.csv`; endpoint sign and the slope of a non-monotonic trajectory can differ. The plots show the complete trajectories.')
    lines+=['','## Figure 3 — frequency-specific correlations','',
            'The original script applies `abs(raw Metric_Value) <= 2` before correlation, although its comment calls this a z-score filter. The exact reconstruction uses that legacy rule in project units. A separate untrimmed analysis is provided. We do not silently treat the raw cutoff as population z-scoring.','',
            '| Group | Heatmap pattern rho | Original p<.05 cells | Same-sign p<.05 retained | Trial p<.05 cells | Trial FDR cells |','|---|---:|---:|---:|---:|---:|']
    c=main(corr_compare);c=c[c.Filtering=='legacy_raw_abs2']
    for _,r in c.iterrows():lines.append(f'| {DISPLAY.get(r.Category,r.Category)} | {r.Pattern_rho:.3f} | {r.Original_nominal_cells} | {r.Retained_nominal_cells} | {r.New_nominal_cells} | {r.FDR_cells} |')
    lines+=['','Pattern rho correlates the full static and trial-wise heatmap vectors; it is descriptive because cells share participants. FDR covers all cohorts × bands × metrics × runs in the condition (600 tests for five runs). Within-cohort FDR is also supplied.','',
            'The paper’s lower-/higher-frequency narrative is checked with the following descriptive summaries; low=delta/theta/alpha, high=beta/gamma. Positive rho/run slope means the signed mean correlation increases; it does not imply an inferentially significant trend.','',
            '| Source | Group | Frequency set | Mean rho | Mean absolute rho | Signed rho/run slope |','|---|---|---|---:|---:|---:|']
    tt=trends[(trends.Window==win)&(trends.Filtering=='legacy_raw_abs2')&((trends.Source=='Static')|((trends.OrderSeed==seed)&(trends.Estimator=='trial_mean')))]
    for _,r in tt.iterrows():lines.append(f'| {r.Source} | {DISPLAY.get(r.Category,r.Category)} | {r.Frequency_group} | {r.Mean_rho:.3f} | {r.Mean_abs_rho:.3f} | {r.Mean_rho_run_slope:.4f} |')
    lines+=['','## Figure 4 — slope differences and post-hoc comparisons','',
            '| Original feature | ' + ' | '.join(f'Seed {sd} p' for sd in seeds) + ' |',
            '|---|'+'---:|'*len(seeds)]
    for f in ORIGINAL_SIX:
        values=[reproduction[(reproduction.Window==win)&(reproduction.Estimator=='trial_mean')&(reproduction.OrderSeed==sd)&(reproduction.Feature==f)].trial_p.iloc[0] for sd in seeds]
        lines.append('| '+f+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines+=['','The original six were selected by nominal permutation p<.05, not multiple-feature FDR. The original three-pair Holm tests and each trial-wise counterpart are listed in `fig4_pairwise_comparison.csv`; a retained omnibus result does not automatically reproduce a particular group contrast. Existing `../reproduction_comparison.csv` and `../group_slope_statistics.csv` contain every feature and both run windows.','']
    pairwise=pd.read_csv(paper_dir/'fig4_pairwise_comparison.csv')
    pairwise=pairwise[(pairwise.Window==win)&(pairwise.Estimator=='trial_mean')&pairwise.Original_pair_significant]
    lines += ['| Original significant contrast | Original Holm p | ' + ' | '.join(f'Seed {sd} Holm p' for sd in seeds) + ' |',
              '|---|---:|'+'---:|'*len(seeds)]
    for (f,contrast),g in pairwise.groupby(['Feature','Contrast']):
        vals=[g[g.OrderSeed==sd].Trial_Holm_p.iloc[0] for sd in seeds]
        lines.append('| '+f+' / '+contrast+' | '+f'{g.Original_Holm_p.iloc[0]:.4f}'+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    n_original=pairwise[['Feature','Contrast']].drop_duplicates().shape[0]
    lines.append('Originally significant pairwise contrasts retained: '+', '.join(f'seed {sd}: {int(g.Pair_reproduced.sum())}/{n_original}' for sd,g in pairwise.groupby('OrderSeed'))+'. Retaining an omnibus finding does not establish that its original Holm-corrected pairwise contrasts recur.')
    lines+=['', '## Figure 5 — one-vs-rest effect sizes and signatures','',
            '| Group | Signed d-pattern rho | Original top-ten overlap | Original top-ten same sign |','|---|---:|---:|---:|']
    e=main(ovr_compare)
    for _,r in e.iterrows():lines.append(f'| {DISPLAY.get(r.Category,r.Category)} | {r.Effect_pattern_rho:.3f} | {r.Top10_overlap}/10 | {r.Original_top10_same_sign}/10 |')
    lines+=['','The paper’s stated signature features are checked directly below. Cohen’s d compares each group with the pooled other two groups. Effect signs and ranks are not classifier performance. Bootstrap CIs resample subjects independently within target/rest pools.','',
            '| Group | Feature | Static d | Trial d | Trial d 95% CI | Same sign |','|---|---|---:|---:|---|---|']
    signature={'Improved':['stability_left_broadband','stability_right_broadband','left_right_broadband'],
               'No Improvement':['stability_left_broadband','stability_right_broadband','left_right_broadband'],
               'Worsened':['left_rest_alpha','right_rest_alpha','left_rest_broadband','right_rest_broadband']}
    for cat,features in signature.items():
        for f in features:
            v=select_case(effects,'Trialwise',seed);r=v[(v.Category==cat)&(v.Feature==f)].iloc[0]
            old=select_case(effects,'Static',seed);b=old[(old.Category==cat)&(old.Feature==f)].iloc[0]
            lines.append(f'| {DISPLAY.get(cat,cat)} | {f} | {b.Cohens_d:.3f} | {r.Cohens_d:.3f} | [{r.CI_low:.3f}, {r.CI_high:.3f}] | {np.sign(b.Cohens_d)==np.sign(r.Cohens_d)} |')
    lines+=['','## Figure 6 — classifier control','',
            f"The saved original MDM cross-validation accuracies reproduce Pearson r={mdm_info['Pearson_r']:.6f}, p={mdm_info['Pearson_p']:.6f} (paper: r=.321, p=.034). Median accuracies: "+', '.join(f"{DISPLAY.get(g,g)} {mdm_info['median_accuracy'][g]:.3f}" for g in GROUPS)+'.','',
            'Metric summaries are not inputs to that original MDM classifier. Thus Figure 6 is numerically unchanged and verifies the original behavioral grouping, but it cannot serve as a new independent validation of the trial-wise metrics or demonstrate a neurofeedback learning benefit. Classifier outputs were reused; the classifier was not retrained.','',
            '## Interpretation and scope','',
            '- The paper’s descriptive claim that all three metric families move together must be assessed using Figure 2 and the effect-size profiles, not merely the six selected omnibus tests. The tables above distinguish direction, association, effect-size ranking and statistical significance.',
            '- The paper’s Results text does not specify a clear increasing rest-distinctiveness pattern for Unchanged, while its Discussion does. The original Figure 2 rest trajectories are mixed; the recomputed metric-by-metric table is the reproducible comparison rather than assigning one direction to the whole family.',
            '- Neither the static paper nor this reanalysis directly measures hemispheric laterality, establishes EEG-defined BCI illiteracy, or shows that simultaneous metric increases are necessary for learning. Those are interpretations and hypotheses, not separate empirical results that can be reproduced by changing the metric estimator.',
            '- Trial order between the separated left/right streams is unavailable. Two seeded interleavings preserve class-internal chronology and paired rest; they do not recover actual online order. Offline filtering and unequal imagery/rest epoch lengths are inherited from the original comparison.',
            '- The five-run results include calibration; the runs 2–5 outputs provide the matched feedback-only sensitivity. All effects use subject-level observations or slopes, not trials as extra independent subjects.','',
            '## Sensitivity across seeds, estimators and run windows','',
            '| Seed | Window | Estimator | Fig 2 endpoint directions matched | All-subject heatmap pattern rho | Improved OVR top10 overlap |','|---:|---|---|---:|---:|---:|']
    for (sd,window,est),g in traj_compare.groupby(['OrderSeed','Window','Estimator']):
        cc=corr_compare[(corr_compare.OrderSeed==sd)&(corr_compare.Window==window)&(corr_compare.Estimator==est)&(corr_compare.Filtering=='legacy_raw_abs2')&(corr_compare.Category=='All')].iloc[0]
        ee=ovr_compare[(ovr_compare.OrderSeed==sd)&(ovr_compare.Window==window)&(ovr_compare.Estimator==est)&(ovr_compare.Category=='Improved')].iloc[0]
        lines.append(f'| {sd} | {window} | {est} | {g.Endpoint_direction_preserved.sum()}/{len(g)} | {cc.Pattern_rho:.3f} | {ee.Top10_overlap}/10 |')
    lines+=['','## Reconstruction checks','',
            f"- Figure 3: {audit['correlation_cells_verified']} original correlation cells reconstructed, maximum rho difference {audit['max_correlation_error']:.3g}; all sample counts match.",
            f"- Figure 5: {audit['OVR_effects_verified']} original Cohen’s d values reconstructed, maximum difference {audit['max_OVR_d_error']:.3g}.",
            '- Figure 4 original subject slopes were already checked in the main replay report (maximum difference about 1e-16). EEG block formula parity, full output coverage and a covariance-rebuild smoke test are recorded in the parent report.',
            '', '## Outputs','',
            'All CSVs and JSON files in this directory expose the numerical figure checks. `Source`, `Estimator`, `OrderSeed` and `Window` identify conditions. `fig3_*` additionally distinguish the legacy cutoff from untrimmed sensitivity. `plots/fig1_*` through `plots/fig6_*` provide the complete figure comparison set. Original data, original paper and original result files are unchanged.','']
    main_corr=corr_compare[(corr_compare.Window==win)&(corr_compare.Estimator=='trial_mean')&(corr_compare.Filtering=='legacy_raw_abs2')&(corr_compare.Category=='All')]
    heatmap_range=f'{main_corr.Pattern_rho.min():.3f}–{main_corr.Pattern_rho.max():.3f}'
    original_hits=reproduction[(reproduction.Window==win)&(reproduction.Estimator=='trial_mean')&reproduction.original_nominal_significant]
    omnibus_counts=', '.join(f'seed {sd}: {int(g.nominal_reproduced.sum())}/6' for sd,g in original_hits.groupby('OrderSeed'))
    ovr_text='; '.join(DISPLAY.get(cat,cat)+': '+', '.join(f'seed {r.OrderSeed} {r.Top10_overlap}/10' for r in g.itertuples()) for cat,g in ovr_compare[(ovr_compare.Window==win)&(ovr_compare.Estimator=='trial_mean')].groupby('Category'))
    summary=['## Results across the whole paper', '',
             '| Figure | What the trial-wise check shows |', '|---|---|',
             '| 1 | Behavioral inputs are invariant. The published figure uses 49 questionnaire subjects; the neural cohort uses 44. Both versions are reconstructed. |',
             '| 2 | Partial trajectory agreement. Calibration changes the five-run comparison; the separate run-2 baseline comparison is supplied. |',
             f'| 3 | Broad all-subject heatmap patterns agree (rho {heatmap_range}), but individual nominally significant cells do not all recur. |',
             f'| 4 | Nominal omnibus findings retained: {omnibus_counts}. Specific Holm-corrected contrasts must be checked separately below. |',
             f'| 5 | Top-ten feature overlap: {ovr_text}. Several main signature directions remain, with changed ranks and magnitudes. |',
             f"| 6 | Original classifier summary is unchanged: r={mdm_info['Pearson_r']:.3f}, p={mdm_info['Pearson_p']:.4f}. This is a control, not classifier retraining. |", '',
             'The complete pattern is partially reproduced; the six omnibus findings alone were insufficient to assess the paper. All direction and rank summaries are descriptive, and full significance results are given separately.', '',
             '## Analysis coverage', '']
    at=lines.index('| Figure | Result being checked | Treatment |');lines[at:at]=summary
    lines += ['', 'Feature-count clarification: the paper Methods states 35 neural features, but the saved Figures 4–5 slope analysis contains 30 (five metrics × six fixed bands), and its source explicitly excludes `best_freq_band`. The 600 reconstructed Figure 3 cells and 90 Figure 5 OVR effects match those six-band analyses. No additional best-band result is inferred or claimed.', '']
    (paper_dir/'PAPER_RESULTS_REPORT.md').write_text('\n'.join(lines))


def analyze_paper_results(out=ROOT/'results/trialwise_feedback'):
    out=Path(out).resolve();paper_dir=out/'paper_results';paper_dir.mkdir(exist_ok=True)
    data,slopes,meta,manifest=build_datasets(out)
    if manifest['bands']!=BANDS or len(manifest['subjects'])!=44:
        raise ValueError('The complete paper comparison requires all six bands and the original 44-subject cohort')
    print('Figure 1 and 6 controls',flush=True)
    behavior=behavioral_controls(meta,paper_dir);mdm,mdm_info=classifier_control(meta,paper_dir)
    print('Figure 2 trajectories',flush=True)
    trajectories,endpoints,traj_compare=trajectory_tables(data)
    trajectories.to_csv(paper_dir/'fig2_broadband_trajectories.csv',index=False)
    endpoints.to_csv(paper_dir/'fig2_endpoint_changes.csv',index=False);traj_compare.to_csv(paper_dir/'fig2_direction_comparison.csv',index=False)
    print('Figure 3 all correlation cells',flush=True)
    corr,corr_cells,corr_compare,trends=correlations(data)
    corr.to_csv(paper_dir/'fig3_correlations.csv',index=False);corr_cells.to_csv(paper_dir/'fig3_cell_comparison.csv',index=False)
    corr_compare.to_csv(paper_dir/'fig3_pattern_comparison.csv',index=False);trends.to_csv(paper_dir/'fig3_frequency_narrative_checks.csv',index=False)
    print('Figure 4 post-hoc comparisons',flush=True)
    groupstats=pd.read_csv(out/'group_slope_statistics.csv');reproduction=pd.read_csv(out/'reproduction_comparison.csv')
    saved=pd.read_csv(ROOT/'results/trialwise_rest/explanation/metric_slope_statistics.csv')
    pairrows=[]
    for _,r in groupstats[(groupstats.Estimator.isin(['trial_mean','trial_endpoint']))&groupstats.Feature.isin(ORIGINAL_SIX)].iterrows():
        old=saved[saved.Feature==r.Feature].iloc[0]
        for oldcol,newcol in [('p_I_vs_N','p_I_vs_N_holm'),('p_I_vs_W','p_I_vs_W_holm'),('p_N_vs_W','p_N_vs_W_holm')]:
            pairrows.append({'Feature':r.Feature,'Estimator':r.Estimator,'OrderSeed':r.OrderSeed,'Window':r.Window,
                'Contrast':oldcol,'Original_Holm_p':old[oldcol],'Trial_Holm_p':r[newcol],
                'Original_pair_significant':old[oldcol]<.05,'Pair_reproduced':old[oldcol]<.05 and r[newcol]<.05,
                'Trial_omnibus_p':r.p_perm})
    pd.DataFrame(pairrows).to_csv(paper_dir/'fig4_pairwise_comparison.csv',index=False)
    print('Figure 5 all OVR signatures',flush=True)
    effects,effect_cells,ovr_compare=effect_sizes(slopes)
    effects.to_csv(paper_dir/'fig5_OVR_effect_sizes.csv',index=False);effect_cells.to_csv(paper_dir/'fig5_effect_comparison.csv',index=False)
    ovr_compare.to_csv(paper_dir/'fig5_signature_comparison.csv',index=False)
    audit=audit_baseline(corr,effects,paper_dir)
    print('All six figure plots and report',flush=True)
    plot_all(paper_dir,behavior,trajectories,corr,slopes,effects,mdm,mdm_info,manifest['seeds'][0],groupstats)
    write_report(paper_dir,manifest,behavior,mdm_info,audit,traj_compare,corr_compare,trends,ovr_compare,effects,reproduction,groupstats)
    print('Complete:',paper_dir/'PAPER_RESULTS_REPORT.md',flush=True)
    return paper_dir

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/trialwise_feedback')
    analyze_paper_results(p.parse_args().output)
