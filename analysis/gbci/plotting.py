"""Six regenerated paper-analysis figures; visual layout is a new rendering."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .paper import GROUPS, DISPLAY, BANDS, METRICS

COLORS = dict(zip(GROUPS, ('#286b67', '#b27c30', '#ad4c48')))
LABELS = {'left-right':'Left–right distinctiveness', 'left-rest':'Left–rest distinctiveness',
          'right-rest':'Right–rest distinctiveness', 'stability_left':'Left stability', 'stability_right':'Right stability'}


def save(fig, out, name):
    if not fig.get_constrained_layout():
        fig.tight_layout()
    fig.savefig(out/(name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out/(name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_figures(out, tables, published_groups):
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    d = tables['fig1_behavior']; fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, cohort, col, title in zip(axes, ('matched_neural', 'matched_neural', 'published_questionnaire'),
                                     ('Performance_mean', 'DI', 'DI'),
                                     ('Expected performance: neural cohort (N=44)', 'Difficulty: neural cohort (N=44)', 'Difficulty: questionnaire cohort (N=49)')):
        for group in GROUPS:
            g=d[(d.Cohort==cohort)&(d.Category==group)].sort_values('Run')
            ax.plot(g.Run, g[col], marker='o', color=COLORS[group], label=f'{DISPLAY[group]} (N={int(g.N.iloc[0])})')
        ax.set(title=title, xlabel='Run'); ax.legend(fontsize=8)
    save(fig, out, 'fig1_behavior')
    d=tables['fig2_trajectories']; fig, axes=plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    for ax, group in zip(axes, GROUPS):
        for metric in METRICS:
            g=d[(d.Category==group)&(d.metric==metric)].sort_values('Run')
            ax.plot(g.Run, g.Median, marker='.', label=LABELS[metric])
            ax.fill_between(g.Run, g.Median-g.SEM, g.Median+g.SEM, alpha=.08)
        ax.axhline(0, color='gray', lw=.6); ax.set(title=DISPLAY[group], xlabel='Run', ylabel='Median change from run 1')
    axes[-1].legend(fontsize=8); save(fig, out, 'fig2_broadband_changes')
    d=tables['fig3_correlations']; d=d[(d.Filtering=='legacy_raw_abs2')&d.band.isin(BANDS)]
    fig, axes=plt.subplots(1, 4, figsize=(20, 8), sharey=True, layout='constrained')
    order=[(band, metric) for band in BANDS for metric in METRICS]
    for ax, group in zip(axes, ('All',)+GROUPS):
        g=d[d.Category==group].pivot(index=['band','metric'], columns='run', values='rho').reindex(order)
        image=ax.imshow(g.to_numpy(), vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto')
        ax.set(title=DISPLAY.get(group, group), xticks=range(5), xticklabels=range(1,6), xlabel='Run')
        ax.set_yticks(range(30), [f'{b}: {m}' for b,m in order], fontsize=7)
    fig.colorbar(image, ax=axes, shrink=.55, label='Spearman rho')
    save(fig, out, 'fig3_correlations')
    selected=published_groups.loc[published_groups.P_Permuted<.05, 'Feature'].tolist()
    groups=tables['fig4_group_statistics'].set_index('Feature')
    fig, axes=plt.subplots(2, 3, figsize=(14, 8)); axes=np.asarray(axes).ravel()
    for ax, feature in zip(axes, selected):
        row=groups.loc[feature]
        ax.bar(range(3), [row['Mean_'+g] for g in GROUPS], yerr=[row['SEM_'+g] for g in GROUPS], color=[COLORS[g] for g in GROUPS], capsize=3)
        ax.set(title=f'{feature}\nseeded permutation p={row.p_permutation:.4f}', xticks=range(3), xticklabels=[DISPLAY[g] for g in GROUPS])
    for ax in axes[len(selected):]:ax.set_visible(False)
    save(fig, out, 'fig4_selected_slopes')
    d=tables['fig5_ovr_effects']; fig, axes=plt.subplots(1, 3, figsize=(17, 6))
    for ax, group in zip(axes, GROUPS):
        g=d[d.Category==group].assign(magnitude=lambda x:x.Cohens_d.abs()).nlargest(10, 'magnitude').sort_values('Cohens_d')
        ax.barh(g.Feature, g.Cohens_d, color=COLORS[group]); ax.axvline(0, color='gray', lw=.7)
        ax.set(title=DISPLAY[group], xlabel="Cohen's d"); ax.tick_params(axis='y', labelsize=8)
    save(fig, out, 'fig5_ovr_signatures')
    d=tables['fig6_mdm_subjects']; fig, axes=plt.subplots(1, 2, figsize=(11, 4))
    axes[0].boxplot([d.loc[d.Category==g,'Accuracy'] for g in GROUPS], labels=[DISPLAY[g] for g in GROUPS])
    axes[0].axhline(.5, color='gray', ls='--'); axes[0].set(ylabel='MDM accuracy', title='Saved five-fold CV accuracies')
    for group in GROUPS:
        g=d[d.Category==group]; axes[1].scatter(g.Slope, g.Accuracy, color=COLORS[group], label=DISPLAY[group])
    slope, intercept=np.polyfit(d.Slope, d.Accuracy, 1); x=np.linspace(d.Slope.min(), d.Slope.max(), 100)
    axes[1].plot(x, slope*x+intercept, color='#222'); axes[1].set(xlabel='Expected-performance slope', ylabel='MDM accuracy'); axes[1].legend()
    save(fig, out, 'fig6_mdm_control')
