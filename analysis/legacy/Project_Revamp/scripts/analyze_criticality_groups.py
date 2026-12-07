"""
Do criticality markers change differently across the behavioural groups?

Mirrors the Riemannian-metric analysis (generate_slope_explanation.py / generate_correlations.py):
  1. population z-score of each marker, |Z|>2 removal (fallback to unfiltered if < 2 runs remain),
     per-subject OLS slope across runs 1-5
  2. permutation Kruskal-Wallis (5000) + Holm-corrected Mann-Whitney post-hoc, one-vs-rest Cohen's d
  3. run-wise trajectories relative to Run 1, per group
  4. Spearman correlation with reported performance, per run
  5. static (subject-level) resting-state criticality vs outcomes - the question of Settgast et al.
  6. sensitivity: avalanche thresholds (2.5 / 4 SD) and sensorimotor ROI

Input : results/criticality/criticality_markers_long.csv   (scripts/run_criticality_pipeline.py)
Output: results/criticality/*.csv, plots/criticality/*.png
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

RES = 'results/criticality'
PLT = 'plots/criticality'
os.makedirs(PLT, exist_ok=True)

N_PERM = 5000
N_BOOT = 2000
RNG = np.random.default_rng(0)

# Group identity colours: first three slots of the validated categorical palette
# (all-pairs CVD dE >= 9). The paper's green/red/blue fails the CVD check, so every figure
# also uses distinct markers + direct labels. Change here to restyle all figures.
ORDER = ['Improved', 'Unchanged', 'Worsened']
COLORS = {'Improved': '#2a78d6', 'Unchanged': '#eb6834', 'Worsened': '#1baf7a'}
MARKERS = {'Improved': 'o', 'Unchanged': 's', 'Worsened': '^'}
CAT_MAP = {'Improved': 'Improved', 'No Improvement': 'Unchanged', 'Worsened': 'Worsened'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e3e2dd'

PRIMARY = ['sigma', 'alpha', 'tau', 'MSCr_Sigma_A', 'MSCr_Sigma_B', 'MSCr_Alpha_A', 'MSCr_Alpha_B',
           'RelDeltaPwr', 'AbsDeltaPwr', 'LZC_mean', 'LZC_CV', 'PLE_mean', 'PLE_CV',
           'spSlopeExp_mean', 'spSlopeOffs_mean']
FAMILY = {  # for readability in figures / tables
    'sigma': 'Avalanche', 'alpha': 'Avalanche', 'tau': 'Avalanche',
    'MSCr_Sigma_A': 'Multiscale', 'MSCr_Sigma_B': 'Multiscale',
    'MSCr_Alpha_A': 'Multiscale', 'MSCr_Alpha_B': 'Multiscale',
    'RelDeltaPwr': 'Delta power', 'AbsDeltaPwr': 'Delta power',
    'LZC_mean': 'Complexity', 'LZC_CV': 'Complexity',
    'PLE_mean': 'Spectral slope', 'PLE_CV': 'Spectral slope',
    'spSlopeExp_mean': 'Spectral slope', 'spSlopeOffs_mean': 'Spectral slope'}
STATES = ['rest', 'task']
STATE_LABEL = {'rest': 'Pre-cue rest', 'task': 'Motor imagery', 'rest_session': 'Resting recording'}

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': '#fcfcfb',
                     'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb'})


# ----------------------------------------------------------------------------- data
def load():
    crit = pd.read_csv(f'{RES}/criticality_markers_long.csv')
    beh = pd.read_csv('results/trialwise_rest/complete_dataset_with_behavioral_and_fits.csv')
    subj = beh.drop_duplicates('Subject')[['Subject', 'Category', 'Slope']].rename(
        columns={'Slope': 'Performance_Slope'})
    subj['Category'] = subj['Category'].map(CAT_MAP)
    perf = beh.drop_duplicates(['Subject', 'Run'])[['Subject', 'Run', 'Y_Reported_Performance']]
    mdm = pd.read_csv('results/moabb_benchmark/classification_results.csv')
    mdm = mdm[mdm.Pipeline == 'MDM'][['Subject', 'Accuracy']].rename(columns={'Accuracy': 'MDM_Accuracy'})
    subj = subj.merge(mdm, on='Subject', how='left')
    subj = subj.merge(perf.groupby('Subject').Y_Reported_Performance.mean().rename('Mean_Reported_Perf'),
                      on='Subject', how='left')
    crit = crit[crit.Subject.isin(subj.Subject)].merge(subj[['Subject', 'Category']], on='Subject')
    return crit, subj, perf


def select(crit, markers, roi='global', suffix=''):
    """Pick markers (optionally a sensitivity variant name suffix) and standardise the name."""
    d = crit[(crit.ROI == roi) & (crit.Marker.isin([m + suffix for m in markers]))].copy()
    if suffix:
        d['Marker'] = d['Marker'].str.replace(suffix, '', regex=False)
    return d


# ----------------------------------------------------------------------------- slopes
def subject_slopes(d, subj):
    """Per-subject OLS slope across runs of each population-z-scored marker (|Z|>2 removed)."""
    d = d[d.Run >= 1].dropna(subset=['Value']).copy()
    out = {}
    for (mk, st), g in d.groupby(['Marker', 'State']):
        g = g.copy()
        g['z'] = (g.Value - g.Value.mean()) / g.Value.std()
        keep = g[g.z.abs() <= 2]
        for sub, gs in g.groupby('Subject'):
            kk = keep[keep.Subject == sub]
            use = kk if len(kk) >= 2 else gs      # same fallback as the Riemannian pipeline
            slope = np.polyfit(use.Run, use.z, 1)[0] if len(use) >= 2 else np.nan
            out.setdefault(sub, {})[f'{mk}__{st}'] = slope
    w = pd.DataFrame(out).T.rename_axis('Subject').reset_index()
    return subj[['Subject', 'Category', 'Performance_Slope']].merge(w, on='Subject')


# ----------------------------------------------------------------------------- stats
def _kw_perm(values, groups_idx, perm_idx):
    """Permutation p for the Kruskal-Wallis H (rank formulation, tie-corrected H not needed
    because the same statistic is evaluated for observed and permuted labels)."""
    n = len(values)
    r = stats.rankdata(values)

    def H(rk):
        s = 0.0
        for idx in groups_idx:
            s = s + (rk[..., idx].sum(axis=-1) ** 2) / len(idx)
        return 12.0 / (n * (n + 1)) * s - 3 * (n + 1)

    h_obs = H(r)
    h_perm = H(r[perm_idx])
    return h_obs, (np.sum(h_perm >= h_obs - 1e-12) + 1) / (len(h_perm) + 1)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def group_stats(slopes, label=''):
    feats = [c for c in slopes.columns if '__' in c]
    rows, ovr_rows = [], []
    for f in feats:
        d = slopes[['Category', f]].dropna()
        groups = [d.loc[d.Category == g, f].values for g in ORDER]
        if min(len(g) for g in groups) < 3:
            continue
        vals = d[f].values
        gi, start = [], 0
        for g in groups:
            gi.append(np.arange(start, start + len(g)))
            start += len(g)
        vals_ord = np.concatenate(groups)
        perm_idx = np.array([RNG.permutation(len(vals_ord)) for _ in range(N_PERM)])
        h, p_perm = _kw_perm(vals_ord, gi, perm_idx)
        _, p_asym = stats.kruskal(*groups)
        post = {}
        for (i, j) in ((0, 1), (0, 2), (1, 2)):
            post[(i, j)] = stats.mannwhitneyu(groups[i], groups[j], alternative='two-sided').pvalue
        hol = multipletests(list(post.values()), method='holm')[1]
        marker, state = f.split('__')
        row = {'Feature': f, 'Marker': marker, 'State': state, 'Family': FAMILY.get(marker, ''),
               'N': len(vals), 'H': h, 'p_asymptotic': p_asym, 'p_perm': p_perm,
               'epsilon_sq': h / (len(vals) - 1),
               'p_I_vs_U_holm': hol[0], 'p_I_vs_W_holm': hol[1], 'p_U_vs_W_holm': hol[2]}
        for g, arr in zip(ORDER, groups):
            row[f'mean_{g}'] = arr.mean()
            row[f'sem_{g}'] = arr.std(ddof=1) / np.sqrt(len(arr))
        rows.append(row)
        # one-vs-rest Cohen's d with bootstrap CI
        for g, arr in zip(ORDER, groups):
            rest = np.concatenate([a for gg, a in zip(ORDER, groups) if gg != g])
            dd = cohens_d(arr, rest)
            boots = [cohens_d(RNG.choice(arr, len(arr)), RNG.choice(rest, len(rest))) for _ in range(N_BOOT)]
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            ovr_rows.append({'Feature': f, 'Marker': marker, 'State': state, 'Group': g,
                             'Cohens_d': dd, 'CI_low': lo, 'CI_high': hi,
                             'CI_excludes_0': bool(lo > 0 or hi < 0)})
    st = pd.DataFrame(rows)
    if len(st):
        st['q_fdr'] = multipletests(st.p_perm, method='fdr_bh')[1]
    return st.sort_values('p_perm').reset_index(drop=True), pd.DataFrame(ovr_rows)


def slope_vs_performance(slopes):
    rows = []
    for f in [c for c in slopes.columns if '__' in c]:
        d = slopes[['Performance_Slope', f]].dropna()
        r, p = stats.spearmanr(d[f], d.Performance_Slope)
        rows.append({'Feature': f, 'rho': r, 'p': p, 'N': len(d)})
    t = pd.DataFrame(rows)
    t['q_fdr'] = multipletests(t.p, method='fdr_bh')[1]
    return t.sort_values('p')


# ----------------------------------------------------------------------------- run-wise
def per_run_correlations(d, perf, subj):
    """Spearman(marker, reported performance) across subjects within each run."""
    d = d[d.Run >= 1].merge(perf, on=['Subject', 'Run'])
    rows = []
    for (mk, st, run), g in d.groupby(['Marker', 'State', 'Run']):
        for cat in ['All'] + ORDER:
            gg = g if cat == 'All' else g[g.Category == cat]
            gg = gg.dropna(subset=['Value', 'Y_Reported_Performance'])
            if len(gg) < 5:
                continue
            r, p = stats.spearmanr(gg.Value, gg.Y_Reported_Performance)
            rows.append({'Marker': mk, 'State': st, 'Run': run, 'Group': cat, 'rho': r, 'p': p, 'n': len(gg)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- static
def static_associations(crit_primary, subj):
    """Subject-level criticality (mean over runs; or the separate resting recording) versus
    MDM decodability, mean reported performance and the behavioural slope."""
    d = crit_primary.copy()
    d['Run'] = d['Run'].astype(int)
    lvl = []
    for st in ['rest', 'task']:
        g = d[(d.State == st) & (d.Run >= 1)].groupby(['Subject', 'Marker']).Value.mean().reset_index()
        g['State'] = st
        lvl.append(g)
    g = d[d.State == 'rest_session'][['Subject', 'Marker', 'Value']].copy()
    g['State'] = 'rest_session'
    lvl.append(g)
    lvl = pd.concat(lvl)
    # distance to criticality: |sigma - 1| (B-ARC predicts best control close to sigma = 1)
    sg = lvl[lvl.Marker == 'sigma'].copy()
    sg['Marker'] = 'abs_sigma_minus_1'
    sg['Value'] = (sg.Value - 1).abs()
    lvl = pd.concat([lvl, sg]).merge(subj, on='Subject')
    rows = []
    for (mk, st), g in lvl.groupby(['Marker', 'State']):
        g = g.dropna(subset=['Value'])
        row = {'Marker': mk, 'State': st, 'N': len(g)}
        for out in ['MDM_Accuracy', 'Mean_Reported_Perf', 'Performance_Slope']:
            gg = g.dropna(subset=[out])
            r, p = stats.spearmanr(gg.Value, gg[out])
            row[f'rho_{out}'], row[f'p_{out}'] = r, p
        groups = [g.loc[g.Category == c, 'Value'].values for c in ORDER]
        row['KW_p_groups'] = stats.kruskal(*groups).pvalue if min(len(x) for x in groups) >= 3 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    for out in ['MDM_Accuracy', 'Mean_Reported_Perf', 'Performance_Slope']:
        t[f'q_{out}'] = np.nan
        for st in t.State.unique():
            m = t.State == st
            t.loc[m, f'q_{out}'] = multipletests(t.loc[m, f'p_{out}'], method='fdr_bh')[1]
    return t, lvl


# ----------------------------------------------------------------------------- plots
def style_axis(ax):
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)


def plot_trajectories(d, state, path):
    d = d[(d.State == state) & (d.Run >= 1)].dropna(subset=['Value']).copy()
    ncol, nrow = 3, int(np.ceil(len(PRIMARY) / 3))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.7 * nrow), sharex=True)
    for ax, mk in zip(axes.flat, PRIMARY):
        g = d[d.Marker == mk].copy()
        g['z'] = (g.Value - g.Value.mean()) / g.Value.std()
        piv = g.pivot_table(index='Subject', columns='Run', values='z')
        piv = piv.sub(piv[1], axis=0).join(g.drop_duplicates('Subject').set_index('Subject').Category)
        for cat in ORDER:
            sub = piv[piv.Category == cat].drop(columns='Category')
            med = sub.median().astype(float)
            sem = (sub.std() / np.sqrt(sub.count())).astype(float)
            xs = np.array(med.index, dtype=float)
            ax.fill_between(xs, (med - sem).values, (med + sem).values, color=COLORS[cat], alpha=0.16, lw=0)
            ax.plot(xs, med.values, color=COLORS[cat], lw=2, marker=MARKERS[cat], ms=6,
                    markeredgecolor='#fcfcfb', markeredgewidth=1.2)
        ax.axhline(0, color=INK2, lw=0.8, ls=':')
        ax.set_title(f'{mk}  ({FAMILY[mk]})', loc='left', fontsize=10.5)
        ax.set_xticks(range(1, 6))
        style_axis(ax)
    for ax in axes.flat[len(PRIMARY):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Run')
    for ax in axes[:, 0]:
        ax.set_ylabel('Δ vs Run 1 (z)')
    handles = [plt.Line2D([0], [0], color=COLORS[c], marker=MARKERS[c], lw=2, ms=7, label=c) for c in ORDER]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f'Run-wise change in criticality markers — {STATE_LABEL[state]} '
                 f'(median ± SEM across subjects)', y=1.03, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_slope_groups(slopes, st, path, k=8):
    top = st.head(k)
    ncol = 4
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.1 * nrow))
    for ax, (_, r) in zip(np.atleast_1d(axes).flat, top.iterrows()):
        f = r.Feature
        for i, cat in enumerate(ORDER):
            v = slopes.loc[slopes.Category == cat, f].dropna()
            jit = RNG.uniform(-0.12, 0.12, len(v))
            ax.scatter(np.full(len(v), i) + jit, v, s=16, color=COLORS[cat], alpha=0.45, lw=0)
            ax.errorbar(i, v.mean(), yerr=v.std() / np.sqrt(len(v)), color=INK, capsize=4, lw=1.6,
                        marker=MARKERS[cat], ms=9, mfc=COLORS[cat], mec='#fcfcfb', mew=1.5, zorder=5)
        ax.axhline(0, color=INK2, lw=0.8, ls=':')
        ax.set_xticks(range(3))
        ax.set_xticklabels(['Impr.', 'Unch.', 'Wors.'])
        mk, state = r.Marker, r.State
        ax.set_title(f'{mk} · {STATE_LABEL[state]}\np_perm={r.p_perm:.3f}, q={r.q_fdr:.2f}', loc='left',
                     fontsize=10)
        style_axis(ax)
    for ax in np.atleast_1d(axes).flat[len(top):]:
        ax.axis('off')
    fig.suptitle('Criticality adaptation slopes (z / run): top features by permutation Kruskal-Wallis p\n'
                 'dots = subjects, marker = mean ± SEM', y=1.02, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


DIV = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#ecebe6', '#eb6834'])


def plot_ovr_heatmap(ovr, path):
    feats = ovr.groupby('Feature').Cohens_d.apply(lambda s: s.abs().max()).sort_values(ascending=False).index
    mat = ovr.pivot(index='Feature', columns='Group', values='Cohens_d').loc[feats, ORDER]
    sig = ovr.pivot(index='Feature', columns='Group', values='CI_excludes_0').loc[feats, ORDER]
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(feats) + 1.5))
    im = ax.imshow(mat.values, cmap=DIV, vmin=-1.2, vmax=1.2, aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels(ORDER)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f.replace('__', ' · ') for f in feats], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(3):
            ax.text(j, i, f'{mat.values[i, j]:.2f}' + ('*' if sig.values[i, j] else ''), ha='center',
                    va='center', fontsize=8, color=INK)
    ax.set_title("One-vs-rest Cohen's d of criticality slopes\n(* = 95% bootstrap CI excludes 0)", loc='left',
                 fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Cohen's d  (orange = steeper slope in group)")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_run_corr(rc, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.2), sharey=True)
    for ax, st in zip(axes, STATES):
        g = rc[(rc.State == st) & (rc.Group == 'All')]
        mat = g.pivot(index='Marker', columns='Run', values='rho').reindex(PRIMARY)
        pv = g.pivot(index='Marker', columns='Run', values='p').reindex(PRIMARY)
        im = ax.imshow(mat.values, cmap=DIV, vmin=-0.6, vmax=0.6, aspect='auto')
        ax.set_xticks(range(5))
        ax.set_xticklabels([f'Run {r}' for r in range(1, 6)])
        ax.set_yticks(range(len(PRIMARY)))
        ax.set_yticklabels(PRIMARY)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                p = pv.values[i, j]
                star = '**' if p < 0.01 else '*' if p < 0.05 else ''
                ax.text(j, i, f'{mat.values[i, j]:.2f}{star}', ha='center', va='center', fontsize=8)
        ax.set_title(STATE_LABEL[st], loc='left')
        ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label('Spearman ρ with reported performance')
    fig.suptitle('Criticality marker vs reported BCI performance, across subjects (n=44, * p<0.05, ** p<0.01)',
                 fontsize=12, y=0.98)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_static(t, path):
    states = ['rest_session', 'rest', 'task']
    outs = [('MDM_Accuracy', 'MDM accuracy'), ('Mean_Reported_Perf', 'Mean reported perf.'),
            ('Performance_Slope', 'Behavioural slope')]
    markers = PRIMARY + ['abs_sigma_minus_1']
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.4), sharey=True)
    for ax, st in zip(axes, states):
        g = t[t.State == st].set_index('Marker').reindex(markers)
        mat = np.column_stack([g[f'rho_{o}'].values for o, _ in outs])
        pv = np.column_stack([g[f'p_{o}'].values for o, _ in outs])
        im = ax.imshow(mat, cmap=DIV, vmin=-0.6, vmax=0.6, aspect='auto')
        ax.set_xticks(range(3))
        ax.set_xticklabels([l for _, l in outs], rotation=25, ha='right')
        ax.set_yticks(range(len(markers)))
        ax.set_yticklabels(markers)
        for i in range(mat.shape[0]):
            for j in range(3):
                p = pv[i, j]
                star = '**' if p < 0.01 else '*' if p < 0.05 else ''
                ax.text(j, i, f'{mat[i, j]:.2f}{star}', ha='center', va='center', fontsize=8)
        ax.set_title(STATE_LABEL[st] + (' (mean over runs)' if st != 'rest_session' else ''), loc='left',
                     fontsize=11)
        ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label('Spearman ρ (n=44)')
    fig.suptitle('Subject-level criticality vs outcomes (* p<0.05, ** p<0.01, uncorrected)', fontsize=12, y=0.98)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    crit, subj, perf = load()
    print(f'Subjects: {subj.shape[0]}; groups: {subj.Category.value_counts().to_dict()}')

    prim = select(crit, PRIMARY, roi='global')
    prim.to_csv(f'{RES}/primary_markers_long.csv', index=False)

    # diagnostics of the avalanche parameter choice
    diag = crit[(crit.Marker.str.startswith('diag_')) & (crit.Run >= 1)]
    diag.groupby(['State', 'Marker']).Value.describe()[['25%', '50%', '75%']].round(3).to_csv(
        f'{RES}/avalanche_diagnostics.csv')
    print('\nAvalanche diagnostics (median over subject-runs):')
    print(diag.groupby(['Marker', 'State']).Value.median().unstack().round(3).to_string())
    print('\nMissing values per marker (primary):', prim[prim.Value.isna()].groupby('Marker').size().to_dict())

    # 1-2. slopes and group statistics
    slopes = subject_slopes(prim[prim.State.isin(STATES)], subj)
    slopes.to_csv(f'{RES}/subject_criticality_slopes.csv', index=False)
    st, ovr = group_stats(slopes)
    st.to_csv(f'{RES}/criticality_slope_group_statistics.csv', index=False)
    ovr.to_csv(f'{RES}/criticality_slope_ovr_effect_sizes.csv', index=False)
    sp = slope_vs_performance(slopes)
    sp.to_csv(f'{RES}/criticality_slope_vs_performance_slope.csv', index=False)

    print('\n=== Group differences in criticality slopes (permutation Kruskal-Wallis, top 12) ===')
    cols = ['Feature', 'H', 'p_perm', 'q_fdr', 'epsilon_sq', 'mean_Improved', 'mean_Unchanged', 'mean_Worsened']
    print(st[cols].head(12).round(4).to_string(index=False))
    print(f"\nFeatures with p_perm<0.05: {(st.p_perm < 0.05).sum()} of {len(st)}  "
          f"(expected by chance ≈ {0.05 * len(st):.1f});  q<0.05: {(st.q_fdr < 0.05).sum()};  q<0.10: {(st.q_fdr < 0.10).sum()}")
    print('\n=== Slope of marker vs behavioural slope (Spearman, top 8) ===')
    print(sp.head(8).round(4).to_string(index=False))

    plot_slope_groups(slopes, st, f'{PLT}/criticality_slopes_by_group.png')
    plot_ovr_heatmap(ovr, f'{PLT}/criticality_ovr_cohens_d.png')
    for state in STATES:
        plot_trajectories(prim, state, f'{PLT}/criticality_trajectories_{state}.png')

    # 4. per-run correlation with reported performance
    rc = per_run_correlations(prim[prim.State.isin(STATES)], perf, subj)
    rc.to_csv(f'{RES}/criticality_per_run_correlations.csv', index=False)
    plot_run_corr(rc, f'{PLT}/criticality_run_correlations.png')
    sig = rc[(rc.Group == 'All') & (rc.p < 0.05)]
    print(f"\nPer-run correlations (All subjects): {len(sig)} of {len(rc[rc.Group == 'All'])} cells p<0.05 "
          f"(≈{0.05 * len(rc[rc.Group == 'All']):.0f} expected by chance)")
    print(rc[rc.Group != 'All'].assign(sig=lambda x: x.p < 0.05).groupby('Group').sig.agg(['sum', 'count']).to_string())

    # 5. static associations
    stat, lvl = static_associations(prim, subj)
    stat.to_csv(f'{RES}/criticality_static_associations.csv', index=False)
    plot_static(stat, f'{PLT}/criticality_static_associations.png')
    print('\n=== Subject-level criticality vs outcomes: strongest |rho| ===')
    long = []
    for o in ['MDM_Accuracy', 'Mean_Reported_Perf', 'Performance_Slope']:
        x = stat[['Marker', 'State', f'rho_{o}', f'p_{o}', f'q_{o}']].copy()
        x.columns = ['Marker', 'State', 'rho', 'p', 'q']
        x['Outcome'] = o
        long.append(x)
    long = pd.concat(long).sort_values('p')
    print(long.head(10).round(4).to_string(index=False))
    print('KW across groups (static), p<0.05:',
          stat[stat.KW_p_groups < 0.05][['Marker', 'State', 'KW_p_groups']].round(4).to_dict('records'))

    # 6. sensitivity analyses
    sens = []
    for thr in (2.5, 4):
        d = select(crit, ['sigma', 'alpha', 'tau'], roi='global', suffix=f'_thr{thr:g}')
        s2, _ = group_stats(subject_slopes(d[d.State.isin(STATES)], subj))
        s2['Set'] = f'avalanche_thr{thr:g}'
        sens.append(s2)
    d = crit[(crit.ROI == 'SM') & (crit.Marker.isin(PRIMARY))]
    s2, _ = group_stats(subject_slopes(d[d.State.isin(STATES)], subj))
    s2['Set'] = 'sensorimotor_ROI'
    sens.append(s2)
    base = st.assign(Set='primary_global')
    sens = pd.concat([base] + sens)
    sens.to_csv(f'{RES}/criticality_sensitivity_group_statistics.csv', index=False)
    print('\n=== Sensitivity: permutation p of group difference ===')
    pv = sens.pivot_table(index='Feature', columns='Set', values='p_perm')
    keep = pv[(pv < 0.05).any(axis=1)]
    print(keep.round(3).to_string())
    print('\nDone. Results in', RES, 'plots in', PLT)


if __name__ == '__main__':
    main()
