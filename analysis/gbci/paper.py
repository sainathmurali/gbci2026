"""Run-level paper definitions and audits of the released derived tables."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BANDS = ('delta', 'theta', 'alpha', 'beta', 'gamma', 'broadband')
METRICS = ('left-right', 'left-rest', 'right-rest', 'stability_left', 'stability_right')
GROUPS = ('Improved', 'No Improvement', 'Worsened')
DISPLAY = {'Improved': 'Improved', 'No Improvement': 'Unchanged', 'Worsened': 'Worsened'}


def behavioral_category(slope):
    if slope > 1.0 + 1e-9:
        return 'Improved'
    if slope < -1.0 - 1e-9:
        return 'Worsened'
    return 'No Improvement'


def validate_runwise(data):
    keys = ['Subject', 'Run', 'metric', 'band']
    if data.duplicated(keys).any():
        raise ValueError('Duplicate subject/run/metric/band observations')
    fixed = data[data.band.isin(BANDS)]
    if len(fixed) != 44*5*6*5 or fixed.Subject.nunique() != 44:
        raise ValueError('Expected 44 subjects × 5 runs × 6 fixed bands × 5 metrics')
    if not np.isfinite(fixed[['Metric_Value', 'Y_Reported_Performance', 'Slope']]).all().all():
        raise ValueError('Nonfinite derived values')
    for sub, d in data.drop_duplicates(['Subject', 'Run']).groupby('Subject'):
        if sorted(d.Run) != [1, 2, 3, 4, 5]:
            raise ValueError(f'Incomplete run sequence: {sub}')
        slope = np.polyfit(d.Run, d.Y_Reported_Performance, 1)[0]
        if not np.isclose(slope, d.Slope.iloc[0], atol=1e-9) or behavioral_category(slope) != d.Category.iloc[0]:
            raise ValueError(f'Behavioral slope/category mismatch: {sub}')
    return fixed


def behavioral_summary(questionnaire, neural):
    rows = []
    labels = neural.drop_duplicates('Subject')[['Subject', 'Category']]
    for cohort in ('published_questionnaire', 'matched_neural'):
        if cohort == 'published_questionnaire':
            d = questionnaire.copy()
            d['Category'] = d.Category.replace({'Unchanged': 'No Improvement'})
        else:
            d = questionnaire.drop(columns='Category').merge(labels, on='Subject', validate='many_to_one')
        for (category, run), g in d.groupby(['Category', 'Run']):
            difficult = g.Ease_of_Imagination.ge(4).sum()
            easy = g.Ease_of_Imagination.le(2).sum()
            rows.append(dict(Cohort=cohort, Category=category, Run=run, N=len(g),
                             Performance_mean=g.Y_Reported_Performance.mean(),
                             Performance_SEM=g.Y_Reported_Performance.sem(),
                             DI=(difficult-easy)/len(g)))
    return pd.DataFrame(rows)


def trajectory_summary(data):
    d = data[data.band == 'broadband'].sort_values(['Subject', 'metric', 'Run']).copy()
    d['Delta'] = d.Metric_Value-d.groupby(['Subject', 'metric']).Metric_Value.transform('first')
    return d.groupby(['Category', 'metric', 'Run']).Delta.agg(Median='median', SEM='sem', N='size').reset_index()


def correlations(data):
    """Preserve the historical raw |metric|<=2 rule, and expose an untrimmed control."""
    rows = []
    for (band, metric, run), g in data.groupby(['band', 'metric', 'Run']):
        for filtering in ('legacy_raw_abs2', 'untrimmed'):
            use = g[g.Metric_Value.abs() <= 2] if filtering == 'legacy_raw_abs2' else g
            if len(use) < 3:
                use = g
            for category in ('All',)+GROUPS:
                v = use if category == 'All' else use[use.Category == category]
                if len(v) >= 3 and v.Metric_Value.nunique() > 1 and v.Y_Reported_Performance.nunique() > 1:
                    rho, p = stats.spearmanr(v.Metric_Value, v.Y_Reported_Performance)
                else:
                    rho, p = np.nan, np.nan
                rows.append(dict(band=band, metric=metric, run=run, Category=category,
                                 Filtering=filtering, rho=rho, p=p, N=len(v)))
    return pd.DataFrame(rows)


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return float((a.mean()-b.mean())/pooled) if pooled else 0.0


def effects(slopes):
    rows = []
    for category in GROUPS:
        for col in slopes.columns[3:]:
            a = slopes.loc[slopes.Category == category, col].to_numpy()
            b = slopes.loc[slopes.Category != category, col].to_numpy()
            rows.append(dict(Category=category, Feature=col, Cohens_d=cohen_d(a, b),
                             Group_Mean=a.mean(), Rest_Mean=b.mean()))
    return pd.DataFrame(rows)


def group_statistics(slopes, permutations=5000, seed=105):
    """Seeded KW label permutations; three Holm-adjusted pairwise tests per feature."""
    if permutations < 1:
        raise ValueError('permutations must be positive')
    rng = np.random.default_rng(seed)
    rows = []
    for feature in slopes.columns[3:]:
        groups = [slopes.loc[slopes.Category == g, feature].to_numpy() for g in GROUPS]
        values = np.concatenate(groups)
        ranks = stats.rankdata(values)
        sizes = np.array([len(g) for g in groups]); n = len(values)
        correction = stats.tiecorrect(ranks)
        if correction == 0:
            h, p = 0., 1.
        else:
            h = stats.kruskal(*groups).statistic
            idx = np.array([rng.permutation(n) for _ in range(permutations)])
            sums = np.add.reduceat(ranks[idx], np.r_[0, np.cumsum(sizes)[:-1]], axis=1)
            null = (12/(n*(n+1))*(sums**2/sizes).sum(axis=1)-3*(n+1))/correction
            p = (1+np.count_nonzero(null >= h-1e-12))/(permutations+1)
        row = dict(Feature=feature, H=h, p_permutation=p)
        raw = [stats.mannwhitneyu(groups[i], groups[j], alternative='two-sided').pvalue
               for i, j in combinations(range(3), 2)]
        for pair, adj in zip(('I_vs_U', 'I_vs_W', 'U_vs_W'), multipletests(raw, method='holm')[1]):
            row['p_'+pair+'_holm'] = adj
        for group, a in zip(GROUPS, groups):
            row['Mean_'+group] = a.mean()
            row['SEM_'+group] = stats.sem(a)
        rows.append(row)
    out = pd.DataFrame(rows)
    out['q_fdr_30_features'] = multipletests(out.p_permutation, method='fdr_bh')[1]
    return out


def classifier_summary(classifiers, neural):
    meta = neural.drop_duplicates('Subject')[['Subject', 'Category', 'Slope']]
    d = classifiers[classifiers.Pipeline == 'MDM'][['Subject', 'Accuracy']].merge(meta, on='Subject', validate='one_to_one')
    if len(d) != len(meta):
        raise ValueError('Missing subject MDM accuracy')
    r, p = stats.pearsonr(d.Slope, d.Accuracy)
    return d, dict(N=len(d), Pearson_r=float(r), Pearson_p=float(p), classifier_retrained=False,
                   accuracy_source='Released historical five-fold CV outputs',
                   median_accuracy=d.groupby('Category').Accuracy.median().to_dict())
