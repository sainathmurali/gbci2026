"""Five run-level metrics in the published paper's scale."""
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance, distance_riemann


def oas_covariances(epochs):
    x = np.asarray(epochs, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] < 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite [trials, channels, samples] epochs')
    result = Covariances(estimator='oas').transform(x)
    np.linalg.cholesky(result)
    return result


def five_runwise_metrics(left, right, rest):
    arrays = dict(left=left, right=right, rest=rest)
    means, phis = {}, {}
    for name, covs in arrays.items():
        c = np.asarray(covs, dtype=np.float64)
        if c.ndim != 3 or len(c) < 2 or c.shape[1] != c.shape[2] or not np.isfinite(c).all():
            raise ValueError('Each class needs at least two finite square SPD matrices')
        if not np.allclose(c, c.swapaxes(-1, -2), rtol=1e-10, atol=0):
            raise ValueError('Covariances must be symmetric')
        np.linalg.cholesky(c)
        means[name] = mean_riemann(c)
        phis[name] = float(np.mean(distance(c, means[name], metric='riemann')))
    out = {}
    for key, a, b in (('left-right','left','right'), ('left-rest','left','rest'), ('right-rest','right','rest')):
        denominator = phis[a]+phis[b]
        out[key] = float(2*distance_riemann(means[a],means[b])/denominator) if denominator > 1e-12 else np.nan
    for name in ('left','right'):
        out['stability_'+name] = 1/(1+phis[name])
    return out
