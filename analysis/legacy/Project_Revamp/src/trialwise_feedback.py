"""Ivanov & Chau (2023), corrected Eqs. 3–6, plus paired rest distinctiveness.

This module accepts SPD covariances in observed order; no filtering, labels or
future trials are inferred here. Run 1 is calibration. A block anchor is fixed
throughout the next block, never replaced by the previous trial's estimate.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from pyriemann.utils.distance import distance_riemann, distance
from pyriemann.utils.geodesic import geodesic_riemann
from pyriemann.utils.mean import mean_riemann

METRICS = ('left-right', 'left-rest', 'right-rest', 'stability_left', 'stability_right')
CLASSES = ('left', 'right', 'rest')


def center(covs):
    return mean_riemann(np.asarray(covs))


def dispersion(covs, mean=None):
    covs = np.asarray(covs)
    mean = center(covs) if mean is None else mean
    return float(np.mean(distance(covs, mean, metric="riemann")))


class SubsetDispersion:
    """Corrected local dispersion: disjoint Nt groups plus overlapping last Nt.

    At n=6,Nt=5 the groups are [0:5] and [1:6], not [0:5],[5:6].
    A partial group with n<Nt is deliberately unavailable (NaN), not zero.
    Completed groups are cached, without changing the mathematical estimate.
    """
    def __init__(self, nt=5):
        self.nt, self.covs, self.completed = nt, [], []

    def append(self, cov):
        self.covs.append(cov)
        n = len(self.covs)
        if n < self.nt:
            return np.nan
        if n % self.nt == 0:
            self.completed.append(dispersion(self.covs[-self.nt:]))
            return float(np.mean(self.completed))
        return float(np.mean(self.completed + [dispersion(self.covs[-self.nt:])]))


def modified_dispersion(covs, nt=5):
    covs = np.asarray(covs)
    if len(covs) < nt:
        return np.nan
    groups = [covs[i:i+nt] for i in range(0, len(covs)-nt+1, nt)]
    if len(covs) % nt:
        groups.append(covs[-nt:])
    return float(np.mean([dispersion(g) for g in groups]))


def five_metrics(means, phis, scale=1.0):
    """scale=1 Ivanov; scale=2 Lotte/project units, stabilities unchanged."""
    out = {}
    for name, a, b in (('left-right','left','right'), ('left-rest','left','rest'),
                       ('right-rest','right','rest')):
        den = phis[a] + phis[b]
        out[name] = (float(scale * distance_riemann(means[a], means[b]) / den)
                     if np.isfinite(den) and den > 1e-12
                     and means[a] is not None and means[b] is not None else np.nan)
    for c in ('left', 'right'):
        out['stability_' + c] = 1 / (1 + phis[c]) if np.isfinite(phis[c]) else np.nan
    return out


def block_statistics(covs, nt=5):
    means = {c: center(covs[c]) for c in CLASSES}
    ordinary = {c: dispersion(covs[c], means[c]) for c in CLASSES}
    modified = {c: modified_dispersion(covs[c], nt) for c in CLASSES}
    return means, ordinary, modified


@dataclass(frozen=True)
class FeedbackConfig:
    alpha_mean: float = .9
    alpha_dispersion: float = .9
    queue: int = 5
    rest_queue: int = 10
    subset: int = 5

    def __post_init__(self):
        if not (0 <= self.alpha_mean <= 1 and 0 <= self.alpha_dispersion <= 1):
            raise ValueError('Weights must be in [0, 1]')
        if min(self.queue, self.rest_queue, self.subset) < 2:
            raise ValueError('Queue and subset sizes must be >=2')


class TrialwiseFeedback:
    """Reusable streaming API. Call start_block(), update(), end_block().

    Supply paired pre-cue and imagery covariance to update(class_name, task, rest).
    Rest updates first; emitted metrics are the post-imagery values. The inactive
    class retains its most recently observed state. Underfilled within-block
    dispersion (<Nt) holds the previous block's dispersion; calibration withholds
    that estimate. This startup convention is our explicit extension.
    """
    def __init__(self, config=FeedbackConfig()):
        self.config = config
        self.queues = {c: deque(maxlen=config.rest_queue if c == 'rest' else config.queue)
                       for c in CLASSES}
        self.anchor_means = self.anchor_phis = None
        self.means = {c: None for c in CLASSES}
        self.phis = {c: np.nan for c in CLASSES}
        self.active = False

    def start_block(self):
        if self.active:
            raise RuntimeError('End the active block first')
        self.current = {c: SubsetDispersion(self.config.subset) for c in CLASSES}
        self.active = True
        if self.anchor_means is not None:
            self.means = dict(self.anchor_means)
            self.phis = dict(self.anchor_phis)

    def _update_class(self, c, cov):
        cov = np.asarray(cov, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
            raise ValueError('Expected a finite square SPD covariance')
        # Cholesky rejects indefinite input; no hidden eigenvalue clipping.
        np.linalg.cholesky(cov)
        self.queues[c].append(cov)
        recent = center(list(self.queues[c]))
        phi = self.current[c].append(cov)
        if self.anchor_means is None:
            self.means[c], self.phis[c] = recent, phi
        else:
            self.means[c] = geodesic_riemann(self.anchor_means[c], recent, self.config.alpha_mean)
            self.phis[c] = ((1-self.config.alpha_dispersion)*self.anchor_phis[c]
                            + self.config.alpha_dispersion*phi
                            if np.isfinite(phi) else self.anchor_phis[c])

    def update(self, class_name, task_cov, rest_cov):
        if not self.active or class_name not in ('left','right'):
            raise ValueError('Start a block and supply left or right')
        self._update_class('rest', rest_cov)
        self._update_class(class_name, task_cov)
        values = five_metrics(self.means, self.phis)
        return values, {'phi_'+c: self.phis[c] for c in CLASSES}

    def end_block(self):
        if not self.active:
            raise RuntimeError('No active block')
        covs = {c: np.asarray(self.current[c].covs) for c in CLASSES}
        if any(len(covs[c]) < self.config.subset for c in CLASSES):
            raise ValueError('Each calibration/block class needs at least Nt observations')
        means, ordinary, modified = block_statistics(covs, self.config.subset)
        self.anchor_means, self.anchor_phis = means, modified
        self.active = False
        return five_metrics(means, ordinary), five_metrics(means, modified)
