"""
Resting-state / task-state criticality markers (after Settgast et al., 2026,
"All Roads Lead to Rome: Resting-State Criticality as a Neurophysiological Marker
of BCI Performance"), adapted to epoched 64-channel EEG.

Marker families (see Table 1 of the paper):
    * Neuronal avalanches: branching parameter (sigma), size exponent (alpha),
      duration exponent (tau)  + multiscale criticality (Fekete et al.): slope (A) and
      intercept (B) of sigma and alpha as a function of the time-bin width.
    * Delta power (critical slowing-down proxy): relative and absolute 1-4 Hz power.
    * Lempel-Ziv complexity (LZC): mean and coefficient of variation.
    * Spectral slope: power-law exponent (PLE) and FOOOF aperiodic exponent / offset.

All functions operate on arrays of shape (n_epochs, n_channels, n_times) sampled at
256 Hz (the sampling rate of the paper's datasets), band-passed 1-40 Hz.
"""
import numpy as np
from numba import njit
from mne.time_frequency import psd_array_multitaper

SFREQ = 256.0
FMIN, FMAX = 1.0, 40.0

# Defaults follow the paper where stated (Delta t = 10 samples ~ 39.1 ms at 256 Hz,
# multiscale timescales 6-14 samples in steps of 2). The event threshold is exposed
# because the paper's +-2 SD was tuned for 12-16 channel recordings.
DEFAULT_DT = 10
# +-3 SD is the standard for high-density arrays. The paper's +-2 SD was tuned for 12-16
# channels; with 64 channels it saturates (~80-90% of bins active, avalanches merge).
DEFAULT_THR = 3.0
SENSITIVITY_THRS = (2.5, 4.0)
MULTISCALE_DTS = (6, 8, 10, 12, 14)

SENSORIMOTOR_ROI = ['FC3', 'FC1', 'FC2', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4',
                    'CP3', 'CP1', 'CPz', 'CP2', 'CP4']


# --------------------------------------------------------------------------- #
# Lempel-Ziv complexity (Zhang & Roy 2001 binarisation, Kaspar & Schuster 1987)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _lz76(seq):
    """Number of distinct patterns of a binary sequence (LZ76, Kaspar-Schuster)."""
    n = len(seq)
    u, v, w = 0, 1, 1
    v_max = 1
    c = 1
    while True:
        if seq[u + v - 1] == seq[w + v - 1]:
            v += 1
            if w + v >= n:
                c += 1
                break
        else:
            if v > v_max:
                v_max = v
            u += 1
            if u == w:
                c += 1
                w += v_max
                if w >= n:
                    break
                u = 0
                v = 1
                v_max = 1
            else:
                v = 1
    return c


@njit(cache=True)
def _lzc_epochs(data):
    """Normalised LZC for every (epoch, channel); median-split binarisation."""
    n_ep, n_ch, n_t = data.shape
    out = np.empty((n_ep, n_ch))
    norm = n_t / np.log2(n_t)
    seq = np.empty(n_t, dtype=np.uint8)
    for e in range(n_ep):
        for c in range(n_ch):
            x = data[e, c]
            med = np.median(x)
            for t in range(n_t):
                seq[t] = 1 if x[t] > med else 0
            out[e, c] = _lz76(seq) / norm
    return out


def lzc(data):
    """data (n_epochs, n_channels, n_times) -> LZC array (n_epochs, n_channels)."""
    return _lzc_epochs(np.ascontiguousarray(data, dtype=np.float64))


# --------------------------------------------------------------------------- #
# Neuronal avalanches (Shriki et al. 2013; Fekete et al. 2021)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _peak_events(z, thr):
    """Binary (C, T) event matrix: one event at the extremum of each supra-threshold
    excursion (positive and negative excursions handled separately)."""
    n_ch, n_t = z.shape
    ev = np.zeros((n_ch, n_t), dtype=np.uint8)
    for c in range(n_ch):
        t = 0
        while t < n_t:
            v = z[c, t]
            if v > thr:
                best, bt = v, t
                while t < n_t and z[c, t] > thr:
                    if z[c, t] > best:
                        best, bt = z[c, t], t
                    t += 1
                ev[c, bt] = 1
            elif v < -thr:
                best, bt = v, t
                while t < n_t and z[c, t] < -thr:
                    if z[c, t] < best:
                        best, bt = z[c, t], t
                    t += 1
                ev[c, bt] = 1
            else:
                t += 1
    return ev


@njit(cache=True)
def _bin_counts(ev, dt):
    """Events per time bin, summed over channels. Returns (n_bins,) int array."""
    n_ch, n_t = ev.shape
    n_bins = n_t // dt
    out = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        s = 0
        for c in range(n_ch):
            for t in range(b * dt, (b + 1) * dt):
                s += ev[c, t]
        out[b] = s
    return out


def avalanches_from_counts(counts_list):
    """
    counts_list: list of 1-D bin-count arrays (one per epoch). Each epoch is padded with
    an empty bin on both sides so avalanches never merge across epochs.
    Returns sizes, durations (in bins), branching ratios (events in bin 2 / bin 1).
    """
    sizes, durs, ratios = [], [], []
    for counts in counts_list:
        active = counts > 0
        n = len(counts)
        i = 0
        while i < n:
            if active[i]:
                j = i
                while j < n and active[j]:
                    j += 1
                seg = counts[i:j]
                sizes.append(int(seg.sum()))
                durs.append(j - i)
                # Beggs & Plenz / Shriki: every avalanche contributes; a single-bin
                # avalanche has 0 events in its (non-existent) second bin.
                ratios.append(seg[1] / seg[0] if j - i >= 2 else 0.0)
                i = j
            else:
                i += 1
    return np.array(sizes), np.array(durs), np.array(ratios)


def powerlaw_exponent(x, xmin_candidates, min_n=30, alpha_grid=None):
    """
    Truncated discrete power-law MLE, P(x) ~ x^-a on [xmin, xmax] with xmax = max(x).
    xmin is selected among candidates by minimum Kolmogorov-Smirnov distance
    (Clauset et al. 2009). Returns (exponent, xmin) or (nan, nan).
    """
    if alpha_grid is None:
        alpha_grid = np.arange(0.8, 4.0001, 0.01)
    x = np.asarray(x, dtype=np.int64)
    if len(x) < min_n:
        return np.nan, np.nan
    xmax = int(x.max())
    best = (np.inf, np.nan, np.nan)
    for xmin in xmin_candidates:
        if xmin >= xmax:
            continue
        xs = x[x >= xmin]
        if len(xs) < min_n:
            continue
        support = np.arange(xmin, xmax + 1, dtype=np.float64)
        lnx = np.log(support)
        counts = np.bincount(xs - xmin, minlength=len(support)).astype(np.float64)
        sum_ln = (counts * lnx).sum()
        logZ = np.log(np.exp(-np.outer(alpha_grid, lnx)).sum(axis=1))
        ll = -alpha_grid * sum_ln - len(xs) * logZ
        k = int(np.argmax(ll))
        a = alpha_grid[k]
        model_pmf = support ** (-a)
        model_cdf = np.cumsum(model_pmf) / model_pmf.sum()
        emp_cdf = np.cumsum(counts) / counts.sum()
        ks = np.max(np.abs(model_cdf - emp_cdf))
        if ks < best[0]:
            best = (ks, a, xmin)
    # An exponent sitting on the edge of the search range means the fit failed
    # (typically saturated / merged avalanches), so report it as missing.
    if np.isfinite(best[1]) and (best[1] <= alpha_grid[0] + 0.02 or best[1] >= alpha_grid[-1] - 0.02):
        return np.nan, np.nan
    return best[1], best[2]


def avalanche_markers(epochs, dt=DEFAULT_DT, thr=DEFAULT_THR, with_exponents=True):
    """
    Avalanche statistics for one block of epochs (n_epochs, n_channels, n_times).
    Channels are z-scored using mean/SD over the whole block (run x state), events are
    +-thr SD excursion peaks, and avalanches are built within each epoch.
    """
    n_ep, n_ch, n_t = epochs.shape
    mu = epochs.mean(axis=(0, 2), keepdims=True)
    sd = epochs.std(axis=(0, 2), keepdims=True)
    z = (epochs - mu) / sd
    counts_list = []
    n_events = 0
    n_bins = 0
    for e in range(n_ep):
        ev = _peak_events(np.ascontiguousarray(z[e]), thr)
        c = _bin_counts(ev, dt)
        counts_list.append(c)
        n_events += int(c.sum())
        n_bins += len(c)
    sizes, durs, ratios = avalanches_from_counts(counts_list)
    out = {
        'event_rate': n_events / n_bins,          # mean events per bin (saturation check)
        'frac_active_bins': float(np.mean(np.concatenate(counts_list) > 0)),
        'n_avalanches': len(sizes),
        'sigma': float(ratios.mean()) if len(ratios) >= 10 else np.nan,
    }
    if with_exponents:
        a, _ = powerlaw_exponent(sizes, (1, 2, 3, 4, 5, 6, 8, 10))
        t, _ = powerlaw_exponent(durs, (1, 2, 3))
        out['alpha'] = -a if np.isfinite(a) else np.nan   # reported as negative exponent
        out['tau'] = -t if np.isfinite(t) else np.nan
    return out


def multiscale_markers(epochs, thr=DEFAULT_THR, dts=MULTISCALE_DTS):
    """Slope (A) and intercept (B) of sigma and alpha as a function of time-bin width."""
    sig, alp, ok = [], [], []
    for dt in dts:
        m = avalanche_markers(epochs, dt=dt, thr=thr)
        sig.append(m['sigma'])
        alp.append(m['alpha'])
    sig, alp, x = np.array(sig), np.array(alp), np.array(dts, dtype=float)
    out = {}
    for name, y in (('Sigma', sig), ('Alpha', alp)):
        good = np.isfinite(y)
        if good.sum() >= 3:
            a, b = np.polyfit(x[good], y[good], 1)
        else:
            a, b = np.nan, np.nan
        out[f'MSCr_{name}_A'] = a
        out[f'MSCr_{name}_B'] = b
    return out


# --------------------------------------------------------------------------- #
# Spectral markers
# --------------------------------------------------------------------------- #
def multitaper_psd(epochs, sfreq=SFREQ, bandwidth=2.0):
    """PSD per epoch/channel over 1-40 Hz (2 Hz smoothing, as in the paper).

    Units: the preprocessed checkpoints store micro-volt-scale numbers labelled as volts
    (see src/utils.dict_to_mne_array), so power is in (stored unit)^2/Hz, i.e. ~uV^2/Hz.
    No rescaling is applied; all downstream analyses use z-scored within-subject slopes."""
    psd, freqs = psd_array_multitaper(epochs, sfreq=sfreq, fmin=FMIN, fmax=FMAX,
                                      bandwidth=bandwidth, adaptive=False,
                                      normalization='full', verbose=False)
    return psd, freqs


def _loglog_slope(psd, freqs):
    """Least-squares slope of log10(PSD) vs log10(f), vectorised over leading axes."""
    lf = np.log10(freqs)
    y = np.log10(psd)
    lf_c = lf - lf.mean()
    return (y * lf_c).sum(axis=-1) / (lf_c ** 2).sum()


def spectral_markers(epochs, fooof_n_jobs=1):
    """
    Per-channel spectral markers for one block of epochs. Returns dict of (n_channels,)
    arrays plus 'ple_cv' / 'lzc_cv' (per-channel CV across epochs).
    """
    from fooof import FOOOFGroup
    psd_ep, freqs = multitaper_psd(epochs)                  # (E, C, F)
    psd = psd_ep.mean(axis=0)                               # epoch-averaged PSD (C, F)

    # Power-law exponent: |slope| of the log-log regression
    ple_mean = np.abs(_loglog_slope(psd, freqs))
    ple_ep = np.abs(_loglog_slope(psd_ep, freqs))           # (E, C)
    ple_cv = ple_ep.std(axis=0) / ple_ep.mean(axis=0)

    # Delta power (1-4 Hz), trapezoidal integration of the linear PSD
    dmask = (freqs >= 1) & (freqs <= 4)
    abs_delta = np.trapezoid(psd[:, dmask], freqs[dmask], axis=-1)
    total = np.trapezoid(psd, freqs, axis=-1)

    # FOOOF aperiodic component (fixed mode, peak width 4-8 Hz as in the paper)
    fg = FOOOFGroup(peak_width_limits=(4, 8), aperiodic_mode='fixed', verbose=False)
    fg.fit(freqs, psd, [FMIN, FMAX], n_jobs=fooof_n_jobs)
    ap = fg.get_params('aperiodic_params')                  # (C, 2): offset, exponent

    # Lempel-Ziv complexity
    lz = lzc(epochs)                                        # (E, C)

    return {
        'PLE_mean': ple_mean, 'PLE_CV': ple_cv,
        'spSlopeExp_mean': ap[:, 1], 'spSlopeOffs_mean': ap[:, 0],
        'AbsDeltaPwr': abs_delta, 'RelDeltaPwr': abs_delta / total,
        'LZC_mean': lz.mean(axis=0), 'LZC_CV': lz.std(axis=0) / lz.mean(axis=0),
    }
