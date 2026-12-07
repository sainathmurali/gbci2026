# Riemannian neurofeedback metrics for the slingshot game

**Purpose:** Calculate EEG-based feedback for pull strength, horizontal pull direction and wobble, and fire only when all three controls reach their thresholds.  
**Updated:** 22 October 2026

This document describes metric calculation and game integration. The existing [metric engine](../src/trialwise_feedback.py) supplies five values. The game selects three of them according to the current target. The within-attempt preview and game controller below are proposed integration code; they have not been connected to the live EEG acquisition or the existing slingshot application in this workspace.

**Reading guide:** [Toolboxes and preprocessing](#31-toolboxes-and-preprocessing-before-the-metric-engine) · [OAS calculation](#34-oas-implementation-details-and-input-checks) · [Riemannian geometry](#41-riemannian-distance-and-numerical-class-mean) · [State updates](#5-updating-the-metric-state) · [Game controller](#9-game-controller-example) · [Complete metric code](#appendix-a-complete-metric-calculation-code) · [Current preprocessing source](#appendix-b-current-project-preprocessing-source)

## 1. The game mapping

The player sees a target on the left or right and performs the corresponding imagery task. EEG feedback controls three properties:

| Game property | Left target | Right target | What improvement does |
|---|---|---|---|
| **Pull strength** | Left–right distinctiveness | Left–right distinctiveness | Pulls the string farther back toward the required shot power |
| **Horizontal pull direction** | Left–rest distinctiveness | Right–rest distinctiveness | Pulls the pouch farther **right** for a leftward shot, or farther **left** for a rightward shot |
| **Wobble** | Left stability | Right stability | Reduces wobble as the target-class imagery becomes more consistent |

Keep three meters on screen:

1. **Power** — driven by left–right distinctiveness.
2. **Aim readiness** — driven by the current target's rest distinctiveness.
3. **Steadiness** — driven by the current target's stability; a higher meter means less wobble.

Each meter has its own threshold. The three conditions use a logical **AND**. High power does not compensate for poor aim or excessive wobble.

```text
Left target:
    power      <- left–right distinctiveness
    pull right <- left–rest distinctiveness
    less wobble<- left stability

Right target:
    power      <- left–right distinctiveness
    pull left  <- right–rest distinctiveness
    less wobble<- right stability

Fire once when power AND aim readiness AND steadiness are ready.
```

The target supplies the required side. Rest distinctiveness is a nonnegative separation score: it sets the **amount** of horizontal pull, not whether the player intended left or right. Assigning an imagery covariance to a class uses the instructed target label; it is not a separate classifier verifying which imagery the player actually performed.

## 2. Five calculated metrics, three active game controls

Maintain three EEG covariance distributions:

- `left`: EEG during instructed left imagery;
- `right`: EEG during instructed right imagery;
- `rest`: pre-cue EEG pooled across both types of attempt.

After each accepted imagery observation, calculate all five outputs:

```python
metrics = {
    'left-right': ...,       # power for either target
    'left-rest': ...,        # horizontal-pull magnitude for a left target
    'right-rest': ...,       # horizontal-pull magnitude for a right target
    'stability_left': ...,   # steadiness for a left target
    'stability_right': ...,  # steadiness for a right target
}
```

For target class $c\in\{L,R\}$, the active control triplet is

$$
\text{power}=D_{LR},\qquad
\text{aim}=D_{c0},\qquad
\text{steadiness}=S_c,
$$

where 0 denotes the shared rest distribution. Do not average the left and right rest distinctiveness or the left and right stability when controlling one target.

Left–right distinctiveness depends on both classes. On a left attempt, the right state is held at its latest estimate; on a right attempt, the left state is held. The game should therefore include both target sides during calibration and training.

## 3. EEG input to one metric update

### 3.1 Toolboxes and preprocessing before the metric engine

The engine accepts covariance matrices, not raw EEG. These are the actual packages in the project environment; versions are an installed-environment snapshot, not a recommendation to silently upgrade an existing calibration.

| Toolbox | Installed version | Code/API used | Role |
|---|---|---|---|
| MNE-Python (`mne`) | 1.9.0 | `RawArray`, `Raw.filter`, `notch_filter`, montage, `Epochs`, `ICA`, interpolation and referencing | EEG representation, filtering, epoching, spatial cleanup and ICA |
| PyPREP (`pyprep`) | 0.4.3 | `NoisyChannels` | Noisy-channel detection, including RANSAC |
| ASRpy (`asrpy`) | 0.0.3 | `ASR.fit`, `ASR.transform` | Artifact Subspace Reconstruction |
| MNE-ICALabel (`mne_icalabel`) | 0.7.0 | `label_components(..., method='iclabel')` | Label fitted ICA components |
| SciPy (`scipy`) | 1.15.2 | `signal.detrend`; proposed live example uses `butter`, `iirnotch`, `tf2sos`, `sosfilt` | Detrending and stateful causal filtering |
| NumPy (`numpy`) | 2.1.3 | Arrays, centering, matrix validation | Numerical data handling |
| PyRiemann (`pyriemann`) | 0.8 | `Covariances('oas')`, `mean_riemann`, `distance`, `distance_riemann`, `geodesic_riemann` | Covariances and Riemannian metric calculation |
| scikit-learn (`sklearn`) | 1.6.1 | OAS implementation called through PyRiemann | Shrinkage covariance estimator |

The project preprocessing source is [src/preprocessing.py](../src/preprocessing.py). Band and covariance helpers are in [src/features.py](../src/features.py), and the existing epoch-construction path is [src/pipelines/trialwise_rest.py](../src/pipelines/trialwise_rest.py). Appendix B preserves the complete current preprocessing source, including its limitations.

#### 3.1.1 Exact order in the existing offline source

| Order | Operation | Setting and meaning |
|---:|---|---|
| 1 | Convert EEG to an MNE Raw object | Matrix is channels × samples; sampling rate comes from the recording. MNE expects volts. |
| 2 | Remove extra channels | The function attempts to drop `CH65`–`CH68`, retaining the 64 scalp channels. |
| 3 | Remove DC offset | Subtract each continuous channel's temporal mean. |
| 4 | Linear detrend | `scipy.signal.detrend(..., axis=-1, type='linear')`. |
| 5 | Notch filter | 60 Hz, using MNE defaults. This is the original recording setting, not an instruction to assume every amplifier/site uses 60 Hz mains. |
| 6 | Broad band-pass | 0.1–50 Hz with the existing MNE FIR defaults; the original source does not explicitly set a causal phase. |
| 7 | Channel naming and montage | Explicit CH-number → scalp-name mapping, followed by `standard_1020` montage. |
| 8 | Find noisy channels | `NoisyChannels(raw, random_state=1337)` then `find_all_bads(channel_wise=True, max_chunk_size=1)`. |
| 9 | ASR | Fit and transform the continuous recording with `blocksize=int(sfreq*2)`; at 512 Hz this is 1,024 samples. |
| 10 | Fit ICA | Infomax; requested `n_components=min(64, n_channels)`, `max_iter=500`, random state 42. No explicit extended-Infomax fit parameter is set. |
| 11 | Label ICA components | MNE-ICALabel `iclabel`; intended removal of eye/muscle components with predicted-label probability at least 0.9. |
| 12 | Apply ICA exclusions | Reconstruct the signal with selected ICA components excluded. The current label-selection issue is explained below. |
| 13 | Interpolate bad channels | `raw.interpolate_bads()` uses the channels actually listed in `raw.info['bads']`. |
| 14 | Average reference | `raw.set_eeg_reference('average')`. |
| 15 | Feedback-band filter | For a narrow band, filter a copy of the preprocessed stream with `fir_design='firwin'`; broadband skips this second filter. |
| 16 | Extract paired windows | Imagery and pre-cue rest from the same attempted task. |
| 17 | Estimate OAS covariances | One SPD matrix for imagery, one for its pre-cue rest. |

The existing raw-data loader contains a magnitude-based conversion heuristic, `if data.max() < 1: data *= 1e-6`. That condition is not a reliable unit declaration. For a new acquisition or MAT conversion, explicitly specify whether the samples are volts or microvolts. A constant rescaling shared by all covariance matrices does not change affine-invariant distance, but correct units still matter to preprocessing and artifact detection.

#### 3.1.2 What RANSAC, ASR and ICA each do

**PyPREP/RANSAC identifies channels.** `find_all_bads` calls detectors for deviation, high-frequency noise, correlation and SNR, and RANSAC; NaN/flat-channel detection is initialized by the object. The RANSAC prediction compares channel behavior with predictions from other channels. In this project it is a detector: marking a channel and interpolating it later are separate operations. Calling RANSAC alone is not proof that channels were repaired.

**ASR repairs transient artifact subspaces.** It learns reference covariance/threshold information from calibration data and uses that reference to reconstruct components with excessive artifact activity. The installed implementation used here is **Euclidean ASR**, not Riemannian ASR. The later feedback geometry is Riemannian; these are separate choices.

The actual ASRpy 0.0.3 constructor defaults used when not overridden are:

```text
cutoff=20
win_len=0.5 seconds
win_overlap=0.66
max_dropout_fraction=0.1
min_clean_fraction=0.25
max_bad_chans=0.1
method='euclid'
```

The project overrides `blocksize` to `int(2*sfreq)`. That is a robust covariance-estimation block size in samples, **not a promise that live EEG is processed in two-second chunks**. The high-level `transform` defaults include `lookahead=0.25` seconds, `stepsize=32`, `maxdims=0.66` and `mem_splits=3`. These values were checked against the installed function signatures; in particular, the constructor's `max_bad_chans=0.1` differs from an older value mentioned in its docstring.

**ICA identifies spatial components.** Infomax fits a decomposition of the available multichannel EEG. ICLabel predicts component labels; the intended project exclusion policy targets only eye and muscle components at probability ≥0.9, not every label other than brain. ICA exclusion, channel interpolation and average referencing are distinct steps.

#### 3.1.3 Two current implementation mismatches

These issues are in the legacy source; documenting them does not imply that the existing preprocessing checkpoints were regenerated.

1. `find_all_bads(...)` returns `None` in installed PyPREP. Detected names must be retrieved by calling `nd.get_bads()` after detection. The current function assigns the method's return value to `bad_channels`, so newly detected channels may never be added to MNE's bad-channel list.
2. Installed ICLabel returns `muscle artifact` and `eye blink`, while the source checks for `muscle` and `eye`. The mismatch can leave the exclusion list empty. The source also catches ICA exceptions and continues, so successful function completion does not establish successful artifact removal.

The next example retrieves the channel list and matches the actual labels. It is a **proposed corrected calibration/offline example**, not the unchanged historical function. It also lets MNE choose a suitable retained PCA dimensionality with `n_components=None`, rather than forcing 64 ICA components after bad-channel removal/rank changes. No analyzed checkpoint or production source is changed by including this example.

#### 3.1.4 Example: preprocessing a calibration recording

This example performs the complete broad-band preprocessing sequence on one recording and returns the fitted objects and a record of what was excluded. It uses the project's channel-number mapping; for a different cap, supply that cap's correct channel names and positions instead of reusing the mapping.

```python
from pathlib import Path
import sys
import numpy as np
import mne
from scipy.signal import detrend
from pyprep import NoisyChannels
from asrpy import ASR
from mne.preprocessing import ICA
from mne_icalabel import label_components

sys.path.insert(0, str(Path('Project_Revamp').resolve()))
from src.preprocessing import channelRenaming


def preprocess_calibration(eeg, sfreq, input_unit):
    """Offline/calibration example; NOT a live per-window processing loop."""
    samples = np.asarray(eeg, dtype=float)
    if samples.ndim != 2 or samples.shape[0] not in (64, 68):
        raise ValueError('Expected [64 or 68 channels, samples]')
    if not np.isfinite(samples).all() or samples.shape[1] == 0:
        raise ValueError('Calibration input must be finite and nonempty')
    if not np.isfinite(sfreq) or sfreq <= 120:
        raise ValueError('This 60-Hz-notch example requires sfreq > 120 Hz')
    scales = {'V': 1.0, 'uV': 1e-6}
    if input_unit not in scales:
        raise ValueError('Declare input_unit as V or uV')

    names = [f'CH{i+1}' for i in range(samples.shape[0])]
    info = mne.create_info(names, sfreq=sfreq, ch_types='eeg')
    raw = mne.io.RawArray(samples * scales[input_unit], info, verbose=False)
    extras = [name for name in ('CH65', 'CH66', 'CH67', 'CH68')
              if name in raw.ch_names]
    if extras:
        raw.drop_channels(extras)

    raw.apply_function(lambda x: x - x.mean(), picks='eeg')
    raw.apply_function(lambda x: detrend(x, type='linear'), picks='eeg')
    raw.notch_filter(60, picks='eeg', verbose=False)
    raw.filter(0.1, 50, picks='eeg', verbose=False)
    raw = channelRenaming(raw)
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'))

    detector = NoisyChannels(raw, random_state=1337)
    detector.find_all_bads(channel_wise=True, max_chunk_size=1)
    bad_names = sorted(set(raw.info['bads']).union(detector.get_bads()))
    raw.info['bads'] = bad_names
    good_names = [name for name in raw.ch_names if name not in bad_names]
    if len(good_names) < 2:
        raise ValueError('Too few usable channels to continue')

    # Use exactly the same named channel subset for ASR fitting and application.
    asr = ASR(sfreq=sfreq, cutoff=20,
              blocksize=int(sfreq * 2), method='euclid')
    asr.fit(raw, picks=good_names)
    raw = asr.transform(raw, picks=good_names)

    # This rank-adaptive choice is an explicit change from the legacy request.
    ica = ICA(n_components=None, method='infomax',
              max_iter=500, random_state=42)
    ica.fit(raw, picks=good_names)
    labels = label_components(raw, ica, method='iclabel')
    artifact_labels = {'muscle artifact', 'eye blink'}
    excluded = [i for i, (probability, label) in enumerate(
        zip(labels['y_pred_proba'], labels['labels']))
        if probability >= 0.9 and label in artifact_labels]
    ica.exclude = excluded
    raw = ica.apply(raw)

    if bad_names:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference('average', verbose=False)
    if not np.isfinite(raw.get_data()).all():
        raise ValueError('Preprocessing produced non-finite data')

    record = dict(
        input_unit=input_unit, sfreq=float(sfreq),
        channel_order=list(raw.ch_names), bad_channels=bad_names,
        asr_channel_order=good_names, excluded_ica_components=excluded,
        ica_labels=list(labels['labels']),
        ica_probabilities=np.asarray(labels['y_pred_proba']).tolist(),
    )
    return raw, asr, ica, record
```

This code is an example for review, not evidence that an entirely new cleaned EEG recording has been validated. It deliberately raises preprocessing errors instead of silently continuing after failed ICA. Use representative, sufficiently long calibration data for the artifact models; five imagery observations per class are the metric engine's minimum, not a general adequacy criterion for ASR or ICA calibration.

#### 3.1.5 Feedback-band filtering after broad preprocessing

The project's fixed bands are:

```python
BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
    'broadband': (0.1, 50),
}
```

In the existing offline helper, broadband inherits the preprocessed 0.1–50 Hz signal without another filter. Narrow bands use `raw.copy().filter(low, high, fir_design='firwin')`. Choose one feedback band for a gameplay block and apply it identically to rest and imagery. Changing it requires new metric calibration and meter profiles.

#### 3.1.6 Adapting these steps for live EEG

| Calibration/offline operation | Live requirement |
|---|---|
| Whole-record mean subtraction and linear detrend | Do not recompute future-dependent means/trends or subtract a new mean from every incoming chunk. Use the selected stateful streaming baseline/filter strategy consistently during live calibration and play. |
| MNE offline FIR filtering | Replace with a tested causal filter or explicitly account for filter delay; preserve filter state between chunks. |
| PyPREP/RANSAC assessment | Establish the cap/channel policy during calibration and reassess signal quality as needed; detection alone does not repair channels. |
| `ASR.fit` | Fit the reference model on available suitable calibration data, not anew for each three-second imagery window. |
| `ASR.transform` | The installed high-level wrapper uses lookahead and does not automatically maintain a complete continuous stream state across independent calls. Review low-level state transfer and latency before live use; repeatedly wrapping unrelated chunks in Raw objects is not a complete streaming-ASR implementation. |
| `ICA.fit` and ICLabel | Fit and select the exclusion policy during calibration. Apply the fixed spatial operation consistently during play, rather than refitting a decomposition on each trial. |
| Channel interpolation | Maintain a consistent retained/reconstructed channel order and the corresponding spatial operation. A new bad-channel configuration can require new calibration. |
| Average reference and feedback band | Apply in the same defined order and channel space as during live calibration. |

ASR's `blocksize=1024` is different from its artifact window length, incoming packet size, and any permitted game latency. Its default 0.25 s lookahead contributes delay. Changes to filtering and artifact processing change the EEG input distribution, so an offline-fitted preprocessing model must not simply be assumed interchangeable with a new causal pipeline.

The following is a **filter-only** streaming example. It does not implement RANSAC, streaming ASR, frozen ICA application, interpolation or quality gating. Insert those reviewed spatial/artifact operations at the appropriate point before the final feedback-band filter.

```python
import numpy as np
from scipy.signal import butter, iirnotch, tf2sos, sosfilt


class StatefulSOS:
    def __init__(self, sos, n_channels):
        self.sos = np.asarray(sos, dtype=float)
        self.n_channels = n_channels
        self.zi = np.zeros((len(self.sos), n_channels, 2), dtype=float)

    def process(self, chunk):
        x = np.asarray(chunk, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError('Chunk must preserve channel count and order')
        if not np.isfinite(x).all():
            raise ValueError('Reject non-finite input; do not poison filter state')
        if x.shape[1] == 0:
            return x.copy()
        y, self.zi = sosfilt(self.sos, x, axis=-1, zi=self.zi)
        return y


fs = 512.0
notch_b, notch_a = iirnotch(60.0, Q=30.0, fs=fs)
notch = StatefulSOS(tf2sos(notch_b, notch_a), n_channels=64)
broad = StatefulSOS(butter(4, [0.1, 50.0], btype='bandpass',
                          fs=fs, output='sos'), n_channels=64)
# Alpha is an example selection, not a claim that it is optimal for every player.
feedback_band = StatefulSOS(butter(4, [8.0, 13.0], btype='bandpass',
                                  fs=fs, output='sos'), n_channels=64)

# For every incoming [64, samples] packet in volts:
# broad_chunk = broad.process(notch.process(chunk))
# cleaned_chunk = reviewed_artifact_and_spatial_pipeline(broad_chunk)
# metric_chunk = feedback_band.process(cleaned_chunk)
# Append metric_chunk to the timestamped window buffer.
```

The IIR order 4 and notch Q=30 in this example are explicit proposed streaming settings, not the settings of the existing MNE FIR routine. The example starts with zero filter state; keep shots disabled during a suitable warm-up and do not reset state at every trial. On a genuine stream interruption, restore a valid state or reinitialize and warm up before treating packets as valid. The actual live pipeline and its timing still need to be integrated and checked.

### 3.2 Rest and imagery windows

For continuity with the current metric implementation, the starting window choices are:

| Window | Timing | Use |
|---|---|---|
| Pre-cue rest | 1.5 s immediately before imagery begins | One rest covariance paired with this attempt |
| Imagery | 3.0 s of imagery EEG | One completed or provisional imagery covariance |

Freeze the pre-cue covariance for the duration of the attempt. Do not replace it with EEG collected while the player is already imagining movement.

For a clean live boundary, define rest as $[t_{cue}-1.5,t_{cue})$ and imagery samples at or after $t_{cue}$. This avoids sharing the cue sample. The inherited offline epoch code included zero in both windows, so this live boundary convention is an explicit integration choice and should be included in game calibration.

Different window lengths affect covariance estimation. If equal-length rest/imagery windows are adopted later, recalibrate all five metric ranges and thresholds for that choice.

### 3.3 OAS covariance

Let a window contain $p$ channels and $T$ samples. Center each channel in that window and estimate an Oracle Approximating Shrinkage covariance:

$$
S=\frac1T\widetilde X\widetilde X^\top,\qquad
C=(1-\rho)S+\rho\frac{\operatorname{tr}(S)}pI.
$$

The OAS implementation estimates $\rho$. In code:

```python
import numpy as np
from pyriemann.estimation import Covariances

# eeg_window: [channels, samples], already preprocessed and quality accepted.
cov = Covariances(estimator='oas').transform(
    np.asarray(eeg_window, dtype=float)[None, :, :]
)[0]
```

Use the same covariance estimator for rest and imagery. Covariances must be finite and positive definite. A rejected, incomplete or artifact-contaminated window is not a valid feedback observation.

### 3.4 OAS implementation details and input checks

For $p>1$, scikit-learn 1.6.1 computes, from the centered covariance $S$:

$$
a=\frac1{p^2}\sum_{u,v}S_{uv}^2,\qquad
\mu=\frac{\operatorname{tr}(S)}p,
$$

$$
\rho=\begin{cases}
1,&(T+1)(a-\mu^2/p)=0,\\
\min\left(\frac{a+\mu^2}{(T+1)(a-\mu^2/p)},1\right),&\text{otherwise}.
\end{cases}
$$

This is the installed implementation's OAS form; do not replace its coefficient with an arbitrary fixed shrinkage. Its single-channel special case is not relevant to the 64-channel game. PyRiemann accepts `[epochs, channels, samples]`; scikit-learn's internal estimator works with samples as rows. Using the PyRiemann wrapper avoids transposing the EEG into a wrong covariance space.

A defensive window-to-covariance helper is:

```python
import numpy as np
from pyriemann.estimation import Covariances


def window_covariance(clean_window, expected_channels=64):
    x = np.asarray(clean_window, dtype=np.float64)
    if (x.ndim != 2 or x.shape[0] != expected_channels or
            x.shape[1] < 2 or not np.isfinite(x).all()):
        raise ValueError('Require finite [channels, >=2 samples] EEG')
    c = Covariances(estimator='oas').transform(x[None, :, :])[0]
    if not np.isfinite(c).all() or not np.allclose(c, c.T):
        raise ValueError('Invalid covariance')
    np.linalg.cholesky(c)
    return c
```

No trace normalization, unit-diagonal normalization, tangent-space projection, CSP, classifier output or log-Euclidean replacement is applied by the current metric engine. Centered covariance uses a $1/T$ convention in this estimator, not an externally substituted $1/(T-1)$ covariance.

Common-average reference can reduce rank; OAS generally supplies the regularization needed for SPD processing. An all-zero or otherwise degenerate window is not made meaningful merely by selecting OAS. Reject it when covariance/quality checks fail, and disable game firing.

The offline epoch path used a baseline-corrected imagery epoch (−1.99 to 5 s, baseline −0.5 to −0.01 s, then cropped to 0–3 s), and a separate rest epoch −1.5 to 0 s without baseline correction. That source is linked above. The live buffering rule in Section 3.2 deliberately avoids sharing the cue sample; neither whole-trial baseline subtraction nor recalculating an offline epoch object is required for every live preview. Centering occurs inside the covariance estimator.

## 4. Metric definitions

### 4.1 Riemannian distance and numerical class mean

Each $p\times p$ covariance is a point on the manifold of symmetric positive definite matrices. The metric engine uses **affine-invariant Riemannian geometry** throughout.

For SPD matrices $A,B$:

$$
d_R(A,B)=\left\|\log(A^{-1/2}BA^{-1/2})\right\|_F
=\sqrt{\sum_{j=1}^{p}(\log\lambda_j)^2},
$$

where $\lambda_j$ are eigenvalues of $A^{-1/2}BA^{-1/2}$. The installed `distance_riemann` implementation obtains generalized eigenvalues of the matrix pair and returns the square root of the sum of squared natural logarithms (`squared=False` by default). Reversing the pair reciprocates the eigenvalues and gives the same distance.

For covariances $C_1,\ldots,C_N$, the class mean is

$$
G=\arg\min_{M\succ0}\frac1N\sum_{j=1}^N d_R^2(M,C_j).
$$

This is computed with `mean_riemann(covs)`, not an elementwise mean of the final covariances. In PyRiemann 0.8 the call used here has:

```text
sample_weight=None -> uniform weights within the supplied observations
init=None          -> arithmetic mean as the initial optimization point
maxiter=50
tol=1e-8
```

At an iteration, the solver forms a tangent update

$$
J=\frac1N\sum_j\log(M^{-1/2}C_jM^{-1/2}),\qquad
M_{new}=M^{1/2}\exp(\nu J)M^{1/2}.
$$

The step starts at $\nu=1$ and is adapted by the installed algorithm (multiplication by 0.95 or 0.5). It stops when the Frobenius norm criterion or step-size criterion reaches the tolerance. Reaching the iteration limit produces a warning and still returns an estimate. The metric engine does not automatically turn that warning into a rejected packet; the live quality/timing wrapper must define its handling rather than assume every finite return is a fully converged solution.

Uniform weights in each call are separate from the explicit previous-block geodesic weight $\alpha_1=0.9$ and dispersion weight $\alpha_2=0.9$. None of those are labels or classifier probabilities.

The actual primitive calls are:

```python
import numpy as np
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance, distance_riemann
from pyriemann.utils.geodesic import geodesic_riemann


def geometric_primitives(covs_a, covs_b):
    a = np.asarray(covs_a, dtype=float)
    b = np.asarray(covs_b, dtype=float)
    mean_a = mean_riemann(a)
    mean_b = mean_riemann(b)
    phi_a = float(np.mean(distance(a, mean_a, metric='riemann')))
    phi_b = float(np.mean(distance(b, mean_b, metric='riemann')))
    separation = float(distance_riemann(mean_a, mean_b))
    # This illustrates geometry for the supplied sets, not the full streaming state.
    return mean_a, mean_b, phi_a, phi_b, separation
```

`distance_riemann(A, B)` is used for two equal-dimensional matrices. The generic `distance(covs, mean, metric='riemann')` wrapper is used to compare a stack of covariances with one mean in the installed version.

The mean minimizes **squared** distances, but dispersion below is the mean of **unsquared** distances. Replacing dispersion with variance, squared distance, standard deviation of entries, or distance to the wrong mean would change all five metrics.

Let $M_L,M_R,M_0$ be the current weighted class centers and $\Phi_L,\Phi_R,\Phi_0$ their current modified dispersions. Their precise state updates are in Section 5.

### 4.2 Power: left–right distinctiveness

$$
D_{LR}=\frac{d_R(M_L,M_R)}{\Phi_L+\Phi_R}.
$$

Higher values increase pull strength. The score grows when class centers separate or when their dispersions shrink. It represents class separation relative to variability, not a direct measure of muscle force or instantaneous imagery intensity.

### 4.3 Horizontal pull: target-class rest distinctiveness

$$
D_{L0}=\frac{d_R(M_L,M_0)}{\Phi_L+\Phi_0},\qquad
D_{R0}=\frac{d_R(M_R,M_0)}{\Phi_R+\Phi_0}.
$$

Use $D_{L0}$ for a left target and $D_{R0}$ for a right target. The selected value controls how far the pouch moves toward the target's required opposite-side pull.

Both compare against the same evolving rest class. A higher value can arise from greater center separation or reduced imagery/rest variability; it is not intrinsically a signed left/right signal.

### 4.4 Wobble: target-class stability

$$
S_L=\frac1{1+\Phi_L},\qquad S_R=\frac1{1+\Phi_R}.
$$

Use $S_L$ for a left target and $S_R$ for a right target. Higher stability means lower class dispersion and should reduce wobble. This is consistency over recent class observations, not a sample-by-sample EEG steadiness measurement.

The three distinctiveness scores have no fixed upper bound. Stability is in $(0,1]$ when dispersion is finite and nonnegative. Missing estimates or a distinctiveness denominator at or below $10^{-12}$ produce `NaN` and must disable firing.

### 4.5 Keep one scale throughout the game

The engine returns the equations above, using Ivanov's denominator $\Phi_A+\Phi_B$. The old offline project's distinctiveness convention is exactly twice this value for identical centers and dispersions. Stability is unchanged.

Use the engine's native scale for both calibration and play. Do not load thresholds from a doubled-scale source without converting them. The game code below does not multiply distinctiveness by two.

## 5. Updating the metric state

### 5.1 State and starting parameters

The existing [TrialwiseFeedback implementation](../src/trialwise_feedback.py) maintains the following:

| State/parameter | Starting setting |
|---|---|
| Left recent queue | Five left imagery covariances |
| Right recent queue | Five right imagery covariances |
| Rest recent queue | Ten paired pre-cue covariances |
| Local dispersion subset size $N_t$ | Five observations per class |
| Mean weight $\alpha_1$ | 0.9 |
| Dispersion weight $\alpha_2$ | 0.9 |
| Block anchor | Previous completed block, fixed during the current block |

The rest queue is longer because one rest observation arrives on every attempt, while each imagery class receives only its own attempts. This approximately matches their time spans under balanced left/right practice.

### 5.2 Weighted class center

At the end of a block, store the ordinary Riemannian mean of all its observations for each class, $G_{prev,c}$. During the next block, let $\gamma_c$ be the mean of the current recent queue. Update the active class center using

$$
M_c=G_{prev,c}^{1/2}
\left(G_{prev,c}^{-1/2}\gamma_cG_{prev,c}^{-1/2}\right)^{\alpha_1}
G_{prev,c}^{1/2}.
$$

Code:

```python
from pyriemann.utils.geodesic import geodesic_riemann
M_c = geodesic_riemann(previous_block_mean, recent_queue_mean, 0.9)
```

The previous-block mean stays fixed throughout the block. This is not recursive smoothing against the preceding preview or trial.

### 5.3 Local modified dispersion

For each class, consider only its observations committed within the current block. Split them chronologically into groups of five. If a remainder exists, use the most recent five observations as an overlapping final group.

| Observations available for a class | Subsets |
|---:|---|
| 1–4 | Dispersion is not yet available from the current block |
| 5 | 1–5 |
| 6 | 1–5 and 2–6 |
| 10 | 1–5 and 6–10 |
| 11 | 1–5, 6–10 and 7–11 |

For each subset, compute its own Riemannian mean and the mean distance of its five members from that mean. Average those subset dispersions:

$$
\phi_c^*=\frac1{N_s}\sum_{s=1}^{N_s}
\frac15\sum_{j\in T_s}d_R(C_j,\operatorname{Mean}_R(T_s)).
$$

The subset size is five for rest as well; it is separate from the ten-observation rest queue.

Blend with the previous completed block's modified dispersion:

$$
\Phi_c=(1-\alpha_2)\phi_{prev,c}^*+\alpha_2\phi_c^*.
$$

Until five observations of that class have arrived in the new block, hold its previous-block dispersion. Do not use a singleton dispersion of zero. The class center can already update while its dispersion is held. For the slingshot this means the target-class stability, and therefore wobble, stays at its anchor during the first four committed observations of that class in a new block. A fifth provisional observation can make current-block dispersion available. Live previewing does not remove this startup rule; do not promise instantaneous wobble changes on those early attempts.

### 5.4 One accepted attempt

On a left attempt:

1. Update rest from the attempt's frozen pre-cue covariance.
2. Update left from the imagery covariance.
3. Hold the latest right-class state.
4. Calculate all five outputs.
5. Select `left-right`, `left-rest` and `stability_left` for the game.

Exchange left/right for a right attempt. Both rest-distinctiveness outputs may change when rest updates, but the game uses only the current target's one.

At a block boundary, call `end_block()` after all observations have been committed. This derives new full-block means and modified dispersions. Call `start_block()` before the next block. A block with no successful shots is still a block containing imagery attempts; successful shots are not the condition for retaining valid EEG.

### 5.5 Exact state lifecycle and edge cases

There are three separate collections for each class:

1. **Recent queue**: at most five imagery or ten rest covariances, retained across blocks; used for the recent center $\gamma_c$.
2. **Current-block history**: all accepted observations of that class in this block; used for modified dispersion and the next block's anchor construction.
3. **Previous-block anchors**: one mean and one modified dispersion, fixed until the current block ends.

The dispersion is **not** computed solely over the recent queue. A full current block can therefore contribute more than five observations to dispersion even though only five imagery observations define the recent mean. For $n\ge N_t$, the number of subsets is $\lfloor n/N_t\rfloor$ plus one if a remainder exists. The overlapping final subset is intentional and can count observations again. Its dispersion gets the same weight as every other subset.

At `end_block()`, the engine calculates from completed observations:

$$
G_{block,c}=\operatorname{Mean}_R(C_{block,c}),\qquad
\sigma_{block,c}=\frac1{N_c}\sum_jd_R(C_{block,c,j},G_{block,c}),
$$

and $\phi^*_{block,c}$ using the chronological subsets. The next block anchors are **$G_{block,c}$ and $\phi^*_{block,c}$**. They are not the last weighted game value, not the last queue center, and not an accumulated whole-session estimate. The ordinary dispersion $\sigma_{block,c}$ is calculated for the API's ordinary block reference; it is not substituted for the modified dispersion used to update game controls.

`end_block()` returns two five-metric dictionaries: one using ordinary dispersions and one using modified dispersions, both using full-block means. The game does not need either reference dictionary to decide readiness: its three meters compare current raw scores directly with their configured thresholds. Subtracting the previous block's metric is not part of the slingshot mapping described here.

At `start_block()`, current means/dispersions become the fixed anchors and current-block histories are emptied. Queues persist. Display current controls from a fresh metric packet after the new attempt begins rather than treating this internal reset as a new observed EEG improvement.

Input and output rules:

- Covariances must have the same channel dimension/order and be finite, symmetric and positive definite. The acquisition wrapper should check channel identity and symmetry. The existing engine directly checks square shape, finiteness and Cholesky factorization; it does not independently verify all channel metadata or explicitly test symmetry.
- Weights $\alpha_1,\alpha_2$ must be in $[0,1]$; use integer queue/subset sizes of at least two. The documented defaults are five/five/ten and $N_t=5$.
- A class not updated by the current imagery attempt retains its latest imagery state; rest is updated first, then the active imagery class.
- Calibration can provide a finite stability for one class before the other is initialized. This does not enable shots; calibration and full game-readiness checks still apply.
- Missing estimates remain `NaN`. A non-finite or at-most-$10^{-12}$ distinctiveness denominator returns `NaN`, not infinity or a ready score.
- The implementation uses floating-point matrix calculations and no explicit eigenvalue flooring. A covariance that fails positive-definiteness checks must be rejected instead of silently repaired without documenting a changed estimator.
- The pairwise denominators add two **class-average dispersions**. Rest's greater observation count does not cause its dispersion to be multiplied by two. These are three pairwise distinctiveness outputs, not a single joint three-class distinctiveness calculation.
- Validate both covariance matrices before updating the real engine. `update()` changes rest first and does not roll back that change if a later task-covariance operation raises an exception. The example helper below validates both matrices up front; a failed temporary preview is simply discarded.
- Only accepted, completed attempts are persisted. Temporary preview copies may include one provisional observation; the next preview starts again from the same committed state.

A complete accepted-pair calculation, after calibration and `start_block()`, is:

```python
# clean_rest and clean_task: accepted EEG windows in the fixed channel/band space.
# window_covariance is defined in Section 3.4.
# engine is the session's existing TrialwiseFeedback object, not a new per-frame one.

def calculate_attempt(engine, target_class, clean_rest, clean_task):
    rest_cov = window_covariance(clean_rest)
    task_cov = window_covariance(clean_task)
    metrics, dispersion_diagnostics = engine.update(
        target_class, task_cov, rest_cov
    )
    # update() has now committed one pair. Do not commit it again after release.
    return metrics, dispersion_diagnostics, task_cov, rest_cov
```

For provisional live feedback, use those same covariances with the temporary-copy operation in Section 8.2 instead of calling this committing helper on every overlapping window.

## 6. Calibration before shots are enabled

The metric state needs examples of **both** imagery classes and pre-cue rest before normal play.

1. Present left and right calibration targets in a known sequence.
2. Collect a valid pre-cue and imagery covariance pair for each attempt.
3. Commit each valid pair to the engine using its instructed class.
4. Collect at least five accepted imagery observations per class. A fuller balanced calibration block can use the existing 20-per-class arrangement.
5. End calibration to create fixed means and dispersions for the next block.
6. Configure the five metric profiles described below and start the gameplay block.

During calibration, the engine uses queue means and current-block dispersions without a previous-block anchor. Early values can be unavailable. Display “Calibrating” and disable shots throughout calibration; do not substitute zeros or ready-meter defaults for missing values.

Threshold/range selection is participant- and configuration-specific. Use calibration and supervised familiarization to choose usable low, ready and full-reference values; there is no universal raw threshold supplied by these equations. Keep the profiles fixed within a block so the goalposts do not move during an attempt.

## 7. Three meters and thresholds

### 7.1 Store five profiles, display three meters

Store a profile for each metric:

```text
left-right       -> shared power profile
left-rest        -> left-target aim profile
right-rest       -> right-target aim profile
stability_left   -> left-target steadiness profile
stability_right  -> right-target steadiness profile
```

Each profile contains:

- `low`: the lower display reference;
- `high`: the full display reference, with `high > low`;
- `threshold`: the raw readiness threshold, with `low < threshold <= high`.

For any raw score $x$, its meter fill and normalized threshold are

$$
m(x)=\operatorname{clip}\left(\frac{x-low}{high-low},0,1\right),
\qquad
\tau=\frac{threshold-low}{high-low}.
$$

Show $100m(x)$ percent and draw the threshold line at $100\tau$ percent. Readiness is checked against the **raw score**: $x\ge threshold$.

For the physical control, use progress toward readiness:

$$
r(x)=\operatorname{clip}\left(\frac{x-low}{threshold-low},0,1\right).
$$

This reaches 1 when that metric reaches its threshold. The meter can continue above the threshold, while the physical control saturates at its target setting. This prevents very high scores from over-pulling or steering past the target after the control is ready.

### 7.2 Pull strength

$$
L=L_{min}+(L_{goal}-L_{min})r_{power}.
$$

`L_goal` is the pull needed by the game's physics for this target. It can depend on target distance. The EEG metric determines progress toward that pull; it does not itself specify a calibrated projectile speed.

### 7.3 Horizontal direction and opposite-side pull

Use the slingshot's local coordinates: positive $x$ is right; positive $z$ is forward toward the target field. No additional vertical aiming control is introduced.

Let

$$
s=\begin{cases}-1&\text{left target}\\+1&\text{right target},\end{cases}
\qquad
b=-s\,b_{goal}\,r_{aim},\quad 0<b_{goal}<1.
$$

`b_goal` is the horizontal direction component that lines up the shot with the current target. The pull vector can be formed as

$$
pouch=L\left(b,-\sqrt{1-b^2}\right).
$$

The release direction is opposite the pull:

$$
launch=\left(-b,+\sqrt{1-b^2}\right).
$$

Therefore a left target makes $b>0$: pouch right, shot left. A right target makes $b<0$: pouch left, shot right.

The vector has unit direction before multiplication by $L$, so changing aim does not accidentally change pull length. Use a target-appropriate `b_goal`; a binary left/right flag alone does not define the exact trajectory needed to hit a particular position. Elevation and gravity compensation, if present, remain part of the game's existing trajectory setup.

### 7.4 Wobble

$$
W=W_{max}(1-r_{steady}).
$$

Higher target-class stability raises the Steadiness meter and reduces the wobble amplitude. In this mapping wobble reaches zero at the readiness threshold. Use bounded visual/angular motion around the base aim, rather than changing the metric score to create wobble.

The **Steadiness** meter rises toward its threshold even though physical wobble decreases. If the UI instead displays raw wobble amplitude, its success condition must be “below the limit”; do not accidentally use a rising-amplitude threshold as the same gate.

### 7.5 Firing condition

For target class $c$:

$$
ready_{power}=(D_{LR}\ge T_{power}),
$$

$$
ready_{aim}=(D_{c0}\ge T_{aim,c}),\qquad
ready_{steady}=(S_c\ge T_{steady,c}).
$$

$$
fire=calibrated\;\land\;valid\;\land\;fresh\;\land
ready_{power}\;\land\;ready_{aim}\;\land\;ready_{steady}
\;\land\;\neg alreadyFired.
$$

For live previews, a short sustained-ready interval can be added to avoid firing on one brief crossing. For example, 0.5 s is a game-design starting point, not an established physiological constant. It must be supported by successive fresh preview packets. Repainting one unchanged packet for 0.5 s does not demonstrate sustained readiness.

For the original one-update-per-trial mode, use no within-attempt dwell requirement; decide once when that trial's score arrives. Always reset the shot latch at the start of the next attempt.

Example with all meter threshold markers at a **normalized** 70%:

| Power | Aim readiness | Steadiness | Result |
|---:|---:|---:|---|
| 82% | 55% | 74% | No shot: aim has not passed |
| 82% | 76% | 74% | All three passed; release once if the other gates are valid |

The 70% values illustrate the UI. They are not raw distinctiveness or stability thresholds.

## 8. What “real time” means here

### 8.1 Existing mode: one update after each imagery trial

The current engine accepts one paired rest/imagery covariance at a time. If imagery is a 3 s window, the first score is available only after those samples exist, plus processing time. The game can then animate its controls and decide whether to release. It cannot legitimately obtain a fresh EEG score on every render frame from that one matrix.

This is post-trial neurofeedback. It uses the existing update semantics directly. Calling `real_engine.update(...)` computes and commits that attempt in one call; do not commit it a second time when the animation releases the shot.

### 8.2 Proposed mode: live previews during an attempt

For continuous-looking play, keep a rolling imagery window **within the current attempt**. A possible starting schedule is a 3 s window with a new preview every 250 ms after the first 3 s. The imagery period must last long enough to permit those previews and any dwell time. Window/step choices are configurable and need timing checks on the actual hardware; 250 ms processing was not demonstrated by the existing engine.

Do not append each overlapping preview to the persistent imagery queue. That would turn one attempt into many trials, repeatedly add its same pre-cue rest, and change the definitions of dispersion and history.

Instead:

1. Start from the committed engine state before the current attempt.
2. For each preview, create a temporary copy of that same state.
3. Append the frozen pre-cue and the current provisional imagery covariance **once to that copy**.
4. Read the provisional metrics and update the game.
5. When the shot fires, or the attempt ends without a shot, commit one accepted covariance pair to the real state.

The next preview replaces the preceding provisional observation; it does not accumulate it. Reject low-quality attempts without committing them. Retain valid attempts that failed to reach the game thresholds, so the history does not contain only successful shots.

```python
from copy import deepcopy

# real_engine has only completed, accepted attempts and an active block.
# frozen_rest_cov was calculated once before this attempt.

def preview_metrics(real_engine, target_class, task_cov, frozen_rest_cov):
    temporary = deepcopy(real_engine)
    values, diagnostic = temporary.update(
        target_class, task_cov, frozen_rest_cov
    )
    return values, diagnostic

# Call preview_metrics again for each new accepted rolling window.
# Do not assign temporary back to real_engine.

# At successful release or valid timeout, commit exactly once:
# real_engine.update(target_class, selected_task_cov, frozen_rest_cov)
```

The `deepcopy` approach makes the semantics clear. An optimized implementation can snapshot only the necessary state, but must preserve the same one-provisional-observation behavior. On release, freeze the metric values that caused release and commit the matching imagery covariance, rather than a later frame's window.

### 8.3 Timing and quality rules

- Process and display the actual live trial order; do not use the offline replay's simulated interleaving.
- Mark every packet with an attempt ID, increasing packet ID and acquisition timestamp.
- Evaluate readiness on one coherent metric packet for the current target.
- Do not join fresh power with an older attempt's aim or stability.
- On missing, non-finite, stale or rejected data, disable firing and clear the sustained-ready timer.
- Animate between packets for visual smoothness, but use actual metric packets for readiness.
- Profile covariance and Riemannian calculation time. If processing falls behind, drop obsolete queued previews rather than presenting them as current feedback.

## 9. Game-controller example

This complete adapter maps an existing metric packet into three meters, pull geometry, wobble amplitude and a single-fire decision. It does not acquire EEG, preprocess samples, render the slingshot or commit covariance history.

`now` and `sample_time` must use the same monotonic time base. `sample_time` is the time of the newest EEG sample represented by the provisional imagery covariance, not the time an old result was repainted. In a networked setup, acquisition timestamps need an explicit mapping into this clock.

Call `on_metrics` once per new metric packet. Separately check packet freshness while rendering; if no fresh packet arrives within the permitted age, show “Waiting for EEG” and call `invalidate()`. Starting a new target always starts a new attempt.

```python
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MetricProfile:
    low: float
    high: float
    threshold: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in
                   (self.low, self.high, self.threshold)):
            raise ValueError('Profile values must be finite')
        if not self.low < self.threshold <= self.high:
            raise ValueError('Require low < threshold <= high')

    def evaluate(self, score):
        clip = lambda value: max(0.0, min(1.0, value))
        fill = clip((score - self.low) / (self.high - self.low))
        progress = clip((score - self.low) /
                        (self.threshold - self.low))
        marker = ((self.threshold - self.low) /
                  (self.high - self.low))
        return dict(fill=fill, threshold=marker,
                    progress=progress, ready=score >= self.threshold)


class SlingshotFeedback:
    def __init__(self, profiles, hold_s=0.0, max_age_s=0.5):
        required = {'left-right', 'left-rest', 'right-rest',
                    'stability_left', 'stability_right'}
        if set(profiles) != required:
            raise ValueError('Provide one profile for each of five metrics')
        if not math.isfinite(hold_s) or hold_s < 0:
            raise ValueError('hold_s must be finite and nonnegative')
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError('max_age_s must be positive and finite')
        self.profiles = profiles
        self.hold_s, self.max_age_s = hold_s, max_age_s
        self.attempt = None
        self.target = None
        self.last_packet = -1
        self.last_sample = None
        self.last_received = None
        self.ready_since = None
        self.fired = False

    def start_attempt(self, attempt_id, target):
        if target not in ('left', 'right'):
            raise ValueError('Target must be left or right')
        self.attempt, self.target = attempt_id, target
        self.last_packet = -1
        self.last_sample = self.last_received = None
        self.ready_since = None
        self.fired = False

    def invalidate(self):
        # Clear sustained readiness; preserve the one-shot latch.
        self.ready_since = None

    def on_metrics(self, *, attempt_id, packet_id, active_class,
                   sample_time, now, metrics, calibrated, quality_ok,
                   pull_min, pull_goal, horizontal_goal, wobble_max):
        blocked = dict(valid=False, fire=False)
        if attempt_id != self.attempt or self.attempt is None:
            return blocked
        if active_class != self.target:
            self.invalidate()
            return blocked
        if packet_id <= self.last_packet:
            # Repainting or delayed duplicate packets cannot advance readiness.
            return blocked
        self.last_packet = packet_id
        if not all(math.isfinite(t) for t in (sample_time, now)):
            self.invalidate()
            return blocked
        age = now - sample_time
        if (not calibrated or not quality_ok or age < 0 or
                age > self.max_age_s):
            self.invalidate()
            return blocked
        if self.last_sample is not None and sample_time <= self.last_sample:
            self.invalidate()
            return blocked
        if self.last_received is not None:
            if now < self.last_received:
                self.invalidate()
                return blocked
            if now - self.last_received > self.max_age_s:
                self.invalidate()
        self.last_sample, self.last_received = sample_time, now

        if not (0 <= pull_min <= pull_goal and
                0 < horizontal_goal < 1 and wobble_max >= 0):
            raise ValueError('Invalid target geometry or wobble amplitude')
        if not all(math.isfinite(v) for v in
                   (pull_min, pull_goal, horizontal_goal, wobble_max)):
            raise ValueError('Geometry values must be finite')

        aim_key = 'left-rest' if self.target == 'left' else 'right-rest'
        steady_key = ('stability_left' if self.target == 'left'
                      else 'stability_right')
        selected = dict(power='left-right', aim=aim_key, steady=steady_key)
        meters = {}
        for control, key in selected.items():
            value = metrics.get(key)
            if value is None or not math.isfinite(value):
                self.invalidate()
                return blocked
            meters[control] = self.profiles[key].evaluate(value)

        power = meters['power']['progress']
        aim = meters['aim']['progress']
        steady = meters['steady']['progress']
        length = pull_min + (pull_goal - pull_min) * power
        target_sign = -1 if self.target == 'left' else 1
        bias = -target_sign * horizontal_goal * aim
        forward = math.sqrt(1 - bias * bias)
        pouch = (length * bias, -length * forward)
        launch_direction = (-bias, forward)
        wobble = wobble_max * (1 - steady)

        all_ready = all(m['ready'] for m in meters.values())
        if all_ready:
            if self.ready_since is None:
                self.ready_since = now
        else:
            self.ready_since = None
        sustained = (self.ready_since is not None and
                     now - self.ready_since >= self.hold_s)
        fire = all_ready and sustained and not self.fired
        if fire:
            self.fired = True

        return dict(valid=True, fire=fire, meters=meters,
                    pull_length=length, pouch=pouch,
                    launch_direction=launch_direction, wobble=wobble)
```

For post-trial feedback, initialize `hold_s=0.0`. For live previews, configure a dwell duration supported by the actual preview cadence and freshness limit. The `max_age_s=0.5` default is an example game-timing parameter, not a measured latency guarantee.

The adapter intentionally returns `fire=True` for one accepted update only. The game should then release the shot, freeze that attempt, commit its covariance pair exactly once, and wait for the next attempt. It should stop requesting or accepting preview-driven control changes after release.

## 10. Connecting the metric engine and the game

The engine is instantiated once for a session, not once for every frame:

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path('Project_Revamp').resolve()))
from src.trialwise_feedback import TrialwiseFeedback, FeedbackConfig

engine = TrialwiseFeedback(FeedbackConfig(
    alpha_mean=0.9,
    alpha_dispersion=0.9,
    queue=5,
    rest_queue=10,
    subset=5,
))
```

The integration sequence is:

```text
Calibration block
    start_block()
    update(class, task_cov, paired_rest_cov) for each accepted attempt
    end_block()
    configure the five profiles

Gameplay block
    start_block()
    for each target:
        start_attempt(id, target)
        collect and freeze pre-cue covariance
        acquire imagery samples
        post-trial mode: call real engine.update() once (score + commit)
        OR preview mode: calculate temporary previews without committing
        send fresh target-matched metrics to the game adapter
        display power, opposite-side pull and reduced wobble
        fire once only if all three conditions pass
        preview mode only: commit the accepted observation pair once
    end_block()
```

Use the actual block structure chosen for the task. End a block only after it contains at least five accepted observations of each imagery class, since the engine requires that to create its next anchors. Calibration and block completion may need additional valid attempts when artifact rejection removes observations.

## 11. Information passed to the slingshot

A practical EEG-to-game packet contains:

| Field | Purpose |
|---|---|
| `attempt_id` | Prevent an earlier attempt from controlling the next target |
| `packet_id` | Prevent duplicate or out-of-order packets from advancing readiness |
| `active_class` | Confirm the score was calculated for the currently instructed target |
| `sample_time` | Check the age of the underlying imagery observation |
| `calibrated` | Keep shots disabled before calibration is complete |
| `quality_ok` | Inhibit firing on rejected EEG |
| `metrics` | All five named metric values on the engine's native scale |

The game already knows its target position and provides `pull_goal`, `horizontal_goal` and `wobble_max`. The metric engine should not infer these from unsigned covariance distances.

Keep the visual controls and their threshold meters synchronized with the same accepted packet. During missing data, show an unavailable/waiting state instead of substituting a high meter value or continuing to evaluate a cached ready state.

## 12. Scope of the implementation

The existing metric module implements covariance-level calibration, class state, fixed block anchors, corrected local dispersion and all five metric outputs. Its complete source is reproduced below.

This summary adds a proposed mapping and adapter for the slingshot, plus the distinction between previews and committed attempts. It does not claim that EEG acquisition, causal preprocessing, rendering, projectile physics, or live timing have already been implemented in the game. Thresholds and geometry parameters must be configured for the actual participant, band, window and target setup.

The calculation is adapted from Ivanov & Chau (2023), with the published dispersion correction. The shared pre-cue rest class and the slingshot mappings are project design choices:

- [Metric paper](https://doi.org/10.3389/fncom.2023.1108889)
- [Dispersion correction](https://doi.org/10.3389/fncom.2023.1286681)

## Appendix A. Complete metric-calculation code

Source: [src/trialwise_feedback.py](../src/trialwise_feedback.py). This is the current covariance-level engine; it does not itself contain the game mapping or continuous EEG processing.

SHA256: `6dc9a72fb29f6d17d4ae03c91ee9ddcf2cf8223d791908599d2a931420aefc0a`

```python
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
```

## Appendix B. Current project preprocessing source

This is the **unchanged existing offline implementation**, not the API-corrected example in Section 3.1.4 and not a live processing loop. Its bad-channel retrieval, ICA label names and exception behavior must be read together with Section 3.1.3. Adding this snapshot changes no production code or EEG checkpoints.

Source: [src/preprocessing.py](../src/preprocessing.py)  
SHA256: `97e8bc7709c5fa8f885983147d86028b3a5b59b4dde509c3bb3eef8de7fa3cec`

```python

import numpy as np
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components
from pyprep import NoisyChannels
from asrpy import ASR
from scipy.signal import detrend

def channelRenaming(raw):
    """Rename channels to 10-20 system."""
    print("Renaming channels to 10-20 system...")
    topoplot_mapping = {
        1: "Fp1", 33: "Fpz", 34: "Fp2", 2: "AF7", 3: "AF3", 37: "AFz", 36: "AF4", 35: "AF8",
        7: "F7", 6: "F5", 5: "F3", 4: "F1", 38: "Fz", 39: "F2", 40: "F4", 41: "F6", 42: "F8",
        8: "FT7", 9: "FC5", 10: "FC3", 11: "FC1", 47: "FCz", 46: "FC2", 45: "FC4", 44: "FC6", 43: "FT8",
        15: "T7", 14: "C5", 13: "C3", 12: "C1", 48: "Cz", 49: "C2", 50: "C4", 51: "C6", 52: "T8",
        16: "TP7", 17: "CP5", 18: "CP3", 19: "CP1", 32: "CPz", 56: "CP2", 55: "CP4", 54: "CP6", 53: "TP8",
        23: "P7", 22: "P5", 21: "P3", 20: "P1", 31: "Pz", 57: "P2", 58: "P4", 59: "P6", 60: "P8",
        24: "P9", 25: "PO7", 26: "PO3", 30: "POz", 63: "PO4", 62: "PO8", 61: "P10", 27: "O1", 29: "Oz", 64: "O2", 28: "Iz"
    }
    topoplot_mapping_1 = {f'CH{i}': v for i, v in topoplot_mapping.items()}
    raw.rename_channels(topoplot_mapping_1)
    print("Channel renaming completed.")
    return raw

def linear_detrend(data):
    """Apply linear detrending to EEG data."""
    return detrend(data, axis=-1, type='linear')

def preprocess_raw(raw, nchannels=64):
    """Preprocess raw EEG data with validation and error handling."""
    print("Starting preprocessing...")
    data = raw.get_data()
    print(f"Initial data shape: {data.shape}")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"Invalid initial data shape: {data.shape} (empty data)")
    
    print("Dropping extra channels...")
    try:
        raw.drop_channels(['CH65', 'CH66', 'CH67', 'CH68'])
    except ValueError as e:
        print(f"Warning: Some channels to drop not found: {e}")
    

    print(f"Data shape after dropping channels: {raw.get_data().shape}")
    
    print("Applying DC offset correction...")
    raw._data -= np.mean(raw._data, axis=1, keepdims=True)
    
    print("Applying linear detrending...")
    raw.apply_function(linear_detrend, picks='eeg')
    
    print("Applying notch filter and band-pass filter...")
    raw.notch_filter(60, picks='eeg').filter(l_freq=0.1, h_freq=50)
    print(f"Data shape after filtering: {raw.get_data().shape}")
    
    print("Setting 10-20 montage...")
    montage = mne.channels.make_standard_montage('standard_1020')
    raw = channelRenaming(raw)
    try:
        raw.set_montage(montage)
    except ValueError as e:
        print(f"Montage warning: {e}")
    
    print("Detecting noisy channels with RANSAC...")
    nd = NoisyChannels(raw, random_state=1337)
    bad_channels = nd.find_all_bads(channel_wise=True, max_chunk_size=1)
    if bad_channels:
        print(f"Found bad channels: {bad_channels}")
        raw.info['bads'].extend(bad_channels)
    else:
        print("No bad channels detected.")
    
    if len(raw.info['bads']) >= len(raw.ch_names):
        raise ValueError(f"All channels marked as bad: {raw.info['bads']}. Cannot proceed.")
    
    print("Applying Artifact Subspace Reconstruction (ASR)...")
    sfreq = raw.info['sfreq']
    blocksize = int(sfreq * 2)  # force 2s blocks
    try:
        asr = ASR(sfreq=sfreq, blocksize=blocksize)
        asr.fit(raw)
        raw = asr.transform(raw)
        print("ASR completed.")
    except Exception as e:
        print(f"ASR failed: {str(e)}")
        raise
    
    print("Applying ICA for artifact removal...")
    try:
        ic = ICA(n_components=min(nchannels, raw.get_data().shape[0]), method='infomax', max_iter=500, random_state=42)
        ic.fit(raw)
        labels = label_components(raw, ic, 'iclabel')
        artifact_components = [i for i, (prob, label) in enumerate(zip(labels['y_pred_proba'], labels['labels']))
                              if prob >= 0.9 and prob <= 1 and label in ['muscle', 'eye']]
        print(f"Identified artifact components: {artifact_components}")
        
        if artifact_components:
            print(f"Removing {len(artifact_components)} artifact components from ICA...")
            ic.exclude = artifact_components
            raw = ic.apply(raw)
            print("Artifact components removed.")
        else:
            print("No artifact components to remove.")
    except Exception as e:
        print(f"ICA failed or skipped: {e}")
    
    print("Interpolating bad channels...")
    raw.interpolate_bads()
    
    print("Applying average reference...")
    raw.set_eeg_reference('average')
    
    print("Preprocessing completed.")
    return raw
```
