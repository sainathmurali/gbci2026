# Trial-wise Riemannian feedback

The slingshot game design, metric equations, live-preview rules, control thresholds and metric-calculation code are in [TRIALWISE_METRICS_COMPLETE_SUMMARY.md](docs/TRIALWISE_METRICS_COMPLETE_SUMMARY.md).

This adds five post-trial metrics to the existing project: left/right class
distinctiveness, left/rest and right/rest distinctiveness, and left/right stability.
The weighted update follows Ivanov & Chau (2023), including the November 2023
correction to local dispersion. Rest is an added distribution of paired pre-cues.

## Run the complete analysis

From the workspace root, in the existing `mneirisnew` environment:

```bash
conda activate mneirisnew
python Project_Revamp/scripts/run_trialwise_feedback.py --n-jobs 16
```

The default cohort is exactly the existing 44 subjects with behavioural labels,
not all 46 EEG checkpoints. All six standard bands, five runs, and two deterministic
interclass order seeds are processed. Existing raw preprocessing is reused.
Results go to `Project_Revamp/results/trialwise_feedback/`; start with `REPORT.md`.
The command can also be run from another directory. No old results are overwritten.

To redo filtering, epoching and OAS covariance estimation from existing preprocessed
EEG checkpoints and MAT event markers, instead of reusing covariance checkpoints:

```bash
python Project_Revamp/scripts/run_trialwise_feedback.py --rebuild-covariances --n-jobs 16
```

That uses `src/pipelines/trialwise_rest.py` so the original windows and preprocessing
remain comparable. Required inputs are `data/checkpoints/raw_data_sXX.pkl`,
`data/dataset/sXX.mat`, and the existing behavioural CSV. This does not rerun ASR/ICA
from unprocessed EEG. To reproduce from unprocessed EEG, first create the project's
preprocessed checkpoints using its established preprocessing workflow; this analysis
assumes those scientific preprocessing choices have already been made.

For a subset or alternative parameters, use a separate output directory:

```bash
python Project_Revamp/scripts/run_trialwise_feedback.py \
  --subjects S01,S02 --bands alpha,beta --seeds 0 --skip-analysis \
  --output /tmp/trialwise_subset
```

Per-subject results are resumable when input covariance hashes and algorithm/config
hashes match. `--overwrite` recomputes them. `manifest.json` records the selected
cohort, bands, seeds, parameters, package versions and scientific conventions. Do not
run two writers into the same output directory simultaneously.

To regenerate statistics and figures from completed outputs:

```bash
python Project_Revamp/scripts/analyze_trialwise_feedback.py
python -m unittest discover -s Project_Revamp/tests -v
```

## Numerical definitions

For classes A and B, means M and dispersions phi:

```
classDis = d_R(M_left, M_right) / (phi_left + phi_right)
restDis_left = d_R(M_left, M_rest) / (phi_left + phi_rest)
restDis_right = d_R(M_right, M_rest) / (phi_right + phi_rest)
stability_left = 1 / (1 + phi_left)
stability_right = 1 / (1 + phi_right)
```

The trial CSV contains Ivanov units. Multiply the three distinctiveness values by
two for the project's Lotte/pyRiemann units; stability needs no conversion. The
statistics script converts before applying the original mixed-metric z-scoring.

During a block, each class mean is a geodesic blend from the previous block's
fixed ordinary Riemannian mean to the mean of its recent queue (alpha=.9).
The imagery queues hold five class observations; the rest queue holds ten. The
previous block's modified dispersion is the fixed dispersion anchor. Current-block
modified dispersion averages deviations within chronological five-trial subsets.
A non-divisible tail uses the most recent five observations, overlapping the last
completed subset, as specified in the correction. The modified dispersion blends
with its anchor at alpha=.9. It is not dispersion around the weighted center.

Run 1 provides calibration; metrics may be unavailable until the class has five
observations. In later runs, dispersion stays at its anchor until five observations
from that class arrive. The inactive imagery class holds its estimate. Each paired
pre-cue updates rest immediately before the imagery update. All five metrics are
logged after every imagery trial, including held values for the inactive class.

## Streaming API

```python
from src.trialwise_feedback import TrialwiseFeedback

feedback = TrialwiseFeedback()
feedback.start_block()
# Feed every calibration pair in observed order, then call end_block().
values, diagnostics = feedback.update("left", imagery_spd, precue_spd)
ordinary_block_values, modified_block_values = feedback.end_block()
# On subsequent blocks, repeat start_block/update/end_block.
```

Each complete block needs at least five observations per class, including rest.
The demonstration above shows one update call; it must be repeated before ending
the block. Supply finite, positive definite covariance matrices of equal channel
shape. The engine does not silently repair indefinite covariances.

## Comparison and limits

`REPORT.md` explains the actual results. The primary group test compares slopes
across runs 2–5, using run 1 for calibration. It also recomputes static slopes on
runs 2–5, because excluding a run can itself change significance. Endpoint metrics,
all-five-run trajectories, a second interleaving seed, and per-feature z-scores
without outlier removal are separately labelled sensitivity analyses.

The main report includes both Ivanov reinforcement-sum validation and change/change
agreement without the identical previous-block subtraction on both axes. Bootstrap
intervals resample whole subjects. Group tests use subject slopes and fixed seeded
permutations. FDR is supplied across all 30 features; saved original findings were
selected using nominal p-values.

The dataset export separates left/right streams, so the original interclass trial
order is unavailable. Interleavings are simulated, while preserving class-internal
order and pairing each covariance with its own pre-cue. The original 3 s imagery
and 1.5 s pre-cue windows and offline zero-phase filters are retained for comparison.
An actual online EEG deployment needs a causal signal-processing implementation,
known trial order, and separate prospective validation. Agreement on these same
subjects does not establish that neurofeedback will improve learning.

Sources: [Ivanov & Chau (2023)](https://doi.org/10.3389/fncom.2023.1108889),
[dispersion correction](https://doi.org/10.3389/fncom.2023.1286681).

## Complete GBCIC 2026 paper comparison (Figures 1–6)

The complete paper analysis is in
[paper_results/PAPER_RESULTS_REPORT.md](results/trialwise_feedback/paper_results/PAPER_RESULTS_REPORT.md).
It covers behavioral/difficulty controls, broadband changes relative to run 1,
all group/band/run performance correlations, omnibus and pairwise slope tests,
OVR effect sizes and top-ten signatures, and the original MDM accuracy control.

To regenerate all paper results from completed trial-wise outputs:

```bash
python Project_Revamp/scripts/analyze_gbcic_trialwise_results.py
```

A full default `run_trialwise_feedback.py` run now invokes this analysis after the
metric comparison. Use `--skip-paper-analysis` to omit it. Figures 1 and 6 are
reconstructed controls: questionnaire data and original classifier CV accuracies
are unchanged by the metric estimator. The classifier is not retrained here.

The report records a cohort inconsistency in the original Figure 1 (49 questionnaire
participants versus 44 EEG participants), reconstructs both cohorts, and separates
five-run comparisons including calibration from feedback-only runs 2–5.
