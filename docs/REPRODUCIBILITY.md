# Reproducibility definitions and limits

## What the release reproduces

`analysis/reproduce.py` starts from the saved run-level neural metric table and the public questionnaire values exported into an anonymized tidy table. It recomputes the paper's figure analyses. The saved MDM accuracies are reused for the Figure 6 summary; the classifier is not retrained by this command. Run `analysis/benchmark_mdm.py` for a new EEG-based benchmark.

The original input table includes six fixed bands plus a subject-selected best band. There are 35 metric/band combinations before excluding the best-band features; the saved neural slope table tests **30 fixed-band features**. The published methods say 35 features. The release exposes the actual implementation and retains that discrepancy rather than treating 35 as 30 independent fixed-band tests.

## Cohorts and behavioral categories

The neural cohort contains 44 subjects (13 Improved, 20 Unchanged, 11 Worsened). The questionnaire analysis used for the published difficulty figure has 49 subjects (15, 22, 12). The regenerated Figure 1 displays both cohorts explicitly. Behavioral OLS slope >1% per run is Improved, <-1% is Worsened, and the remaining range is Unchanged (historical internal label `No Improvement`); boundary tolerance is 1e-9.

## Epochs and metrics

Historical preprocessing retained 64 scalp channels at 512 Hz, removed DC and linear trends, used a 60 Hz notch and 0.1–50 Hz bandpass, and applied PyPREP, ASR, ICA, interpolation and average reference. The historical MNE whole-record filtering is zero phase. Imagery epochs are initially -1.99 to 5 seconds, baseline -0.5 to -0.01, then cropped to 0–3 seconds inclusive (1,537 samples). Paired rest is -1.5–0 inclusive (769 samples), without baseline correction. Rest pools the left and right pre-cues within each 20-left/20-right run. Neural metrics use the first five runs.

OAS uses the installed scikit-learn implementation through PyRiemann; geometric means and distances use affine-invariant Riemannian geometry. Dispersion is the mean unsquared distance to a class's geometric mean. Published distinctiveness is `2*distance/(dispersion_A+dispersion_B)`. Stability is `1/(1+dispersion)`. The later Ivanov-style feedback engine uses half the paper's distinctiveness scale and modified chronological dispersion; those outputs must not silently replace the paper's run-level values.

## Figure analyses

- Figure 1: mean expected performance and difficulty index `(count(ratings 4–5)-count(ratings 1–2))/N`.
- Figure 2: each participant's metric minus their own run-1 value; then group median and SEM of participant changes.
- Figure 3: the original code applies `abs(raw metric)<=2`, although its comment calls this z-scoring. The release preserves that rule and also outputs an untrimmed control. It verifies all 700 historical cells, including best-band cells; fixed-band plots contain 600 cells.
- Figure 4: the historical slope function is preserved verbatim. Within each band it standardizes all five metrics together, trims absolute z>2, and uses the historical per-feature fallback when too few points remain. This mixes metric scales. Original p-values were nominal feature-wise permutation tests, with Holm correction for three pairwise tests within selected features. New output additionally supplies BH-FDR across 30 features.
- Figure 5: Cohen's d uses the sample-variance pooled standard deviation and compares each group with both other groups pooled.
- Figure 6: Pearson correlation of saved subject MDM accuracy and behavioral slope. OAS→MDM uses five-fold stratified within-subject trial CV, shuffled with seed 42. Historical benchmark scripts use all retained trials in the class streams; neural trajectories use five runs. Offline preprocessing is fitted before CV, so the benchmark is not validation of a strictly online artifact model.

The historical permutation RNG seed was not recorded. The maintained command uses 5,000 permutations and seed 105, with tie correction and a +1 Monte Carlo correction. Consequently its Monte Carlo p-values need not exactly equal the retained historical p-values. Plots of the original six features use the historical selection, while displaying newly seeded p-values. Regenerated figures use a new visual layout; their numerical tables and audits establish the reproduction scope.

## Preprocessing corrections

Two legacy API mismatches are retained in archived `src/preprocessing.py`: PyPREP `find_all_bads()` returns None, while names are retrieved by `get_bads()`; installed ICLabel labels are `eye blink` and `muscle artifact`, whereas the original source checks `eye`/`muscle`. The historical loader also uses an unreliable amplitude-based unit heuristic. These code facts do not establish how every old checkpoint was produced.

The maintained `analysis/gbci/preprocessing.py` uses explicit units, `get_bads()`, the actual ICLabel labels and rank-adaptive ICA. It is the corrected offline example previously documented for the project. New preprocessing can change the neural metrics and is not claimed to recreate the old checkpoints. ICLabel's recommended CAR/bandpass/extended-Infomax training conditions differ from the historical pipeline; runtime warnings and fitted component choices require review. Optional backend versions can affect probabilities.

Raw EEG and large local pickle checkpoints are not redistributed here. The main derived-table reproduction has been executed and audited. A full 44-subject preprocessing rerun and classifier retraining were not performed for this release. The realtime slingshot implementation reviewed elsewhere is outside this paper repository's release scope.
