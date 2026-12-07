
# MI-BCI Project Revamp

This directory contains the modularized and refactored codebase for the MI-BCI Multi-Method Analysis (Epoched Rest, Full Rest, Trialwise Rest).

## Directory Structure

*   `data/`: Contains dataset and checkpoints.
    *   `dataset/`: Symlink to the raw data (.mat files).
    *   `checkpoints/`: Stores `raw_data_sXX.pkl` (preprocessed subjects) and `distinctdict_BAND.pkl` (results).
*   `src/`: Core python modules.
    *   `preprocessing.py`: Validation, filtering, ASR, ICA, interpolation.
    *   `features.py`: Epoching, covariance estimation, band-pass filtering.
    *   `metrics.py`: Riemannian distinctiveness and stability calculations.
    *   `analysis.py`: Finding best bands.
    *   `plotting.py`: Visualization logic.
    *   `export.py`: Saving SPD matrices for classification.
    *   `utils.py`: IO and validation helpers.
    *   `pipelines/`: Method-specific logic.
        *   `epoched_rest.py`: Epochs rest sesssion into 3s chunks.
        *   `full_rest.py`: Uses global covariance of entire rest session.
        *   `trialwise_rest.py`: Extracts rest from pre-trial (-1.5s to 0s) of imagery trials.
    *   `post_processing.py`: Handles aggregation, plotting, and exporting after pipelines run.
*   `scripts/`: Entry points.
    *   `run_pipeline.py`: Main CLI script.
    *   `generate_correlations.py`: Generates correlation heatmaps and scatter plots between metrics and behavioral data for different rest methods.
    *   `generate_questionnaire_trends.py`: Plots BCI performance and "Ease of Motor Imagery" trends across runs based on Likert scale data.
    *   `generate_lme_analysis.py`: Performs Linear Mixed Effects (LME) modeling to evaluate metrics vs performance across subjects and runs.
*   `results/`: Output directory for plots and CSVs, organized by method (e.g., `results/epoched_rest/`).
*   `logbooks/`: Tracks detailed progress, decisions, and results throughout the project evolution.

## How to Run

Ensure you are in the correct environment (`mneirisnew`) and navigate to the `Project_Revamp` folder:

```bash
conda activate mneirisnew
cd Project_Revamp
```

Run the pipeline using `python` or `nohup` for long processes:

```bash
# Run Epoched Rest method (example for subject 1)
nohup python -u scripts/run_pipeline.py --method epoched_rest --subjects 1 > logs/run_epoched_s1.log 2>&1 &

# Run Full Rest method (all subjects)
nohup python -u scripts/run_pipeline.py --method full_rest --n_jobs 10 > logs/full_rest_all.log 2>&1 &

# Run Trialwise Rest method
nohup python -u scripts/run_pipeline.py --method trialwise_rest --n_jobs 10 > logs/trialwise_all.log 2>&1 &
```

You can select specific subjects using the `--subjects` argument (e.g., `--subjects 1,2,3`).

### Running Analysis Scripts

After running the main pipeline for a method, you can generate the corresponding correlation plots and heatmaps:

```bash
# Generate correlations for Epoched Rest
conda run -n mneirisnew python scripts/generate_correlations.py --method epoched_rest

# Generate correlations for Trialwise Rest
conda run -n mneirisnew python scripts/generate_correlations.py --method trialwise_rest
```

To generate behavioral questionnaire trend plots (combining performance metrics with ease of imagination likert scales):

```bash
conda run -n mneirisnew python scripts/generate_questionnaire_trends.py
```

To run Linear Mixed Effects (LME) statistical analysis:

```bash
# Example for full rest
conda run -n mneirisnew python scripts/generate_lme_analysis.py --method full_rest
```

## Future Updates & Consistency

To maintain the modular structure:

1.  **Shared Logic in Modules**: If you add a generic function (e.g., a new metric), add it to `src/metrics.py` or `src/features.py`, NOT in the pipeline script.
2.  **Pipeline Specifics**: Only logic that differs *strictly* between methods (e.g. how data is sliced/epoched) should go into `src/pipelines/`.
3.  **Paths**: Always use relative paths from the project root (e.g., `data/checkpoints`), never hardcoded absolute paths or paths assuming a workspace parent.
4.  **Parity Checks**: When modifying `preprocessing.py`, ensure you do not break compatibility with existing checkpoints unless you plan to re-run preprocessing for all subjects.

### Trial-by-trial feedback and run-level reproducibility

The block-anchored Ivanov-style feedback extension computes all five metrics,
including distinctiveness from paired pre-cue rest, after each trial. See
[TRIALWISE_FEEDBACK.md](TRIALWISE_FEEDBACK.md) for the streaming API, full replay,
calibration and ordering assumptions, and reproducibility commands. The completed
comparison report is written to `results/trialwise_feedback/REPORT.md`.
