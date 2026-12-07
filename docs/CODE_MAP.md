# Figure-to-code map and source inventory

The maintained entry point is [`analysis/reproduce.py`](../analysis/reproduce.py). Historical source paths below are relative to `analysis/legacy/Project_Revamp/` and are preserved with hashes in [`SOURCE_MANIFEST.json`](../analysis/legacy/SOURCE_MANIFEST.json).

| Paper stage | Maintained entry point | Historical source |
|---|---|---|
| Preprocessing | `analysis/preprocess_eeg.py`, `analysis/gbci/preprocessing.py` | `src/preprocessing.py`, `src/utils.py`; original preprocessing loader also appears in workspace `archive/eegpreprocrun.py` |
| Epochs, bands and OAS covariance | `analysis/gbci/eeg.py`, `analysis/gbci/metrics.py` | `src/features.py`, `src/pipelines/trialwise_rest.py` |
| Five run-level metrics | `analysis/extract_runwise.py` | `src/metrics.py`, `src/pipelines/trialwise_rest.py` |
| Behavioral table and categories | `analysis/gbci/paper.py` | `scripts/generate_complete_dataset.py` |
| Figure 1: performance and difficulty | `behavioral_summary` in `analysis/gbci/paper.py` | `scripts/generate_questionnaire_trends.py`, `scripts/calculate_difficulty_index.py` |
| Figure 2: within-subject changes | `trajectory_summary` in `analysis/gbci/paper.py` | `scripts/generate_broadband_side_by_side.py` |
| Figure 3: Spearman correlations | `correlations` in `analysis/gbci/paper.py` | `scripts/generate_correlations.py` |
| Figure 4: neural slopes and group tests | `analysis/gbci/legacy_slopes.py`, `group_statistics` in `paper.py` | `scripts/generate_slope_explanation.py` |
| Figure 5: one-versus-rest effects | `effects` in `analysis/gbci/paper.py` | `scripts/generate_slope_explanation.py` |
| Figure 6: MDM accuracy/control | `analysis/benchmark_mdm.py`, `classifier_summary` in `paper.py` | `scripts/run_moabb_benchmark.py`, `scripts/plot_mdm_broadband_summary.py` |
| All regenerated plots | `analysis/gbci/plotting.py` | Original plotting functions in the scripts above |
| Later trialwise-feedback extension | Preserved source and tests; not part of the paper estimator | `src/trialwise_feedback.py`, `scripts/run_trialwise_feedback.py`, `scripts/analyze_trialwise_feedback.py`, `scripts/analyze_gbcic_trialwise_results.py`, `scripts/audit_trialwise_convergence.py` |

All 62 modular Python source files are retained, including alternative rest strategies, classifier comparisons, exploratory clustering and statistics. Their presence does not imply that every experiment contributed to the paper. Use the table above for the publication's primary path. Historical scripts retain their original relative paths, assumptions, optional dependencies and preprocessing behavior; the maintained entry points provide the portable release interface.

[`WORKSPACE_CODE_INVENTORY.json`](WORKSPACE_CODE_INVENTORY.json) lists all **151** Python/notebook files located across `Project_Revamp`, `archive`, and `archive2`. Old notebooks, unrelated exploratory outputs and large checkpoints are indexed rather than republished as the canonical paper implementation.

The held-fixed original tables and the seven released input-table hashes are documented in `analysis/data/derived/SOURCE_MANIFEST.json`. Regenerated outputs are in `analysis/results/`. Inspect `reproduction_audit.json` for numerical parity and package versions.
