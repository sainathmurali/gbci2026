# Data

`derived/` contains anonymized subject/run metrics, tidy questionnaire values, the historical statistical summaries, and saved classifier accuracies used by the paper. `SOURCE_MANIFEST.json` records each original path and SHA-256 hash; the questionnaire entry also records its workbook transformation.

The main release command reads these tables without loading EEG. Public raw MAT recordings are obtained from the source linked by [Cho et al., 2017](https://doi.org/10.1093/gigascience/gix034). Keep raw recordings, corrected preprocessed FIF and local pickle checkpoints outside Git; `.gitignore` excludes them. Public subject identifiers such as `S01` are pseudonymous dataset identifiers.

`runwise_metrics.csv` includes the six fixed bands and the historical best-band rows; the maintained slope analysis excludes best-band features. `published_*.csv` retain the original saved results. Generated, seeded analyses are written separately to `analysis/results/`.
