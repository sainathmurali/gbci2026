# Beyond Hemispheric Laterality

**Riemannian Metrics as Markers of Motor Imagery Performance in BCI Training**

Sainath Murali, Aryan Sudeep, Raghavendran Lakshminarayanan, and Nivethida Thirugnanasambandam.

Published in the **Proceedings of the 10th Graz Brain-Computer Interface Conference 2026: Science or Application?**, pp. **565–570**, Verlag der Technischen Universität Graz.

[![Paper PDF](assets/readme/paper.svg)](paper/published-paper.pdf)
[![Poster PDF](assets/readme/poster.svg)](assets/poster.pdf)
[![Paper DOI](assets/readme/doi.svg)](https://doi.org/10.3217/978-3-99161-093-9-097)
[![Proceedings](assets/readme/proceedings.svg)](https://www.tugraz-verlag.at/en/gesamtverzeichnis/informatik-und-biomedizinische-technik/proceedings-of-the-10th-graz-brain-computer-interface-conference-2026-ebook/)

[![Figure-to-code map](assets/readme/code-map.svg)](docs/CODE_MAP.md)
[![Reproducibility notes](assets/readme/methods.svg)](docs/REPRODUCIBILITY.md)
[![BibTeX](assets/readme/bibtex.svg)](paper/citation.bib)

We looked at how EEG patterns changed over five runs of motor imagery BCI training. Alongside left–right separation, we measured how consistent the patterns were across trials and how distinct each imagery condition was from pre-cue rest. The EEG analysis includes 44 participants (13 improved, 20 unchanged, 11 worsened), grouped by changes in their expected accuracy. The original questionnaire figure includes data from 49 participants.

## Reproduce the analyses

Use Python 3.12. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r analysis/requirements.txt
python analysis/reproduce.py
python -m unittest discover -s analysis/tests -v
```

The default workflow reads the included anonymized derived tables, regenerates six analysis figures as PNG/PDF, and writes CSV results and `analysis/results/reproduction_audit.json`. It checks the saved slopes, 700 correlation cells, 90 effect sizes, and Figure 6's Pearson correlation (r≈0.321143, p≈0.033540). Raw EEG preprocessing and classifier retraining are separate stages.

The historical permutation seed was not recorded. The maintained reproduction uses 5,000 permutations with seed 105; the original saved p-values are retained alongside the regenerated values. See the [statistical definitions and known differences](docs/REPRODUCIBILITY.md).

## Repository layout

```text
analysis/
  reproduce.py                  # Derived-table reproduction of Figures 1–6
  preprocess_eeg.py              # Corrected offline preprocessing, explicit units
  extract_runwise.py             # Five run-level metrics from preprocessed FIF
  benchmark_mdm.py               # OAS→MDM five-fold within-subject benchmark
  gbci/                         # Maintained calculations and plotting
  data/derived/                 # Anonymized inputs and historical output tables
  results/                      # Regenerated analyses and parity audit
  tests/                        # Analytical and dataset regression checks
  legacy/Project_Revamp/         # 62 preserved source files, with SHA-256 manifest
docs/                           # Code map, methods, data and deployment guidance
paper/                          # Published article, citation and official metadata
index.html, paper.css, paper.js  # Paper website
poster.html, app.js, styles.css  # Existing interactive poster companion
assets/                         # Poster, figures and original manuscript
```

The paper uses **run-level metrics with paired pre-cue rest**. `trialwise_rest` in the historical code names the resting-reference strategy. The later trial-by-trial feedback engine is an extension, documented separately; it is not the estimator used for the published paper.

## Raw EEG and optional preprocessing

The raw recordings are from [Cho et al. (2017), GigaScience](https://doi.org/10.1093/gigascience/gix034). Obtain the MAT recordings from the original dataset source. Large recordings and private local checkpoints are excluded from Git.

```bash
python -m pip install -r analysis/requirements-eeg.txt
python analysis/preprocess_eeg.py --mat /path/to/s01.mat --subject S01 --input-unit uV --output /path/to/preprocessed
python analysis/extract_runwise.py --dataset /path/to/mat --preprocessed /path/to/preprocessed --subjects S01 --output /path/to/runwise.csv
python analysis/benchmark_mdm.py --dataset /path/to/mat --preprocessed /path/to/preprocessed --subjects S01 --output /path/to/mdm.csv
```

Declare acquisition units explicitly after confirming them. The corrected preprocessing fixes documented PyPREP/ICLabel API mismatches and is separately identified from the historical checkpoint-producing code. Reprocessing can change the historical results. The preprocessing is offline and uses future samples; it is not a deployed realtime neurofeedback pipeline.

## Website and Vercel

```bash
npm test
npm run build
npm start
```

Open `http://localhost:8000`. The paper is at `/`; the original interactive poster is at `/poster.html`. Vercel uses `npm run build` and serves `dist/`; no Python analysis dependencies are needed for deployment. [Deployment notes](docs/DEPLOYMENT.md) explain the project settings.

Questions and reproducibility issues belong in the [issue tracker](https://github.com/sainathmurali/gbci2026/issues). The old demonstration messenger has been retired.

## Citation and licenses

Use the preferred paper citation in [CITATION.cff](CITATION.cff), or import [BibTeX](paper/citation.bib). Code is under [MIT](LICENSE), consistent with the original website package declaration. The published paper is CC BY 4.0 except third-party material noted otherwise. Dataset and third-party asset terms remain those of their original sources.
