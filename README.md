# Human Movement Data Mining

## Overview

A data mining and machine learning project focused on analyzing human movement using real wearable IMU sensor data from the EPIC dataset.

The project explores activity recognition, dimensionality reduction, clustering, association rule mining, and novelty detection to discover meaningful movement patterns and identify previously unseen activities.

## Objectives

- Recognize human activities using IMU signals.
- Extract time-domain and frequency-domain features.
- Explore movement patterns using PCA and clustering.
- Discover interpretable associations between movement features.
- Detect activities that were not included during training.

## Dataset

The project uses the EPIC human movement dataset.

Only real IMU measurements are used as core predictors. Participant, trial, and activity identifiers are retained for analysis and evaluation but are not used as predictors.

Dataset files are stored separately and are not committed to this repository.

## Project Structure

- `data/` — Raw, processed, and feature datasets.
- `notebooks/` — Exploratory analysis and experiments.
- `src/` — Reusable Python modules.
- `tests/` — Unit and integration tests.
- `results/` — Figures and reports.
- `docs/` — Project documentation.

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Collaboration

Git and GitHub are used for version control, collaboration, and code review.


## Phase 2 data loading and windowing

Configure the mounted processed dataset with `DATA_DIR`; do not place dataset files in Git:

```bash
export DATA_DIR=/path/to/mounted/processed-dataset
.venv/bin/python -m pytest -q
.venv/bin/python -m jupyter notebook
```

Reusable APIs are provided in `src/io.py`, `src/preprocessing.py`, and `src/windowing.py`. The default proposed window parameters are 200 Hz, 400 samples (2 seconds), 50% overlap, and a 200-sample step. Generated arrays have shape `(n_windows, 400, n_real_imu_channels)` and are paired with label and metadata CSV tables.

The legacy mounted window files use an outdated schema. The quality notebook audits every recording and writes a new set locally under `data/processed/windowed_v2/`; mounted source and root-level legacy outputs are preserved. Set `FORCE_REGENERATE = True` explicitly to create or replace only that local versioned set. See [docs/data_access.md](docs/data_access.md) and [docs/decisions.md](docs/decisions.md).

## Phase 2 evaluation protocol

Participant-independent internal model evaluation uses nested participant-based cross-validation on the Phase1And2 feature data. The current processed feature dataset contains 15 eligible participants and 168 trials (947 participant/trial combinations). The outer LOPO strategy in `src/splitting.py` creates 15 folds, holding out exactly one participant in each fold.

Within each outer training partition, `src/splitting.py` uses 5-fold `GroupKFold` by `participant_id`. Model and hyperparameter choices are made only from the 14 outer-training participants. The outer held-out participant is absent from all inner training and validation data. Preprocessing, imputation, scaling, and feature selection must therefore be performed inside each pipeline/fold.

The Phase3 validation dataset is excluded from internal development and remains untouched until final external validation. Phase3 must not influence feature selection, imputation statistics, model choice, or hyperparameters.

See [docs/evaluation_protocol.md](docs/evaluation_protocol.md) for the full protocol and leakage rules.

## Phase 3 classification

The participant-independent classification pipeline uses the existing `features_v1.csv`, with nested Leave-One-Participant-Out evaluation and participant-grouped inner validation. Run the harness check and models from the repository root:

```bash
.venv/bin/python -m src.models --model dummy
.venv/bin/python -m src.models --model lr
.venv/bin/python -m src.models --model rf
```

The saved predictions and metrics are written to `results/tables/`. Open and run [notebooks/04_classification.ipynb](notebooks/04_classification.ipynb) to regenerate summary tables and confusion matrices under `results/figures/`. See [docs/evaluation_protocol.md](docs/evaluation_protocol.md) and [docs/handoff_A.md](docs/handoff_A.md) for details.

## features_v2: active-fraction windows (decision D14)

`data/features/features_v2.csv` is rebuilt from `features_v1.csv` without changing
any original feature values. It appends `left_active_fraction`,
`right_active_fraction`, and `active_fraction` metadata, then keeps windows where
`active_fraction >= 0.25`. The combined fraction is the share of the 400 samples
in a 2-second window where either raw side flag is 1; the threshold therefore
requires at least 0.5 seconds flagged active. The side-wise majority-vote flags
remain unchanged.

The previous majority-vote `features_v2` was discarded before any model result
used it. The rebuilt dataset keeps approximately 64.8% of ball-toss windows,
39.6% cutting, 91.6% jump, 96.0% lift-weight, 94.2% squats, and 100% of
normal-walk and stairs windows. Cutting has 1,201 fully unflagged windows, which
the team elected to drop because their signals resemble normal walking.
Inspection evidence and detailed plots are in
[`results/inspection_flags/`](results/inspection_flags/). The team decision is
that cutting windows represent the flagged turn only.

Rebuild with:

```powershell
.\.venv\Scripts\python.exe -m src.active_filter
```

Use `--rule majority` only for a legacy sensitivity comparison; it keeps a
window when either majority-voted side flag is 1. The filter also writes
participant, activity, and participant/activity reports under `results/tables/`.
Running `src.active_filter` requires the raw dataset under `data/raw`.

features_v1 SHA-256: `9130bc0c11eb72c5b1dc5bb8dac9e3bafb7e100fc2517e9f28d6ec0ae2aa301e`
features_v2 SHA-256: `788f26ba78f188b0f7fe9746e75f184722bd91f08d1c1bb4b2329739c3aa66df`

## Current results

The v1-v2 sensitivity comparison is in
`results/tables/sensitivity_v1_vs_v2.csv`. Clustering and association rules are
pending a rerun on `features_v2`.
