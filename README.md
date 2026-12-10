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

## Evaluation protocol overview

The current workflows use the `data/features/features_v1.csv` feature table and
participant-level outer Leave-One-Participant-Out (LOPO) evaluation. With the
current 15 participants, this produces 15 outer folds. Classification and PCA
use five-fold participant-grouped inner validation for model/hyperparameter
selection. Clustering and association-rule analysis do not use inner GroupKFold:
they select or learn fold-specific structures from outer-training participants
and evaluate them on the held-out participant.

Preprocessing and other learned transformations are fitted only on the relevant
training partition. These runs do not constitute external validation on an
independent dataset. For details on the unsupervised workflows, see the
[clustering guide](docs/clustering_notebook_guide.md) and
[association-rule guide](docs/association_rules.md).
