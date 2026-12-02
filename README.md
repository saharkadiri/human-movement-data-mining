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

