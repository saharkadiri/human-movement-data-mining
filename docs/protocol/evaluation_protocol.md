# Classification evaluation protocol

## Dataset and split units

The classification input is the existing, frozen `data/features/features_v1.csv`. Its current local copy contains 14,504 windows from 15 participants, 947 participant/trial combinations, seven `activity_label` classes, and 378 numeric predictor columns. `window_id`, participant/trial identifiers, `activity_label`, activity flags, and all other metadata are excluded from predictors. The feature data includes two undefined acceleration correlations; the models impute them with a median fitted within each training partition.

The repository's `src/splitting.py` implements Leave-One-Group-Out by `participant_id` for outer evaluation and `GroupKFold` by `participant_id` for inner model selection. With this dataset, this produces 15 outer folds and five inner folds per outer fold. The assignment's stated expectation of 12 participants does not match the actual dataset and must not be used to fabricate or omit folds.

Up to five inner candidate fits run in parallel; the estimators themselves use one worker to avoid nested parallel oversubscription.

## Model selection and leakage safeguards

Each model is evaluated independently. Within every outer fold, `GridSearchCV` searches only the outer training participants, using five participant-grouped validation splits and macro-F1 as the selection score. The chosen pipeline is refit on all outer training rows by scikit-learn and predicts the held-out participant once. The existing assertion helpers check participant separation, participant/trial integrity, and complete split coverage before fitting.

Median imputation is fitted inside each pipeline. Logistic Regression additionally uses `StandardScaler`, also fitted inside the pipeline. Random Forest does not use scaling. The outer test participant is not passed to fitting, inner validation, or hyperparameter selection.

The observed dataset includes all seven classes for every participant. For stable reporting, macro-F1 and balanced accuracy use the global sorted class order; both use zero recall/F1 for a class with no true examples in a fold. The pooled metrics are computed from the concatenated held-out predictions, not by averaging participant scores.

## Configurations

- Logistic Regression: multinomial `LogisticRegression(solver="lbfgs")` from `src/classifiers.py`, with `C = [0.1, 1.0, 10.0]`, `max_iter=5000`, `tol=1e-4`, and seed 42. The PCA pipeline uses the identical estimator (decision D15).
- Random Forest: four explicit configurations varying `n_estimators` (50/100), `max_depth` (10/20), and `min_samples_leaf` (1/5), random seed 42.
- Inner scoring: macro-F1.
- Inner splits: five `GroupKFold` folds by participant.

### P4-04 PCA sweep

The P4-04 sweep evaluates full features, PCA k = 5, 10, 20, and PCA retaining
95% of training variance for both Logistic Regression and Random Forest.
Imputation, scaling, PCA, and the 95% component count are fitted only within
each training partition; the held-out participant is excluded. LR and RF use
the shared definitions and grids from `src/classifiers.py`, and are tuned with
the same nested LOPO protocol and `n_jobs=5`. Results are written to
`clf_pca_sweep.csv`, `clf_pca_sweep_summary.csv`, and
`clf_pca_sweep_per_class.csv`.

The LR and RF parameter grids are deliberately small. A `DummyClassifier(strategy="most_frequent")` run validates the harness across all outer folds before the tuned models.

## Outputs

`src/models.py` writes one participant-metrics CSV, one pooled-metrics CSV, and one row-level held-out-predictions CSV for each model under `results/classification/`. The `notebooks/04_classification.ipynb` notebook verifies those saved predictions and regenerates participant/pooled summary tables and pooled confusion matrices in the same folder.
