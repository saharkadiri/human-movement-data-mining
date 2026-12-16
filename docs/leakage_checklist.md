# PCA Evaluation Leakage Checklist

## Protocol scope

The PCA classifier uses the existing nested participant-independent protocol: outer Leave-One-Participant-Out (LOPO), with five-fold `GroupKFold` by participant in each outer-training partition. The current feature table is loaded locally; it remains gitignored. The table's identifiers, metadata, target, and annotations are retained for grouping or evaluation but excluded from predictors.

## Audit

| Check | Status | Evidence |
|---|---|---|
| Predictor selection excludes metadata and identifiers | **PASS** | `pca_predictor_columns()` delegates to `get_predictor_columns()` / `validate_predictor_columns()` in `src/leakage_checks.py`. `METADATA_COLUMNS` includes IDs, timestamps, sample bounds, sampling rate, channel schema, target, and activity flags. `tests/test_pca_pipeline.py::test_pca_predictor_selection_excludes_metadata_and_labels` checks the resulting feature list. |
| Activity labels are used only as the target | **PASS** | `evaluate_pca_lopo()` passes `activity_label` as `target_column`; validated predictor columns reject the target. |
| Imputation is fitted only within training folds | **PASS** | `build_pca_pipeline()` places median `SimpleImputer` inside the estimator passed to `nested_lopo_evaluate()`. The existing evaluator fits cloned pipelines inside `GridSearchCV` inner folds and refits the selected estimator only on outer-training rows. No imputation is done before splitting. The training/test transform regression test verifies that transforming extreme test values does not alter fitted imputer statistics. |
| Scaling is fitted only within training folds | **PASS** | `StandardScaler` is in the same pipeline as the imputer and PCA, so it is fit with the inner-training data during CV and the full outer-training data on refit. The test verifies test transformation does not change `scaler.mean_`. |
| PCA is fitted only within training folds | **PASS** | `PCA` follows imputation and scaling in the same cloned estimator pipeline. `GridSearchCV(refit=True)` refits on outer-training rows; only then does the evaluator predict the outer-test rows. The regression test confirms test transform does not alter fitted PCA components. |
| Outer held-out participant is isolated | **PASS** | `src/model_selection.py::nested_lopo_evaluate()` uses `outer_lopo_splits()` and `assert_outer_split()` before separating `outer_training` and `outer_test`. Prediction is called on `X_outer_test` only after fitting/search on `X_outer_train`. Existing `tests/test_splitting.py` and `tests/test_model_selection.py`, plus `tests/test_pca_pipeline.py::test_pca_lopo_uses_participant_splits_and_evaluates_every_fold`, cover participant-held-out behavior. |
| Inner validation is participant-grouped and excludes the outer test participant | **PASS** | `nested_lopo_evaluate()` obtains folds from `inner_group_kfold_splits()` and calls `assert_inner_split()`, `assert_participant_trials_stay_together()`, and `assert_trial_no_overlap()`. `tests/test_splitting.py::test_inner_splits_are_participant_disjoint_and_outer_test_is_absent` covers the split rule. |
| Hyperparameter selection uses no outer-test information | **PASS** | Each PCA dimension (`5`, `10`, or `20`) uses the same Logistic Regression `C` grid (`0.1`, `1.0`, `10.0`). `nested_lopo_evaluate()` evaluates these values only in inner GroupKFold splits of outer-training participants, selects by inner score, and refits the selected pipeline on the full outer-training partition. Outer test data is used only for prediction and metric calculation. Selected `C` is retained in each result row's `best_params`. |
| No global imputation, scaling, or PCA occurs before splitting | **PASS** | `evaluate_pca_lopo()` delegates to the existing nested evaluator. `lopo_explained_variance()` explicitly fits a fresh imputer/scaler/PCA transformer separately on each outer-training partition. |
| Explained-variance plot excludes each fold's held-out participant during fitting | **PASS** | `lopo_explained_variance()` iterates the checked outer LOPO splits, fits on `data.iloc[train_indices]`, and aggregates fold-level variance ratios. The held-out participant's features are not used in that fold's PCA fit. |

## Interpretation and limitations

- The PCA dimension grid is a proposal documented in `docs/decisions.md`; no PCA-specific D7 decision was present in that file when this checklist was prepared. The required smoke-test dimensions do not establish a final model choice.
- Results are internal LOPO estimates on the supplied Phase 2 feature data. The separate Phase 3 validation dataset must remain untouched until the agreed external validation stage.
- The runtime recorded in each classifier table is wall-clock time for the complete fixed-k nested LOPO run, not a per-fold fit duration.
- Logistic Regression regularization strength `C` is tuned consistently across PCA dimensions using inner participant-grouped validation. The selected C value is serialized in the `best_params` result column.
- Earlier PCA runs used older fixed iteration and tolerance settings and are superseded. PCA now uses the multinomial `LogisticRegression(solver="lbfgs")` from `src/classifiers.py`, with `C = [0.1, 1.0, 10.0]`, `max_iter=1000`, `tol=1e-4`, and seed 42. These settings are identical to the full-feature LR and are not tuned using outer test participants.
- Undefined correlation values are median-imputed from each training partition only; their raw feature-generation values are not modified.
