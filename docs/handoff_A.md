# Member A classification handoff

## Dataset and environment

Use the repository's existing `.venv` and `requirements.txt` dependencies (NumPy, pandas, scikit-learn, matplotlib, Jupyter, and pytest). Run commands from the repository root. The input is the existing local `data/features/features_v1.csv`; it is intentionally ignored by Git and is not regenerated or modified by this workflow.

The verified feature schema is 14,504 rows and 392 columns: `window_id`, `participant_id`, `trial_id`, `activity_label`, additional metadata/annotations, and 378 numeric predictor columns. It contains 15 participants, 947 participant/trial combinations, and seven activity classes. `activity_label` is the target. All identifiers and metadata are excluded from predictors. Two feature values are missing because axis correlations are undefined; median imputation occurs inside each training pipeline.

## Reproduce the evaluation

From the repository root:

```bash
.venv/bin/python -m src.models --model dummy
.venv/bin/python -m src.models --model lr
.venv/bin/python -m src.models --model rf
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_classification.ipynb
```

The dummy run verifies the harness on all outer folds. The LR and RF commands independently run their full nested-LOPO experiments. The notebook command regenerates participant-level and pooled metric tables plus confusion matrices from the saved model predictions; it does not refit the models. The same notebook can be opened interactively and run from top to bottom after both model commands finish.

To use a different local copy of the exact feature schema:

```bash
.venv/bin/python -m src.models --model lr --features /path/to/features_v1.csv
.venv/bin/python -m src.models --model rf --features /path/to/features_v1.csv
```

## Protocol and safeguards

`src/splitting.py` supplies 15 outer Leave-One-Participant-Out splits and five inner `GroupKFold` splits by participant. The dataset has 15 eligible participants; the assignment's anticipated 12 does not match the data, so all 15 are evaluated. Each model tunes only on the outer training participants, refits its selected pipeline on those training rows, and predicts the held-out participant once. Split assertions check participant separation, complete held-out coverage, and participant/trial integrity. The evaluator also verifies prediction completeness and unique `window_id` values.

Inner model selection uses accuracy. LR uses median imputation, `StandardScaler`, and one-vs-rest `LogisticRegression(solver="liblinear")` with `C = [0.1, 1.0, 10.0]`, `max_iter=1000`, and `tol=1e-3`. The explicit one-vs-rest wrapper is required because this scikit-learn version's `liblinear` solver does not directly support multiclass targets. RF uses median imputation and a fixed-seed Random Forest without scaling. Its four configurations vary `n_estimators` (50/100), `max_depth` (10/20), and `min_samples_leaf` (1/5). The estimator seed is 42.

Grid search runs up to five inner fits in parallel; individual estimators use one worker to avoid nested oversubscription.

Macro-F1 and balanced accuracy use the global sorted class order. Any class absent from a fold's truth labels is assigned zero recall/F1 for consistent comparison. The actual dataset has all seven classes in every participant fold. Pooled scores are calculated from concatenated held-out predictions, not by averaging participant scores.

## Generated files

`results/tables/` contains, for `dummy`, `lr`, and `rf`:

- `clf_<model>_full_participant_metrics.csv`: one metric/configuration row per held-out participant.
- `clf_<model>_full_pooled_metrics.csv`: pooled scores from all held-out predictions.
- `clf_<model>_full_predictions.csv`: one prediction per held-out window with participant and trial identifiers.

The results notebook additionally writes LR/RF participant summaries, pooled summaries, and `clf_full_pooled_comparison.csv` in `results/tables/` (using `_participant_summary.csv` and `_pooled_summary.csv`, so it does not overwrite the detailed evaluation outputs). It writes `fig_clf_confusion_lr_full.png` / `fig_clf_confusion_rf_full.png` in `results/figures/`.

## Verification and remaining coordination

The final suite passed: 88 tests. New evaluation tests cover participant holdout coverage, inner-validation separation, identifier exclusion, missing-value handling, invalid inner split counts, and regenerating summaries/figures from predictions. The dummy, LR, and RF evaluations each completed all 15 folds and saved 14,504 held-out predictions. The results notebook was executed successfully and regenerated both confusion figures and all summary tables.

Observed pooled outer-fold results were LR macro-F1 0.868437 / balanced accuracy 0.861206 and RF macro-F1 0.876452 / balanced accuracy 0.861860. Participant-level macro-F1 ranges were 0.6406-0.9389 (LR) and 0.8080-0.9327 (RF). Mean outer-fold evaluation runtimes were 160.9 seconds (LR) and 137.5 seconds (RF); per-fold runtime is saved in each detailed participant-metrics CSV. These are descriptive internal results, not evidence of external validation or statistical significance.

This handoff does not merge branches, push changes, create tags, or upload data. The pre-break freeze, shared-drive backup, and any integration with teammates' work still require team coordination and explicit authorization.
