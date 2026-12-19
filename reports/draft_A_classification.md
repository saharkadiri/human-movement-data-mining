# Draft A: Participant-independent classification

## Objective and data

This phase compares Logistic Regression (LR) and Random Forest (RF) for activity classification using the existing `features_v1.csv`. The verified local dataset contains 14,504 windows from 15 participants and 947 participant/trial combinations, with seven activity classes and 378 numeric predictors. `activity_label` is the target; identifiers, annotations, and all other metadata are excluded from predictors. Two undefined acceleration correlations are median-imputed inside each fitted pipeline.

## Evaluation and leakage safeguards

Each model uses nested evaluation: 15 outer Leave-One-Participant-Out folds and five inner `GroupKFold` splits grouped by participant. Hyperparameters are selected with macro-F1 using outer-training participants only. The selected pipeline is refit on all outer-training rows and predicts the held-out participant once. Split assertions check participant separation and participant/trial integrity; saved outputs confirm that every participant is held out once and each of the 14,504 windows is predicted once.

LR uses median imputation, `StandardScaler`, and multinomial `LogisticRegression(solver="lbfgs")` from `src/classifiers.py`, with `C = [0.1, 1.0, 10.0]`, `max_iter=5000`, `tol=1e-4`, and seed 42. The PCA pipeline uses the identical classifier (decision D15). RF uses median imputation and a fixed-seed forest without scaling, tuning four configurations across `n_estimators` (50/100), `max_depth` (10/20), and `min_samples_leaf` (1/5). Both use macro-F1 and balanced accuracy for reporting.

## Observed results

Pooled outer-fold scores, calculated from concatenated held-out predictions, were:

| Model | Macro-F1 | Balanced accuracy |
|---|---:|---:|
| LR | 0.8632 | 0.8568 |
| RF | 0.8765 | 0.8620 |

Across participants, LR macro-F1 ranged from 0.6187 to 0.9389; RF ranged from 0.8079 to 0.9327. RF's pooled macro-F1 was numerically higher in this run, while balanced accuracy was similar. This is a descriptive comparison only; it does not establish a statistically significant difference or external generalization beyond the evaluated participants.

LR selected `C=0.1` in 10 folds, `C=1.0` in three folds, and `C=10.0` in two folds. RF selected 100 trees, depth 20, and minimum leaf size 1 in all 15 folds. Mean outer-fold evaluation runtimes were 191.6 seconds (LR) and 178.4 seconds (RF).

## Limitations and next steps

The assignment anticipated 12 participants, but the verified dataset and project split implementation support 15; all 15 were evaluated. Results are internal participant-independent validation on this feature set. Next steps are external validation on the reserved Phase 3 data, class-wise review of the saved confusion matrices, and coordination before any shared-drive backup or project freeze.

## P4-03 final full-feature results and hardest activities

### Scope and evaluation

The principal P4-03 table is [`clf_final_full.csv`](../results/tables/clf_final_full.csv). It reports full-feature Logistic Regression (LR) and Random Forest (RF) classification on `features_v2`: 12,114 active windows, 378 movement predictors, and 15 participants. Each participant is held out once in outer leave-one-participant-out (LOPO) evaluation. The other 14 participants form the training set; five participant-grouped inner folds select hyperparameters using macro-F1. Active-fraction columns are metadata, not predictors. No PCA transformation is used.

There are 30 participant-model rows: 15 for LR and 15 for RF. The CSV contains fold-level metrics, selected parameters, participant IDs, and fold sizes. The results table includes a readable `model` identifier. The original LR and RF experiments were not rerun for this deliverable.

### Overall results

| Model | Mean participant macro-F1 (SD) | Pooled macro-F1 | Pooled balanced accuracy |
|---|---:|---:|---:|
| Logistic Regression (LR) | 0.896779 (0.054496) | 0.898961 | 0.900599 |
| Random Forest (RF) | 0.883462 (0.048452) | 0.889016 | 0.871726 |
| Dummy most-frequent baseline | 0.058796 (0.003489) | 0.059229 | 0.142857 |

The mean participant score averages the 15 outer-fold scores. The pooled score is calculated after combining held-out predictions; these summaries are distinct. The dummy baseline predicts the most frequent training activity in each participant fold. Its v2 predictions cover all 12,114 unique windows and all 15 participants.

### Fold results by held-out participant

| Held-out participant | LR macro-F1 | RF macro-F1 | LR balanced accuracy | RF balanced accuracy |
|---|---:|---:|---:|---:|
| BT01 | 0.796988 | 0.921963 | 0.796960 | 0.913049 |
| BT02 | 0.853195 | 0.839179 | 0.842470 | 0.849503 |
| BT03 | 0.829962 | 0.850116 | 0.859663 | 0.848133 |
| BT06 | 0.981186 | 0.933685 | 0.989487 | 0.910111 |
| BT07 | 0.902604 | 0.802007 | 0.879022 | 0.790579 |
| BT08 | 0.833668 | 0.923421 | 0.892597 | 0.948808 |
| BT09 | 0.907706 | 0.876531 | 0.904797 | 0.870012 |
| BT10 | 0.917852 | 0.939306 | 0.937621 | 0.932645 |
| BT11 | 0.875155 | 0.807981 | 0.851992 | 0.773398 |
| BT12 | 0.959985 | 0.913877 | 0.948861 | 0.889057 |
| BT13 | 0.939341 | 0.870534 | 0.921513 | 0.851897 |
| BT14 | 0.949061 | 0.957493 | 0.963565 | 0.966688 |
| BT15 | 0.890258 | 0.880469 | 0.900475 | 0.873726 |
| BT16 | 0.953597 | 0.896080 | 0.973728 | 0.888966 |
| BT17 | 0.861122 | 0.839283 | 0.867152 | 0.825626 |

### Per-activity results and hardest activities

| Activity | Support | LR F1 | RF F1 | Largest LR confusion | Largest RF confusion |
|---|---:|---:|---:|---|---|
| ball_toss | 843 | 0.907216 | 0.899387 | lift_weight (51) | lift_weight (93) |
| cutting | 976 | 0.975078 | 0.967300 | normal_walk (19) | normal_walk (45) |
| jump | 2,942 | 0.989127 | 0.988451 | ball_toss (15) | lift_weight (16) |
| lift_weight | 3,168 | 0.894189 | 0.907068 | squats (328) | squats (130) |
| normal_walk | 3,078 | 0.988801 | 0.982212 | jump (12), stairs (12) | jump (25) |
| squats | 645 | 0.619699 | 0.535549 | lift_weight (182) | lift_weight (329) |
| stairs | 462 | 0.918618 | 0.943144 | lift_weight (32) | normal_walk (23) |

Squats is the weakest activity for both models. Squat windows are most often mistaken for `lift_weight`; the reverse confusion also occurs. Detailed counts are in [`clf_hardest_confusion_counts.csv`](../results/tables/clf_hardest_confusion_counts.csv) and class metrics are in [`clf_hardest_per_class.csv`](../results/tables/clf_hardest_per_class.csv). The pooled confusion matrices are shown below.

![LR and RF pooled held-out confusion matrices](../results/figures/fig_clf_hardest_confusion.png)

### Sensitivity comparison: v1 and v2

The v1 run uses all 14,504 windows; the final v2 run uses 12,114 windows after D14 active-window filtering. These are observed results under the two dataset versions, not a claim that filtering alone caused every score change.

| Model | Mean participant macro-F1 v1 | Mean participant macro-F1 v2 | Change | Pooled macro-F1 v1 | Pooled macro-F1 v2 | Pooled balanced accuracy v1 | Pooled balanced accuracy v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR | 0.865290 | 0.896779 | +0.031489 | 0.871189 | 0.898961 | 0.870110 | 0.900599 |
| RF | 0.868722 | 0.883462 | +0.014740 | 0.876523 | 0.889016 | 0.861975 | 0.871726 |

The complete sensitivity and per-class v1/v2 files are [`sensitivity_v1_vs_v2.csv`](../results/tables/sensitivity_v1_vs_v2.csv) and [`per_class_f1_v1_vs_v2.csv`](../results/tables/per_class_f1_v1_vs_v2.csv).

### Model settings and column meanings

- **LR:** shared D15 Logistic Regression (`lbfgs`, `max_iter=5000`, `tol=1e-4`), with `C` selected from `{0.1, 1.0, 10.0}` inside training folds.
- **RF:** seed 42 and the approved four-configuration grid. The saved outer folds selected 100 trees, depth 20, and minimum leaf size 1 in all 15 folds.
- Median imputation is fitted within each training pipeline; LR also uses a training-fitted standard scaler. Held-out participants are excluded from training and inner model selection.
- `macro_f1` is the macro-averaged F1 for an outer held-out participant. `balanced_accuracy` is that participant's mean class recall. `inner_best_score` is the best inner grouped-CV macro-F1. `runtime_seconds` records the outer experiment runtime. `n_test_windows` and `n_training_participants` give fold sizes. `best_params` and model-specific columns record selected settings. `model` identifies LR or RF; `model_name` preserves the source value. Participant-list columns retain the participants recorded by evaluation.

### Provenance

The combined table was checked against the existing LR and RF participant-metric files. All 30 source records match, with no duplicate model-participant pairs. The final table adds the readable `model` column. Dataset comparison details, including the localized v1 difference excluded by D14 and checksum caveats, are in [`clf_final_full_provenance.md`](../results/tables/clf_final_full_provenance.md). The v2 dummy outputs and run log are [`clf_dummy_full_participant_metrics.csv`](../results/tables/clf_dummy_full_participant_metrics.csv), [`clf_dummy_full_pooled_metrics.csv`](../results/tables/clf_dummy_full_pooled_metrics.csv), [`clf_dummy_full_predictions.csv`](../results/tables/clf_dummy_full_predictions.csv), and [`run_v2_dummy.txt`](../results/logs/run_v2_dummy.txt).
