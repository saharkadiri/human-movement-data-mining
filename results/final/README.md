# Results explained

## Scope and evaluation

The principal P4-03 table is [`clf_final_full.csv`](clf_final_full.csv). It
reports full-feature LR and RF classification on `features_v2`: 12,114 active
windows, 378 movement predictors, and 15 participants. Each participant is
held out once in outer leave-one-participant-out (LOPO) evaluation. The other
14 participants form the training set; five participant-grouped inner folds
select hyperparameters using macro-F1. The active-fraction columns are
metadata, not predictors. No PCA transformation is used.

There are 30 participant-model rows: 15 for LR and 15 for RF. The CSV contains
the fold-level metrics, selected parameters, participant IDs, and fold sizes.
The original combined table at [`../tables/clf_final_full.csv`](../tables/clf_final_full.csv)
is retained. The final copy adds an uppercase `model` identifier and does not
rerun either experiment.

## Overall results

| Model | Mean participant macro-F1 (SD) | Pooled macro-F1 | Pooled balanced accuracy |
|---|---:|---:|---:|
| Logistic Regression (LR) | 0.896779 (0.054496) | 0.898961 | 0.900599 |
| Random Forest (RF) | 0.883462 (0.048452) | 0.889016 | 0.871726 |

The mean participant score is the average of the 15 outer-fold scores. The
pooled score is calculated after combining all held-out predictions; these
are different summaries and are shown separately.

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

## Per-activity results and confusions

| Activity | Support | LR F1 | RF F1 | Largest LR confusion | Largest RF confusion |
|---|---:|---:|---:|---|---|
| ball_toss | 843 | 0.907216 | 0.899387 | lift_weight (51) | lift_weight (93) |
| cutting | 976 | 0.975078 | 0.967300 | normal_walk (19) | normal_walk (45) |
| jump | 2,942 | 0.989127 | 0.988451 | ball_toss (15) | lift_weight (16) |
| lift_weight | 3,168 | 0.894189 | 0.907068 | squats (328) | squats (130) |
| normal_walk | 3,078 | 0.988801 | 0.982212 | jump (12), stairs (12) | jump (25) |
| squats | 645 | 0.619699 | 0.535549 | lift_weight (182) | lift_weight (329) |
| stairs | 462 | 0.918618 | 0.943144 | lift_weight (32) | normal_walk (23) |

`Squats` is the weakest activity for both models. Squat windows are most often
mistaken for `lift_weight`, and the reverse confusion also occurs. The
[hardest-activities folder](hardest_activities/) contains the per-class CSV,
all confusion counts, and this pooled confusion-matrix image:

![LR and RF pooled held-out confusion matrices](hardest_activities/confusion_matrices.png)

## Sensitivity comparison: v1 and v2

The v1 run uses all 14,504 windows; the final v2 run uses 12,114 windows after
D14 active-window filtering. These are observed results under the two dataset
versions, not a claim that filtering alone caused every score change.

| Model | Mean participant macro-F1 v1 | Mean participant macro-F1 v2 | Change | Pooled macro-F1 v1 | Pooled macro-F1 v2 | Pooled balanced accuracy v1 | Pooled balanced accuracy v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR | 0.865290 | 0.896779 | +0.031489 | 0.871189 | 0.898961 | 0.870110 | 0.900599 |
| RF | 0.868722 | 0.883462 | +0.014740 | 0.876523 | 0.889016 | 0.861975 | 0.871726 |

The full sensitivity and per-class v1/v2 files are
[`sensitivity_v1_vs_v2.csv`](../tables/sensitivity_v1_vs_v2.csv) and
[`per_class_f1_v1_vs_v2.csv`](../tables/per_class_f1_v1_vs_v2.csv).

## Model settings

- **LR:** shared D15 Logistic Regression (`lbfgs`, `max_iter=5000`,
  `tol=1e-4`), with `C` selected from `{0.1, 1.0, 10.0}` inside the training
  folds.
- **RF:** seed 42 and the approved four-configuration grid. The saved outer
  folds selected 100 trees, depth 20, and minimum leaf size 1 in all 15 folds.
- Median imputation is fitted within each training pipeline; LR also uses a
  training-fitted standard scaler. Held-out participants are excluded from
  training and inner model selection.

## Column definitions

- `macro_f1`: macro-F1 for the outer held-out participant.
- `balanced_accuracy`: mean class recall for the outer held-out participant.
- `inner_best_score`: best inner grouped-CV score, selected by macro-F1.
- `runtime_seconds`: recorded runtime for that participant's outer experiment.
- `n_test_windows`: held-out window count; `n_training_participants` records
  the training participant count.
- `best_params` and model-specific columns record selected hyperparameters;
  `model` is the readable LR/RF identifier, while `model_name` preserves the
  source-table value.
- `training_participants` and `inner_validation_participants` preserve the
  participant IDs recorded by the evaluation output.

## Provenance

The table was checked against the existing LR and RF participant-metric
files. All 30 source records match, with no duplicate model-participant pairs.
Dataset comparison notes, including the localized v1 difference excluded by
D14 and checksum caveats, are in
[`../tables/clf_final_full_provenance.md`](../tables/clf_final_full_provenance.md).
