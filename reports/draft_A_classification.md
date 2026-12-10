# Draft A: Participant-independent classification

## Objective and data

This phase compares Logistic Regression (LR) and Random Forest (RF) for activity classification using the existing `features_v1.csv`. The verified local dataset contains 14,504 windows from 15 participants and 947 participant/trial combinations, with seven activity classes and 378 numeric predictors. `activity_label` is the target; identifiers, annotations, and all other metadata are excluded from predictors. Two undefined acceleration correlations are median-imputed inside each fitted pipeline.

## Evaluation and leakage safeguards

Each model uses nested evaluation: 15 outer Leave-One-Participant-Out folds and five inner `GroupKFold` splits grouped by participant. Hyperparameters are selected with macro-F1 using outer-training participants only. The selected pipeline is refit on all outer-training rows and predicts the held-out participant once. Split assertions check participant separation and participant/trial integrity; saved outputs confirm that every participant is held out once and each of the 14,504 windows is predicted once.

LR uses median imputation, `StandardScaler`, and one-vs-rest `LogisticRegression(solver="liblinear")`, with `C = [0.1, 1.0, 10.0]`. This explicit one-vs-rest wrapper is needed because the installed scikit-learn version's `liblinear` solver does not directly handle multiclass targets. RF uses median imputation and a fixed-seed forest without scaling, tuning four configurations across `n_estimators` (50/100), `max_depth` (10/20), and `min_samples_leaf` (1/5). Both use macro-F1 and balanced accuracy for reporting.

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
