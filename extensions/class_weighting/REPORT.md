# RF balanced class-weighting extension

## Motivation

Squats was the hardest activity, often confused with lift_weight.

## Method

The RF-only analysis keeps the project model and nested LOPO design unchanged
and sets `class_weight='balanced'`. Evaluation is LOPO on the 15 training
participants; an external Phase 3 test is future work.

## Pre-registered rule

The preregistered rule (`D20a_rules.md`) adopts balanced weights if the mean
per-participant macro-F1 is not lower by more than 0.005 and pooled squats F1
improves by at least 0.05. RF met both conditions (+0.0140 and +0.0558) and was
adopted. Balanced Logistic Regression was tested under the same rule and not adopted
(macro-F1 0.897 before and after, pooled squats F1 0.620 to 0.610); the Holm family
covers both models.

## RF before/after

| Metric | Unweighted RF | Balanced RF |
|---|---:|---:|
| Mean per-participant macro-F1 | 0.883462 | 0.897462 |
| Mean per-participant balanced accuracy | 0.875480 | 0.902306 |
| Pooled squats F1 | 0.535549 | 0.591304 |

Pooled per-class RF F1:

| Activity | Unweighted | Balanced |
|---|---:|---:|
| ball_toss | 0.899387 | 0.905973 |
| cutting | 0.967300 | 0.961378 |
| jump | 0.988451 | 0.985863 |
| lift_weight | 0.907068 | 0.894929 |
| normal_walk | 0.982212 | 0.982650 |
| squats | 0.535549 | 0.591304 |
| stairs | 0.943144 | 0.960526 |

## Squats/lift_weight confusions

Unweighted: 329 squats windows predicted as lift_weight; 130 lift_weight
windows predicted as squats. Balanced: 211 squats windows predicted as
lift_weight; 307 lift_weight windows predicted as squats.

## Trade-off

Lift_weight pooled F1 decreased from 0.907068 to 0.894929, while squats pooled
F1 increased from 0.535549 to 0.591304.

## Tests

RF macro-F1 paired test: p=0.187622 raw and p_holm=0.375244. RF squats F1
paired test: p=0.083252 raw and p_holm=0.166503. Thus, the tests were not
significant after Holm correction: this is a consistent trend, not a proven gain.

## Regression check

The RF-only regression check is retained in `tests/regression_check.csv`.

## Adoption

RF balanced class weighting is adopted.

RUN COMPLETE
