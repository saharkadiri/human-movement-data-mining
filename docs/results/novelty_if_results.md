# Isolation Forest Novelty Detection Results

## 1. Introduction

This report presents the Isolation Forest experiments for P5-02, P5-03, and P5-04. The experiments assess whether a movement window from an activity excluded from training receives a more anomalous score than windows from the six activities treated as known. The full-feature representation uses the 378 movement predictors. The reduced representation applies fold-local PCA retaining 95% of training variance before fitting the same Isolation Forest configuration.

The task is binary novelty detection: flag a window as known or unknown. The detector does not identify which excluded activity produced an unknown score.

## Run summary

The completed run evaluated all 105 held-out participant × excluded-activity cases for each representation. Mean AUROC was 0.5990 with full features and 0.6203 with PCA; mean sensitivity was 0.1266 and 0.2080, and mean held-out test FPR was 0.0465 and 0.0471, respectively. The results are descriptive; the 95% intervals use 2,000 participant bootstrap resamples with seed 42. PCA retained 89–103 components across final outer fits and 86–102 across inner calibration fits.

Dataset: `features_v2.csv`; content fingerprint `8c9be0cb0847fc597e5563626be932b5f7d939f8bb0f834fcf8f8782777a2c6e`; byte-level SHA-256 `ec85c5643c733722b5ffa06f6661e1eb4b17333586e8832ddd8a67d323217ab2`; 12,114 rows and 378 predictors.

## 2. Experimental protocol

The experiment follows the agreed [Novelty Detection Protocol](../docs/novelty_protocol.md), decisions D10 and D11 in [the decision log](../docs/decisions.md), and uses `data/features/features_v2.csv` (12,114 windows, 15 participants, seven activities, 378 predictors). Predictor selection uses `get_predictor_columns()` so participant, trial, activity, activity-flag, and other metadata columns are not model inputs.

Each of the seven activities—`ball_toss`, `cutting`, `jump`, `lift_weight`, `normal_walk`, `squats`, and `stairs`—is excluded in turn. For each excluded activity, all windows of that activity are removed from all training-side operations. Leave-One-Participant-Out evaluation holds out each participant once, giving 15 × 7 = 105 participant/activity cases per representation. The held-out participant's known and excluded-activity windows form the test set.

For each case, the 14 outer-training participants' known-activity windows are split into five participant-grouped calibration folds. Each fold fits fresh preprocessing and a fresh detector on four groups, then scores the fifth group's known windows. These out-of-fold scores calibrate the operating threshold. A final fresh preprocessing pipeline and detector are fitted on all 14 outer-training participants' known windows and score the held-out participant.

For full features, preprocessing is median imputation without scaling. For PCA, median imputation, standardisation, and `PCA(n_components=0.95)` are fitted inside each inner calibration fit and again for the final outer fit. The component count is selected independently from each fit's training data. Across final outer fits, the saved count ranges from 89 to 103 components (median 96); inner calibration fits range from 86 to 102.

Isolation Forest uses `n_estimators=200`, `max_samples=256`, `max_features=1.0`, and `random_state=42`; `contamination` remains at its default. Anomaly scores are `-score_samples(X)`, with larger values meaning more anomalous. No built-in `predict()` decision is used.

Calibration assigns every scored window from participant *p* weight `1/n_p`, so each participant has equal total weight. The threshold is the smallest observed score for which cumulative weight at or below the score reaches 95% of total weight. A window is flagged only when its score is strictly greater than the threshold; ties remain classified as known. The threshold is applied unchanged to test data. The protocol's calibration target is 5% weighted false-positive rate; achieved test FPR is reported separately and is not forced to 5%.

Known test windows have binary label 0 and excluded-activity windows label 1. AUROC uses the continuous anomaly scores; sensitivity is the fraction of unknown windows scoring above the calibrated threshold; test FPR is the fraction of known windows scoring above it. Reported intervals are 95% percentile intervals from 2,000 participant bootstrap resamples with seed 42, calculated separately by representation and excluded activity. These intervals describe variability across participants, not uncertainty from independent windows.

## 3. Results using full features

Across the 105 cases, mean AUROC was **0.5990**, mean sensitivity **0.1266**, and mean test FPR **0.0465**. The average calibrated weighted FPR was **0.04994**; case thresholds ranged from 0.5098 to 0.5415 and calibration FPR ranged from 0.04983 to 0.05000. The overall intervals below bootstrap participants after averaging each participant's seven activity cases.

| Metric | Mean | 95% participant-bootstrap interval |
|---|---:|---:|
| AUROC | 0.5990 | [0.5868, 0.6120] |
| Sensitivity at calibrated threshold | 0.1266 | [0.1052, 0.1467] |
| Held-out test FPR | 0.0465 | [0.0348, 0.0600] |
| Calibration weighted FPR | 0.04994 | — |
| Mean participant calibration FPR | 0.04994 | — |

*Table 1. Overall full-feature case means and participant-bootstrap intervals. The two calibration FPR summaries are equal here because each participant has unit total calibration weight.*

Performance varied substantially by excluded activity (Table 4). `jump` had the highest mean AUROC (0.9516) and sensitivity (0.5863). `cutting` also had AUROC above 0.8, but mean sensitivity was 0.1720. `ball_toss`, `squats`, and `stairs` had low AUROC and zero mean sensitivity at the operating threshold. `lift_weight` illustrates that AUROC ranking and threshold performance differ: mean AUROC was 0.7136, while mean sensitivity was 0.0010.

Participant averages across the seven excluded-activity cases also varied (Table 3). Mean AUROC ranged from 0.5633 for BT10 to 0.6589 for BT08. Mean sensitivity ranged from 0.0437 for BT11 to 0.2115 for BT02; mean test FPR ranged from 0.0094 for BT17 to 0.1104 for BT02. These are averages over seven repeated scenarios for each participant, not seven independent participant observations.

| Held-out participant | Full AUROC | PCA AUROC | Full sensitivity | PCA sensitivity | Full test FPR | PCA test FPR |
|---|---:|---:|---:|---:|---:|---:|
| BT01 | 0.600 | 0.658 | 0.170 | 0.472 | 0.057 | 0.169 |
| BT02 | 0.579 | 0.598 | 0.211 | 0.272 | 0.110 | 0.087 |
| BT03 | 0.630 | 0.617 | 0.141 | 0.230 | 0.066 | 0.084 |
| BT06 | 0.620 | 0.652 | 0.116 | 0.210 | 0.052 | 0.055 |
| BT07 | 0.573 | 0.603 | 0.113 | 0.181 | 0.039 | 0.022 |
| BT08 | 0.659 | 0.653 | 0.153 | 0.178 | 0.046 | 0.016 |
| BT09 | 0.600 | 0.621 | 0.109 | 0.167 | 0.028 | 0.018 |
| BT10 | 0.563 | 0.551 | 0.103 | 0.150 | 0.039 | 0.031 |
| BT11 | 0.593 | 0.600 | 0.044 | 0.136 | 0.017 | 0.028 |
| BT12 | 0.596 | 0.697 | 0.112 | 0.153 | 0.040 | 0.010 |
| BT13 | 0.578 | 0.617 | 0.131 | 0.226 | 0.034 | 0.029 |
| BT14 | 0.581 | 0.620 | 0.176 | 0.242 | 0.084 | 0.085 |
| BT15 | 0.590 | 0.575 | 0.149 | 0.182 | 0.047 | 0.030 |
| BT16 | 0.588 | 0.613 | 0.115 | 0.163 | 0.030 | 0.028 |
| BT17 | 0.633 | 0.631 | 0.056 | 0.158 | 0.009 | 0.016 |

*Table 3. Participant means across the seven excluded-activity cases. Values are descriptive averages, not participant-level model fits pooled across activities.*

## 4. Results using PCA-reduced features

Across the 105 PCA cases, mean AUROC was **0.6203**, mean sensitivity **0.2080**, and mean test FPR **0.0471**. The average calibrated weighted FPR was **0.04994**; case thresholds ranged from 0.4845 to 0.4966 and calibration FPR ranged from 0.04982 to 0.05000.

| Metric | Mean | 95% participant-bootstrap interval |
|---|---:|---:|
| AUROC | 0.6203 | [0.6030, 0.6383] |
| Sensitivity at calibrated threshold | 0.2080 | [0.1749, 0.2556] |
| Held-out test FPR | 0.0471 | [0.0281, 0.0695] |
| Calibration weighted FPR | 0.04994 | — |
| Mean participant calibration FPR | 0.04994 | — |

*Table 2. Overall PCA case means and participant-bootstrap intervals.*

The PCA activity pattern was mixed. `jump` remained the easiest activity to detect (mean AUROC 0.9537, sensitivity 0.7171). Mean sensitivity for `cutting`, `lift_weight`, and `normal_walk` was higher than with full features, but remained between 0.1226 and 0.2883. Sensitivity remained near zero for `ball_toss` and `squats`; for `stairs` it was 0.0732 with high participant variability. PCA did not make all excluded activities detectable at the calibrated operating point.

Participant averages ranged from 0.5506 AUROC (BT10) to 0.6966 (BT12). Mean sensitivity ranged from 0.1358 (BT11) to 0.4722 (BT01), and mean test FPR from 0.0104 (BT12) to 0.1687 (BT01). As with the full representation, these summaries average the seven scenarios for a participant.

## 5. Comparison between full features and PCA

The overall mean AUROC was 0.0214 higher with PCA, and mean sensitivity was 0.0814 higher. Mean test FPR was 0.0006 higher. Across the 105 matched participant/activity cases, PCA AUROC was higher in 60 and lower in 45; PCA sensitivity was higher in 60, lower in 4, and tied in 41. Test FPR was higher with PCA in 49 cases, lower in 52, and tied in 4. These counts and mean differences are descriptive paired comparisons; no significance test is reported here.

By activity, PCA improved mean AUROC for `ball_toss`, `jump`, `squats`, and `stairs`, while full features had higher mean AUROC for `cutting`, `lift_weight`, and `normal_walk`. PCA sensitivity was higher for every activity, although the gains for `ball_toss` and `squats` were very small and their sensitivity remained near zero. The associated FPR means were similar, but participant-level FPR variability was wider for PCA. The results therefore suggest that PCA preserved useful novelty-ranking information for some activities and improved threshold sensitivity in several scenarios, but they do not establish that PCA is generally superior.

| Excluded activity | Unknown test windows across 15 participants | Full AUROC | PCA AUROC | Full sensitivity | PCA sensitivity | Full test FPR | PCA test FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ball_toss` | 843 | 0.2778 [0.2240, 0.3334] | 0.3690 [0.3152, 0.4200] | 0.0000 [0.0000, 0.0000] | 0.0010 [0.0000, 0.0030] | 0.0485 | 0.0489 |
| `cutting` | 976 | 0.8136 [0.7674, 0.8536] | 0.7874 [0.7125, 0.8587] | 0.1720 [0.1001, 0.2528] | 0.2883 [0.1491, 0.4355] | 0.0449 | 0.0474 |
| `jump` | 2,942 | 0.9516 [0.9422, 0.9613] | 0.9537 [0.9353, 0.9690] | 0.5863 [0.4853, 0.6842] | 0.7171 [0.6499, 0.7857] | 0.0433 | 0.0450 |
| `lift_weight` | 3,168 | 0.7136 [0.6540, 0.7679] | 0.6626 [0.6106, 0.7107] | 0.0010 [0.0000, 0.0023] | 0.1226 [0.0894, 0.1555] | 0.0450 | 0.0474 |
| `normal_walk` | 3,078 | 0.7237 [0.6966, 0.7519] | 0.6992 [0.6669, 0.7318] | 0.1266 [0.0920, 0.1625] | 0.2507 [0.2027, 0.3029] | 0.0477 | 0.0440 |
| `squats` | 645 | 0.2594 [0.2181, 0.3063] | 0.3723 [0.3306, 0.4159] | 0.0000 [0.0000, 0.0000] | 0.0028 [0.0000, 0.0071] | 0.0491 | 0.0498 |
| `stairs` | 462 | 0.4530 [0.4250, 0.4811] | 0.4980 [0.4430, 0.5779] | 0.0000 [0.0000, 0.0000] | 0.0732 [0.0021, 0.2087] | 0.0470 | 0.0473 |

*Table 4. Per-activity means and 95% participant-bootstrap intervals for AUROC and sensitivity. Test FPR entries are means. Each activity has 15 held-out participant cases; unknown supports sum to the dataset's 12,114 windows across the seven one-at-a-time scenarios.*

## 6. Discussion

Isolation Forest's performance depends strongly on which activity is excluded. `jump` was consistently separable by score ranking and had the strongest threshold sensitivity for both representations. In contrast, `ball_toss` and `squats` were difficult to distinguish from known activities by these scores. Low sensitivity for `lift_weight` despite moderate AUROC shows that ranking quality does not necessarily translate into high detection at a threshold calibrated to a 5% training-side false-alarm target.

The calibration weighted FPR is close to 5% by construction. The held-out test FPR is an outcome: its mean was 4.65% for full features and 4.71% for PCA, with considerable case-level variation. It should not be interpreted as guaranteed to equal the calibration target for a new participant.

The project objective is to detect that a window belongs to an activity absent from training. This experiment does not classify that window as `stairs`, `jump`, or another specific activity after flagging it. Low or moderate AUROC and sensitivity for several activities indicate that an unknown activity may still be scored as familiar under these fixed settings.

The evaluation uses active windows from `features_v2`; it does not establish performance on idle or transitional windows that a deployed system might encounter. There are 15 participants, and supports are imbalanced: for example, `stairs` has 6–54 unknown test windows per held-out participant, while `jump` has 115–273. Small supports make individual sensitivity values coarse. The repeated 105 cases are not 105 independent participants. Finally, this report is descriptive: it does not perform the paired Wilcoxon/Holm analysis assigned to P5-09, and no representation-level superiority claim is made.

## 7. Conclusion

Under the agreed LOPO and participant-balanced calibration protocol, Isolation Forest achieved mean AUROC 0.5990 with full features and 0.6203 with PCA. Mean sensitivity at the calibrated threshold was low (0.1266 and 0.2080), while mean test FPR was close to the 5% calibration target (0.0465 and 0.0471). `jump` was the clearest unknown activity; `ball_toss` and `squats` were particularly difficult at the selected operating point. PCA improved average sensitivity but did not improve every activity or participant and introduced greater test-FPR variability. These results support activity-dependent novelty detection, not identification of the unknown activity, and do not establish a statistically significant winner between representations.
