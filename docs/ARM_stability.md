# P5-10 — ARM Rule Stability Deliverable Report

## 1. Existing Implementation Inspected

The following existing files were inspected prior to implementation, without modifying them or rerunning ARM mining:

- `src/association_rules.py` — specifically `calculate_rule_metrics()`, `select_top_rules()`, `heldout_rule_metrics()`, and the aggregation logic in `run_analysis()`.
- `results/tables/arm_top_rules.csv` — 19 pre-selected rules across the 7 activities.
- `results/tables/arm_rule_stability.csv` — 702 aggregated rule rows across the 15 Leave-One-Participant-Out (LOPO) folds.
- `results/tables/arm_rules_by_fold.csv` — 7,465 fold-level rule rows covering all 15 unique participants (`BT01`, `BT02`, `BT03`, `BT06`, `BT07`, `BT08`, `BT09`, `BT10`, `BT11`, `BT12`, `BT13`, `BT14`, `BT15`, `BT16`, `BT17`).

**Consistency check:** All stored metrics in `arm_top_rules.csv` and `arm_rule_stability.csv` match the exact aggregations recomputed from `arm_rules_by_fold.csv` within a tolerance of `1e-12`. No inconsistencies were found between the source code and the CSV files.

## 2. Selection of the Seven Representative Rules

The existing `select_top_rules()` function applies the project's criteria-based selection procedure. The new script does not perform a second selection or ranking. Instead, it takes the first already-selected rule for each activity from `arm_top_rules.csv`, preserving the existing ordering.

The existing selection procedure considers:

1. **Stability threshold:** The rule must appear in at least 10 of the 15 training folds (`folds_present >= 10`).
2. **Mean training lift:** Rules are ranked in descending order.
3. **Mean training class coverage:** Used as a secondary ranking criterion.
4. **Non-overlapping antecedent items:** Avoids selecting rules with overlapping antecedent features within the same activity.

Exactly one representative rule is selected for each activity:

- `stairs`
- `squats`
- `ball_toss`
- `cutting`
- `jump`
- `normal_walk`
- `lift_weight`

Held-out performance is never used to rank or select rules. Held-out participants remain an independent evaluation set.

This is a criteria-based selection, not proof that the selected rules are statistically significantly better than alternative rules. No statistical significance test was performed to compare competing association rules.

## 3. Output Path

The final deliverable is:

`results/tables/rules_stability.csv`

It contains exactly **7 rows and 17 columns**, representing one selected rule per activity.

## 4. Final CSV Columns

The output contains the following groups of columns.

**Rule identification:**

- `activity`
- `rule`
- `antecedent`
- `consequent`

**Stability:**

- `folds_present`
- `recurrence_percent`
- `stable`
- `stability_status`

**Training performance:**

- `mean_training_support`
- `mean_training_confidence`
- `mean_training_lift`
- `mean_training_class_coverage`

**Held-out performance:**

- `mean_heldout_support`
- `mean_heldout_confidence`
- `mean_heldout_lift`
- `mean_heldout_class_coverage`
- `mean_heldout_precision`

The `stability_status` column provides a descriptive interpretation of recurrence:

- 14/15 or 15/15 folds: `Highly recurrent`
- 10/15 to 13/15 folds: `Less recurrent`

These labels are descriptive and do not introduce a new statistical stability definition.

## 5. Selected Rules and Performance

The following table presents the seven selected association rules and their main training and held-out metrics.

| Activity    | Selected rule                                                                                                             | Recurrence | Training lift | Held-out support | Held-out confidence | Held-out lift |
| ----------- | ------------------------------------------------------------------------------------------------------------------------- | ---------: | ------------: | ---------------: | ------------------: | ------------: |
| stairs      | IF foot_imu_l_accel_x_dominant_frequency=high AND shank_imu_l_accel_x_dominant_frequency=low THEN activity=stairs         |       100% |         12.14 |         0.007789 |              0.4584 |         12.30 |
| squats      | IF shank_imu_r_accel_x_dominant_frequency=very_low AND thigh_imu_l_accel_x_spectral_energy=very_high THEN activity=squats |       100% |          8.85 |         0.023907 |              0.5408 |         10.48 |
| ball_toss   | IF foot_imu_l_accel_magnitude_rms=very_low AND thigh_imu_l_gyro_x_range=very_high THEN activity=ball_toss                 |     73.33% |         13.74 |         0.000097 |              0.5000 |          6.06 |
| cutting     | IF foot_imu_l_accel_magnitude_rms=very_high AND thigh_imu_l_gyro_x_dominant_frequency=low THEN activity=cutting           |     93.33% |         11.28 |         0.013324 |              0.9272 |         11.56 |
| jump        | IF foot_imu_l_accel_magnitude_rms=medium AND thigh_imu_l_accel_x_spectral_energy=very_high THEN activity=jump             |       100% |          4.04 |         0.034763 |              0.9811 |          4.10 |
| normal_walk | IF foot_imu_l_accel_magnitude_rms=very_high AND thigh_imu_l_gyro_x_range=medium THEN activity=normal_walk                 |       100% |          3.52 |         0.042743 |              0.8468 |          3.34 |
| lift_weight | IF foot_imu_l_accel_magnitude_rms=very_low AND thigh_imu_l_accel_x_spectral_energy=very_low THEN activity=lift_weight     |       100% |          3.47 |         0.042048 |              0.9378 |          3.65 |

**Note:** Held-out support and class coverage are averaged over all folds in which the rule was present. Held-out confidence, lift, and precision are averaged only over valid held-out evaluations. Therefore, the denominators are not necessarily the same for all metrics. This is explained in Section 7.

### 5.1 Interpretation of the Selected Rules

Each rule describes a combination of discretized sensor features associated with a particular activity.

- **Stairs:** A high dominant frequency in the left foot acceleration signal combined with a low dominant frequency in the left shank acceleration signal is associated with stair activity.
- **Squats:** Very low dominant frequency in the right shank acceleration signal combined with very high spectral energy in the left thigh acceleration signal is associated with squats.
- **Ball toss:** Very low left foot acceleration magnitude RMS combined with very high left thigh gyroscope range is associated with ball-toss activity.
- **Cutting:** Very high left foot acceleration magnitude RMS combined with low dominant frequency in the left thigh gyroscope signal is associated with cutting.
- **Jump:** Medium left foot acceleration magnitude RMS combined with very high left thigh acceleration spectral energy is associated with jumping.
- **Normal walk:** Very high left foot acceleration magnitude RMS combined with medium left thigh gyroscope range is associated with normal walking.
- **Lift weight:** Very low left foot acceleration magnitude RMS combined with very low left thigh acceleration spectral energy is associated with weight lifting.

These interpretations describe associations in the dataset. They do not establish causal relationships between sensor measurements and activities.

## 6. Validation Results

All validation checks implemented in `src/rules_stability.py` passed.

1. `results/tables/rules_stability.csv` exists and contains exactly 7 rows.
2. Every required activity appears exactly once and in the specified order.
3. Each selected rule matches the first corresponding row in `arm_top_rules.csv`.
4. All copied stability, training, and held-out metric values match the source files within `1e-12`.
5. Fold counts, recurrence percentages, and mean metrics match the fold-level evidence.
6. Held-out aggregation denominators and invalid evaluations were verified per rule.
7. The `ball_toss` limitation is explicitly documented.
8. Existing ARM outputs and `src/association_rules.py` were preserved unchanged.

### 6.1 Per-Rule Verification Summary

| Activity    | Folds present | Recurrence | Stability status | Valid held-out | Invalid held-out | Absent from folds      | Support/coverage denominator | Confidence/lift/precision denominator |
| ----------- | ------------: | ---------: | ---------------- | -------------: | ---------------: | ---------------------- | ---------------------------: | ------------------------------------: |
| stairs      |         15/15 |    100.00% | Highly recurrent |             15 |                0 | None                   |                           15 |                                    15 |
| squats      |         15/15 |    100.00% | Highly recurrent |             15 |                0 | None                   |                           15 |                                    15 |
| ball_toss   |         11/15 |     73.33% | Less recurrent   |              2 |                9 | BT01, BT02, BT08, BT09 |                           11 |                                     2 |
| cutting     |         14/15 |     93.33% | Highly recurrent |             14 |                0 | BT11                   |                           14 |                                    14 |
| jump        |         15/15 |    100.00% | Highly recurrent |             15 |                0 | None                   |                           15 |                                    15 |
| normal_walk |         15/15 |    100.00% | Highly recurrent |             15 |                0 | None                   |                           15 |                                    15 |
| lift_weight |         15/15 |    100.00% | Highly recurrent |             13 |                2 | None                   |                           15 |                                    13 |

## Valid held-out::The antecedent and consequent both occur, so the rule can be evaluated.

## Invalid held-out::The rule exists, but its antecedent never occurs, so confidence, lift and precision cannot be meaningfully calculated.

## Absent from folds :: Rule was not discovered during training of those folds , so there was no rule to evaluate on the held-out participant.

## 7. Held-Out Metric Aggregation Methodology and Denominators

The held-out evaluation follows the existing implementation in `src/association_rules.py`.

The validity condition is:

`valid_heldout = (antecedent_count > 0) and (consequent_count > 0)`

When `valid_heldout == False`, the antecedent never fires on the held-out participant. In this case:

- `heldout_confidence`, `heldout_precision`, and `heldout_lift` are assigned `NaN`.
- `heldout_support` and `heldout_class_coverage` remain numeric `0.0`, provided the activity is present in the held-out participant.

The `run_analysis()` function aggregates the held-out metrics across folds where the rule was present, using `dropna().mean()`.

Consequently, the held-out metrics do not always share the same denominator:

- **Support and class coverage:** Averaged over all folds in which the rule was present, including invalid evaluations where these metrics are zero.
- **Confidence, lift, and precision:** Averaged only over valid held-out evaluations, because invalid evaluations contain `NaN` for these metrics.

This distinction affects two selected rules:

**Ball toss:**

- Support and class coverage are averaged over 11 folds.
- Confidence, lift, and precision are averaged over only 2 valid folds (`BT03` and `BT16`).
- The other 9 folds have invalid held-out evaluations.

**Lift weight:**

- Support and class coverage are averaged over 15 folds.
- Confidence, lift, and precision are averaged over 13 valid folds.
- The evaluations for `BT08` and `BT10` are invalid.

Missing or invalid evaluations are therefore not silently treated as zero for confidence, lift, or precision. The different denominators must be considered when interpreting the aggregated results.

## 8. Limitations and Special Note on Ball Toss

The selected `ball_toss` rule requires particular attention because its recurrence and held-out support are lower than those of the other selected rules.

### 8.1 Lower Recurrence

The selected rule:

`IF foot_imu_l_accel_magnitude_rms=very_low AND thigh_imu_l_gyro_x_range=very_high THEN activity=ball_toss`

appears in 11 out of 15 training folds, corresponding to a recurrence of **73.33%**.

It is absent from the folds holding out `BT01`, `BT02`, `BT08`, and `BT09`.

The rule is retained because it satisfies the existing minimum recurrence criterion of 10 out of 15 folds.

### 8.2 Very Low Held-Out Support

The mean held-out support is approximately **0.000097**, averaged over 11 folds.

The mean held-out class coverage is approximately **0.001181**.

In 9 of the 11 folds where the rule was present, the antecedent never fired on the held-out participant. These participants are:

`BT06`, `BT07`, `BT10`, `BT11`, `BT12`, `BT13`, `BT14`, `BT15`, and `BT17`.

This indicates that the rule is rarely observed in the held-out data.

### 8.3 Caution When Interpreting Confidence and Lift

The mean held-out confidence of **0.5000** and mean held-out lift of **6.0584** are based on only two valid held-out evaluations:

| Participant | Held-out support | Held-out confidence | Held-out lift |
| ----------- | ---------------: | ------------------: | ------------: |
| BT03        |         0.001072 |              1.0000 |       12.1169 |
| BT16        |         0.000000 |              0.0000 |        0.0000 |

These results must be interpreted cautiously because they are based on only two valid evaluations, with very limited rule occurrences.

A high lift does not compensate for very low support. The reported lift does not demonstrate consistently strong generalization across unseen participants.

However, this does not establish statistical insignificance. No statistical significance test comparing the candidate rules was performed.

### 8.4 Lift Weight

The `lift_weight` rule appears in all 15 training folds. However, two held-out evaluations (`BT08` and `BT10`) are invalid.

Consequently, support and class coverage use 15 folds, whereas confidence, lift, and precision use 13 valid folds.

This is another example of why the aggregation denominator must be considered when interpreting held-out metrics.

## 9. Overall Discussion and Conclusion

The P5-10 analysis evaluates the stability of selected association rules across 15 Leave-One-Participant-Out folds.

Six of the seven selected rules are highly recurrent, appearing in at least 14 of the 15 folds. The selected `ball_toss` rule is less recurrent, appearing in 11 folds.

The results also show that recurrence alone does not guarantee strong generalization. The `ball_toss` rule illustrates this distinction: although it satisfies the recurrence threshold, its held-out support is extremely low, and its confidence and lift are based on only two valid evaluations.

The other selected rules show higher recurrence and more consistent held-out evaluation availability. Nevertheless, their metrics describe associations in the available dataset and should not be interpreted as causal relationships or as proof of statistical significance.

Overall, the analysis provides a reproducible set of seven representative association rules, together with their training stability and held-out performance. It also identifies limitations that must be considered when interpreting the rules on unseen participants.
