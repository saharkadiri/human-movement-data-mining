# P5-10 — ARM Rule Stability Deliverable Report

## 1. Existing Implementation Inspected

The following existing files were inspected prior to implementation, without modifying them or rerunning ARM mining:

- `src/association_rules.py` — specifically `calculate_rule_metrics()`, `select_top_rules()`, `heldout_rule_metrics()`, and the aggregation logic in `run_analysis()`.
- `results/association_rules/arm_top_rules.csv` — 19 pre-selected rules across the 7 activities.
- `results/association_rules/arm_rule_stability.csv` — 702 aggregated rule rows across the 15 Leave-One-Participant-Out (LOPO) folds.
- `results/association_rules/arm_rules_by_fold.csv` — 7,465 fold-level rule rows covering all 15 unique participants (`BT01`, `BT02`, `BT03`, `BT06`, `BT07`, `BT08`, `BT09`, `BT10`, `BT11`, `BT12`, `BT13`, `BT14`, `BT15`, `BT16`, `BT17`).

**Consistency check:** All stored metrics in `arm_top_rules.csv` and `arm_rule_stability.csv` match the exact aggregations recomputed from `arm_rules_by_fold.csv` within a tolerance of `1e-9` (the script asserts `1e-9` directly against `arm_top_rules.csv`). No inconsistencies were found between the source code and the CSV files.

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

`results/association_rules/rules_stability.csv`

It contains exactly **7 rows and 30 columns**, representing one selected rule per activity (run with `python -m src.rules_stability`; log saved to `results/logs/run_v2_rules_stability.txt`). Plain-language explanations are not generated or stored by the P5-10 module; they belong in the **P5-04 report** (drafted in Section 5.1 below).

## 4. Final CSV Columns

The output contains the following groups of columns.

**Rule identification:**

- `activity`
- `rule`
- `antecedent`
- `consequent`

**Stability:**

- `folds_present`
- `n_valid_heldout_folds`
- `recurrence_percent`
- `stable`
- `stability_status`

**Training performance (overall fold means, asserted equal to `arm_top_rules.csv` within `1e-9`):**

- `mean_training_support`
- `mean_training_confidence`
- `mean_training_lift`
- `mean_training_class_coverage`

**Held-out performance (overall fold means, asserted equal to `arm_top_rules.csv` within `1e-9`):**

- `mean_heldout_support`
- `mean_heldout_confidence`
- `mean_heldout_lift`
- `mean_heldout_class_coverage`
- `mean_heldout_precision`

**Held-out spread across `valid_heldout == True` folds only (sample SD with `ddof=1`; `NaN` if fewer than 2 valid folds):**

- `valid_heldout_precision_mean`, `valid_heldout_precision_std`, `valid_heldout_precision_min`, `valid_heldout_precision_max`
- `valid_heldout_lift_mean`, `valid_heldout_lift_std`, `valid_heldout_lift_min`, `valid_heldout_lift_max`
- `valid_heldout_class_coverage_mean`, `valid_heldout_class_coverage_std`, `valid_heldout_class_coverage_min`, `valid_heldout_class_coverage_max`

The `stability_status` column is computed in code using the D16 recurrence cut-offs:

- `folds_present >= 14` (14/15 or 15/15 folds): `highly recurrent`
- `10 <= folds_present <= 13` (10/15 to 13/15 folds): `recurrent`
- `folds_present < 10`: `not recurrent` (excluded from stable rules)

If an activity has no stable rule in `arm_top_rules.csv`, `src/rules_stability.py` skips it and reports it in the CLI output and log. These labels are descriptive and do not introduce a new statistical stability definition.

## 5. Selected Rules and Performance

The following table presents the seven selected association rules and their main training and held-out metrics.

| Activity    | Selected rule                                                                                                             | `folds_present` (`valid`) | `stability_status` | Training lift | Held-out precision (mean ± SD; min–max) | Held-out lift (mean ± SD; min–max) |
| ----------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------: | ------------------ | ------------: | --------------------------------------: | ---------------------------------: |
| stairs      | IF foot_imu_l_accel_x_dominant_frequency=high AND shank_imu_l_accel_x_dominant_frequency=low THEN activity=stairs         |                   15 (15) | `highly recurrent` |         12.14 |         0.4584 ± 0.2330 (0.0625–0.8750) |  12.2973 ± 5.4418 (5.1143–23.8551) |
| squats      | IF shank_imu_r_accel_x_dominant_frequency=very_low AND thigh_imu_l_accel_x_spectral_energy=very_high THEN activity=squats |                   15 (15) | `highly recurrent` |          8.85 |         0.5408 ± 0.1523 (0.2681–0.8158) |  10.4788 ± 3.1467 (4.3708–15.0141) |
| ball_toss   | IF foot_imu_l_accel_magnitude_rms=very_low AND thigh_imu_l_gyro_x_range=very_high THEN activity=ball_toss                 |                    11 (2) | `recurrent`        |         13.74 |         0.5000 ± 0.7071 (0.0000–1.0000) |   6.0584 ± 8.5679 (0.0000–12.1169) |
| cutting     | IF foot_imu_l_accel_magnitude_rms=very_high AND thigh_imu_l_gyro_x_dominant_frequency=low THEN activity=cutting           |                   14 (14) | `highly recurrent` |         11.28 |         0.9272 ± 0.1069 (0.6667–1.0000) |  11.5649 ± 3.5426 (6.1724–17.9423) |
| jump        | IF foot_imu_l_accel_magnitude_rms=medium AND thigh_imu_l_accel_x_spectral_energy=very_high THEN activity=jump             |                   15 (15) | `highly recurrent` |          4.04 |         0.9811 ± 0.0355 (0.9048–1.0000) |    4.1030 ± 0.4230 (3.6227–5.0548) |
| normal_walk | IF foot_imu_l_accel_magnitude_rms=very_high AND thigh_imu_l_gyro_x_range=medium THEN activity=normal_walk                 |                   15 (15) | `highly recurrent` |          3.52 |         0.8468 ± 0.1938 (0.3333–1.0000) |    3.3393 ± 0.7740 (1.3377–4.1740) |
| lift_weight | IF foot_imu_l_accel_magnitude_rms=very_low AND thigh_imu_l_accel_x_spectral_energy=very_low THEN activity=lift_weight     |                   15 (13) | `highly recurrent` |          3.47 |         0.9378 ± 0.0654 (0.8197–1.0000) |    3.6454 ± 0.4523 (3.0625–4.5664) |

**Note:** Overall `mean_heldout_support` and `mean_heldout_class_coverage` are averaged over all folds in which the rule was present (matching `arm_top_rules.csv`). All `valid_heldout_*_{mean,std,min,max}` spread columns are computed strictly over folds with `valid_heldout == True`. See Section 7 for denominator details.

### 5.1 Plain-Language Explanations of the Selected Rules

Each sentence is derived from `docs/protocol/feature_dictionary.md` definitions, training-fitted quintile levels (`very_low` … `very_high`), and the rule's held-out mean precision. These explanations belong in the **P5-04 report** and are not generated or stored by `src/rules_stability.py`:

- **stairs:** Windows with a high left-foot X-axis acceleration dominant frequency and a low left-shank X-axis acceleration dominant frequency tend to co-occur with stairs (precision about 0.46 on held-out participants).
- **squats:** Windows with a very low right-shank X-axis acceleration dominant frequency and very high left-thigh X-axis acceleration spectral energy tend to co-occur with squats (precision about 0.54 on held-out participants).
- **ball_toss:** Windows with very low left-foot acceleration magnitude RMS and a very high left-thigh X-axis gyroscope range tend to co-occur with ball_toss (precision about 0.50 on held-out participants, **based on only 2 valid held-out evaluations; see §8**).
- **cutting:** Windows with very high left-foot acceleration magnitude RMS and a low left-thigh X-axis gyroscope dominant frequency mostly co-occur with cutting (precision about 0.93 on held-out participants).
- **jump:** Windows with moderate left-foot acceleration magnitude RMS and very high left-thigh X-axis acceleration spectral energy mostly co-occur with jump (precision about 0.98 on held-out participants).
- **normal_walk:** Windows with very high left-foot acceleration magnitude RMS and a moderate left-thigh X-axis gyroscope range mostly co-occur with normal_walk (precision about 0.85 on held-out participants).
- **lift_weight:** Windows with very low left-foot acceleration magnitude RMS and very low left-thigh X-axis acceleration spectral energy mostly co-occur with lift_weight (precision about 0.94 on held-out participants).

These explanations describe **co-occurrence** on held-out participants. They do not establish causal relationships between sensor measurements and activities.

## 6. Validation Results

All validation checks implemented in `src/rules_stability.py` passed.

1. `results/association_rules/rules_stability.csv` exists and contains exactly 7 rows and 30 columns (without `explanation`).
2. Every required activity appears exactly once and in the specified order (any activity with no stable rule is skipped and logged).
3. Each selected rule matches the first `stable == True` corresponding row in `arm_top_rules.csv` (never reordered by held-out metrics).
4. All copied stability, training, and held-out mean values match `arm_top_rules.csv` within `1e-9`.
5. Spread columns (`valid_heldout_*_{mean,std,min,max}`) are computed strictly from `valid_heldout == True` rows.
6. Synthetic unit tests in `tests/test_rules_stability.py` pass (`9 passed`).
7. Existing ARM outputs and `src/association_rules.py` were preserved unchanged.

### 6.1 Per-Rule Verification Summary

| Activity    | Folds present | Recurrence | Stability status   | Valid held-out | Invalid held-out | Absent from folds      | Support/coverage denominator | Confidence/lift/precision denominator |
| ----------- | ------------: | ---------: | ------------------ | -------------: | ---------------: | ---------------------- | ---------------------------: | ------------------------------------: |
| stairs      |         15/15 |    100.00% | `highly recurrent` |             15 |                0 | None                   |                           15 |                                    15 |
| squats      |         15/15 |    100.00% | `highly recurrent` |             15 |                0 | None                   |                           15 |                                    15 |
| ball_toss   |         11/15 |     73.33% | `recurrent`        |              2 |                9 | BT01, BT02, BT08, BT09 |                           11 |                                     2 |
| cutting     |         14/15 |     93.33% | `highly recurrent` |             14 |                0 | BT11                   |                           14 |                                    14 |
| jump        |         15/15 |    100.00% | `highly recurrent` |             15 |                0 | None                   |                           15 |                                    15 |
| normal_walk |         15/15 |    100.00% | `highly recurrent` |             15 |                0 | None                   |                           15 |                                    15 |
| lift_weight |         15/15 |    100.00% | `highly recurrent` |             13 |                2 | None                   |                           15 |                                    13 |

**Evaluation status of a rule in a held-out fold:**

- **Valid:** the rule's conditions occur at least once in the held-out participant's windows, and that participant has windows of the activity (not necessarily the same windows). Confidence, lift and precision can be computed.
- **Invalid:** the rule was found in training, but its conditions never occur in the held-out participant's windows, or the participant has no windows of that activity. Confidence, lift and precision are undefined (NaN).
- **Absent:** the rule was not found when mining that fold's training participants, so there is nothing to evaluate.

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

Six of the seven selected rules are `highly recurrent`, appearing in at least 14 of the 15 folds. The selected `ball_toss` rule is `recurrent`, appearing in 11 folds.

The results also show that recurrence alone does not guarantee strong generalization. The `ball_toss` rule illustrates this distinction: although it satisfies the recurrence threshold, its held-out support is extremely low, and its confidence and lift are based on only two valid evaluations.

The other selected rules show higher recurrence and more consistent held-out evaluation availability. Nevertheless, their metrics describe associations in the available dataset and should not be interpreted as causal relationships or as proof of statistical significance.

Overall, the analysis provides a reproducible set of seven representative association rules, together with their training stability and held-out performance. It also identifies limitations that must be considered when interpreting the rules on unseen participants.
