# Association Rules for Movement Features

## Purpose

This analysis looks for recurring combinations of movement-feature levels in individual windows. It uses association rules to describe feature co-occurrence, not to predict activity labels or establish cause and effect. `participant_id` and `trial_id` are used only to construct participant-level splits; identifiers and `activity_label` are not transaction items.

## Selected features

The notebook uses four numerical acceleration-magnitude RMS features:

| Column | Meaning |
|---|---|
| `thigh_imu_l_accel_magnitude_rms` | Left thigh acceleration magnitude RMS |
| `thigh_imu_r_accel_magnitude_rms` | Right thigh acceleration magnitude RMS |
| `foot_imu_l_accel_magnitude_rms` | Left foot acceleration magnitude RMS |
| `foot_imu_r_accel_magnitude_rms` | Right foot acceleration magnitude RMS |

RMS is a summary of signal magnitude over a window. The four measures give a compact, interpretable view of relative movement intensity at both thighs and feet. The notebook validates the selected columns and their numeric, finite values before using them.

## Correlation and participant window counts

The notebook displays and saves a descriptive Pearson correlation matrix for the four selected features. Left/right thigh RMS are strongly correlated (r = 0.984), as are left/right foot RMS (r = 0.942); cross-location correlations are lower, approximately 0.704–0.719. These descriptive correlations do not affect discretization or rule discovery.

Participants contribute between 676 and 1,160 windows (maximum/minimum ratio 1.72). The LOPO training set for each fold contains the other 14 participants. FP-Growth computes support over pooled windows, so participants with more windows can have more influence on itemset frequencies and which patterns pass the support threshold. Counts are reported for context; the existing pooled-training method is unchanged.

## Quantile discretization and transactions

For each outer Leave-One-Participant-Out (LOPO) fold, each feature's one-third and two-thirds quantiles are calculated using only the 14 training participants. A feature value at or below the first cut is categorized as `low`; a value above the first cut and at or below the second is `medium`; and a value above the second is `high`. The training-derived boundaries are then applied unchanged to the held-out participant.

Every window becomes a transaction containing one item per selected feature, such as `left thigh acceleration magnitude RMS is high`. These bins are fold-relative rather than universal physical thresholds. The data contains 14,504 windows from 15 participants, producing 15 LOPO folds.

## FP-Growth and rule metrics

FP-Growth mines frequent itemsets from training transactions. It builds a compact frequent-pattern tree rather than enumerating every possible candidate itemset. The selected minimum thresholds are training support 5%, training confidence 60%, and lift 1.00, with a maximum itemset length of three items. A rule is retained only when it passes all three thresholds. Rules are discovered on training participants only and are applied unchanged to that fold's held-out participant.

- **Support**: fraction of transactions containing both the rule's antecedent and consequent.
- **Confidence**: among transactions containing the antecedent, the fraction that also contain the consequent.
- **Lift**: confidence divided by the overall support of the consequent. Lift above 1 means the consequent co-occurs with the antecedent more often than its overall frequency would suggest.

Training metrics describe rule discovery. Held-out support, confidence, and lift are calculated from test-window co-occurrences without mining new rules. The fold results contain 1,140 frequent-itemset records and 1,593 evaluations of training-discovered rules.

### Training-only threshold experiments

The notebook checks candidate minimum support values of 0.02, 0.03, 0.05, 0.07, and 0.10; confidence values of 0.40, 0.50, 0.60, 0.70, 0.80, and 0.90; and lift values of 1.00, 1.25, 1.50, 2.00, and 2.50. For each of the 15 LOPO folds, the candidate rule pool and all sweep statistics are derived solely from that fold's training transactions. The selected values remain 0.05, 0.60, and 1.00; held-out participants do not select thresholds. Each plot shows mean rule count and the relevant mean training metric across folds, with the selected threshold marked. The three plots are diagnostic descriptions of association-rule quality and yield, not supervised model-performance curves.

To keep mining consistent and efficient, each fold mines a candidate pool once at the lowest candidate support and confidence. The existing selected support, confidence, and lift are then applied to this pool; the frequent-itemset export is restricted to the selected support. Since all selected thresholds are at least as strict as the candidate-mining thresholds, this preserves the selected rule definitions.

A held-out evaluation is valid when both the antecedent and consequent occur at least once in that participant's windows. If either side is absent, confidence and/or lift are undefined; the notebook excludes all three held-out metrics for that fold from aggregate means. If both sides occur, the metrics are valid even when the joint pattern never occurs, in which case held-out support and confidence can be zero.

The aggregate summary uses different fold sets for training and held-out metrics. `folds_present` counts folds where the rule was mined; mean training support, confidence, and lift average over those mined folds. `valid_heldout_evaluations` counts mined-rule folds where both rule sides occur in the held-out participant; mean held-out support, confidence, and lift average only over those valid evaluations. A rule mined in a fold but not evaluable on its held-out participant contributes to recurrence and training averages, but not held-out averages. A rule not mined in a fold is not recorded as a zero-valued rule or evaluation. `recurrence_percent` is `folds_present / total_lopo_folds * 100`.

## Observed rules

The notebook reports up to 10 rules that occur in at least three training folds, have at least 2% mean held-out support, and have mean held-out lift above 1. In this run, all reported rules were found in all 15 folds. Selected examples from `results/tables/association_rules_top_rules.csv` are:

Each of these reported rules has 15/15 fold recurrence (100%) and 15 valid held-out evaluations.

| Rule | Mean held-out support | Mean held-out confidence | Mean held-out lift |
|---|---:|---:|---:|
| High left-thigh RMS **and** medium right-foot RMS → high right-thigh RMS | 11.2% | 97.0% | 2.95 |
| Medium left-foot RMS **and** high left-thigh RMS → high right-thigh RMS | 11.3% | 96.8% | 2.95 |
| High left-foot RMS **and** high right-thigh RMS → high left-thigh RMS | 20.9% | 96.4% | 2.94 |
| High left-thigh RMS → high left-foot RMS **and** high right-thigh RMS | 20.9% | 61.9% | 2.94 |
| High left-thigh RMS → high right-foot RMS **and** high right-thigh RMS | 21.0% | 62.3% | 2.93 |
| High right-foot RMS **and** high right-thigh RMS → high left-thigh RMS | 21.0% | 96.2% | 2.93 |
| Low right-foot RMS **and** medium right-thigh RMS → low left-foot RMS | 8.3% | 95.2% | 2.93 |
| High left-thigh RMS → high right-thigh RMS | 32.2% | 96.2% | 2.93 |

For example, the last rule says that among held-out windows categorized as high in left-thigh RMS, 96.2% were also categorized as high in right-thigh RMS; the two categories co-occurred more than expected from the right-thigh category's overall frequency (lift 2.93). These are associations among binned features only. They are not activity predictions or causal statements.

## Evaluation and limitations

The notebook uses the project's outer LOPO splitter. For each held-out participant, quantile boundaries and FP-Growth rules are learned from the other participants. The held-out feature values are binned with the training boundaries and used only to calculate metrics for those fixed rules. Activity labels are not included in transactions or used for rule selection.

Results depend on the selected features, fold-relative quantiles, support/confidence thresholds, and windowing scheme. Overlapping windows may be correlated. A high confidence or lift does not imply causality, clinical meaning, or activity recognition performance. Training averages use `folds_present`; held-out averages use `valid_heldout_evaluations`.

## Outputs

The notebook writes these files:

- `results/tables/frequent_itemsets_by_fold.csv`: training frequent itemsets by LOPO fold.
- `results/tables/association_rules_by_fold.csv`: training rules and their held-out support, confidence, and lift.
- `results/tables/association_rules_feature_correlation.csv`: Pearson correlations for the selected features.
- `results/tables/association_rules_windows_by_participant.csv`: window contribution count by participant.
- `results/tables/association_rule_bin_boundaries.csv`: training quantile boundaries by fold and feature.
- `results/tables/association_rules_fold_summary.csv`: participants, windows, itemset, and rule counts by fold.
- `results/tables/association_rules_summary.csv`: training metrics averaged across folds where each rule was mined, and held-out metrics averaged across valid held-out evaluations.
- `results/tables/association_rules_top_rules.csv`: up to 10 rules meeting the reporting criteria.
- `results/tables/rules_train.csv`: actual training-only rules that meet all three selected thresholds, with `Rule`, `Antecedent`, `Consequent`, `Support`, `Confidence`, and `Lift` columns.
- `results/figures/association_rules_feature_correlation.png`: annotated correlation heatmap.
- `results/figures/association_rules_heldout_lift.png`: held-out lift for the reported rules.
- `results/figures/association_rules_support_threshold_selection.png`: support sweep, retained-rule counts, and mean training support.
- `results/figures/association_rules_confidence_threshold_selection.png`: confidence sweep, retained-rule counts, and mean training confidence.
- `results/figures/association_rules_lift_threshold_selection.png`: lift sweep, retained-rule counts, and mean training lift.

The focused unit tests for quantile discretization, transaction construction, LOPO leakage checks, and rule metrics are in `tests/test_association_rules.py`.

## Run the notebook

From the repository root, with dependencies installed from `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\07_association_rules.ipynb
```
