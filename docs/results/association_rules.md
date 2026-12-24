# Association Rules with Activity Consequent

## Purpose

This method mines descriptive feature-and-activity co-occurrence rules under participant-grouped leave-one-participant-out evaluation. It does not train or act as a classifier. Rules describe correlations in overlapping fixed windows and should not be interpreted as causal or clinical effects.

## Candidate pool

The pool is built label-free from the 378 predictors in `features_v2` and covers thigh, shank, and foot locations; left and right sensors; accelerometer and gyroscope measurements; and mean, standard deviation, range, RMS, dominant-frequency, spectral-energy, and spectral-entropy families. Magnitude features are preferred to per-axis features when equivalent. Up to 50 balanced candidate features are retained and written to `results/association_rules/arm_candidate_features.csv`.

## Per-fold eligibility and two-stage feature selection

Inside every training partition, candidate features are checked for finite values, non-constancy, strictly increasing training quintile cut points, and all five populated training bins; ineligible features are excluded with documented `skip_reason` values.

Features are selected up to `N` in two stages:

1. **Stage A (per-activity):** activities are ordered rarest-first (by training window count, tie-broken alphabetically). For each activity, eligible features are ranked by one-vs-rest separation `|2 * AUC - 1|` (tie-broken by global Kruskal-Wallis `epsilon_squared`, then feature name), selecting one feature per activity (or fewer if activities share a top feature).
2. **Stage B (global fill):** any remaining slots up to `N` are filled from the global Kruskal-Wallis `epsilon_squared` ranking.

Both stages enforce:

- absolute Spearman correlation with each already-selected feature must not exceed `0.70`;
- at most `ceil(N/2)` features come from one location;
- at least one accelerometer and one gyroscope feature are selected;
- at most two features come from one family.

If needed, the family limit is relaxed first and the location limit second; sensor-type diversity and target count are relaxed only if strictly necessary, while `|rho| <= 0.70` is never relaxed. All selections and relaxations are recorded in `arm_feature_ranking_by_fold.csv`.

## Binning diagnostic and transactions

A training-only diagnostic (`python -m src.association_rules --diagnose`) compares tertiles (`[1/3, 2/3]`, `low`/`medium`/`high`) against quintiles (`[0.2, 0.4, 0.6, 0.8]`, `very_low`/`low`/`medium`/`high`/`very_high`) across 1- and 2-feature antecedents on the 15 outer training partitions (`arm_diagnostic_best_rules.csv`, `arm_diagnostic_summary.csv`). Quintiles are adopted if, for strictly more activities than tertiles, the median best confidence at `class_coverage >= 0.05` is higher; in the diagnostic, quintiles beat tertiles on `6` activities vs `0` (`jump` tied at `1.000`), so **quintiles** are used.

Each selected feature is discretized into `very_low`, `low`, `medium`, `high`, and `very_high` quintiles fitted only on the fold's training participants, and the same boundaries are applied to inner-validation or held-out windows. A transaction contains one item per selected feature plus `activity=<label>`. FP-Growth uses `min_support = 0.002` and `max_len = 3` (at most two feature items plus one activity consequent).

Only rules with exactly one consequent item of the form `activity=<label>` and no activity item in the antecedent are retained. Rules qualify by `class_coverage` and `lift` thresholds only; `confidence` is computed and reported without filtering.

For consequent activity `A`:

- `support` = fraction of all windows containing the rule;
- `confidence` = fraction of antecedent-matched windows containing `A`;
- `lift` = `confidence` divided by the overall share of `A`;
- `class_coverage` = `support` divided by the overall share of `A` (the share of `A`'s windows matched by the rule).

## Bounded per-activity rule sets

Rather than taking the union of all qualifying rules, each activity's **rule set** is its top 3 qualifying rules ranked by training `lift` (tie-breaker: higher training `class_coverage`), skipping any rule whose antecedent shares an item with an already-selected rule of that activity (keeping fewer than 3 if fewer non-overlapping rules remain). All inner-validation and held-out activity-level metrics evaluate only these per-activity sets, one-vs-rest per activity with no cross-activity conflict resolution, reporting `coverage`, `precision`, and `set_lift = precision / activity_share`.

## Nested option selection

Each outer fold uses three-split participant-grouped `GroupKFold` inner validation. Eligibility, two-stage feature selection, quintiles, FP-Growth rules, and top-3 disjoint-item rule sets are refitted within every inner-training partition.

- **Selecting `N`:** searches `N in {7, 9, 11}` with fixed thresholds `class_coverage >= 0.10` and `lift >= 2.5`.
- **Selecting thresholds (with `N` fixed):** searches `class_coverage in {0.05, 0.10, 0.20}` × `lift in {2.0, 2.5, 3.0}`.

Feasibility requires every activity's rule set to have validation `set_lift >= 2.0` in at least `2` of `3` inner splits (`mean_val_precision` and `activities_precision_ge_060` are reported but not gated on). Among feasible options, selection maximizes `mean_val_set_lift` (mean across activities of validation `set_lift`); ties within `0.05` select the smaller `N`, then larger `lift`, then larger `class_coverage`.

If no option is feasible, the fallback maximizes `activities_covered`, then `mean_val_set_lift` (within `0.05`, same tie-breakers; never `mean_val_coverage`). All options, `feasible`, `fallback_reason`, and `failed_activities` are saved in `arm_n_selection.csv` and `arm_threshold_selection.csv`.

## Outer evaluation and stability

The selected `N` and thresholds are refitted on all 14 outer-training participants. `arm_rules_by_fold.csv` preserves `training_class_coverage` and `heldout_class_coverage` separately. Undefined held-out confidence/lift/precision/set_lift (when the antecedent or consequent is absent) remain `NaN` and are excluded from means.

`arm_rule_stability.csv` summarizes per-rule fold recurrence (`folds_present`, `recurrence_percent`) and mean training/held-out metrics; `arm_item_stability.csv` summarizes per-activity item recurrence across folds. In `arm_top_rules.csv`, `stable` is defined as `folds_present >= 10`; stable rules are ranked by `mean_training_lift` then `mean_training_class_coverage` (never held-out metrics) using the same no-shared-item filter (up to 3 per activity), and held-out metrics are reported afterward. If no rule reaches 10 of 15 folds, the most recurrent fallback (`stable = False`, `fallback_reason = "no_rule_met_10_of_15_folds"`) or a placeholder (`"no_rule_generated"`) is written.

## P5-10 rules stability

`src/rules_stability.py` (`python -m src.rules_stability`) builds the final summary table `results/association_rules/rules_stability.csv` directly from `arm_top_rules.csv` and `arm_rules_by_fold.csv` without rerunning ARM mining:

- **Selection rule:** takes the first rule with `stable == True` per activity in `arm_top_rules.csv` (ranked by training `lift`, never by held-out metrics), yielding one representative rule per activity (7 rules on `features_v2`). If an activity has no stable rule, it is skipped and reported in the log output.
- **Recurrence categories (D16 cut-offs):**
  - `highly recurrent`: `folds_present >= 14` (14 or 15 of 15 folds)
  - `recurrent`: `10 <= folds_present <= 13` (10 to 13 of 15 folds)
  - `not recurrent`: `folds_present < 10` (excluded from stable rules)
- **Spread columns:** for each selected rule, `valid_heldout_<metric>_{mean,std,min,max}` summarize `heldout_precision`, `heldout_lift`, and `heldout_class_coverage` strictly across rows in `arm_rules_by_fold.csv` with `valid_heldout == True` (sample standard deviation with `ddof=1`; `NaN` when fewer than 2 valid folds exist). `n_valid_heldout_folds` records how many folds contributed to those spreads. The overall `mean_training_*` and `mean_heldout_*` columns are recomputed from `arm_rules_by_fold.csv` and asserted to match `arm_top_rules.csv` within `1e-9`.
- **Interpretation:** plain-language rule explanations belong in the **P5-04 report** and are not generated or stored by `src/rules_stability.py` (drafted in [ARM_stability.md](./ARM_stability.md)). Rules describe **co-occurrence** on held-out participants, **not causal relationships**.

## Limitations

- Quintile boundaries are fold-relative, not universal physical thresholds.
- Fixed-length windows overlap and neighbouring windows are correlated.
- Pooled windows and participants do not receive participant-balanced frequency weighting.
- One-vs-rest evaluation allows multiple activity rule sets to match the same window; rules describe co-occurrence, not a classifier or causal effect.
- The `N` search is limited to `{7, 9, 11}`.

## Outputs

The CLI writes candidate features, rankings, diagnostic tables, `N`/threshold selections, fold rules (`training_class_coverage` and `heldout_class_coverage`), rule/item stability, activity coverage (`heldout_coverage`, `heldout_precision`, `heldout_set_lift`), top rules, and plots under `results/association_rules/`:

```powershell
python -m src.association_rules --diagnose
python -m src.association_rules
```
