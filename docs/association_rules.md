# Association Rules with Activity Consequent

## Purpose

This method mines descriptive feature-and-activity co-occurrence rules under participant-grouped leave-one-participant-out evaluation. It does not train or act as a classifier. Rules describe correlations in overlapping fixed windows and should not be interpreted as causal or clinical effects.

## Candidate pool

The pool is built label-free from the 378 predictors in `features_v2` and covers thigh, shank, and foot locations; left and right sensors; accelerometer and gyroscope measurements; and mean, standard deviation, range, RMS, dominant-frequency, spectral-energy, and spectral-entropy families. Magnitude features are preferred to per-axis features when equivalent. Up to 50 balanced candidate features are retained and written to `results/tables/arm_candidate_features.csv`.

## Per-fold eligibility and two-stage feature selection

Inside every training partition, candidate features are checked for finite values, non-constancy, strictly increasing training tertile cut points, and three populated training bins; ineligible features are excluded with documented `skip_reason` values.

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

A training-only diagnostic (`python -m src.association_rules --diagnose`) compares tertiles (`[1/3, 2/3]`, `low`/`medium`/`high`) against quintiles (`[0.2, 0.4, 0.6, 0.8]`, `very_low`/`low`/`medium`/`high`/`very_high`) across 1- and 2-feature antecedents on the 15 outer training partitions (`arm_diagnostic_best_rules.csv`, `arm_diagnostic_summary.csv`). Quintiles are adopted only if they achieve `lift >= 3.0` and `class_coverage >= 0.05` in `>= 12/15` folds for strictly more activities than tertiles; both reached `7/7` activities (`15/15` folds each), so training-fitted tertiles were retained.

Each selected feature is discretized into `low`, `medium`, and `high` tertiles fitted only on the fold's training participants, and the same boundaries are applied to inner-validation or held-out windows. A transaction contains one item per selected feature plus `activity=<label>`. FP-Growth uses `min_support = 0.002` and `max_len = 3` (at most two feature items plus one activity consequent).

Only rules with exactly one consequent item of the form `activity=<label>` and no activity item in the antecedent are retained. Rules qualify by `class_coverage` and `lift` thresholds only; `confidence` is computed and reported but not used as a filter because confidence is bounded by class prevalence and suppresses rare activities (`stairs`, `squats`, `ball_toss`, `cutting`).

For consequent activity `A`:

- `support` = fraction of all windows containing the rule;
- `confidence` = fraction of antecedent-matched windows containing `A`;
- `lift` = `confidence` divided by the overall share of `A`;
- `class_coverage` = `support` divided by the overall share of `A` (the share of `A`'s windows matched by the rule).

## Nested option selection

Each outer fold uses three-split participant-grouped `GroupKFold` inner validation. Eligibility, two-stage feature selection, tertiles, and rules are refitted within every inner-training partition.

- **Selecting `N`:** searches `N in {7, 9, 11}` with fixed thresholds `class_coverage >= 0.10` and `lift >= 3.0`.
- **Selecting thresholds (with `N` fixed):** searches `class_coverage in {0.05, 0.10, 0.20}` × `lift in {2.0, 3.0, 5.0}`.

Feasibility requires mean inner-validation precision `>= 0.60` (undefined `NaN` precisions when no rule fires are kept as `NaN` and excluded from means) and every activity having `>= 1` qualifying rule in at least `2` of `3` inner splits. Among feasible options, selection maximizes `mean_val_coverage`; within `0.01` of the top coverage, `N` selection chooses the smaller `N` and threshold selection chooses the stricter `lift` then `class_coverage`.

If no option is feasible, the fallback maximizes `activities_covered`, then `mean_val_coverage` within `0.01`, then smaller `N` (for `N` selection) or stricter `lift` then `class_coverage` (for threshold selection). All options and `fallback_reason` / `failed_activities` are saved in `arm_n_selection.csv` and `arm_threshold_selection.csv`.

## Outer evaluation and stability

The selected `N` and thresholds are refitted on all 14 outer-training participants. Held-out metrics use the fixed rules and fold-specific tertiles; undefined held-out confidence/lift/precision (when the antecedent or consequent is absent) remain `NaN` and are excluded from means.

`arm_rule_stability.csv` summarizes per-rule fold recurrence (`folds_present`, `recurrence_percent`) and mean training/held-out metrics; `arm_item_stability.csv` summarizes per-activity item recurrence across folds; `arm_top_rules.csv` reports up to 3 rules per activity with `folds_present >= 10` (`stable = True`), or the most recurrent fallback / placeholder row (`stable = False`) when fewer than 10 folds contain any rule for an activity.

## Limitations

- Tertile boundaries are fold-relative, not universal physical thresholds.
- Fixed-length windows overlap and neighbouring windows are correlated.
- Pooled windows and participants do not receive participant-balanced frequency weighting.
- Union coverage across ~60+ qualifying rules per activity reaches ~99–100% at the expense of low union precision (~0.04–0.41 across activities; macro mean ~0.20), so nested inner validation falls back under the `>= 0.60` macro union-precision target even though individual top rules remain interpretable and recur across 13–15/15 folds.
- Rules describe co-occurrence, not a classifier or causal effect.
- The `N` search is limited to `{7, 9, 11}`.

## Outputs

The CLI writes candidate features, rankings, diagnostic tables, `N`/threshold selections, fold rules, rule/item stability, activity coverage, top rules, and plots under `results/tables/` and `results/figures/`:

```powershell
python -m src.association_rules --diagnose
python -m src.association_rules
```
