# Association Rules with Activity Consequent

## Purpose

This method mines descriptive feature-and-activity co-occurrence rules under participant-grouped leave-one-participant-out evaluation. It does not train or act as a classifier. Rules describe correlations in overlapping fixed windows and should not be interpreted as causal or clinical effects.

## Candidate pool

The pool is built label-free from the 378 predictors in `features_v2` and covers thigh, shank, and foot locations; left and right sensors; accelerometer and gyroscope measurements; and mean, standard deviation, range, RMS, dominant-frequency, spectral-energy, and spectral-entropy families. Magnitude features are preferred to per-axis features when equivalent. Candidate features that are constant or effectively constant on the full dataset are documented and excluded. The retained pool is written to `results/tables/arm_candidate_features.csv`.

## Per-fold ranking

Inside every outer training partition, Kruskal-Wallis epsilon-squared effect size is calculated for every candidate across the seven activities. Features are ranked by effect size only; p-values are not used for selection.

Greedy selection applies these constraints:

- absolute Spearman correlation with each selected feature must not exceed 0.70;
- at most `ceil(N/2)` features come from one location;
- at least one accelerometer and one gyroscope feature is selected;
- at most two features come from one family.

If needed, the family limit is relaxed first and the location limit second. Both relaxations are recorded in `arm_feature_ranking_by_fold.csv`.

## Transactions and FP-Growth

Each selected feature is discretized into low, medium, and high tertiles fitted only on the fold's training participants. The same boundaries are applied to inner-validation or held-out windows. A transaction contains one item per selected feature plus `activity=<label>`. FP-Growth uses `min_support=0.005` and `max_len=3`, retaining at most two feature items plus one activity consequent.

Only rules with exactly one consequent item of the form `activity=<label>` and no activity item in the antecedent are retained.

For consequent activity A:

- support = fraction of all windows containing the rule;
- confidence = fraction of antecedent-matched windows containing A;
- lift = confidence divided by the overall share of A;
- class_coverage = support divided by the overall share of A, representing the share of A's windows matched by the rule.

Class coverage replaces a global support threshold because stairs and squats occupy only about 3.8% and 5.3% of `features_v2`, respectively.

## Nested option selection

Each outer fold uses three-split participant-grouped `GroupKFold` inner validation. Ranking, tertiles, and rules are refitted within every inner-training part.

N is selected from `{4, 6, 8}` with fixed thresholds `class_coverage >= 0.10`, confidence `>= 0.70`, and lift `>= 2.0`. The chosen N has the highest mean across activities of inner-validation coverage, subject to mean inner-validation precision `>= 0.80` and at least one rule for every activity in every inner split. A coverage tie within 0.01 selects the smaller N.

With N fixed, the threshold grid is `class_coverage in {0.05, 0.10, 0.20}`, confidence in `{0.60, 0.70, 0.80}`, and lift in `{1.5, 2.0, 3.0}`. The same coverage/precision constraints apply. The stricter option wins ties: confidence first, then lift, then class coverage. If no option satisfies the constraints, the option with highest mean inner-validation precision is chosen.

## Outer evaluation

The selected N and thresholds are refitted on all 14 outer-training participants. Held-out metrics use the fixed rules and fold-specific tertiles. Held-out class coverage and rule metrics are `NaN` when the consequent activity or antecedent is absent. `NaN` evaluations are excluded from means and counted as invalid.

## Limitations

- Tertile boundaries are fold-relative, not universal physical thresholds.
- Fixed-length windows overlap and can be correlated.
- Pooled windows and participants do not receive participant-balanced frequency weighting.
- Rules describe co-occurrence, not a classifier or causal effect.
- The N search is limited to `{4, 6, 8}`.

## Outputs

The CLI writes candidate features and rankings, N/threshold choices, rules and stability, activity coverage, top rules, and plots under `results/tables/` and `results/figures/`.

```powershell
python -m src.association_rules
```
