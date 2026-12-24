# Project decisions

This file records the methodological decisions of the project: what was decided, why, and what it changes. Each decision has a status and a date. A decision is never deleted: when it is replaced, it is marked **Superseded** and points to the decision that replaces it.

## Index

| ID  | Decision                                                                    | Phase | Status                                | Date                            |
| --- | --------------------------------------------------------------------------- | ----- | ------------------------------------- | ------------------------------- |
| P2  | Data processing rules (windowing, flags, interpolation, sampling, channels) | 2     | Accepted (P2.3 partly refined by D14) | —                               |
| D7  | PCA dimensions to compare                                                   | 3–4   | Accepted                              | 2026-12-18                      |
| D10 | Novelty detection design (unknown activity, LOPO, metrics)                  | 4     | Accepted                              | 2026-12-19                      |
| D11 | Novelty detector settings and threshold calibration                         | 4     | Accepted                              | 2026-12-19                      |
| D14 | Keep only active windows (`features_v2`)                                    | 3     | Accepted                              | 2026-12-16                      |
| D15 | One Logistic Regression for full-feature and PCA runs                       | 3     | Accepted                              | 2026-12-16 (updated 2026-12-17) |
| D16 | Association rules with activity consequent                                  | 4     | Accepted (Revision 2: 2026-12-18)     | 2026-12-17                      |
| D17 | Clustering k from silhouette and participant-resampling stability           | 4     | Accepted                              | 2026-12-18                      |
| D18 | P5-09 novelty statistical analysis                                          | 5     | Accepted                              | 2026-12-21                      |
| D19 | External validation on the dataset's Phase 3 ([preregistration](../results/external_validation/D19_preregistration.md)) | 5 | Preregistered, completed | 2026-12-22 |
| D20a | Balanced class weights for LR and RF ([preregistration](../extensions/class_weighting/D20a_rules.md)) | 5 | Preregistered; RF adopted, LR not adopted | 2026-12-23 |
| D20b | Multi-window novelty scores, m = 5 ([preregistration](../extensions/multiwindow_novelty/D20b_rules.md)) | 5 | Preregistered; m = 5 adopted | 2026-12-23 |

[Inventory decisions (I1-I13)](data_inventory_decisions.md): the dataset inventory and the choice of the 7 activities, made before the decisions above.

---

## P2 — Data processing rules (Phase 2)

**Status:** Accepted, implemented in the current pipeline. Rule P2.3 is refined by D14.

| #    | Topic                   | Rule                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P2.1 | Windowing               | 200 Hz, 2-second windows (400 samples), 50% overlap (200-sample step).                                                                                                                                                                                                                                                                                                                                                     |
| P2.2 | Incomplete windows      | Incomplete recording tails are discarded, not padded or partially included.                                                                                                                                                                                                                                                                                                                                                |
| P2.3 | Activity flags          | Left and right flags are majority-voted independently within each window. Ties are labeled 0. A window with no valid votes stays unlabeled and fails output validation. The activity category is trial-level and is derived from the trial ID. _D14 adds an active-fraction filter on top of these flags._                                                                                                                 |
| P2.4 | Short gaps              | Linear interpolation is allowed for gaps of at most 2 consecutive samples, in real IMU channels only.                                                                                                                                                                                                                                                                                                                      |
| P2.5 | Sampling frequency      | 200 Hz is required for the 400-sample / 2-second configuration. Timestamps must be finite and strictly increasing. A measured rate more than 2% away from 200 Hz is rejected; the pipeline never resamples silently.                                                                                                                                                                                                       |
| P2.6 | Channel consistency     | Every recording must contain the same real-IMU channels in the same order. Recordings with missing channels fail explicitly instead of changing the model input shape.                                                                                                                                                                                                                                                     |
| P2.7 | Short recordings        | Recordings shorter than 400 samples cannot produce a complete window. They are reported separately, not treated as missing output.                                                                                                                                                                                                                                                                                         |
| P2.8 | Legacy windowed outputs | The older root-level outputs contain only `left_active` and `right_active` labels, lack the full metadata schema, and hold 14,495 windows from 947 participant/trial combinations. The other 29 manifest recordings are all shorter than 400 samples (216–398 rows), so their exclusion is expected. Legacy outputs are preserved but not accepted as current-format output. New outputs are written under `windowed_v2/`. |

---

## D7 — PCA dimensions to compare

**Status:** Accepted.
**Date:** 2026-12-18.

**Reason:** Measure how dimensionality reduction affects classification, against the full-feature baseline.
Runtimes are not comparable across configurations: the reused LR k5/k10/k20 runs used n_jobs=1, the new runs n_jobs=5.

**Proposed comparison grid:**

- Full features (no PCA), as the baseline.
- PCA with k = 5, 10 and 20 components.
- PCA keeping at least 95% of the variance, with the number of components determined on training data only.

**Done in Phase 3:** a Logistic Regression smoke test with k = 5, 10 and 20, evaluated on all participant folds. This does not confirm the complete grid above.

**Phase 4 run:** Logistic Regression and Random Forest were compared across full features, k = 5, 10, 20, and 95% variance on `features_v2` with LOPO evaluation. Logistic Regression k = 5, 10, and 20 were reused from the 2026-12-17 run. Across the 15 folds, 95% variance selected 96 or 97 components (median 97) for both LR and RF.

**Method and leakage prevention:**

- Imputation, scaling and PCA (including the choice of components for 95% variance) are fitted on training participants only.
- The explained-variance curve is computed by fitting imputation, scaling and full PCA separately on each outer LOPO training partition, then summarising the fold-level curves.
- Classifier runs use the outer LOPO and five-fold participant-grouped inner validation protocol described in the README.
- Outer test results are reported per participant and are never used to choose a dimension.

---

## D10 — Novelty detection design

**Status:** Accepted (reviewed in P4-08; to be confirmed at meeting P4-09).
**Date:** 2026-12-19.

**Decision:** full protocol in [novelty_protocol.md](protocol/novelty_protocol.md). In short:

- Dataset `features_v2`; the 378 movement predictors only.
- Each of the 7 activities is treated as unknown in turn; 15-fold leave-one-participant-out; 105 cases per detector configuration.
- The unknown activity and the held-out participant are excluded from every training-side step (imputation, scaling, PCA, detector fit, threshold).
- Known = 0, unknown = 1; scores oriented so that higher = more anomalous.
- Metrics: AUROC from continuous scores; sensitivity and achieved test FPR at a threshold calibrated for 5% false alarms on training participants; calibration FPR; class supports.
- Detectors and representations: Isolation Forest on full features and on PCA (95% variance); PCA reconstruction error with k = 5, 10, 20 and 95% variance.
- Statistics: participant bootstrap intervals; paired Wilcoxon on per-participant AUROC between representations with Holm correction (P5-09), reported as exploratory.

**Reason:** detect activities never seen in training, for people never seen in training, without leakage.

---

## D11 — Novelty detector settings and threshold calibration

**Status:** Accepted (reviewed in P4-08; to be confirmed at meeting P4-09).
**Date:** 2026-12-19.

**Decision:**

- **Isolation Forest:** median imputation; `n_estimators=200`, `max_samples=256`, `max_features=1.0`, `random_state=42`; score `-score_samples`. `contamination` is never the operating point.
- **PCA reconstruction error:** median imputation, `StandardScaler`, `PCA(svd_solver="full")`; score = mean squared reconstruction error over the 378 scaled features.
- **No tuning:** without unknown examples there is no honest tuning criterion.
- **Threshold:** 5 participant-grouped inner folds give out-of-fold known-activity scores; each training participant has total weight 1; the threshold is the weighted 95th percentile; a window is flagged when its score is strictly above it. The threshold is applied unchanged to the held-out participant.
- **Transfer check:** calibration FPR and achieved test FPR are reported per case and compared; the threshold is never adjusted with test data.

**Reason:** fixed, documented settings keep both detectors comparable and reproducible, and the participant-balanced threshold matches the unseen-person objective.

---

## D14 — Keep only active windows (`features_v2`)

**Status:** Accepted.
**Date:** 2026-12-16.

**Problem:**

- In `features_v1`, every window carries its trial's activity label, even when the dataset's activity flag shows the movement was not happening (for example standing between ball tosses). Cutting alone has 1,201 windows with no flagged sample; their signals resemble `normal_walk`.
- Filtering with the side-wise majority vote (more than 50% active) goes too far: it drops windows that contain brief but real activity. 413 ball-toss windows have an active fraction between 0.25 and 0.5.

**Decision:**

- Keep a window when `active_fraction >= 0.25`, where `active_fraction` is the share of the window's 400 samples in which the raw left OR right flag is 1. This means at least 0.5 seconds of the 2-second window is flagged active.
- The majority-voted `left_active` and `right_active` columns stay unchanged.
- `--rule majority` reproduces the previous majority-vote filter for sensitivity comparisons.
- **Cutting (team decision):** the labeled movement is the flagged turn only. Unflagged jogging windows stay excluded because their signals resemble `normal_walk`.
- The earlier majority-vote `features_v2` was discarded before any model used it.

**Evidence:** all 14,504 windows were rebuilt from the raw recordings, with no mismatch against the stored majority flags.

- 1,201 of 2,467 cutting windows (48.7%) have no flagged sample; the median active fraction for cutting is 0.03.
- A strict majority rule (> 0.5) would keep only 32.4% of ball_toss and 26.3% of cutting windows; the 0.25 threshold keeps 64.8% and 39.6%.
- normal_walk and stairs are fully active, so the filter does not change them.
- The files we have do not document what the raw flag physically marks. This is a limitation.

Figure: [active-fraction histograms](../results/figures/data_quality/active_fraction_histograms_by_activity.png). Counts: [`active_filter_by_activity.csv`](../results/data_quality/active_filter_by_activity.csv).

Windows kept at the chosen threshold:

| Activity    | Kept    |
| ----------- | ------- |
| ball_toss   | ≈ 64.8% |
| cutting     | ≈ 39.6% |
| jump        | ≈ 91.6% |
| lift_weight | ≈ 96.0% |
| squats      | ≈ 94.2% |
| normal_walk | 100%    |
| stairs      | 100%    |

**Consequences:**

- `features_v2.csv` keeps every `features_v1.csv` column and feature value, adds three flag-fraction metadata columns (never used as predictors), and removes only rows below the threshold.
- `src.active_filter` rebuilds the fractions from raw recordings, checks a one-to-one match for all 14,504 feature windows, checks that each side's fraction `> 0.5` matches its majority flag, and refuses to remove all windows of a participant.
- It writes participant, activity and participant/activity reports to `results/data_quality/`.
- `features_v1` results are kept as a sensitivity analysis (`results/sensitivity/v1_all_windows/`).

---

## D15 — One Logistic Regression for full-feature and PCA runs

**Status:** Accepted.
**Date:** 2026-12-16; convergence update 2026-12-17.

**Problem:** the full-feature Logistic Regression used a one-vs-rest wrapper with a different solver, while the PCA run used multinomial lbfgs with other iteration and tolerance settings. The full-vs-PCA comparison therefore changed the classifier and the features at the same time, so differences could not be attributed to PCA alone.

**Decision:** `src/classifiers.py` is the single definition of the Logistic Regression. Both runs use multinomial `LogisticRegression(solver="lbfgs")` with:

- `C` grid `[0.1, 1.0, 10.0]`
- `max_iter=5000`, `tol=1e-4`
- seed 42

The PCA pipeline adds only the PCA step and uses the identical estimator.

Random Forest is also defined once in `src/classifiers.py` via
`make_random_forest()` and `RF_PARAM_GRID`; full-feature and PCA runs use the
same estimator parameters and four configurations.

**Convergence update (2026-12-17):** `max_iter` was raised from 1000 to 5000 because the PCA run logged 36 lbfgs convergence warnings. Only the PCA run was affected; the full-feature run had converged before 1000 iterations.

**Guard:** `tests/test_pca_pipeline.py::test_pca_and_full_feature_runs_use_identical_logistic_regression` checks that both estimators have the same type and parameters and share the C grid.

**Rule for future work:** Random Forest on PCA features (P4-04) must reuse the unchanged full-feature RF grid.

---

## D16 — Association rules with activity consequent

**Status:** Accepted.
**Date:** 2026-12-17.

**Problem:** the four-feature method used left/right thigh and foot acceleration-magnitude RMS features. Left/right thigh RMS are highly correlated (r = 0.984) and left/right foot RMS are also highly correlated (r = 0.942), so the previous rules largely described sensor symmetry rather than a diverse movement pattern. A global 5% support threshold also makes rare activities such as stairs and squats difficult to represent.

**Decision:** replace the fixed four-feature pool with fold-local feature ranking and selection. Build a label-free 40–50-feature candidate pool spanning locations, sides, sensor types, and feature families. Rank candidates by training-participant Kruskal-Wallis epsilon-squared effect size across the seven activities and greedily select 4, 6, or 8 features, with rho, location, sensor-type, and family constraints.

Mine FP-Growth transactions containing feature tertiles plus `activity=<label>`. Retain rules whose consequent is exactly one activity item. Replace global support filtering for activity rules with class coverage: rule support divided by the held-out or validation share of the consequent activity. Start from low global mining support (`0.005`) and apply confidence, lift, and class-coverage thresholds afterward.

Select N and thresholds within participant-grouped inner validation. The N choice is 4, 6, or 8; thresholds are fixed first, then searched on the confidence × lift × class-coverage grid. The decision favors mean activity coverage while requiring mean precision of at least 0.80 and at least one rule for every activity in every inner split.

**Consequences:** tertile cut points remain fold-relative, and the rules remain descriptive co-occurrence patterns rather than a classifier. The method will not use held-out participant labels for feature ranking or threshold selection.

### Revision 2026-12-18

**Three problems found in the initial v2 run (`2398.7 s`):**

1. **No rules for `cutting`, `squats`, or `stairs`:** across all 15 outer folds, `arm_rules_by_fold.csv` generated rules only for `jump` (117), `lift_weight` (50), `normal_walk` (28), and `ball_toss` (7); `cutting`, `squats`, and `stairs` had `0` rules, `0.0` held-out coverage, and `NaN` held-out precision.
2. **Inner selection rule infeasible in all folds:** `0/45` rows in `arm_n_selection.csv` and `0/405` rows in `arm_threshold_selection.csv` were feasible; every fold fell back with `missing_activity_consequent_rule`, and inner-validation precision was `0.240–0.400` across folds (`np.nanmean` emitted empty-slice `RuntimeWarning`s).
3. **Empty `arm_top_rules.csv`:** `0` rows were written because the maximum rule recurrence in `arm_rule_stability.csv` was `9` of `15` folds (below the `>= 10` requirement).

**Diagnosis (`python -m src.association_rules --diagnose`, training-only across 15 folds):**

Scanning all 1- and 2-feature antecedents over the 50-feature candidate pool (`arm_diagnostic_summary.csv`, `arm_diagnostic_best_rules.csv`) showed that predictive patterns exist for every activity, but absolute confidence is bounded by class prevalence (`stairs` ~3.8%, `squats` ~5.3%, `ball_toss` ~7.0%, `cutting` ~8.1% of `features_v2`):

| Activity      | Median best lift (tertiles / quintiles) | Median best confidence at coverage >= 0.05 (tertiles / quintiles) | Folds with lift >= 3 and coverage >= 0.05 |
| ------------- | --------------------------------------: | ----------------------------------------------------------------: | ----------------------------------------: |
| `ball_toss`   |                           13.97 / 14.34 |                                                     0.975 / 1.000 |                                   15 / 15 |
| `cutting`     |                            6.70 / 11.92 |                                                     0.536 / 0.962 |                                   15 / 15 |
| `jump`        |                             4.12 / 4.12 |                                                     1.000 / 1.000 |                                   15 / 15 |
| `lift_weight` |                             3.74 / 3.82 |                                                     0.979 / 1.000 |                                   15 / 15 |
| `normal_walk` |                             3.31 / 3.74 |                                                     0.843 / 0.951 |                                   15 / 15 |
| `squats`      |                             7.04 / 9.85 |                                                     0.377 / 0.525 |                                   15 / 15 |
| `stairs`      |                           14.06 / 16.44 |                                                     0.542 / 0.649 |                                   15 / 15 |

**Revisions decided:**

- **Binning decision:** switch to training-fitted quintiles only if quintiles reach `lift >= 3.0` and `class_coverage >= 0.05` in `>= 12/15` folds for strictly more activities than tertiles. Both schemes reached `7/7` activities (`15/15` folds each), so **tertiles were retained**. Non-constant features whose training tertiles collapse or leave a bin empty are excluded from eligibility before ranking.
- **Per-activity feature selection:** replace global-only selection over `{4, 6, 8}` with two-stage selection over `N in {7, 9, 11}`. Stage A orders activities rarest-first and selects one feature per activity (fewer if shared) by one-vs-rest separation `|2 * AUC - 1|` (tie-broken by Kruskal-Wallis `epsilon_squared`, then name); Stage B fills remaining slots from global `epsilon_squared`. Both stages enforce `|rho| <= 0.70`, `<= ceil(N/2)` per location, `<= 2` per family, and `>= 1` accelerometer and `>= 1` gyroscope feature (relaxing family first, then location, then sensor diversity, then target count; never `rho`).
- **Lift + class-coverage thresholds:** lower FP-Growth `min_support` from `0.005` to `0.002` and qualify rules by `class_coverage` (`{0.05, 0.10, 0.20}`) and `lift` (`{2.0, 3.0, 5.0}`) only; `confidence` is still computed and reported without filtering.
- **Validation precision & feasibility:** undefined precision (`0/0` when no rule fires for an activity) stays `NaN` and is excluded from means; missing rules fail the `>= 2` of `3` inner splits feasibility rule instead of forcing precision to zero. Feasibility requires `mean_val_precision >= 0.60` and `>= 2/3` inner splits with a rule per activity. Fallback maximizes `activities_covered`, then `mean_val_coverage` within `0.01`, then smaller `N` or stricter `lift`/`class_coverage`.
- **Stability and `arm_top_rules.csv`:** add item-level stability (`arm_item_stability.csv`) and select up to 3 rules per activity with `folds_present >= 10` (`stable = True`); if none reach 10/15 folds, retain the most recurrent rule (`stable = False`, `fallback_reason = "no_rule_met_10_of_15_folds"`) or a placeholder (`"no_rule_generated"`). On the rerun (`4968.6 s`), all 7 activities produced 3 `stable = True` rules (`13–15/15` folds, 21 rows total).

### Revision 2 (2026-12-18)

**Audit findings on the Revision 1 run (condensed from the 2026-12-18 audit):**

1. **Infeasible validation precision gate across all 15 folds (`0/45` `N` rows, `0/135` threshold rows):** unthresholded confidence + `lift >= 2.0` admitted minority rules down to `0.074` confidence (41.0% of outer rules had `< 0.20`), `lift = 5.0` was mathematically impossible for `lift_weight` (max lift `3.824`), `normal_walk` (`3.935`), and `jump` (`4.117`), and the fallback maximized coverage without precision, defaulting every fold to the lowest-precision `lift = 2.0` option (`mean_val_precision = 0.197–0.208`).
2. **Unbounded per-activity `OR`-union collapsed held-out precision:** OR-ing 56–75 rules per activity pushed `predicted_windows` to `61%–86%` of windows per activity (`5.34` activities firing per window in Fold 1), collapsing held-out precision to `0.044` (`stairs`), `0.071` (`squats`), `0.102` (`ball_toss`), and `0.110` (`cutting`).
3. **Diagnostic & schema issues:** comparing schemes solely on `lift >= 3.0` missed the confidence ceiling of tertiles (`<= 0.542` on minority classes vs `0.525–0.962` for quintiles); `arm_rules_by_fold.csv` overwrote `training_class_coverage` with held-out `class_coverage`; and `arm_top_rules.csv` ranked by held-out metrics and allowed redundant overlapping-item rules.
4. **No conflict resolution between activities:** in fold 1, every window triggered 3 to 7 activities (mean 5.34), so at least 81.3% of activity-window predictions had to be false positives.
5. **Two meanings of precision:** `arm_top_rules.csv` reports the precision of single rules, while `arm_activity_coverage.csv` reports the precision of an activity's rule set. They must not be compared directly.

**Changes decided (keeping descriptive one-vs-rest evaluation and avoiding classifier conversion):**

- **Binning decision (training-only diagnostic):** select quintiles (`[0.2, 0.4, 0.6, 0.8]`, `very_low`..`very_high`) if, for strictly more activities than with tertiles, the median best confidence at `class_coverage >= 0.05` across the 15 training-only LOPO folds is higher. From `arm_diagnostic_summary.csv` (using training participants only), quintiles had higher median best confidence for **6 activities** vs **0 for tertiles** (`jump` tied at `1.000`; `ball_toss` `1.000 > 0.975`, `cutting` `0.962 > 0.536`, `lift_weight` `1.000 > 0.979`, `normal_walk` `0.951 > 0.843`, `squats` `0.525 > 0.377`, `stairs` `0.649 > 0.542`), so **quintiles** were adopted.
- **Lift & coverage grid:** remove `lift = 5.0` and search `lift in {2.0, 2.5, 3.0}` × `class_coverage in {0.05, 0.10, 0.20}` (`N` selection fixes `lift = 2.5`, `class_coverage = 0.10`). No confidence filter is applied.
- **Bounded non-overlapping rule sets:** for each activity, its rule set is the top 3 qualifying rules ranked by **training** `lift` (tie-breaker: higher training `class_coverage`), skipping any rule whose antecedent shares an item with an already chosen rule of that activity (keeping fewer if fewer than 3 remain). All inner-validation and held-out activity-level metrics evaluate only these per-activity sets (never the unbounded union of all rules), staying one-vs-rest per activity with no cross-activity conflict resolution. Set metrics report `coverage`, `precision`, and `set_lift = precision / activity_share`.
- **Selection, feasibility, and fallback:**
  - `feasible`: every activity's rule set has validation `set_lift >= 2.0` in `>= 2` of `3` inner splits.
  - `objective`: `mean_val_set_lift` (mean across activities of validation `set_lift`); ties within `0.05` prefer smaller `N`, then larger `lift`, then larger `class_coverage`.
  - Fallback: most activities feasible, then highest `mean_val_set_lift` (within `0.05`, same tie-breakers; never `mean_val_coverage`).
  - `mean_val_precision` and `activities_precision_ge_060` are reported for transparency but not gated on.
- **Bug fix & `arm_top_rules.csv`:** keep `training_class_coverage` and `heldout_class_coverage` as separate columns in `arm_rules_by_fold.csv`. In `arm_top_rules.csv`, `stable = (folds_present >= 10)`; stable rules are ranked by `mean_training_lift` then `mean_training_class_coverage` (never held-out metrics) with the same no-shared-item filter, and held-out metrics are reported afterward.

**Result (`1795.0 s`, `python -m src.association_rules`):** `45/45` `N` rows and `135/135` threshold rows were feasible (`0` fallbacks); `N = 11` in 14 folds (`N = 9` in fold 9) with `(class_coverage = 0.05, lift = 3.0)` in all 15 folds (`mean_val_set_lift = 4.74–5.35`, `mean_val_precision = 0.552–0.603`). Held-out set precision rose 3.9–6.2× on minority classes (`stairs` `0.269`, `squats` `0.338`, `ball_toss` `0.398`, `cutting` `0.441`; majority classes `0.832–0.898`) with `heldout_set_lift` `3.28–7.81`. `arm_top_rules.csv` contains 19 `stable = True` rules (`11–15/15` folds; 3 per activity except `lift_weight` with 1 non-overlapping stable rule).

---

## D17 — Clustering k from silhouette and participant-resampling stability

**Status:** Accepted.
**Date:** 2026-12-18.

**Problem:** `notebooks/06_clustering.ipynb` selected `k` per LOPO fold by maximizing training-fold Silhouette alone, and earlier stability checks only tested random-seed variation on `k in {4, 5}` (which ignores sampling variability across participants).

**Decision:** implement `src/clustering_stability.py` (`python -m src.clustering_stability`) on `features_v2.csv` reusing the exact preprocessing (`SimpleImputer(strategy="median")`, `StandardScaler`), `KMeans` settings (`init="k-means++"`, `n_init=10`, `random_state=42`), and participant-balanced Silhouette sampling (`<= 2,000` rows, `seed=42`) from `notebooks/06_clustering.ipynb` across `k in 4..12`:

- **Silhouette:** mean and SD across the 15 outer LOPO training folds.
- **Seed stability:** 10 seeds (`0, 11, 21, 42, 84, 123, 999, 2026, 2718, 31415`), ARI between each non-42 seed run and the `seed=42` full-data fit.
- **Participant-resampling stability:** 30 seeded draws of 12 of the 15 participants without replacement; each draw fits preprocessing + `KMeans(seed=42)` on the 12-participant subsample, assigns all 12,114 windows, and computes ARI against the full-data `seed=42` fit on the same windows (reporting mean, SD, 5th/95th percentiles, and median).
- **External comparison (descriptive only):** `activity_ari` and `activity_nmi` of the full-data `seed=42` clusters vs `activity_label`.

**Pre-stated selection rule:** pick the `k` with the largest `silhouette_mean` among `k` whose `resampling_ari_p05 >= 0.60`; if none satisfy `>= 0.60`, fall back to the `k` with the highest `resampling_ari_median` with an explanatory note.

**Result (`1449.2 s`):** `k = 4` was selected (`silhouette_mean = 0.2435 ± 0.0049`, `seed_ari_mean = 1.0000`, `resampling_ari_mean = 0.9614`, `resampling_ari_p05 = 0.9393 >= 0.60`; eligible `k`: `4, 5, 7, 9, 10`, whereas `k = 6, 8, 11, 12` fell below `0.60` at the 5th percentile). Outputs are written to `results/clustering/clustering_stability.csv`, `results/clustering/clustering_stability_choice.csv`, and `results/clustering/clustering_stability_vs_k.png`.

## D18 — P5-09 novelty statistical analysis

**Status:** Accepted.
**Date:** 2026-12-21.

**Objective:** Compare the predefined novelty-detector representations using paired participant-level results from the P4-07/P4-08 novelty protocol. All statistical results are written to the single deliverable `results/statistics/stats_novelty.csv`.

### Primary analysis — protocol-required per-activity AUROC

For each of the seven unknown activities, perform paired, two-sided Wilcoxon signed-rank tests on the 15 participants' AUROC values for each of these seven representation comparisons:

1. Isolation Forest Full vs Isolation Forest PCA 95% variance.
2. PCA reconstruction error k=5 vs k=10.
3. PCA reconstruction error k=5 vs k=20.
4. PCA reconstruction error k=5 vs 95% variance.
5. PCA reconstruction error k=10 vs k=20.
6. PCA reconstruction error k=10 vs 95% variance.
7. PCA reconstruction error k=20 vs 95% variance.

This gives **49 primary tests** (7 comparisons × 7 unknown activities). Apply one Holm correction across all 49 raw p-values. The participant is the statistical unit; the 15 paired observations are the same held-out participants for each comparison and activity.

### Secondary analysis — exploratory overall participant averages

In addition to the protocol-required analysis, perform paired, two-sided Wilcoxon signed-rank tests on participant-level averages across the seven unknown activities. For each participant and each detector representation, calculate the mean across the seven activity-level case results before forming paired differences. Test both AUROC and sensitivity for these nine comparisons:

1. Isolation Forest Full vs Isolation Forest PCA 95% variance.
2. PCA reconstruction error k=5 vs k=10.
3. PCA reconstruction error k=5 vs k=20.
4. PCA reconstruction error k=5 vs 95% variance.
5. PCA reconstruction error k=10 vs k=20.
6. PCA reconstruction error k=10 vs 95% variance.
7. PCA reconstruction error k=20 vs 95% variance.
8. Isolation Forest Full vs PCA reconstruction error 95% variance.
9. Isolation Forest PCA 95% variance vs PCA reconstruction error 95% variance.

This gives **18 secondary tests** (9 comparisons × 2 metrics). Apply a separate Holm correction across these 18 raw p-values; do not combine the secondary p-values with the primary family. The cross-detector comparisons use the 95%-variance PCA reconstruction-error setting to match the Isolation Forest PCA 95%-variance representation. This is a predefined methodological match, not a choice based on observed performance.

The overall participant averages are a secondary exploratory summary and do not replace the per-activity primary analysis. Per-activity sensitivity is reported descriptively only and is not subjected to additional hypothesis tests.

### Statistical methods and reporting

- Use the paired, two-sided Wilcoxon signed-rank test with `zero_method="wilcox"`, consistent with the P5-08 statistical implementation.
- Report the rank-biserial effect size.
- Report the participant count and the number of non-zero paired differences used by the Wilcoxon test; exact-zero pairs are excluded from the signed-rank calculation.
- Calculate a 95% percentile confidence interval for the mean paired difference by bootstrapping participants (2,000 resamples, seed 42). Do not bootstrap windows.
- Define every paired difference as **comparison A minus comparison B**. Positive differences therefore favor A for AUROC and sensitivity; the sign of the effect size follows the same ordering.
- Report both raw and Holm-adjusted p-values. Use alpha = 0.05.
- If all paired differences are zero, report the test as statistic = 0, p = 1, and effect size = 0, consistent with the shared P5-08 handling.
- Keep the analysis exploratory. A non-significant result is not evidence that two representations are equivalent.

### Output

Write all 67 test rows (49 primary + 18 secondary) to `results/statistics/stats_novelty.csv`. Use one row per test and include the analysis family, comparison, metric, unknown activity (or an overall marker for the secondary analysis), participant count, non-zero pair count, mean paired difference, bootstrap confidence-interval bounds, Wilcoxon statistic, rank-biserial effect size, raw p-value, and Holm-adjusted p-value. Descriptive per-activity sensitivity values may be included in this same CSV if the output schema supports them clearly, but they must not be represented as hypothesis tests.

**Reason:** The primary family implements the P4-07/P4-08 protocol requirement. The secondary family adds an explicitly labelled overall comparison of AUROC and sensitivity, including cross-detector comparisons, while keeping its multiplicity correction separate. Participant-level pairing and resampling preserve the unseen-participant evaluation unit and avoid treating windows as independent observations.
