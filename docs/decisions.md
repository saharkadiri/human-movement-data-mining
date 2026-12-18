# Project decisions

This file records the methodological decisions of the project: what was decided, why, and what it changes. Each decision has a status and a date. A decision is never deleted: when it is replaced, it is marked **Superseded** and points to the decision that replaces it.

## Index

| ID | Decision | Phase | Status | Date |
|---|---|---|---|---|
| P2 | Data processing rules (windowing, flags, interpolation, sampling, channels) | 2 | Accepted (P2.3 partly refined by D14) | — |
| D7 | PCA dimensions to compare | 3–4 | Accepted | 2026-12-18 |
| D14 | Keep only active windows (`features_v2`) | 3 | Accepted | 2026-12-16 |
| D15 | One Logistic Regression for full-feature and PCA runs | 3 | Accepted | 2026-12-16 (updated 2026-12-17) |
| D16 | Association rules with activity consequent | 4 | Accepted | 2026-12-17 |

---

## P2 — Data processing rules (Phase 2)

**Status:** Accepted, implemented in the current pipeline. Rule P2.3 is refined by D14.

| # | Topic | Rule |
|---|---|---|
| P2.1 | Windowing | 200 Hz, 2-second windows (400 samples), 50% overlap (200-sample step). |
| P2.2 | Incomplete windows | Incomplete recording tails are discarded, not padded or partially included. |
| P2.3 | Activity flags | Left and right flags are majority-voted independently within each window. Ties are labeled 0. A window with no valid votes stays unlabeled and fails output validation. The activity category is trial-level and is derived from the trial ID. *D14 adds an active-fraction filter on top of these flags.* |
| P2.4 | Short gaps | Linear interpolation is allowed for gaps of at most 2 consecutive samples, in real IMU channels only. |
| P2.5 | Sampling frequency | 200 Hz is required for the 400-sample / 2-second configuration. Timestamps must be finite and strictly increasing. A measured rate more than 2% away from 200 Hz is rejected; the pipeline never resamples silently. |
| P2.6 | Channel consistency | Every recording must contain the same real-IMU channels in the same order. Recordings with missing channels fail explicitly instead of changing the model input shape. |
| P2.7 | Short recordings | Recordings shorter than 400 samples cannot produce a complete window. They are reported separately, not treated as missing output. |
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

**Evidence:** flag inspection and figures are in `results/inspection_flags/`. Windows kept at the chosen threshold:

| Activity | Kept |
|---|---|
| ball_toss | ≈ 64.8% |
| cutting | ≈ 39.6% |
| jump | ≈ 91.6% |
| lift_weight | ≈ 96.0% |
| squats | ≈ 94.2% |
| normal_walk | 100% |
| stairs | 100% |

**Consequences:**
- `features_v2.csv` keeps every `features_v1.csv` column and feature value, adds three flag-fraction metadata columns (never used as predictors), and removes only rows below the threshold.
- `src.active_filter` rebuilds the fractions from raw recordings, checks a one-to-one match for all 14,504 feature windows, checks that each side's fraction `> 0.5` matches its majority flag, and refuses to remove all windows of a participant.
- It writes participant, activity and participant/activity reports to `results/tables/`.
- `features_v1` results are kept as a sensitivity analysis (`results/tables/v1_all_windows/`).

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