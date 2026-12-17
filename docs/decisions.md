# Phase 2 data processing decisions

The following processing choices are implemented for the current pipeline:

1. **Default windowing:** 200 Hz, 2-second windows (400 samples), and 50% overlap (200-sample step).
2. **Incomplete windows:** incomplete recording tails are discarded rather than padded or included partially.
3. **Changing activity flags:** left and right flags are majority-voted independently within each window. Ties are labeled 0; a window with no valid votes remains unlabeled and fails output validation. The dataset's semantic activity category is trial-level and is derived from the trial ID.
4. **Short-gap interpolation:** linear interpolation is allowed for gaps of at most 2 consecutive samples only in real IMU channels.
5. **Sampling frequency:** 200 Hz is required for this 400-sample/two-second configuration. Timestamps must be finite and strictly increasing. A measured rate more than 2% away from 200 Hz is rejected; the pipeline does not silently resample.
6. **Channel consistency:** every recording must contain the same selected real-IMU channel order. Recordings with missing channels fail explicitly rather than changing the model input shape.
7. **Short recordings:** recordings shorter than the 400-sample window cannot produce a complete window and are reported separately, not treated as missing output.
8. **Existing-window compatibility:** the mounted root-level outputs use only `left_active` and `right_active` in labels and lack the complete metadata schema. They contain 14,495 windows and 947 participant/trial combinations. The other 29 manifest recordings are all shorter than 400 samples (216–398 rows), so they are expected exclusions under the fixed two-second window policy. Legacy outputs are preserved and are not accepted as current-format output. New outputs are written under `windowed_v2/`.

## PCA analysis proposal

### D7 — PCA dimensions to compare

**Status:** Proposed for Phase 4 confirmation.

**Proposed comparison grid:**
- Full features (no PCA), as the baseline.
- PCA with k = 5, 10 and 20 components.
- PCA retaining at least 95% of the variance, with the number of components determined using training data only.

**Phase 3 implementation:** The exploratory Logistic Regression smoke test used k = 5, 10 and 20. These values were tested through the evaluation harness across all participant folds. This does not mean the complete D7 grid was confirmed.

**Phase 4 plan:** Compare Logistic Regression and Random Forest across the agreed PCA configurations using leave-one-participant-out evaluation. Save per-participant macro-F1 and runtime.

**Leakage prevention:** Scaling and PCA fitting, including the selection of the number of components for 95% explained variance, must use training participants only.

**Reason:** Evaluate the effect of dimensionality reduction on classification performance and compare reduced representations against the full-feature baseline.


The explained-variance curve is computed by fitting imputation, scaling, and full PCA independently on each outer LOPO training partition, then summarizing the fold-level curves. Classifier smoke tests use the same outer LOPO and five-fold participant-grouped inner validation protocol documented in the README. A dimension's outer test results are reported per participant and are not used to select a dimension.

## D15 — One Logistic Regression for full-feature and PCA runs

**Date:** 2026-12-16

**Problem:** The full-feature LR previously used a wrapper and a separate solver, while the PCA LR used multinomial lbfgs with separate iteration and tolerance settings. This changed the classifier and features together, making full-versus-PCA comparisons unsuitable for attribution to PCA alone.

**Decision:** `src/classifiers.py` is the single source of truth for Logistic Regression. Both runs use multinomial `LogisticRegression(solver="lbfgs")` with `C = [0.1, 1.0, 10.0]`, `max_iter=5000`, `tol=1e-4`, and seed 42. The PCA pipeline adds only the PCA transformation and uses the identical estimator.

**Convergence update (2026-12-17):** `max_iter` was raised from 1000 to 5000 because the PCA run logged 36 lbfgs convergence warnings. The warnings occurred only in the PCA run; the full-feature LR run converged before 1000 iterations.

**Guard:** `tests/test_pca_pipeline.py::test_pca_and_full_feature_runs_use_identical_logistic_regression` verifies that the PCA and full-feature estimators have identical types and parameters and share the C grid. Random Forest on PCA features (P4-04) must reuse the unchanged full-feature RF grid.

## D14 — Keep only active windows (features_v2)

**Date:** 2026-12-16

**Problem:** A side-wise majority vote drops windows with brief but nonzero activity. In the inspection data, 413 ball-toss windows have an either-side active fraction in `[0.25, 0.5)`. Cutting has 1,201 fully unflagged windows; their sensor signals resemble normal walking.

**Decision:** Keep a window when `active_fraction >= 0.25`, where `active_fraction` is the share of the 400 samples in the 2-second window for which the raw left OR right activity flag is 1. This requires at least 0.5 seconds flagged active. The side-wise majority-voted `left_active` and `right_active` annotations are unchanged. `--rule majority` retains the previous left-active OR right-active decision for sensitivity comparisons.

For cutting, the team decision is that the labeled movement is the flagged turn only. Unflagged jogging windows remain excluded because their signals resemble `normal_walk`. The prior majority-vote `features_v2` was discarded and was not used for any model result.

**Evidence:** The all-window flag inspection and figures are in `results/inspection_flags/`. At the selected threshold, approximately 64.8% of ball-toss, 39.6% of cutting, 91.6% of jump, 96.0% of lift-weight, 94.2% of squats, and 100% of normal-walk and stairs windows are retained.

**Consequences:** `features_v2.csv` retains every `features_v1.csv` column and feature value, appends the three raw flag-fraction metadata columns, and removes only rows below the threshold. `src.active_filter` rebuilds fractions from raw recordings, verifies a one-to-one match for all 14,504 feature windows, checks that each side's fraction `> 0.5` matches its existing majority flag, and refuses to remove all windows for a participant. It writes participant, activity, and participant/activity reports to `results/tables/`. Existing `features_v1` model results remain unchanged.

