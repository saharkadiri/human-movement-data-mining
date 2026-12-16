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

**Decision:** `src/classifiers.py` is the single source of truth for Logistic Regression. Both runs use multinomial `LogisticRegression(solver="lbfgs")` with `C = [0.1, 1.0, 10.0]`, `max_iter=1000`, `tol=1e-4`, and seed 42. The PCA pipeline adds only the PCA transformation and uses the identical estimator.

**Guard:** `tests/test_pca_pipeline.py::test_pca_and_full_feature_runs_use_identical_logistic_regression` verifies that the PCA and full-feature estimators have identical types and parameters and share the C grid. Random Forest on PCA features (P4-04) must reuse the unchanged full-feature RF grid.

## D14 — Keep only active windows (features_v2)

**Date:** 2026-12-16

**Problem:** `features_v1.csv` labels every window with the activity from the trial ID, even when the window's left and right activity flags are both 0. These inactive or transitional windows can carry standing, waiting, or transition behavior under a trial-derived activity label, blurring standing-heavy classes such as ball_toss, lift_weight, and squats. That blurs classification scores and would lower novelty AUROC.

**Decision:** `features_v2.csv` is `features_v1.csv` minus rows where both activity flags are 0. It is built with `python -m src.active_filter`; the filter does not recompute or modify features. The default `either` rule keeps a window if at least one leg is active. This is appropriate for one-legged phases such as landings and steps. `--rule both` is retained for sensitivity checks.

**Consequences:** `features_v2` is the common Phase 4 dataset. Phase 3 results on `features_v1` remain in `results/tables/v1_all_windows/` as an all-windows sensitivity analysis. The filter writes `active_filter_by_participant.csv` and `active_filter_by_activity.csv` to `results/tables/`, and refuses to drop every window for any participant because that would invalidate leave-one-participant-out folds.

