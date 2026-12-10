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

No PCA-specific D7 decision is recorded in this document. For the P3-06–P3-09 implementation, the proposed exploratory/smoke-test component grid is **k = 5, 10, 20**, matching the dimensions explicitly required for the Logistic Regression smoke test. This is a proposed grid for this analysis, not a claim that the team has selected a final PCA dimension.

The explained-variance curve is computed by fitting imputation, scaling, and full PCA independently on each outer LOPO training partition, then summarizing the fold-level curves. Classifier smoke tests use the same outer LOPO and five-fold participant-grouped inner validation protocol documented in the README. A dimension's outer test results are reported per participant and are not used to select a dimension.
