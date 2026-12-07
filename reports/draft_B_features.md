# Draft B: Feature Extraction

## Purpose and window basis

Feature extraction converts each fixed-length IMU window into a row suitable for exploration and downstream modelling. The current `windowed_v2` array contains **14,504 windows**, each with **400 samples** and **36 real IMU channels**. The 400-sample windows correspond to the project decision of 2 seconds at approximately 200 Hz, with 50% overlap.

## Implemented features

`extract_windowed_feature_dataset()` loads the window array, metadata, and labels, validates row alignment and the channel schema, and calls `extract_combined_features()`.

For every real IMU channel, the time-domain extractor calculates mean, population standard deviation, minimum, maximum, range, and RMS. These 216 channel statistics are accompanied by magnitude statistics for six complete left/right thigh, shank, and foot acceleration triads (36 magnitude statistics) and pairwise x-y, x-z, and y-z acceleration correlations (18 columns). The time-domain section therefore has 270 columns.

The frequency-domain extractor calculates dominant non-DC frequency, one-sided Parseval spectral energy, and Shannon spectral entropy (bits) for each of the 36 channels. This adds 108 columns. The resulting `features_v1.csv` has **378 predictor columns** and 392 columns overall, including metadata and annotations.

## Record fields and missing values

`window_id`, participant/trial identifiers, sample/time metadata, sampling frequency, window index, and sensor channel order are retained separately. `activity_label`, `left_active`, and `right_active` are retained as target/annotation fields; `activity_label` is deduplicated when present in both metadata and labels. None of these fields is included as a predictor.

The current generated dataset has **3 missing values**, all in right-foot acceleration correlations for window `BT10_lift_weight_2_1_0lbs-l-l_on_000008`. The right-foot X, Y, and Z axes are each constant in that window, so all three Pearson correlations are undefined. The implementation correctly preserves these values as `NaN`; no extraction-time zero replacement or imputation is performed. PCA or machine-learning pipelines must impute inside fitted training partitions.

## Limitations

Features do not cross window, participant, or trial boundaries. Sensor-derived units remain those of the processed signals; dominant frequency is in Hz, spectral entropy in bits, and correlations are dimensionless. Any exclusion or later imputation of problematic columns must be recorded and performed without leakage.
