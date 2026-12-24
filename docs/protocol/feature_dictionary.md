# features_v1.csv Feature Dictionary

## Purpose

`data/features/features_v1.csv` combines time-domain and frequency-domain features from the current fixed-length IMU windows in `data/processed/windowed_v2/`. It contains 14,504 rows and 392 columns: 378 predictor features, 12 metadata/identifier columns, and 2 annotation/target columns not used as predictors.

Each row corresponds to exactly one window. The source window array has shape `(14504, 400, 36)`: 400 samples per window, with a measured sampling frequency of approximately 200 Hz and 36 real IMU channels.

## Metadata and identifier columns

| Column | Meaning |
|---|---|
| `window_id` | Unique window identifier combining participant, trial, and window index |
| `participant_id` | Participant identifier used for participant-based splitting and analysis |
| `trial_id` | Trial identifier used for trial-level tracking and splitting |
| `start_sample` | Starting sample index of the window in the source recording |
| `end_sample` | End sample index of the window in the source recording |
| `start_time` | Window start time in seconds, copied from metadata |
| `end_time` | Window end time in seconds, copied from metadata |
| `window_duration` | Window duration in seconds |
| `sampling_frequency` | Measured window sampling frequency in Hz |
| `window_index` | Window position within the source trial |
| `sensor_channels` | Pipe-separated ordered list of the 36 real IMU channels |

## Target and annotation columns

- `activity_label`: semantic activity category derived from the trial. It is used for grouping and evaluation, not as a predictor.
- `left_active`: majority-voted left-side activity flag (`0` or `1`) for the window.
- `right_active`: majority-voted right-side activity flag (`0` or `1`) for the window.

The overlap of `activity_label` in metadata and labels is retained only once. The 12-column metadata/identifier group consists of the 11 columns above plus `activity_label`; `left_active` and `right_active` are retained as annotation columns. No identifier, timestamp, channel-order string, target, or annotation column is a predictor feature.

## Time-domain predictor features

### Channel statistics

For each of the 36 real IMU channels, the following six statistics are generated:

- `_mean`: arithmetic mean of the signal samples
- `_std`: population standard deviation (`ddof=0`)
- `_min`: minimum sample value
- `_max`: maximum sample value
- `_range`: maximum minus minimum
- `_rms`: square root of the mean squared sample value

The input accelerometer and gyroscope values retain their source units. The extraction code does not convert those units; units should therefore be taken from the EPIC/processed sensor channel definitions.

Channel statistics produce 216 columns (36 channels × 6 statistics).

### Acceleration magnitude

Complete three-axis acceleration triads produce sample-wise magnitude
`sqrt(accel_x^2 + accel_y^2 + accel_z^2)`. The six statistics above are generated for the magnitude, producing 36 columns across six triads:

- `thigh_imu_l_accel_magnitude`
- `shank_imu_l_accel_magnitude`
- `foot_imu_l_accel_magnitude`
- `thigh_imu_r_accel_magnitude`
- `shank_imu_r_accel_magnitude`
- `foot_imu_r_accel_magnitude`

### Acceleration axis correlations

Each complete three-axis acceleration triad also has three pairwise Pearson correlations:

- x-y axis correlation
- x-z axis correlation
- y-z axis correlation

The code produces 18 correlation columns, all named with `_corr_`.

Correlation values are dimensionless and range from -1 to 1 when defined. Correlation is undefined for a constant axis and is returned as `NaN` rather than replaced with zero.

## Frequency-domain predictor features

For each of the 36 real IMU channels, the extraction generates:

- `_dominant_frequency`: frequency bin with the largest non-DC magnitude, in Hz
- `_spectral_energy`: one-sided Parseval energy; the implementation returns the sum of squared sample values for the window
- `_spectral_entropy`: Shannon spectral entropy of the one-sided power distribution, in bits, calculated as `-sum(p * log2(p))`

Spectral energy retains the squared units of the source signal and is the **sum of squared samples**, not mean-square energy. The one-sided `rfft` power is scaled and weighted according to Parseval's identity so the result equals `sum(x[n]**2)`; fixed-length windows use the same sample count. Spectral entropy is not normalized to the range [0, 1]; it is 0 for a zero-power or single-bin spectrum under the implementation. DC is included in energy and entropy but excluded from dominant-frequency selection. A constant or zero signal has dominant frequency 0 Hz. These three families produce 108 columns.

## Missing-value policy

The current feature dataset contains 3 missing values out of 392 columns/14,504 rows in total. They are the three pairwise correlations in `foot_imu_r_accel_*` for window `BT10_lift_weight_2_1_0lbs-l-l_on_000008` (`window_index = 8394`):

- `foot_imu_r_accel_x_corr_foot_imu_r_accel_y`
- `foot_imu_r_accel_x_corr_foot_imu_r_accel_z`
- `foot_imu_r_accel_y_corr_foot_imu_r_accel_z`

The right-foot X, Y, and Z acceleration axes are each constant in this window, so all three pairwise correlations are undefined. The NaNs are valid missing values and are not replaced during feature extraction. Training workflows that need complete numeric matrices must impute them within each training partition.

No predictor column is constant across the dataset. No duplicate column names or duplicate feature columns were found. PCA and machine-learning workflows must impute these values inside a training-fitted pipeline so validation or held-out participants do not influence imputation.

## Changelog

### features_v2

`features_v2` rebuilt on 2026-12-16 with `active_fraction >= 0.25` before any model used it; the majority-vote version was discarded.

`features_v2.csv` retains the original `features_v1.csv` columns and feature values, appends these raw-flag metadata columns, and removes rows below the D14 threshold:

| Column | Meaning |
|---|---|
| `left_active_fraction` | Share of the window's samples where the raw left activity flag is 1 |
| `right_active_fraction` | Share of the window's samples where the raw right activity flag is 1 |
| `active_fraction` | Share of the window's samples where the raw left OR right activity flag is 1 |

These columns are metadata and are excluded from predictors. At 200 Hz, the 0.25 threshold on a 400-sample window retains windows with at least 100 active samples (0.5 seconds). The existing `left_active` and `right_active` majority-voted annotations are unchanged. The filter is defined by decision D14 and is built with `.venv\Scripts\python.exe -m src.active_filter`. No feature is recomputed or modified by this step. The rebuilt file's SHA-256 is recorded in the README.

## Limitations and interpretation

- Features are computed independently within fixed 400-sample windows and do not cross windows, participants, or trials.
- Window metadata and labels are preserved for grouping and participant/trial analysis but must remain excluded from predictors.
- Sampling-frequency metadata is approximately 200 Hz; the extraction uses measured per-window frequency values for the FFT dominant-frequency calculation.
- Sensor-derived feature units follow the source-sensor units; dominant frequency is in Hz and spectral entropy is in bits.
- Feature dictionary entries do not imply a model is selected; data-derived preprocessing decisions such as imputation and scaling must occur within the documented leakage-safe evaluation protocol.
