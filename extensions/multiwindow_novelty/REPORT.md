# Multi-window novelty extension

## Motivation

Single windows are noisy, so scores are averaged over 5 neighbouring windows with
a centred moving mean.

## Pre-registered adoption rule

Rule R-a (`D20b_rules.md`) adopts m=5 for a detector if, compared with m=1:

- the all-activity mean AUROC does not decrease,
- the mean sensitivity increases, and
- the mean false-alarm rate on known test windows is at most 0.055.

IF full and PCA error 95% are checked separately. If both pass, m=5 applies to all six existing settings.

## m=1 vs m=5

| Setting | m | Mean AUROC | Mean threshold | Mean sensitivity | Mean FAR |
|---|---:|---:|---:|---:|---:|
| IF full | 1 | 0.598961 | 0.525284 | 0.126560 | 0.046493 |
| IF full | 5 | 0.602101 | 0.521865 | 0.131256 | 0.046373 |
| IF PCA95 | 1 | 0.620314 | 0.489760 | 0.207969 | 0.047103 |
| IF PCA95 | 5 | 0.625611 | 0.481051 | 0.233017 | 0.046242 |
| PCA error 95% | 1 | 0.631947 | 0.147940 | 0.240872 | 0.043510 |
| PCA error 95% | 5 | 0.641119 | 0.141345 | 0.265590 | 0.042200 |
| PCA error k20 | 1 | 0.650986 | 0.414524 | 0.237941 | 0.048242 |
| PCA error k20 | 5 | 0.657889 | 0.395579 | 0.259915 | 0.047810 |

## Family A tests

Family A compares m=5 with m=1 separately for IF full and PCA error 95%.
The saved registered tests show positive AUROC and sensitivity differences;
PCA error 95% AUROC and sensitivity comparisons were significant after Holm
correction. See `tests/registered_tests.csv`.

## Adoption decisions

- IF full: all three conditions met.
- PCA error 95%: all three conditions met.
- Both pass, so the rule extends m=5 to all six settings. IF PCA95 and PCA error k20 are reported above; PCA error k5 and k10 have no saved m=5 results.

## Regression check

The saved regression check is retained in `tests/regression_check.csv`. The
recorded run's 12 comparisons passed the registered 1e-9 tolerance.

## BT01 corrected F2 data-quality check

The corrected F2 BT01 check uses 88 matched feature windows. The corrected
before/after evidence is in `data_quality/`.

## Sensor-range limitation

Besides the BT01 fault, the quality scan lists 55 trials where a gyroscope
channel reads 399 deg/s or more for over 20% of samples
(`data_quality/quality_f2_clipped_not_faulty_trials.csv`). They are not sensor
faults, and most were not flagged for clipping:

- **10 trials** were flagged for a shank channel. Shank gyroscopes are limited to
  +/-400 deg/s, so their peaks are clipped. All 10 are fast walking trials
  (2.0 or 2.5 m/s).
- **45 trials** were flagged only because of foot channels. Foot gyroscopes
  record up to about 1,147 deg/s, so these trials show fast movement, not a
  sensor limit.

All trials in this table were kept in the analysis. All 45 foot-only trials
also have some shank clipping, below the 20% threshold: see [docs/data_quality.md](../../docs/data_quality.md).

Two standard alternatives (maximum softmax probability and Mahalanobis distance)
were also compared and did not outperform PCA reconstruction error.

RUN COMPLETE
