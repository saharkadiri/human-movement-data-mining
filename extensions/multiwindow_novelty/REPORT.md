# Multi-window novelty extension

## Motivation

Single windows are noisy, so scores are averaged over 5 neighbouring windows with
a centred moving mean.

## Pre-registered adoption rule

The adopted rule was R-a: m=5 adoption requires both a mean AUROC improvement
and a mean sensitivity improvement over m=1. IF full and PCA error 95% were
adopted; IF PCA95 and PCA error k20 remain reported scored settings.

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

- IF full: adopted.
- PCA error 95%: adopted.
- IF PCA95: reported; not adopted under the recorded R-a decisions.
- PCA error k20: reported; not adopted under the recorded R-a decisions.

## Regression check

The saved regression check is retained in `tests/regression_check.csv`. The
recorded run's 12 comparisons passed the registered 1e-9 tolerance.

## BT01 corrected F2 data-quality check

The corrected F2 BT01 check uses 88 matched feature windows. The corrected
before/after and clipped-not-faulty evidence is in `data_quality/`.

## Sensor-range limitation

Clipping and sensor-range exceedance are classified conservatively:
clipped-not-faulty trials are retained in the sensor-range table and are not
automatically interpreted as sensor faults. This limitation prevents causal
claims about clipping as a detector of faulty sensors.

Two standard alternatives (maximum softmax probability and Mahalanobis distance)
were also compared and did not outperform PCA reconstruction error.

RUN COMPLETE
