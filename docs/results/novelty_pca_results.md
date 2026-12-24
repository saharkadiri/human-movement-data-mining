# PCA Reconstruction-Error Novelty Detection Results

## 1. Run summary

The PCA reconstruction-error novelty run used [novelty_pca_error.csv](../../results/novelty/novelty_pca_error.csv) and evaluated 420 held-out participant × unknown-activity cases: 105 cases for each of k=5, k=10, k=20, and 95% variance. The shared protocol uses leave-one-participant-out evaluation, participant-grouped 5-fold calibration, and the same known/unknown test labels as Isolation Forest. Figures and intervals are descriptive; formal comparisons are reserved for P5-09.

Dataset: `data/features/features_v2.csv`; 378 predictors and 12,114 rows; content fingerprint `8c9be0cb0847fc597e5563626be932b5f7d939f8bb0f834fcf8f8782777a2c6e`. The summary uses 2,000 participant bootstrap resamples with seed 42.

## 2. Results by excluded activity

Cells show mean [95% participant-bootstrap interval].

<!-- table:by_activity -->
| Excluded activity | k=5 AUROC | k=5 sensitivity | k=10 AUROC | k=10 sensitivity | k=20 AUROC | k=20 sensitivity | 95% AUROC | 95% sensitivity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ball_toss` | 0.3028 [0.2619, 0.3445] | 0.0000 [0.0000, 0.0000] | 0.3905 [0.3463, 0.4346] | 0.0010 [0.0000, 0.0030] | 0.4234 [0.3755, 0.4664] | 0.0020 [0.0000, 0.0061] | 0.4166 [0.3826, 0.4451] | 0.0000 [0.0000, 0.0000] |
| `cutting` | 0.7908 [0.7132, 0.8586] | 0.3170 [0.1821, 0.4783] | 0.8199 [0.7438, 0.8850] | 0.3665 [0.2193, 0.5284] | 0.8298 [0.7588, 0.8947] | 0.3482 [0.1983, 0.5018] | 0.8835 [0.8307, 0.9271] | 0.4318 [0.2856, 0.5809] |
| `jump` | 0.9755 [0.9574, 0.9877] | 0.8864 [0.8225, 0.9403] | 0.9655 [0.9476, 0.9782] | 0.7990 [0.7521, 0.8430] | 0.9656 [0.9477, 0.9788] | 0.7895 [0.7223, 0.8521] | 0.9687 [0.9493, 0.9816] | 0.8013 [0.7293, 0.8659] |
| `lift_weight` | 0.6266 [0.5714, 0.6794] | 0.0908 [0.0649, 0.1180] | 0.6599 [0.6092, 0.7104] | 0.1507 [0.1203, 0.1823] | 0.7042 [0.6608, 0.7476] | 0.1934 [0.1569, 0.2269] | 0.6176 [0.5729, 0.6663] | 0.1830 [0.1502, 0.2161] |
| `normal_walk` | 0.6398 [0.6048, 0.6741] | 0.2165 [0.1770, 0.2579] | 0.6741 [0.6399, 0.7075] | 0.2373 [0.1876, 0.2885] | 0.7047 [0.6700, 0.7370] | 0.2533 [0.2008, 0.3095] | 0.6721 [0.6401, 0.7020] | 0.2033 [0.1611, 0.2504] |
| `squats` | 0.3548 [0.3155, 0.3953] | 0.0000 [0.0000, 0.0000] | 0.3219 [0.2886, 0.3560] | 0.0000 [0.0000, 0.0000] | 0.3528 [0.3152, 0.3921] | 0.0000 [0.0000, 0.0000] | 0.2453 [0.2020, 0.3006] | 0.0000 [0.0000, 0.0000] |
| `stairs` | 0.4877 [0.4286, 0.5736] | 0.0667 [0.0000, 0.2000] | 0.5245 [0.4663, 0.6005] | 0.0667 [0.0000, 0.2000] | 0.5762 [0.5236, 0.6470] | 0.0793 [0.0042, 0.2155] | 0.6199 [0.5640, 0.6870] | 0.0667 [0.0000, 0.2000] |
<!-- /table:by_activity -->

## 3. All-activities summary

<!-- table:all_activities -->
| Setting | Mean AUROC [95% CI] | Mean sensitivity [95% CI] |
|---|---:|---:|
| k=5 | 0.5969 [0.5832, 0.6106] | 0.2253 [0.1937, 0.2679] |
| k=10 | 0.6223 [0.6073, 0.6385] | 0.2316 [0.2002, 0.2744] |
| k=20 | 0.6510 [0.6359, 0.6668] | 0.2379 [0.2037, 0.2844] |
| 95% variance | 0.6319 [0.6205, 0.6429] | 0.2409 [0.2066, 0.2819] |
<!-- /table:all_activities -->

These all-activities rows average the seven activity cases within each participant before summarizing across the 15 participants.

![Novelty detection comparison](../../results/novelty/fig_novelty_comparison.png)

## 4. Interpretation

For every k, `ball_toss` and `squats` had mean AUROC below 0.5 (and k=5 `stairs` also did); below-chance AUROC means the unknown windows tended to receive scores that were more normal than known-activity windows rather than more anomalous, not that every individual window reversed rank.

The k setting changes results by activity: k=5 is highest for `jump` and `squats`, k=20 is highest for `ball_toss`, `lift_weight`, and `normal_walk`, 95% variance is highest for `cutting` and `stairs`; no single k is highest everywhere.

Overall all-activities sensitivity at the 5% threshold is 0.1266 for IF full, 0.2079 for IF PCA 95%, 0.2253 for PCA error k=5, 0.2316 for PCA error k=10, 0.2379 for PCA error k=20, and 0.2409 for PCA error 95%.

The PCA-error comparison with Isolation Forest is descriptive only. Performance depends on activity and representation, and the 95% CIs overlap in several settings, so this report does not claim superiority.

Formal significance tests and paired comparisons are reserved for P5-09.
