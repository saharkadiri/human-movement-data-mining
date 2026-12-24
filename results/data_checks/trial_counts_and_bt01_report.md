# Inspection checks

Read-only analysis. Full per-file and per-feature tables are in the CSV files listed below.

## A. Trial counts

Raw files: 976; v1 unique trials: 947; v2 unique trials: 947.

| activity | raw | v1 | v2 | absent from v1 |
|---|---:|---:|---:|---:|
| ball_toss | 75 | 75 | 75 | 0 |
| cutting | 60 | 60 | 60 | 0 |
| jump | 175 | 175 | 175 | 0 |
| lift_weight | 200 | 200 | 200 | 0 |
| normal_walk | 162 | 162 | 162 | 0 |
| squats | 50 | 50 | 50 | 0 |
| stairs | 254 | 225 | 225 | 29 |

947 is the number of raw trials represented in both feature files. The current raw inventory has 976 files; 29 are missing from v1. All 29 are stairs, shorter than 2 s, and measured at 200 Hz. Current raw file count is 976, one more than the 975 dataset activity summary.

Files: `raw_trial_inventory.csv` (not kept; all raw files); `feature_trial_counts.csv` (not kept); `v1_missing_raw_trials.csv` (full missing-trial table).

Reason counts: shorter than 2 s = 29; failed rate check = 0; failed channel check = 0; other = 0.

## B. BT01 PCA reconstruction error

Fit exactly through the project detector for k=20: v1 numeric predictors, 14 participants excluding BT01 and squats; median imputation, standard scaling, PCA full solver. Fitted components: 20. Contribution is squared residual in standardized feature space.

Files: `bt01_pca_k20_scores.csv` (not kept; all BT01 window scores); `bt01_top15_pca_contributions.csv` (top 15 each for stairs and cutting); `top_channels_raw_trial_stats.csv` (not kept); `top_channels_bt01_vs_others.csv` (full comparisons; saturation shares at full-raw-dataset channel extrema).

BT01 window score summary:

| activity | windows | mean | median | min | max |
|---|---:|---:|---:|---:|---:|
| ball_toss | 106 | 0.176775 | 0.164712 | 0.107648 | 0.438387 |
| cutting | 148 | 5.135657 | 5.215047 | 3.606022 | 7.036267 |
| jump | 273 | 0.365557 | 0.324651 | 0.139405 | 0.939558 |
| lift_weight | 235 | 0.180359 | 0.171909 | 0.067896 | 0.487506 |
| normal_walk | 228 | 0.205955 | 0.183739 | 0.084736 | 0.521114 |
| squats | 56 | 0.191417 | 0.179760 | 0.110354 | 0.328747 |
| stairs | 25 | 5.426201 | 5.411880 | 4.624929 | 5.848051 |
