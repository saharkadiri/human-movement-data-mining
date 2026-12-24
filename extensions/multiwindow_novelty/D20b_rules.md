# D20b preregistration: novelty extension

Motivation: this post-hoc extension follows the observation that novelty detectors miss unknown activities resembling known ones, and BT01 has a faulty right-shank gyroscope in cutting and stairs. Training participants only (15 participants x 7 activities) from features_v2; no Phase 3 inputs. Adopted variants will later be tested once on Phase 3 under these fixed rules.

## Fixed methods and settings
Cases follow src/novelty.py: leave one participant out, then one activity unknown and the other six known. Predictors are src.leakage_checks.get_predictor_columns. Seed 42. Five-fold participant-grouped OOF calibration via src.splitting.inner_group_kfold_splits; every known training window gets one score. Threshold is src.novelty.participant_balanced_threshold, weighted 95th percentile with equal participant total weight; strict score > threshold flags unknown. Final fit uses all known training windows.
Settings: IF full (project detector, median imputation); IF PCA 95% (median imputation, StandardScaler, PCA 95%, IF); PCA reconstruction error k=20 and 95% (project detector, median imputation, StandardScaler, full solver); MSP (src.classifiers shared LR C=1.0, fit on six activities, score 1-max predicted probability, refit each calibration fold); Mahalanobis (median imputer, StandardScaler, PCA 95%, class means and pooled Ledoit-Wolf covariance, minimum class-mean Mahalanobis distance; all fold-local).
Save all held-out per-window scores and OOF calibration scores with case, participant, trial, window index, activity, unknown flag, setting, m, score, and threshold.

## Multi-window and metrics
For m=1,3,5, order by window_index within trial and replace score by centred moving mean, truncated at trial edges. Apply identical aggregation to OOF calibration scores within participant/trial, then recalibrate threshold. Test windows never set thresholds. Per case metrics: AUROC, sensitivity, known-test false-alarm rate, weighted and mean-participant calibration FPR. Summaries per unknown activity and all activities (average cases within participant first), participant bootstrap mean 95% percentile CI (2,000 draws, seed 42).

## Regression
Re-run BT01 x jump and BT06 x squats for IF full and PCA error 95% through project code; compare AUROC, threshold, sensitivity with saved rows in results/tables/novelty_if_full.csv and novelty_pca_error.csv at atol 1e-9.

## Exploratory tests
Family A: IF full and PCA error 95%, m=5 vs m=1, AUROC and sensitivity, paired participant averages across seven activities (4 Wilcoxon tests). Family B: MSP vs IF full, MSP vs PCA error 95%, Mahalanobis vs IF full, Mahalanobis vs PCA error 95%, all m=1, AUROC and sensitivity (8 tests). Two-sided Wilcoxon zero_method=wilcox as src/stats.py; Holm correction within family; report rank-biserial effect and n non-zero pairs. Exploratory; non-significance is not equivalence. Flag per-activity pairs where both AUROCs <0.5 as “less inverse”, not detection.

## Post-hoc data quality and sensitivity
Scan every raw training trial and every gyro channel; saturation share is |value|>=399 deg/s. Flag trial-channel if share >20% or absolute mean >100 deg/s. Save all scan rows and flags. F is all feature windows in flagged trials (expected about 173). From saved scores remove F from test metrics only; thresholds unchanged. Report BT01 cases and activity/all-activity summaries before/after. From saved LR and RF full prediction tables recompute BT01 and pooled classification metrics with F removed, no retraining. Main results retain all windows.

## Adoption rules
R-a: adopt m=5 for a detector if all-activity mean AUROC does not decrease, sensitivity increases, and known-test false-alarm mean <=0.055. Check IF full and PCA error 95% separately; if both pass, apply m=5 to all six existing settings in main results.
R-b: recommend MSP or Mahalanobis only if all-activity AUROC exceeds both IF full and PCA error 95% with Holm-adjusted p<0.05 in family B, and sensitivity is no lower than either. IF full and PCA error remain fully reported.

## Outputs and checks
Generate regression and quality scan CSVs, per-window test/OOF CSVs, case metrics, summaries, tests, sensitivity CSVs, REPORT.md, DECISIONS.md, and fig_extension_auroc.png (mean AUROC by activity; existing/new colour; m=1/m=5 shape; dashed 0.5). Verify 105 cases, complete settings x m coverage, OOF uniqueness, regression atol, and empty tracked-path git diff --stat. UTF-8 logs; save after each block and resume from saved outputs. Final report line: RUN COMPLETE.
