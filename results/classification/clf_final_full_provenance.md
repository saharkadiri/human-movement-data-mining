# P4-03 full-feature classification provenance

## Classification results

[`clf_final_full.csv`](clf_final_full.csv) combines the existing
participant-level full-feature results for Logistic Regression and Random
Forest. It contains 15 LOPO folds per model (30 rows total), with a leading
`model` identifier. No LR or RF experiment was rerun to produce this table.

The source tables are [`clf_lr_full_participant_metrics.csv`](clf_lr_full_participant_metrics.csv)
and [`clf_rf_full_participant_metrics.csv`](clf_rf_full_participant_metrics.csv);
their run record is [`run_v2_models.txt`](../logs/run_v2_models.txt). The saved
held-out predictions for each model cover 12,114 unique window IDs. Their
participant IDs and true activity labels match the currently available
[`features_v2.csv`](../../data/features/features_v2.csv) exactly. The results
and current dataset contain 15 participants, so the earlier 12-fold
expectation does not match the actual project data.

The v2 dummy most-frequent baseline is recorded in
[`clf_dummy_full_participant_metrics.csv`](clf_dummy_full_participant_metrics.csv),
[`clf_dummy_full_pooled_metrics.csv`](clf_dummy_full_pooled_metrics.csv), and
[`clf_dummy_full_predictions.csv`](clf_dummy_full_predictions.csv); its run
log is [`run_v2_dummy.txt`](../logs/run_v2_dummy.txt). The previous v1 dummy
outputs are preserved under [`v1_all_windows/`](../sensitivity/v1_all_windows/).

## Dataset comparison

Available feature files:

| File | Shape | SHA-256 |
|---|---:|---|
| [`features_v1.csv`](../../data/features/features_v1.csv) | 14,504 × 392 | `e50e97d3f0f0092cbcbe6a802e119767cf49e815130872d545fd22e846adc7d8` |
| [`features.csv`](../../data/processed/windowed_v2/features.csv) | 14,504 × 392 | `664f2fdead4a584df5bc1f0d820f52cf9cd254c6c88365b519562c3901d7626f` |
| [`features_v2.csv`](../../data/features/features_v2.csv) | 12,114 × 395 | `ec85c5643c733722b5ffa06f6661e1eb4b17333586e8832ddd8a67d323217ab2` |

The two local v1 CSVs have identical headers, row order, and window IDs. Their
CSV bytes differ in exactly one field, adding three bytes to the processed
copy: `BT10_lift_weight_2_1_0lbs-l-l_on_000008`, feature
`foot_imu_r_accel_x_corr_foot_imu_r_accel_z`, is blank/NaN in
`data/features/features_v1.csv` and `1.0` in
`data/processed/windowed_v2/features.csv`. Both files use LF line endings.

The underlying 400-sample window has constant values for both channels (one
unique value per channel, with only floating-point epsilon in the calculated
standard deviation), so the correlation is undefined. The current v1 NaN is
consistent with that; `1.0` is a degenerate-correlation artifact. D14 filters
this window out: it is absent from the current v2 file. Comparing all shared
columns for all 12,114 retained windows shows exact equality between current
v2 and the corresponding current-v1 rows. Thus this observed v1 discrepancy
does not affect the retained movement-feature values in v2.

The README records older expected hashes (`9130bc0c…` for v1 and
`788f26ba…` for v2), but those exact files are not available for byte-level
comparison. The v1 hash difference between the two local copies is explained
by the one three-byte field difference above; it is not caused by line-ending
or general CSV float-format differences. The cause of the README-to-current
hash differences cannot be established from the available artifacts alone.
Hashes are recorded as provenance identifiers, not used by themselves to
invalidate semantically matching results.

## Results summary

Pooled held-out results from the saved prediction tables:

| Model | Pooled macro-F1 | Pooled balanced accuracy | Mean participant macro-F1 |
|---|---:|---:|---:|
| LR | 0.898961 | 0.900599 | 0.896779 |
| RF | 0.889016 | 0.871726 | 0.883462 |
| Dummy most-frequent baseline (v2) | 0.059229 | 0.142857 | 0.058796 |

Squats is the weakest class in both confusion matrices: LR F1 is 0.619699
with 182 squat windows predicted as `lift_weight`; RF F1 is 0.535549 with 329
such errors. Per-class F1 values are also in
[`per_class_f1_v1_vs_v2.csv`](../sensitivity/per_class_f1_v1_vs_v2.csv). The reorganized
hardest-activity outputs are [`clf_hardest_confusion_counts.csv`](clf_hardest_confusion_counts.csv),
[`clf_hardest_per_class.csv`](clf_hardest_per_class.csv), and
[`fig_clf_hardest_confusion.png`](fig_clf_hardest_confusion.png).

Dataset content fingerprints, which normalize row and column order, round
floating-point columns to 10 decimals, and are independent of CSV line endings,
are documented in the repository [README](../../README.md).
