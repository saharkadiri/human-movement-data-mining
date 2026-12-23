# Data checks

- `phase3_raw_overlap_comparison.csv` and `phase3_overlap_alignment.csv`: the 55 Phase 3 trials of BT01, BT02, and BT13 whose names match training trials are different recordings, with no shared signal segment.
- `v1_missing_raw_trials.csv` and `trial_counts_and_bt01_report.md`: 976 raw trials; 29 stairs trials shorter than 2 s give no window, so 947 trials are used.
- `bt01_top15_pca_contributions.csv` and `top_channels_bt01_vs_others.csv`: BT01?s right-shank gyroscope is saturated/offset (z mean ~380 deg/s, ~70% of samples at the 400 deg/s limit) in all cutting and stairs trials only.
