# Data quality

Known properties of the recordings and how the project handles them. No recording was modified.

## Trial counts

- The training data has **976 raw trials**.
- **29 stairs trials are shorter than 2 s** and cannot fill one window ([`v1_missing_raw_trials.csv`](../results/data_quality/v1_missing_raw_trials.csv)).
- The remaining **947 trials** give the 14,504 windows of `features_v1`. The active-window filter (decision [D14](decisions.md)) keeps 12,114 of them ([`active_filter_by_activity.csv`](../results/data_quality/active_filter_by_activity.csv)).

## BT01: offset on the right-shank gyroscope

In all of BT01's cutting and stairs trials, the z axis of the right-shank gyroscope has a mean of about 360 to 397 deg/s, with 41% to 90% of samples at the 400 deg/s limit. BT01's other activities do not show this offset.

- Channel comparison with the other participants: [`top_channels_bt01_vs_others.csv`](../results/data_quality/top_channels_bt01_vs_others.csv).
- These channels dominate BT01's PCA reconstruction error in cutting and stairs: [`bt01_top15_pca_contributions.csv`](../results/data_quality/bt01_top15_pca_contributions.csv).
- The main results keep these windows. A sensitivity check without BT01's 88 affected windows is in the [multi-window extension](../extensions/multiwindow_novelty/REPORT.md).

## Gyroscope range during fast walking

The gyroscopes saturate at +/-400 deg/s. In 55 other trials, at least one channel is at the limit for more than 20% of samples: 54 normal_walk trials, mostly with speed codes 1-8 to 2-5, and one stairs trial ([table](../extensions/multiwindow_novelty/data_quality/quality_f2_clipped_not_faulty_trials.csv)). This is a sensor-range limit, not treated as a sensor fault.

## Overlap between the training data and the dataset's Phase 3

BT01, BT02 and BT13 appear in both. All 55 Phase 3 trials that share a name with a training trial are different recordings ([`phase3_overlap_alignment.csv`](../results/data_quality/phase3_overlap_alignment.csv)). The preregistered exclusion of four BT13 trials was therefore cautious, and is kept.
