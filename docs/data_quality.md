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

**Shank: clipped.** The shank gyroscopes cannot record more than +/-400 deg/s. In normal_walk, the z axis reaches this limit in all 15 participants during fast walking, so the peak rotation speeds are cut off:

| Walking speed | Samples at exactly 400 deg/s (per shank sensor) |
| ------------- | ----------------------------------------------: |
| 1.8 m/s | about 8-9% |
| 2.0 m/s | about 10% |
| 2.5 m/s | about 16% |

All 75 walking trials at these three speeds have at least one clipped shank channel. In 10 of them, a shank channel reads 399 deg/s or more for over 20% of samples.

**Foot: not clipped at 400 deg/s.** The foot gyroscopes have a wider range, with a maximum of about 1,147 deg/s. They often read above 400 deg/s in fast walking, which is real fast movement. Only 12 of the 976 raw trials reach the foot limit, and only for a few samples.

**The saved table of 55 trials.** The [quality scan table](../extensions/multiwindow_novelty/data_quality/quality_f2_clipped_not_faulty_trials.csv) lists trials where a gyroscope channel reads 399 deg/s or more for over 20% of samples. The scan applied this threshold to the foot channels too. Only 10 trials were flagged for a shank channel, which is real clipping. The other 45 were flagged only because of foot channels, which shows fast movement, not a sensor limit. All 45 also have some shank clipping, below the 20% threshold.

## Overlap between the training data and the dataset's Phase 3

BT01, BT02 and BT13 appear in both. All 55 Phase 3 trials that share a name with a training trial are different recordings ([`phase3_overlap_alignment.csv`](../results/data_quality/phase3_overlap_alignment.csv)). The preregistered exclusion of four BT13 trials was therefore cautious, and is kept.
