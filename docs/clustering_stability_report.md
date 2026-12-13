# Clustering Stability Analysis

## Experimental methodology

This analysis used the existing participant-level Leave-One-Participant-Out (LOPO) splits in `src/splitting.py` and the feature dataset `data/features/features_v1.csv`. It evaluated fixed K=4 and K=5 for all 15 folds and 10 seeds: `0, 11, 21, 42, 84, 123, 2026, 31415, 2718, 999`. Each run used `init="k-means++"`, `n_init=10`, and the listed random seed. All seeds within a fold used exactly the same training observations and scaled feature matrix.

As in Phase 3, each fold replaced infinities with missing values, fitted median `SimpleImputer` on training participants only, fitted `StandardScaler` on the training-imputed matrix only, and transformed held-out observations with those fitted preprocessing steps. The numeric feature list excluded the participant ID, trial ID, activity label, and metadata columns. Activity labels were used only after clustering for held-out ARI and NMI.

The Silhouette score used the fixed Phase 3-style participant-balanced sample of up to 2,000 training observations, sampled once with seed 42 for every seed run in that fold. Pairwise stability compared the 10 seed-derived cluster assignments within each fold and K using ARI. It therefore measures assignment stability, while external ARI and NMI measure agreement with activity labels.

## Pairwise stability summary

Activity ARI/NMI compare held-out cluster assignments with activity labels. Pairwise ARI/NMI instead compare the cluster assignments from two different random seeds on the exact same held-out rows. Both pairwise metrics are invariant to arbitrary cluster-number permutations; values closer to 1 indicate more similar partitions. Similar average Silhouette scores do not guarantee identical assignments: Silhouette measures geometry and cohesion/separation for each individual partition, not agreement between two partitions.

Each unordered seed pair is evaluated once (`seed_a < seed_b`), within a single fold, held-out participant, and K. The held-out row positions and their order must match exactly, and invalid or missing assignments are excluded. The summary CSV counts all valid unique seed pairs, but its means and standard deviations are calculated from fold-level averages so multiple seed pairs within one fold are not treated as independent evaluation folds. A fold's average is the mean across its valid seed pairs. `n_folds` counts folds with at least one valid pair. With 10 valid seeds, each fold/K contributes 45 unique pairs.

The pairwise summary CSV retains results for each evaluated K, but the pairwise plots are intentionally fixed at K=4. The comparison plot shows fold-level mean ARI and NMI with standard-deviation error bars; the participant heatmap shows the corresponding K=4 averages by held-out participant. The only generated plots are the three K=4 seed-score plots, this pairwise comparison plot, and this pairwise heatmap.

| K | Seed pairs | Pairwise ARI mean | Pairwise ARI std across folds | Pairwise NMI mean | Pairwise NMI std across folds | Folds |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 675 | 0.999218 | 0.001009 | 0.998393 | 0.002092 | 15 |
| 5 | 675 | 0.992249 | 0.020118 | 0.990480 | 0.014801 | 15 |

## Aggregate seed variation

| K | Silhouette mean +/- std | External ARI mean +/- std | External NMI mean +/- std | Mean pairwise ARI |
|---:|---:|---:|---:|---:|
| 4 | 0.225579 +/- 0.002506 | 0.355644 +/- 0.057071 | 0.488592 +/- 0.052668 | 0.999218 |
| 5 | 0.221712 +/- 0.008944 | 0.322781 +/- 0.048636 | 0.482775 +/- 0.048532 | 0.992249 |

## Silhouette comparison

The mean training Silhouette was 0.225579 for K=4 and 0.221712 for K=5. K=4 has the higher mean cohesion/separation score.

## External ARI and NMI comparison

Mean external ARI was 0.355644 for K=4 and 0.322781 for K=5. Mean external NMI was 0.488592 and 0.482775, respectively. ARI and NMI are reported separately from pairwise seed stability and do not represent supervised prediction accuracy.

## Pairwise stability comparison

The mean of the fold-level pairwise seed ARI summaries was 0.999218 for K=4 and 0.992249 for K=5. The minimum and maximum values for a fold-level mean are therefore shown in the generated tables and plots rather than being pooled across observations.

## Variation across participants

Across 15 held-out participants, seed/fold metric variation was largest enough to be visible in the fold plots and the comparison boxplots. Row-level standard deviations across all seeds and folds were:

| K | Silhouette std | External ARI std | External NMI std |
|---:|---:|---:|---:|
| 4 | 0.002506 | 0.057071 | 0.052668 |
| 5 | 0.008944 | 0.048636 | 0.048532 |

## Seed variation and final choice

The data-driven ranking jointly considered mean Silhouette, external ARI, external NMI, and pairwise seed stability. It recommends **K=4** with **random seed 0**. Over the selected seed and K, the fold means were Silhouette 0.225642, external ARI 0.355919, and external NMI 0.488785.

Separate K=4 seed comparison plots show how the three scores vary by random seed across the 15 LOPO folds, with error bars showing participant-fold standard deviations. The corresponding seed-summary table is `clustering_stability_k4_by_seed.csv`.

This choice is justified by the combined aggregate evidence: stability and external agreement indicate whether the partition is both reproducible and meaningfully aligned with the activity partition. It is not chosen from a test result or by tuning on held-out labels.

K=5 was not selected because it did not win the combined evidence ranking. This may still indicate a useful nearby partition, but its aggregate Silhouette, external agreement, or seed stability was weaker according to the recorded metrics.

## Limitations and unexpected findings

- External ARI and NMI remain descriptive external evaluations and do not establish activity-class predictive performance.
- Cluster labels are arbitrary and K-means fits are fold-local, so cluster IDs should not be aligned across LOPO folds.
- The Silhouette statistic is based on a participant-balanced sample rather than every training window, preserving the Phase 3 convention.
- Small participant or fold differences can dominate aggregate comparisons; the figures show within-fold and across-fold variation.
- Seed variation can reflect local minima or splitting differences even with `n_init=10`.
- Pairwise metrics are conditional on this dataset, preprocessing, K-means settings, and selected seeds; a high score does not establish stability under different samples or model settings.
- If fewer than two valid seed assignments are available for a fold/K, there is no pair to compare for that fold. Undefined pair scores are omitted, and the summary's `n_folds` reflects only folds with valid pairs.
