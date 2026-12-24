# Phase 3 clustering results

This note describes the files produced by [`notebooks/06_clustering.ipynb`](../../notebooks/06_clustering.ipynb) from `data/features/features_v2.csv`. The reported values below are from the current 12,114-row active-window feature dataset and the notebook's 15-fold participant-level LOPO evaluation. Each fold selects its own K using its training Silhouette scores. Re-run the notebook to regenerate the output files.

The latest run reports three undefined right-foot acceleration correlations in one window. The X, Y, and Z axes are each constant there, so the Pearson correlations are undefined; these are not missing sensor readings. The values remain unchanged in the source CSV and are median-imputed using only each fold's training participants before scaling and clustering.

## Output files

### Silhouette-versus-K table

File: [`results/clustering/silhouette_vs_k.csv`](../../results/clustering/silhouette_vs_k.csv)

One row summarizes each tested number of clusters. Silhouette is computed on a reproducible, participant-balanced sample of up to 2,000 training rows in each fold, then summarized across folds. This global summary is descriptive; it is not used to select one K for every held-out participant.

| Column | Meaning |
| --- | --- |
| `n_clusters` | K-means cluster count, from 4 through 12. |
| `mean_silhouette` | Mean training-fold Silhouette score for this K. |
| `std_silhouette` | Standard deviation of the fold scores. |
| `valid_folds` | Number of folds with a valid score. |

Current mean Silhouette scores:

| K | Mean Silhouette |
| ---: | ---: |
| 4 | 0.243531 |
| 5 | 0.195345 |
| 6 | 0.200461 |
| 7 | 0.132860 |
| 8 | 0.121238 |
| 9 | 0.116011 |
| 10 | 0.118471 |
| 11 | 0.117628 |
| 12 | 0.118237 |

K=4 has the highest global mean score (0.243531), followed by K=6 (0.200461) and K=5 (0.195345). The fold-specific selections are listed in `clustering_selected_k_by_fold.csv`; K=4 was selected in all 15 folds (training Silhouette range 0.238292 to 0.254304). D17's stability analysis (`src/clustering_stability.py`) selects the same `k = 4`. Silhouette scores are unsupervised partition diagnostics, not evidence of the best activity-recognition model.

### Per-fold Silhouette scores and selected K

Files:

- [`results/clustering/clustering_silhouette_by_fold.csv`](../../results/clustering/clustering_silhouette_by_fold.csv)
- [`results/clustering/clustering_selected_k_by_fold.csv`](../../results/clustering/clustering_selected_k_by_fold.csv)

The first file records every tested K and its training Silhouette score/status for each LOPO fold. The second records the fold's selected K, its corresponding training Silhouette score, number of training participants, and Silhouette sample size.

| Held-out participant | Selected K | Selected training Silhouette |
| --- | ---: | ---: |
| BT01 | 4 | 0.254304 |
| BT02 | 4 | 0.251168 |
| BT03 | 4 | 0.243233 |
| BT06 | 4 | 0.242855 |
| BT07 | 4 | 0.238926 |
| BT08 | 4 | 0.239159 |
| BT09 | 4 | 0.247650 |
| BT10 | 4 | 0.238292 |
| BT11 | 4 | 0.249302 |
| BT12 | 4 | 0.238986 |
| BT13 | 4 | 0.239200 |
| BT14 | 4 | 0.241011 |
| BT15 | 4 | 0.242597 |
| BT16 | 4 | 0.243121 |
| BT17 | 4 | 0.243153 |

### Silhouette-versus-K figure

File: [`results/clustering/silhouette_vs_k.png`](../../results/clustering/silhouette_vs_k.png)

The x-axis is K and the y-axis is the mean training-fold Silhouette score. Error bars show the standard deviation across participant folds. Larger Silhouette values indicate better separation and cohesion under this metric; they do not measure activity-prediction accuracy or replace fold-specific K selection.

### Clusters-versus-activity contingency table

File: [`results/clustering/clustering_vs_activity.csv`](../../results/clustering/clustering_vs_activity.csv)

This long-form table contains held-out observations assigned using each fold's selected K (K=4 in all 15 folds). Each row gives the count of windows for one activity within one cluster for one held-out participant.

| Column | Meaning |
| --- | --- |
| `held_out_participant` | Participant excluded from that fold's imputer, scaler, and K-means fit. |
| `cluster_id` | Fold-local K-means cluster number assigned to that held-out observation. |
| `activity_label` | Real activity label, used only for this external comparison. |
| `window_count` | Number of held-out windows for that participant/cluster/activity combination. |

The file has 217 populated combinations across 15 held-out participants. Cluster IDs are local to independently fitted folds; do not sum rows across participants as if a given ID had a shared meaning across models. Multiple activities in one participant's cluster indicate that the unsupervised partition groups those activities together; the cluster is not renamed as an activity.

### Readable per-participant contingency tables

File: [`results/clustering/clustering_vs_activity_crosstab.csv`](../../results/clustering/clustering_vs_activity_crosstab.csv)

This wide table has one row per held-out participant and cluster ID, and one column per real activity. The cell values are held-out window counts. The participant column keeps cluster IDs scoped to the fold that produced them; the notebook also displays a separate cross-tab for each participant.

### Per-participant clustering metrics

File: [`results/clustering/clustering_metrics_by_participant.csv`](../../results/clustering/clustering_metrics_by_participant.csv)

One row reports external metrics for the held-out participant in each LOPO fold, using that fold's selected K.

| Column | Meaning |
| --- | --- |
| `fold` | LOPO fold number. |
| `held_out_participant` | Participant evaluated in that fold. |
| `n_clusters` | Fold-specific selected K used to generate held-out cluster IDs. |
| `selected_training_silhouette` | The training-only Silhouette score used to select this fold's K. |
| `adjusted_rand_index` | ARI between held-out cluster IDs and activity labels. |
| `normalized_mutual_information` | Arithmetic-average NMI between held-out cluster IDs and activity labels. |

### Summary clustering metrics

File: [`results/clustering/clustering_metrics_summary.csv`](../../results/clustering/clustering_metrics_summary.csv)

This file summarizes the per-participant external scores. `mean` and `std` are calculated across the 15 participant folds; they are not pooled scores over all windows.

| `metric` | Mean | Standard deviation |
| --- | ---: | ---: |
| `adjusted_rand_index` | 0.355046 | 0.031725 |
| `normalized_mutual_information` | 0.492871 | 0.020980 |

ARI is near zero for agreement around chance and can be negative. NMI ranges from zero to one; higher values indicate more shared information. Both compare partitions and are invariant to permutations of cluster numbers. They do not turn cluster IDs into activity predictions.

## Re-running the outputs

From the repository root with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\06_clustering.ipynb
```

The notebook overwrites the result CSVs and PNG when rerun.

---

## Phase 4 clustering stability and k selection (`P4-05`, `features_v2.csv`)

Implemented in [`src/clustering_stability.py`](../../src/clustering_stability.py) (decision [D17](../decisions.md)) on the 12,114 active windows of `data/features/features_v2.csv` (15 participants, 378 predictors), reusing the exact median `SimpleImputer`, `StandardScaler`, `KMeans(init="k-means++", n_init=10, random_state=42)`, and participant-balanced Silhouette sampling (`<= 2,000` training rows, `seed=42`) from `notebooks/06_clustering.ipynb`.

### Stability table and selection (`results/clustering/clustering_stability.csv`, `clustering_stability_choice.csv`)

For `k in 4..12`:
- `silhouette_mean`, `silhouette_std`: across the 15 LOPO training folds.
- `seed_ari_mean`, `seed_ari_std`: 10-seed stability (`0, 11, 21, 42, 84, 123, 999, 2026, 2718, 31415`), ARI between each non-42 seed and the `seed=42` full-data fit.
- `resampling_ari_mean`, `resampling_ari_std`, `resampling_ari_p05`, `resampling_ari_p95`, `resampling_ari_median`: 30 seeded draws of 12 of 15 participants without replacement; each draw fits preprocessing + `KMeans(seed=42)` on the subsample, assigns all 12,114 windows, and computes ARI against the full-data fit on the same windows.
- `activity_ari`, `activity_nmi`: descriptive comparison of the full-data `seed=42` partition against `activity_label`.

| k | Silhouette (mean ± SD) | Seed ARI (mean ± SD) | Resampling ARI mean (5th–95th pct) | Activity ARI | Activity NMI |
|---:|---:|---:|---:|---:|---:|
| **4** | **0.2435 ± 0.0049** | 1.0000 ± 0.0000 | 0.9614 (0.9393–0.9831) | 0.3467 | 0.4800 |
| 5 | 0.1953 ± 0.0023 | 0.9976 ± 0.0020 | 0.9689 (0.9465–0.9885) | 0.4148 | 0.5293 |
| 6 | 0.2005 ± 0.0199 | 0.9993 ± 0.0005 | 0.9185 (0.5447–0.9920) | 0.3767 | 0.5026 |
| 7 | 0.1329 ± 0.0036 | 0.9978 ± 0.0042 | 0.9403 (0.9005–0.9786) | 0.2921 | 0.4740 |
| 8 | 0.1212 ± 0.0081 | 0.8907 ± 0.1536 | 0.7464 (0.5899–0.9518) | 0.3100 | 0.4918 |
| 9 | 0.1160 ± 0.0085 | 0.8879 ± 0.0922 | 0.8405 (0.6389–0.9744) | 0.3035 | 0.4890 |
| 10 | 0.1185 ± 0.0098 | 0.8053 ± 0.0960 | 0.7825 (0.6535–0.9626) | 0.3072 | 0.4976 |
| 11 | 0.1176 ± 0.0093 | 0.6656 ± 0.0792 | 0.6606 (0.5373–0.8775) | 0.2730 | 0.4991 |
| 12 | 0.1182 ± 0.0076 | 0.7294 ± 0.0830 | 0.7278 (0.5891–0.9564) | 0.2852 | 0.5207 |

**Selected `k = 4`:** highest `silhouette_mean` (`0.2435`) among `k` with `resampling_ari_p05 >= 0.60` (eligible `k`: `4, 5, 7, 9, 10`). Figure: [`results/clustering/clustering_stability_vs_k.png`](../../results/clustering/clustering_stability_vs_k.png).

### Limitations

- `features_v2.csv` retains only active windows (`active_fraction >= 0.25`); idle/transition windows are excluded.
- Consecutive 2-second windows overlap by 50% and are not independent samples.
- Resampling ARI compares each 12-participant fit against the 15-participant full-data fit (which shares 12/15 participants with each draw), and `k`-means assumes spherical clusters in standardized feature space.
- `activity_ari` and `activity_nmi` are descriptive only; clustering is not an activity classifier (`k = 5` aligns slightly better with the 7 activity labels descriptively, while `k = 4` maximizes Silhouette among stable `k`).

### Re-running clustering stability

```powershell
python -m src.clustering_stability
```
