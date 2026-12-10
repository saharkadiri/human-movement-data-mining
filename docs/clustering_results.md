# Phase 3 clustering results

This note describes the files produced by [`notebooks/06_clustering.ipynb`](../notebooks/06_clustering.ipynb) from `data/features/features_v1.csv`. The reported values below are from the current 14,504-row feature dataset and the notebook's 15-fold participant-level LOPO evaluation. Each fold selects its own K using its training Silhouette scores. Re-run the notebook to regenerate the output files.

The latest run reports three undefined right-foot acceleration correlations in one window. The X, Y, and Z axes are each constant there, so the Pearson correlations are undefined; these are not missing sensor readings. The values remain unchanged in the source CSV and are median-imputed using only each fold's training participants before scaling and clustering.

## Output files

### Silhouette-versus-K table

File: [`results/tables/silhouette_vs_k.csv`](../results/tables/silhouette_vs_k.csv)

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
| 4 | 0.225567 |
| 5 | 0.222286 |
| 6 | 0.123308 |
| 7 | 0.122756 |
| 8 | 0.110010 |
| 9 | 0.109427 |
| 10 | 0.108313 |
| 11 | 0.111647 |
| 12 | 0.114289 |

K=4 has the highest global mean score, with K=5 close behind. The fold-specific selections are listed in `clustering_selected_k_by_fold.csv`; K=4 was selected for 14 participants and K=5 for BT11. Silhouette scores are unsupervised partition diagnostics, not evidence of the best activity-recognition model.

### Per-fold Silhouette scores and selected K

Files:

- [`results/tables/clustering_silhouette_by_fold.csv`](../results/tables/clustering_silhouette_by_fold.csv)
- [`results/tables/clustering_selected_k_by_fold.csv`](../results/tables/clustering_selected_k_by_fold.csv)

The first file records every tested K and its training Silhouette score/status for each LOPO fold. The second records the fold's selected K, its corresponding training Silhouette score, number of training participants, and Silhouette sample size.

| Held-out participant | Selected K | Selected training Silhouette |
| --- | ---: | ---: |
| BT01 | 4 | 0.224160 |
| BT02 | 4 | 0.223493 |
| BT03 | 4 | 0.224144 |
| BT06 | 4 | 0.221532 |
| BT07 | 4 | 0.225007 |
| BT08 | 4 | 0.225366 |
| BT09 | 4 | 0.223296 |
| BT10 | 4 | 0.225740 |
| BT11 | 5 | 0.228260 |
| BT12 | 4 | 0.225161 |
| BT13 | 4 | 0.231136 |
| BT14 | 4 | 0.228517 |
| BT15 | 4 | 0.224528 |
| BT16 | 4 | 0.224217 |
| BT17 | 4 | 0.228942 |

### Silhouette-versus-K figure

File: [`results/figures/silhouette_vs_k.png`](../results/figures/silhouette_vs_k.png)

The x-axis is K and the y-axis is the mean training-fold Silhouette score. Error bars show the standard deviation across participant folds. Larger Silhouette values indicate better separation and cohesion under this metric; they do not measure activity-prediction accuracy or replace fold-specific K selection.

### Clusters-versus-activity contingency table

File: [`results/tables/clustering_vs_activity.csv`](../results/tables/clustering_vs_activity.csv)

This long-form table contains held-out observations assigned using each fold's selected K (K=4 for most folds, K=5 for BT11). Each row gives the count of windows for one activity within one cluster for one held-out participant.

| Column | Meaning |
| --- | --- |
| `held_out_participant` | Participant excluded from that fold's imputer, scaler, and K-means fit. |
| `cluster_id` | Fold-local K-means cluster number assigned to that held-out observation. |
| `activity_label` | Real activity label, used only for this external comparison. |
| `window_count` | Number of held-out windows for that participant/cluster/activity combination. |

The file has 235 populated combinations across 15 held-out participants. Cluster IDs are local to independently fitted folds; do not sum rows across participants as if a given ID had a shared meaning across models. Multiple activities in one participant's cluster indicate that the unsupervised partition groups those activities together; the cluster is not renamed as an activity.

### Readable per-participant contingency tables

File: [`results/tables/clustering_vs_activity_crosstab.csv`](../results/tables/clustering_vs_activity_crosstab.csv)

This wide table has one row per held-out participant and cluster ID, and one column per real activity. The cell values are held-out window counts. The participant column keeps cluster IDs scoped to the fold that produced them; the notebook also displays a separate cross-tab for each participant.

### Per-participant clustering metrics

File: [`results/tables/clustering_metrics_by_participant.csv`](../results/tables/clustering_metrics_by_participant.csv)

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

File: [`results/tables/clustering_metrics_summary.csv`](../results/tables/clustering_metrics_summary.csv)

This file summarizes the per-participant external scores. `mean` and `std` are calculated across the 15 participant folds; they are not pooled scores over all windows.

| `metric` | Mean | Standard deviation |
| --- | ---: | ---: |
| `adjusted_rand_index` | 0.355278 | 0.059816 |
| `normalized_mutual_information` | 0.487908 | 0.055596 |

ARI is near zero for agreement around chance and can be negative. NMI ranges from zero to one; higher values indicate more shared information. Both compare partitions and are invariant to permutations of cluster numbers. They do not turn cluster IDs into activity predictions.

## Re-running the outputs

From the repository root with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\06_clustering.ipynb
```

The notebook overwrites the result CSVs and PNG when rerun.
