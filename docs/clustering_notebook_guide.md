# Clustering notebook guide

[`notebooks/06_clustering.ipynb`](../notebooks/06_clustering.ipynb) implements Phase 3 P3-10 (K-means) and P3-11 (external comparison with real activity labels). It uses the project feature data and existing participant-level split utilities to avoid mixing windows from the same participant across training and evaluation.

## Data and predictors

The notebook loads `data/features/features_v2.csv`, which currently contains 12,114 active windows. It uses the project's `get_predictor_columns` helper to select 378 numeric movement features while excluding identifiers, timestamps, activity labels, and annotation columns. The data's real activity field is named `activity_label`.

The participant ID, trial ID, and activity label remain metadata; none are included in the K-means feature matrix. In particular, activity labels are not used to fit clusters or choose K.

## Participant-level preprocessing and clustering

The clustering protocol is based on the documented Leave-One-Participant-Out (LOPO) split in `src/splitting.py`. No clustering-specific train/test protocol is specified in the project decisions, so the notebook applies the existing LOPO protocol: each fold holds out one participant and trains on the remaining participants.

For each fold, the notebook:

1. Replaces non-finite feature values with missing values and reports missingness.
2. Fits a median `SimpleImputer` on the training participants and transforms the held-out participant with that fitted imputer. The current feature file contains three undefined pairwise correlations in one right-foot window. Each right-foot acceleration axis is constant in that window, so these derived values are undefined; they are not missing sensor readings or other data-collection gaps. They remain unchanged in the source data and are imputed only inside each training fold.
3. Fits a `StandardScaler` on the imputed training features and applies it to the held-out participant without refitting.
4. Samples up to 2,000 training rows for Silhouette evaluation with a fixed seed and near-equal allocation by participant. Participants with fewer available rows contribute all their rows, and remaining sample capacity is redistributed across participants with rows left. The same sampled rows and precomputed pairwise distances are used across K values within each fold.
5. Fits K-means on all scaled training-participant rows for every K in `[4, 5, 6, 7, 8, 9, 10, 11, 12]`. Initialization is `k-means++`, `n_init=10`, and `random_state=42`. Invalid Silhouette cases are recorded with a status rather than treated as valid scores.
6. Selects the best valid K independently for that fold using training Silhouette only (lower K breaks exact ties). The chosen K and its training score are saved in `clustering_selected_k_by_fold.csv`; all per-fold candidate scores are saved in `clustering_silhouette_by_fold.csv`.
7. Uses only that fold's selected K-means model to assign the held-out participant to clusters. Held-out assignments are retained for external evaluation after K selection.

This separation prevents validation-participant data from affecting imputation, scaling, or cluster fitting. All participants are held out once, and no random window-level split is used.

## Selecting K

The notebook aggregates the training-fold Silhouette scores for each K and plots their means with fold standard-deviation error bars. This global table and plot are descriptive only. The notebook does **not** choose one global K: each fold selects its own K from its own training-fold scores, without using held-out features or labels.

For the current results, the global mean Silhouette is highest for K=4 (0.2435), followed by K=6 (0.2005) and K=5 (0.1953). K=4 is selected in all 15 folds (training Silhouette range `0.2383`–`0.2543`), matching D17's stability analysis (`src/clustering_stability.py`), which also selects `k = 4`. Silhouette describes cluster cohesion and separation. It does not show that K is optimal for activity recognition.

## External comparison with activity labels

Only after each fold selects K and predicts the held-out cluster IDs does the notebook use the real `activity_label` values. It compares each held-out fold's cluster IDs with those labels by:

- Calculating Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI) separately for each held-out participant, using that participant's fold-specific K.
- Summarizing each metric by its mean and standard deviation across participants.
- Writing a long-form contingency table of held-out participant, cluster ID, activity, and window count.
- Writing a wide contingency table with one row per held-out participant/cluster and one column per activity; the notebook also displays a separate cross-tab for each participant.
- Listing activities that occur together within held-out clusters.

Cluster IDs are arbitrary and are not activity predictions. IDs from different LOPO folds are not aligned, because each fold has a separately fitted K-means model. Therefore, the contingency file preserves the held-out participant dimension rather than combining same-numbered clusters across folds.

Current external results are ARI `0.355 ± 0.032` and NMI `0.493 ± 0.021` across participant folds. These describe agreement between two partitions; they are not classification accuracy.

## Outputs

The notebook creates or overwrites:

- [`results/tables/silhouette_vs_k.csv`](../results/tables/silhouette_vs_k.csv)
- [`results/tables/clustering_silhouette_by_fold.csv`](../results/tables/clustering_silhouette_by_fold.csv)
- [`results/tables/clustering_selected_k_by_fold.csv`](../results/tables/clustering_selected_k_by_fold.csv)
- [`results/figures/silhouette_vs_k.png`](../results/figures/silhouette_vs_k.png)
- [`results/tables/clustering_vs_activity.csv`](../results/tables/clustering_vs_activity.csv)
- [`results/tables/clustering_vs_activity_crosstab.csv`](../results/tables/clustering_vs_activity_crosstab.csv)
- [`results/tables/clustering_metrics_by_participant.csv`](../results/tables/clustering_metrics_by_participant.csv)
- [`results/tables/clustering_metrics_summary.csv`](../results/tables/clustering_metrics_summary.csv)

For a description of each result file's columns and interpretation, see [`clustering_results.md`](./clustering_results.md).

## Running the notebook

Run the notebook end-to-end from the repository root:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\06_clustering.ipynb
```

Run the project's tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Phase 4 stability analysis (`src.clustering_stability`)

To jointly evaluate Silhouette and cluster stability across `k = 4..12` on `features_v2.csv` (decision [D17](./decisions.md)), run:

```powershell
.\.venv\Scripts\python.exe -m src.clustering_stability
```

This reuses the exact imputer, scaler, `KMeans`, and participant-balanced Silhouette sampling settings above and writes [`results/tables/clustering_stability.csv`](../results/tables/clustering_stability.csv), [`results/tables/clustering_stability_choice.csv`](../results/tables/clustering_stability_choice.csv), and [`results/figures/clustering_stability_vs_k.png`](../results/figures/clustering_stability_vs_k.png). See [`clustering_results.md`](./clustering_results.md) for the summary table and limitations.
