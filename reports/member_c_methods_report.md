# Member C Report: Clustering and Association Rules

## 1. Scope and dataset

This report summarizes the clustering and Association Rules analyses implemented in [`notebooks/06_clustering.ipynb`](../notebooks/06_clustering.ipynb) and [`notebooks/07_association_rules.ipynb`](../notebooks/07_association_rules.ipynb). Both use `data/features/features_v1.csv`; neither changes the source dataset.

The current file contains **14,504 windows**, **392 columns**, and **15 participants**. A window is a fixed-length sensor segment. Because windows from the same participant can be similar, both analyses use participant-level Leave-One-Participant-Out (LOPO) folds rather than randomly splitting individual windows. In each of 15 folds, one participant is held out and the other 14 participants form the training data.

The analyses answer different questions:

- **K-means clustering:** Can unsupervised groups be formed from numerical movement features, and how do those groups compare with activity labels that were not used to fit them?
- **Association Rules:** Which combinations of low, medium, and high movement-feature levels repeatedly co-occur?

Neither workflow treats cluster IDs or association rules as activity predictions.

## 2. Clustering method and decisions

### Input features and preparation

The clustering notebook selects **378 numerical movement predictors** using the project's predictor-selection helper. Participant and trial IDs, `activity_label`, timestamps, window identifiers, and annotation/metadata columns are excluded from the clustering matrix. The activity label is kept aside for external comparison only.

The predictors combine time- and frequency-domain summaries: 216 statistics over 36 real IMU channels, 36 statistics over six acceleration-magnitude triads, 18 acceleration-axis correlations, and 108 frequency-domain features (three per channel). The frequency features are dominant non-DC frequency in Hz, spectral energy as the **sum of squared samples** for a window, and Shannon spectral entropy in bits. The 400-sample windows use their measured sampling frequency (approximately 200 Hz) when mapping FFT bins to frequency. Further implementation details are in [`docs/feature_dictionary.md`](../docs/feature_dictionary.md) and [`docs/FFT_IMPLEMENTATION_REPORT.md`](../docs/FFT_IMPLEMENTATION_REPORT.md).

Three undefined acceleration-axis correlations are missing in one right-foot window: the X, Y, and Z axes are each constant, so all three pairwise correlations are undefined. For every LOPO fold:

1. A median `SimpleImputer` is fitted on that fold's 14 training participants.
2. The fitted imputer transforms both the training and held-out features.
3. A `StandardScaler` is fitted on the imputed training data and then applied unchanged to the held-out participant.

The imputer and scaler are learned separately in every fold. This avoids letting the held-out participant influence the feature representation.

### K-means and parameter choices

K-means partitions points by assigning them to the nearest cluster centroid. The implementation uses Euclidean distance after standardization. The candidate cluster counts are **K = 4 through 12**.

| Choice | Setting | Reason |
|---|---:|---|
| Initialization | `k-means++` | Spreads initial centroids using the data geometry and generally gives a better starting point than arbitrary initialization. |
| Repeated initializations | `n_init = 10` | Reduces sensitivity to one random centroid initialization without excessive computation. |
| Random seed | `42` | Makes centroid initialization and sampling reproducible. |
| Candidate K | 4–12 inclusive | Provides the requested range of cluster granularities for Silhouette comparison; it is an exploratory range, not a claim that the true number of activities is known. |
| Silhouette sample cap | 2,000 training windows per fold | Makes Silhouette calculation tractable while retaining a substantial sample. |
| Sample allocation | Participant-balanced, approximately 142–143 windows per training participant in each fold | Prevents participants with more windows from dominating the Silhouette sample. The fixed seed makes selected rows reproducible. |

K-means itself is fitted to **all scaled training windows** in each fold; the capped sample is used for Silhouette evaluation, not as the only data used to fit K-means.

### Choosing K and external evaluation

For each K in every fold, Silhouette is calculated on the sampled training windows using the labels assigned by that fold's training-fitted K-means model. Silhouette balances within-cluster cohesion and separation from neighboring clusters; higher values indicate a more separated partition under this metric. The fold selects the valid K with the highest training Silhouette. The held-out participant does not affect K selection.

Current results:

- The current mean Silhouette across folds is highest at **K=4: 0.2256**, followed by **K=5: 0.2223**. All nine K values had valid scores in all 15 folds.
- Fold-specific selection chose **K=4 in 14 folds** and **K=5 in one fold** (held-out participant BT11).
- Global mean Silhouette is descriptive only; it is not used as a single K for evaluating every participant.

After each fold has selected K, the corresponding fitted K-means model assigns clusters to the held-out participant. Only then are held-out `activity_label` values used to calculate external comparison metrics:

- **Adjusted Rand Index (ARI): 0.3553 ± 0.0598** across 15 participants.
- **Normalized Mutual Information (NMI): 0.4879 ± 0.0556** across 15 participants.

ARI and NMI compare two partitions while accounting for arbitrary cluster numbering. They are not classification accuracy. Cluster IDs are fold-local and are never renamed as activity names.

## 3. Association Rules method and decisions

### Input features and transaction design

Association Rules uses four numerical, understandable features:

1. Left thigh acceleration magnitude RMS.
2. Right thigh acceleration magnitude RMS.
3. Left foot acceleration magnitude RMS.
4. Right foot acceleration magnitude RMS.

RMS summarizes acceleration magnitude within each window. Using four features keeps transactions readable and focuses on movement intensity at bilateral thigh and foot locations. Participant IDs, trial IDs, activity labels, and other metadata are not transaction items.

For each LOPO fold, each feature's one-third and two-thirds quantiles are calculated using only the 14 training participants. Values are converted to `low`, `medium`, or `high`; the exact training boundaries are applied unchanged to the held-out participant. Thus each window becomes a transaction with one category item for each of the four features. Bins are relative to a fold's training distribution, not universal physical thresholds.

### FP-Growth and rule parameters

FP-Growth mines frequent itemsets by compressing training transactions into a frequent-pattern structure. Association rules are generated from those itemsets. The held-out transactions are used only to calculate metrics for these already-mined rules; no held-out itemsets or rules are discovered.

| Choice | Setting | Reason |
|---|---:|---|
| Quantile categories | 3 (`low`, `medium`, `high`) | Gives interpretable levels while retaining more information than a simple low/high split. |
| Minimum training support | 0.05 | Excludes itemsets found in fewer than 5% of the training windows, limiting very rare patterns. |
| Minimum training confidence | 0.60 | Retains rules where at least 60% of training transactions with the antecedent also contain the consequent. |
| Maximum itemset length | 3 | Keeps rules short enough to interpret and limits combinatorial complexity. |
| Random seed | 42 | Recorded for reproducibility; quantile binning and FP-Growth here are deterministic for the supplied data/order. |
| Important-rule report | At least 3 training folds, mean held-out support at least 0.02, and mean held-out lift greater than 1 | Highlights recurring rules that also occur meaningfully in held-out data and outperform the consequent's baseline prevalence. |

These are transparent analysis thresholds, not parameters selected by optimizing held-out performance.

### Metric definitions and current results

- **Support:** fraction of windows containing both antecedent and consequent.
- **Confidence:** fraction of antecedent windows that also contain the consequent.
- **Lift:** confidence divided by the consequent's prevalence. Lift above 1 means the consequent is more common when the antecedent occurs than in the held-out windows overall.

The notebook mines **76 frequent itemsets per fold** and **1,593 fold-level rule evaluations** across the 15 held-out participants. Its aggregate summary contains **107 unique rules**. **101 rules** recur in all 15 folds; the other 6 recur in 13 folds. The ten rules in the important-rule table each recur in 15/15 folds and have 15 valid held-out evaluations. A valid held-out evaluation requires both sides of the rule to occur, so confidence and lift are defined; their aggregate means use valid evaluations only.

As an example, “high left-thigh RMS → high right-thigh RMS” had mean held-out support **32.2%**, confidence **96.2%**, and lift **2.93** across 15 valid participant evaluations. This means those binned feature states frequently co-occur in held-out windows. It does not show that one movement causes another or identify the activity.

## 4. Data characteristics and limitations

The four Association Rules features are correlated: left/right thigh RMS have Pearson correlation **0.984**, and left/right foot RMS **0.942**. Many rules therefore express related bilateral intensity patterns; they should not be interpreted as independent evidence.

The dataset contributes between **676 and 1,160 windows per participant** (maximum/minimum ratio **1.72**). FP-Growth support is computed over pooled windows, so a participant with more windows can influence itemset frequency more than a participant with fewer windows. The current workflow reports the imbalance but intentionally preserves pooled training transactions rather than changing the agreed procedure.

Other limitations:

- The dataset has 15 participants; findings may not generalize to a different cohort or acquisition setup.
- Overlapping sensor windows can be statistically dependent.
- K-means is sensitive to distance geometry and represents groups by centroids; standardization is important when features have different scales.
- Silhouette evaluates geometric separation, not semantic activity recognition.
- Association-rule findings depend on selected features, fold-relative quantiles, and support/confidence thresholds.
- Neither workflow supports causal claims. Held-out clustering comparisons are external partition comparisons; Association Rules are feature co-occurrence patterns.

## 5. Reproducibility and related outputs

Run either notebook from the repository root using the project environment:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\06_clustering.ipynb
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks\07_association_rules.ipynb
```

The notebooks write detailed CSVs to `results/tables/` and figures to `results/figures/`. See [`member_c_graphs_guide.md`](member_c_graphs_guide.md) for a visual interpretation guide. More detailed workflow/output notes are in [`clustering_notebook_guide.md`](../docs/clustering_notebook_guide.md), [`clustering_results.md`](../docs/clustering_results.md), and [`association_rules.md`](../docs/association_rules.md).
