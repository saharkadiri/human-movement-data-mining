# Classification Statistical Analysis Report

*Source tables:* `results/classification/clf_final_full.csv` (Full baseline, 378 predictors) and `results/pca/clf_pca_sweep.csv` (`representation == "pca_v95"`). Across the 15 Leave-One-Participant-Out (LOPO) folds, PCA 95% retained `96` components in 4 fold(s), `97` components in 11 fold(s).

## Section 1 — Wilcoxon Signed-Rank Test

The paired Wilcoxon signed-rank test is conducted separately for Logistic Regression (LR) and Random Forest (RF) across the 15 paired participant-level LOPO observations.

### 1.1 Hypotheses

The following two-sided hypotheses are tested separately for **LR** and **RF**:

- **H0:** There is no systematic paired difference in macro-F1 between Full features and PCA 95%.
- **H1:** There is a systematic paired difference in macro-F1 between Full features and PCA 95%.

Significance level:

`alpha = 0.05`

### 1.2 Ranked Absolute Differences

Differences are defined as `difference = macro_f1_pca - macro_f1_full` and `absolute_difference = abs(difference)`. Exact zero differences are excluded prior to ranking. Nonzero absolute differences are ranked from smallest to largest with average ranks for ties, preserving the sign of each original difference. Ranks are computed independently within each classifier.

#### Logistic Regression (LR)

| participant_id | difference | absolute_difference | rank | sign |
|---|---:|---:|---:|---|
| BT01 | -0.003603 | 0.003603 | 1.0 | - |
| BT02 | -0.020396 | 0.020396 | 9.0 | - |
| BT03 | +0.004217 | 0.004217 | 3.0 | + |
| BT06 | -0.017321 | 0.017321 | 8.0 | - |
| BT07 | -0.069645 | 0.069645 | 14.0 | - |
| BT08 | +0.010277 | 0.010277 | 4.0 | + |
| BT09 | -0.004036 | 0.004036 | 2.0 | - |
| BT10 | -0.031946 | 0.031946 | 12.0 | - |
| BT11 | -0.017087 | 0.017087 | 7.0 | - |
| BT12 | -0.024371 | 0.024371 | 10.0 | - |
| BT13 | -0.011478 | 0.011478 | 5.0 | - |
| BT14 | -0.026943 | 0.026943 | 11.0 | - |
| BT15 | -0.037263 | 0.037263 | 13.0 | - |
| BT16 | -0.014371 | 0.014371 | 6.0 | - |
| BT17 | -0.071885 | 0.071885 | 15.0 | - |

#### Random Forest (RF)

| participant_id | difference | absolute_difference | rank | sign |
|---|---:|---:|---:|---|
| BT01 | -0.184866 | 0.184866 | 15.0 | - |
| BT02 | -0.024688 | 0.024688 | 3.0 | - |
| BT03 | -0.028480 | 0.028480 | 4.0 | - |
| BT06 | -0.054223 | 0.054223 | 10.0 | - |
| BT07 | -0.057075 | 0.057075 | 11.0 | - |
| BT08 | -0.032727 | 0.032727 | 6.0 | - |
| BT09 | -0.001182 | 0.001182 | 1.0 | - |
| BT10 | -0.095002 | 0.095002 | 14.0 | - |
| BT11 | -0.052955 | 0.052955 | 9.0 | - |
| BT12 | -0.052500 | 0.052500 | 8.0 | - |
| BT13 | -0.029788 | 0.029788 | 5.0 | - |
| BT14 | -0.051878 | 0.051878 | 7.0 | - |
| BT15 | -0.072472 | 0.072472 | 12.0 | - |
| BT16 | -0.012641 | 0.012641 | 2.0 | - |
| BT17 | -0.084867 | 0.084867 | 13.0 | - |

### 1.3 Wilcoxon Test Results

#### Logistic Regression (LR)

- **W_plus (sum of positive ranks):** 7.0
- **W_minus (sum of negative ranks):** 113.0
- **Wilcoxon statistic:** 7.0
- **Raw p-value:** 0.0012
- **Holm-adjusted p-value:** 0.0012
- **Effect size (matched-pairs rank-biserial correlation):** -0.8833
- **95% bootstrap confidence interval (mean paired difference):** [-0.0345, -0.0119]

#### Random Forest (RF)

- **W_plus (sum of positive ranks):** 0.0
- **W_minus (sum of negative ranks):** 120.0
- **Wilcoxon statistic:** 0.0
- **Raw p-value:** 0.000061
- **Holm-adjusted p-value:** 0.000122
- **Effect size (matched-pairs rank-biserial correlation):** -1.0000
- **95% bootstrap confidence interval (mean paired difference):** [-0.0797, -0.0367]

*Bootstrap note:* 95% percentile bootstrap confidence intervals for the mean paired difference use 10,000 resamples with replacement (sample size 15), fixed seed `42` for LR and `43` for RF, taking the 2.5th and 97.5th percentiles. Holm-Bonferroni correction is applied across the two raw p-values (LR and RF) only.

| Model | W_plus | W_minus | Wilcoxon statistic | p-value | Adjusted p-value | Effect size | CI_lower | CI_upper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | 7.0 | 113.0 | 7.0 | 0.0012 | 0.0012 | -0.8833 | -0.0345 | -0.0119 |
| RF | 0.0 | 120.0 | 0.0 | 0.000061 | 0.000122 | -1.0000 | -0.0797 | -0.0367 |

## Section 2 — Interpretation

### 2.1 Compare Mean Scores

#### Logistic Regression (LR)

- `mean_full` = 0.8968
- `mean_pca` = 0.8744
- `mean_difference` (PCA − Full) = -0.0224 (PCA higher on 2/15, Full higher on 13/15, ties: 0)

Descriptively, Full features have the higher mean macro-F1.

#### Random Forest (RF)

- `mean_full` = 0.8835
- `mean_pca` = 0.8278
- `mean_difference` (PCA − Full) = -0.0557 (PCA higher on 0/15, Full higher on 15/15, ties: 0)

Descriptively, Full features have the higher mean macro-F1.

### 2.2 Interpret Effect Size

#### Logistic Regression (LR)

- Rank-biserial correlation: $r = -0.8833$ (large magnitude).
- The effect size is negative, favouring **Full features** (positive values favour PCA, negative values favour Full, and near-zero values indicate little directional difference).

#### Random Forest (RF)

- Rank-biserial correlation: $r = -1.0000$ (large magnitude).
- The effect size is negative, favouring **Full features** (positive values favour PCA, negative values favour Full, and near-zero values indicate little directional difference).

### 2.3 Interpret Confidence Interval

#### Logistic Regression (LR)

- The 95% bootstrap confidence interval is **entirely negative** ([-0.0345, -0.0119]), which favours **Full features**.

#### Random Forest (RF)

- The 95% bootstrap confidence interval is **entirely negative** ([-0.0797, -0.0367]), which favours **Full features**.

### 2.4 Interpret p-value

#### Logistic Regression (LR)

- The Holm-adjusted p-value is **0.0012** ($\le 0.05$), so we **reject $H_0$**. There is statistically significant evidence of a systematic paired difference in macro-F1 between Full features and PCA 95%.

#### Random Forest (RF)

- The Holm-adjusted p-value is **0.000122** ($\le 0.05$), so we **reject $H_0$**. There is statistically significant evidence of a systematic paired difference in macro-F1 between Full features and PCA 95%.

### 2.5 Overall Interpretation

#### Logistic Regression (LR)

For LR, all four lines of evidence align: Full features achieve a higher mean macro-F1 (0.8968 vs 0.8744, `mean_difference = -0.0224`), the rank-biserial effect size is large and negative ($r = -0.8833$), the 95% bootstrap CI ([-0.0345, -0.0119]) lies entirely below zero, and the Holm-adjusted p-value is significant ($p_{\text{adj}} = 0.0012 \le 0.05$). Together, these results show a statistically significant performance drop when moving from Full features to PCA 95%.

#### Random Forest (RF)

For RF, all four lines of evidence align: Full features achieve a higher mean macro-F1 (0.8835 vs 0.8278, `mean_difference = -0.0557`), the rank-biserial effect size is large and negative ($r = -1.0000$), the 95% bootstrap CI ([-0.0797, -0.0367]) lies entirely below zero, and the Holm-adjusted p-value is significant ($p_{\text{adj}} = 0.000122 \le 0.05$). Together, these results show a statistically significant performance drop when moving from Full features to PCA 95%.

## Section 3 — Final Classification Decision

### Logistic Regression (LR)

- **Decision:** **Full features perform better.**
- **Evidence summary:** `mean_full = 0.8968`, `mean_pca = 0.8744`, `mean_difference = -0.0224`, $r = -0.8833$ (large), 95% CI [-0.0345, -0.0119], $p_{\text{adj}} = 0.0012$.

### Random Forest (RF)

- **Decision:** **Full features perform better.**
- **Evidence summary:** `mean_full = 0.8835`, `mean_pca = 0.8278`, `mean_difference = -0.0557`, $r = -1.0000$ (large), 95% CI [-0.0797, -0.0367], $p_{\text{adj}} = 0.000122$.

### Overall Comparison of LR and RF

Both classifiers show **statistically significant** paired macro-F1 advantages for **Full features (378 predictors)** over PCA 95% after Holm correction (LR: $p_{\text{adj}} = 0.0012$; RF: $p_{\text{adj}} = 0.000122$). Descriptively, the performance loss under PCA 95% is more than twice as large for Random Forest (`mean_difference = -0.0557`, Full higher on 15/15 participants, $r = -1.0000$) as for Logistic Regression (`mean_difference = -0.0224`, Full higher on 13/15 participants, $r = -0.8833$). Note that this report formally tests Full vs PCA 95% within each classifier; comparing LR directly against RF is descriptive here and does not represent a separate paired hypothesis test between the two classifiers.
