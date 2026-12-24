# P5-09 — Novelty Detection Statistical Analysis Report

**Authoritative data source:** [`results/statistics/stats_novelty.csv`](../../results/statistics/stats_novelty.csv)  
**Implementation:** [`src/novelty_stats.py`](../../src/novelty_stats.py) (reusing statistical primitives from [`src/stats.py`](../../src/stats.py))  
**Governing decisions:** [D10, D11, and D18](../decisions.md); protocol in [`docs/protocol/novelty_protocol.md`](../protocol/novelty_protocol.md) (Sections 6.1 and 8.3)

---

## 1. Statistical Analysis Overview

### 1.1 Objective

Task P5-09 evaluates whether observed differences in novelty-detection performance across feature representations are consistent across unseen participants, beyond chance variability. Under the P4-07/P4-08 novelty protocol, each detector configuration is evaluated on the same 15 held-out participants and 7 unknown-activity scenarios (`features_v2.csv`, 12,114 active windows, 378 predictors). Raw descriptive summaries alone cannot distinguish consistent participant-level shifts from sampling noise; P5-09 therefore applies paired, non-parametric hypothesis testing with multiplicity control and participant-level bootstrap confidence intervals.

### 1.2 Representations Compared

Six detector/representation configurations are evaluated from the raw participant-level result tables (`novelty_if_full.csv`, `novelty_if_pca.csv`, and `novelty_pca_error.csv`, each containing `15 × 7 = 105` matched cases, `0` duplicates, and identical dataset content fingerprint `8c9be0cb0847…`):

| Canonical label | Source file             | Raw `representation` | Detector                                                       |
| --------------- | ----------------------- | -------------------- | -------------------------------------------------------------- |
| IF Full         | `novelty_if_full.csv`   | `full`               | Isolation Forest on all 378 predictors (median imputation)     |
| IF PCA 95%      | `novelty_if_pca.csv`    | `pca`                | Isolation Forest on training-fitted PCA retaining 95% variance |
| PCA error k=5   | `novelty_pca_error.csv` | `pca_k5`             | PCA reconstruction error with `k = 5` components               |
| PCA error k=10  | `novelty_pca_error.csv` | `pca_k10`            | PCA reconstruction error with `k = 10` components              |
| PCA error k=20  | `novelty_pca_error.csv` | `pca_k20`            | PCA reconstruction error with `k = 20` components              |
| PCA error 95%   | `novelty_pca_error.csv` | `pca_kvar95`         | PCA reconstruction error retaining 95% variance                |

### 1.3 Evaluation Setup

- **Participants (`n = 15`):** `BT01, BT02, BT03, BT06, BT07, BT08, BT09, BT10, BT11, BT12, BT13, BT14, BT15, BT16, BT17`.
- **Unknown activities (`7`):** `ball_toss`, `cutting`, `jump`, `lift_weight`, `normal_walk`, `squats`, `stairs`.
- **Pairing unit:** The **held-out participant** is the independent statistical unit. Every comparison pairs the exact same participant under representation A and representation B, never treating individual overlapping windows as independent observations.
- **Total hypothesis tests:** **67 rows** in `stats_novelty.csv` (**49 primary** + **18 secondary**), all with `n_participants = 15` and `n_nonzero_differences = 15`.

---

## 2. Statistical Methodology

All statistical primitives are reused directly from [`src/stats.py`](../../src/stats.py) without modification:

- **Paired, two-sided Wilcoxon signed-rank test (`compute_wilcoxon_test`, `zero_method="wilcox"`):** Tests the null hypothesis of zero location shift in the paired differences (A minus B), using the signed ranks of the 15 participant-level differences. It does not require the differences to follow a normal distribution, but its location-shift interpretation relies on a symmetry assumption. Exact-zero pairs are excluded from ranking (`zero_method="wilcox"`); in the actual dataset, all 67 tests have `15` non-zero pairs. If all differences were zero, the shared helper returns `statistic = 0`, `p = 1`, `effect_size = 0`.
- **Difference direction (`A minus B`):** Every test defines paired difference as metric(A) − metric(B). A **positive** mean difference and effect size favor **representation A**; a **negative** mean difference and effect size favor **representation B**.
- **Rank-biserial effect size (`compute_rank_biserial_effect_size`):** Computed as \((W^+ - W^-) / (W^+ + W^-)\), ranging from `−1.0` (every ranked difference favors B) to `+1.0` (every ranked difference favors A). Values near `0` indicate mixed or balanced directions across participants.
- **Mean paired difference:** Arithmetic mean of the 15 participant-level `A − B` differences, quantifying the average magnitude of change in AUROC or sensitivity units.
- **95% percentile bootstrap confidence interval (`bootstrap_mean_ci`):** Resamples the **15 paired participants** with replacement using `2,000` bootstrap iterations, fixed seed `42`, and the 2.5th and 97.5th percentiles of the bootstrap distribution of mean paired differences. Windows are never bootstrapped.
- **Holm-Bonferroni correction (`holm_correction`):** Controls the family-wise error rate at \(\alpha = 0.05\) via step-down adjustment within each hypothesis family independently. Statistical significance is determined strictly by **`p_holm < 0.05`**, not `p_raw < 0.05`.

---

## 3. Primary Analysis — 49 Hypothesis Tests

The primary family implements the protocol-required evaluation (D10, D18): **7 representation comparisons × 7 unknown activities = 49 tests** on **AUROC** only.

1. `IF Full vs IF PCA 95%`
2. `PCA error k=5 vs k=10`
3. `PCA error k=5 vs k=20`
4. `PCA error k=5 vs 95%`
5. `PCA error k=10 vs k=20`
6. `PCA error k=10 vs 95%`
7. `PCA error k=20 vs 95%`

Each test pairs the 15 participants within a single unknown activity. One **Holm-Bonferroni correction** is applied across all **49** primary raw p-values.

### 3.1 Primary Results (`results/statistics/stats_novelty.csv`, `family = "primary"`)

All 49 rows have `n_participants = 15`, `n_nonzero_differences = 15`, and `metric = auroc`.

| Comparison (A vs B)    | Unknown activity | Mean diff (A−B) |             95% CI | Wilcoxon `W` | Effect size `r` |  `p_raw` | `p_holm` | Sig. (`p_holm < 0.05`) |
| ---------------------- | ---------------- | --------------: | -----------------: | -----------: | --------------: | -------: | -------: | ---------------------- |
| IF Full vs IF PCA 95%  | `ball_toss`      |         −0.0913 | [−0.1289, −0.0584] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| IF Full vs IF PCA 95%  | `cutting`        |         +0.0262 | [−0.0083, +0.0626] |         35.0 |          +0.417 | 0.168823 | 1.000000 | No                     |
| IF Full vs IF PCA 95%  | `jump`           |         −0.0021 | [−0.0161, +0.0178] |         32.0 |          −0.467 | 0.120544 | 1.000000 | No                     |
| IF Full vs IF PCA 95%  | `lift_weight`    |         +0.0510 | [+0.0218, +0.0741] |         14.0 |          +0.767 | 0.006714 | 0.107422 | No                     |
| IF Full vs IF PCA 95%  | `normal_walk`    |         +0.0246 | [+0.0070, +0.0438] |         22.0 |          +0.633 | 0.030151 | 0.361816 | No                     |
| IF Full vs IF PCA 95%  | `squats`         |         −0.1129 | [−0.1665, −0.0645] |          4.0 |          −0.933 | 0.000427 | 0.010681 | Yes (favors B)         |
| IF Full vs IF PCA 95%  | `stairs`         |         −0.0449 | [−0.1073, +0.0052] |         40.0 |          −0.333 | 0.276855 | 1.000000 | No                     |
| PCA error k=5 vs k=10  | `ball_toss`      |         −0.0877 | [−0.0989, −0.0768] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=5 vs k=10  | `cutting`        |         −0.0291 | [−0.0439, −0.0147] |          7.0 |          −0.883 | 0.001160 | 0.024353 | Yes (favors B)         |
| PCA error k=5 vs k=10  | `jump`           |         +0.0100 | [+0.0073, +0.0126] |          0.0 |          +1.000 | 0.000061 | 0.002991 | Yes (favors A)         |
| PCA error k=5 vs k=10  | `lift_weight`    |         −0.0332 | [−0.0406, −0.0242] |          1.0 |          −0.983 | 0.000122 | 0.004395 | Yes (favors B)         |
| PCA error k=5 vs k=10  | `normal_walk`    |         −0.0344 | [−0.0429, −0.0262] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=5 vs k=10  | `squats`         |         +0.0329 | [+0.0105, +0.0519] |         19.0 |          +0.683 | 0.018066 | 0.234863 | No                     |
| PCA error k=5 vs k=10  | `stairs`         |         −0.0368 | [−0.0526, −0.0215] |          6.0 |          −0.900 | 0.000854 | 0.019653 | Yes (favors B)         |
| PCA error k=5 vs k=20  | `ball_toss`      |         −0.1206 | [−0.1426, −0.1023] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=5 vs k=20  | `cutting`        |         −0.0390 | [−0.0558, −0.0214] |          6.0 |          −0.900 | 0.000854 | 0.019653 | Yes (favors B)         |
| PCA error k=5 vs k=20  | `jump`           |         +0.0098 | [+0.0067, +0.0130] |          1.0 |          +0.983 | 0.000122 | 0.004395 | Yes (favors A)         |
| PCA error k=5 vs k=20  | `lift_weight`    |         −0.0776 | [−0.0945, −0.0608] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=5 vs k=20  | `normal_walk`    |         −0.0649 | [−0.0751, −0.0546] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=5 vs k=20  | `squats`         |         +0.0020 | [−0.0194, +0.0207] |         52.0 |          +0.133 | 0.678772 | 1.000000 | No                     |
| PCA error k=5 vs k=20  | `stairs`         |         −0.0885 | [−0.1078, −0.0688] |          1.0 |          −0.983 | 0.000122 | 0.004395 | Yes (favors B)         |
| PCA error k=5 vs 95%   | `ball_toss`      |         −0.1138 | [−0.1454, −0.0807] |          1.0 |          −0.983 | 0.000122 | 0.004395 | Yes (favors B)         |
| PCA error k=5 vs 95%   | `cutting`        |         −0.0927 | [−0.1260, −0.0621] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=5 vs 95%   | `jump`           |         +0.0068 | [+0.0015, +0.0115] |         14.0 |          +0.767 | 0.006714 | 0.107422 | No                     |
| PCA error k=5 vs 95%   | `lift_weight`    |         +0.0090 | [−0.0154, +0.0325] |         42.0 |          +0.300 | 0.330261 | 1.000000 | No                     |
| PCA error k=5 vs 95%   | `normal_walk`    |         −0.0323 | [−0.0476, −0.0150] |         12.0 |          −0.800 | 0.004272 | 0.076904 | No                     |
| PCA error k=5 vs 95%   | `squats`         |         +0.1095 | [+0.0689, +0.1540] |          3.0 |          +0.950 | 0.000305 | 0.007935 | Yes (favors A)         |
| PCA error k=5 vs 95%   | `stairs`         |         −0.1322 | [−0.1603, −0.1030] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=10 vs k=20 | `ball_toss`      |         −0.0329 | [−0.0474, −0.0190] |          4.0 |          −0.933 | 0.000427 | 0.010681 | Yes (favors B)         |
| PCA error k=10 vs k=20 | `cutting`        |         −0.0099 | [−0.0167, −0.0028] |         17.0 |          −0.717 | 0.012451 | 0.174316 | No                     |
| PCA error k=10 vs k=20 | `jump`           |         −0.0001 | [−0.0023, +0.0021] |         52.0 |          −0.133 | 0.678772 | 1.000000 | No                     |
| PCA error k=10 vs k=20 | `lift_weight`    |         −0.0443 | [−0.0554, −0.0350] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=10 vs k=20 | `normal_walk`    |         −0.0306 | [−0.0377, −0.0231] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=10 vs k=20 | `squats`         |         −0.0309 | [−0.0429, −0.0199] |          2.0 |          −0.967 | 0.000183 | 0.005127 | Yes (favors B)         |
| PCA error k=10 vs k=20 | `stairs`         |         −0.0517 | [−0.0637, −0.0389] |          1.0 |          −0.983 | 0.000122 | 0.004395 | Yes (favors B)         |
| PCA error k=10 vs 95%  | `ball_toss`      |         −0.0261 | [−0.0602, +0.0090] |         42.0 |          −0.300 | 0.330261 | 1.000000 | No                     |
| PCA error k=10 vs 95%  | `cutting`        |         −0.0636 | [−0.0895, −0.0400] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=10 vs 95%  | `jump`           |         −0.0032 | [−0.0087, +0.0018] |         40.0 |          −0.333 | 0.276855 | 1.000000 | No                     |
| PCA error k=10 vs 95%  | `lift_weight`    |         +0.0423 | [+0.0182, +0.0641] |         12.0 |          +0.800 | 0.004272 | 0.076904 | No                     |
| PCA error k=10 vs 95%  | `normal_walk`    |         +0.0020 | [−0.0141, +0.0209] |         54.0 |          −0.100 | 0.761536 | 1.000000 | No                     |
| PCA error k=10 vs 95%  | `squats`         |         +0.0767 | [+0.0381, +0.1185] |          9.0 |          +0.850 | 0.002014 | 0.040283 | Yes (favors A)         |
| PCA error k=10 vs 95%  | `stairs`         |         −0.0954 | [−0.1192, −0.0713] |          0.0 |          −1.000 | 0.000061 | 0.002991 | Yes (favors B)         |
| PCA error k=20 vs 95%  | `ball_toss`      |         +0.0068 | [−0.0250, +0.0414] |         54.0 |          +0.100 | 0.761536 | 1.000000 | No                     |
| PCA error k=20 vs 95%  | `cutting`        |         −0.0537 | [−0.0760, −0.0336] |          1.0 |          −0.983 | 0.000122 | 0.004395 | Yes (favors B)         |
| PCA error k=20 vs 95%  | `jump`           |         −0.0030 | [−0.0086, +0.0010] |         46.0 |          −0.233 | 0.454285 | 1.000000 | No                     |
| PCA error k=20 vs 95%  | `lift_weight`    |         +0.0866 | [+0.0643, +0.1086] |          1.0 |          +0.983 | 0.000122 | 0.004395 | Yes (favors A)         |
| PCA error k=20 vs 95%  | `normal_walk`    |         +0.0326 | [+0.0198, +0.0496] |          1.0 |          +0.983 | 0.000122 | 0.004395 | Yes (favors A)         |
| PCA error k=20 vs 95%  | `squats`         |         +0.1076 | [+0.0685, +0.1504] |          2.0 |          +0.967 | 0.000183 | 0.005127 | Yes (favors A)         |
| PCA error k=20 vs 95%  | `stairs`         |         −0.0437 | [−0.0661, −0.0230] |          9.0 |          −0.850 | 0.002014 | 0.040283 | Yes (favors B)         |

### 3.2 Primary Results Interpretation

Across the primary family, **31 of 49 tests (63.3%)** remain statistically significant after Holm correction across all 49 tests:

- **IF Full vs IF PCA 95% (2/7 significant):** For `squats`, IF PCA 95% ranks windows less inversely than IF Full (`mean diff = −0.1129`, 95% CI `[−0.1665, −0.0645]`, `r = −0.933`, `p_holm = 0.0107`; AUROC IF Full `0.2594` vs IF PCA 95% `0.3723`, both below chance; sensitivity `0.0000` vs `0.0028`). For `ball_toss`, IF PCA 95% similarly ranks windows less inversely than IF Full (`−0.0913`, CI `[−0.1289, −0.0584]`, `r = −1.000`, `p_holm = 0.0030`; AUROC IF Full `0.2778` vs IF PCA 95% `0.3690`, both below chance; sensitivity `0.0000` vs `0.0010`). For the remaining five activities (`cutting`, `jump`, `lift_weight`, `normal_walk`, `stairs`), differences are non-significant after Holm correction (note that `lift_weight` and `normal_walk` point slightly toward IF Full, with `p_raw = 0.0067` and `0.0302`, respectively, but do not survive correction across 49 tests).
- **PCA reconstruction error dimensionality is strongly activity-dependent:**
  - **`k=5 vs k=10` (6/7 significant) and `k=5 vs k=20` (6/7 significant):** Moving from `k=5` to `k=10` or `k=20` significantly **improves** AUROC for the above-chance activities `cutting` (`0.7908` vs `0.8199` / `0.8298`), `lift_weight` (`0.6266` vs `0.6599` / `0.7042`), and `normal_walk` (`0.6398` vs `0.6741` / `0.7047`), and moves `stairs` above chance (`0.4877` vs `0.5245` / `0.5762`; effect sizes `r = −0.883` to `−1.000`). For `ball_toss`, the significant shift (`−0.0877` vs `k=10`, `−0.1206` vs `k=20`, `r = −1.000`) moves mean AUROC from `0.3028` to `0.3905` / `0.4234` — still below chance, with sensitivity `≤ 0.0020`, so it ranks windows less inversely rather than detecting `ball_toss`. Conversely, `jump` shows a very small but consistent opposite shift favoring `k=5` (`0.9755` vs `0.9655` / `0.9656`, `+0.0100` vs `k=10`, `+0.0098` vs `k=20`, `r ≥ +0.983`).
  - **`k=10 vs k=20` (5/7 significant, 0/7 favoring `k=10`):** Across all 7 activities, point estimates favor `k=20` (or are essentially zero for `jump`, `−0.0001`). Four above-chance activities (`lift_weight`, `normal_walk`, `stairs`) plus two below-chance activities (`ball_toss`: `0.3905` vs `0.4234`; `squats`: `0.3219` vs `0.3528`) reach significance after Holm correction (`r = −0.933` to `−1.000`). For `ball_toss` and `squats`, both settings remain below 0.5 with sensitivity `≤ 0.0020`.
  - **`k=20 vs 95%` (5/7 significant, mixed direction):** Here the direction clearly reverses across activities. Among above-chance activities, `k=20` significantly **outperforms** 95% variance on `lift_weight` (`0.7042` vs `0.6176`, `+0.0866`, `r = +0.983`) and `normal_walk` (`0.7047` vs `0.6721`, `+0.0326`, `r = +0.983`), while 95% variance significantly **outperforms** `k=20` on `cutting` (`0.8298` vs `0.8835`, `−0.0537`, `r = −0.983`) and `stairs` (`0.5762` vs `0.6199`, `−0.0437`, `r = −0.850`). On `squats`, `k=20` ranks windows less inversely than 95% variance (`0.3528` vs `0.2453`, `+0.1076`, `r = +0.967`), but both are below chance with sensitivity `0.0000`.
  - **`k=5 vs 95%` (4/7 significant) and `k=10 vs 95%` (3/7 significant):** Similar reversals occur: `squats` favors lower-dimensional PCA only in the sense of ranking less inversely (`k=5` `0.3548` vs 95% `0.2453`, `+0.1095`; `k=10` `0.3219` vs 95% `0.2453`, `+0.0767`; all below chance with sensitivity `0.0000`), while `cutting` and `stairs` strongly favor 95% variance (`stairs` up to `−0.1322` vs `k=5`: `0.4877` vs `0.6199`, `r = −1.000`).
- **Strongest activity sensitivity:** `stairs` (`6/7` significant), `ball_toss` (`5/7`), `cutting` (`5/7`), and `squats` (`5/7`) exhibit the most consistent differences across representations; `jump` (`2/7`) changes the least in magnitude (`|mean diff| ≤ 0.0100` across all 7 comparisons).
- **What CIs and effect sizes add:** Several significant effects (such as `jump` for `k=5 vs k=10`, `mean diff = +0.0100`, `r = +1.000`) are statistically consistent across all 15 participants yet modest in practical magnitude, whereas `squats`, `ball_toss`, `cutting`, `lift_weight`, and `stairs` exhibit much larger AUROC shifts (`~0.04` to `0.13`).

**Below-chance activities.** In `novelty_summary_if.csv` and `novelty_summary_pca.csv`, **15 of 42 (setting, activity) combinations** have mean AUROC `< 0.5`: all six settings for **`ball_toss`** (AUROC `0.2778`–`0.4234`, sensitivity `0.0000`–`0.0020`), all six settings for **`squats`** (AUROC `0.2453`–`0.3723`, sensitivity `0.0000`–`0.0028`), and three settings for **`stairs`** (IF full `0.4530`, sens `0.0000`; PCA err `k=5` `0.4877`, sens `0.0667`; IF PCA 95% `0.4980`, sens `0.0732`). Where both compared settings are below 0.5, a statistically significant difference means one setting fails **less inversely** than the other — not that it detects the activity. Genuine detection gains come only from activities above chance (`cutting`, `jump`, `lift_weight`, `normal_walk`, and the higher-dimensional PCA error settings for `stairs`: `k=10` `0.5245`, `k=20` `0.5762`, `95%` `0.6199`).

---

## 4. Secondary Analysis — 18 Hypothesis Tests (Exploratory)

The secondary family summarizes **overall participant-level performance** across the 7 unknown activities before pairing:

1. For each participant and each representation, average `auroc` (and separately `sensitivity_at_threshold`) across all 7 unknown activities.
2. Perform paired, two-sided Wilcoxon tests across the 15 participants for **9 comparisons × 2 metrics = 18 tests**.
3. Apply a **separate Holm-Bonferroni correction** across the **18** secondary raw p-values. Primary and secondary p-values are never pooled.

The two cross-detector comparisons added to the secondary family compare both Isolation Forest configurations against **PCA error 95%**, chosen a priori to match the 95%-variance representation.

### 4.1 Secondary Results (`results/statistics/stats_novelty.csv`, `family = "secondary"`)

All 18 rows have `activity = all_activities`, `n_participants = 15`, and `n_nonzero_differences = 15`.

| Comparison (A vs B)         | Metric                     | Mean diff (A−B) |             95% CI | Wilcoxon `W` | Effect size `r` |  `p_raw` | `p_holm` | Sig. (`p_holm < 0.05`) |
| --------------------------- | -------------------------- | --------------: | -----------------: | -----------: | --------------: | -------: | -------: | ---------------------- |
| IF Full vs IF PCA 95%       | `auroc`                    |         −0.0214 | [−0.0376, −0.0076] |         18.0 |          −0.700 | 0.015076 | 0.075378 | No                     |
| IF Full vs IF PCA 95%       | `sensitivity_at_threshold` |         −0.0814 | [−0.1179, −0.0566] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |
| PCA error k=5 vs k=10       | `auroc`                    |         −0.0255 | [−0.0326, −0.0192] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |
| PCA error k=5 vs k=10       | `sensitivity_at_threshold` |         −0.0062 | [−0.0123, −0.0004] |         31.0 |          −0.483 | 0.106995 | 0.254883 | No                     |
| PCA error k=5 vs k=20       | `auroc`                    |         −0.0541 | [−0.0622, −0.0472] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |
| PCA error k=5 vs k=20       | `sensitivity_at_threshold` |         −0.0126 | [−0.0191, −0.0060] |         12.0 |          −0.800 | 0.004272 | 0.038452 | Yes (favors B)         |
| PCA error k=5 vs 95%        | `auroc`                    |         −0.0351 | [−0.0435, −0.0283] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |
| PCA error k=5 vs 95%        | `sensitivity_at_threshold` |         −0.0155 | [−0.0247, −0.0069] |         13.0 |          −0.783 | 0.005371 | 0.042969 | Yes (favors B)         |
| PCA error k=10 vs k=20      | `auroc`                    |         −0.0287 | [−0.0332, −0.0244] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |
| PCA error k=10 vs k=20      | `sensitivity_at_threshold` |         −0.0064 | [−0.0124, +0.0000] |         27.0 |          −0.550 | 0.063721 | 0.254883 | No                     |
| PCA error k=10 vs 95%       | `auroc`                    |         −0.0096 | [−0.0174, −0.0007] |         14.0 |          −0.767 | 0.006714 | 0.046997 | Yes (favors B)         |
| PCA error k=10 vs 95%       | `sensitivity_at_threshold` |         −0.0093 | [−0.0194, +0.0001] |         28.0 |          −0.533 | 0.072998 | 0.254883 | No                     |
| PCA error k=20 vs 95%       | `auroc`                    |         +0.0190 | [+0.0120, +0.0266] |          1.0 |          +0.983 | 0.000122 | 0.001343 | Yes (favors A)         |
| PCA error k=20 vs 95%       | `sensitivity_at_threshold` |         −0.0029 | [−0.0125, +0.0057] |         54.0 |          −0.100 | 0.761536 | 0.761536 | No                     |
| IF Full vs PCA error 95%    | `auroc`                    |         −0.0330 | [−0.0442, −0.0226] |          2.0 |          −0.967 | 0.000183 | 0.001831 | Yes (favors B)         |
| IF Full vs PCA error 95%    | `sensitivity_at_threshold` |         −0.1143 | [−0.1467, −0.0891] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |
| IF PCA 95% vs PCA error 95% | `auroc`                    |         −0.0116 | [−0.0196, −0.0028] |         16.0 |          −0.733 | 0.010254 | 0.061523 | No                     |
| IF PCA 95% vs PCA error 95% | `sensitivity_at_threshold` |         −0.0329 | [−0.0445, −0.0215] |          0.0 |          −1.000 | 0.000061 | 0.001099 | Yes (favors B)         |

### 4.2 Secondary Results Interpretation

Overall, **12 of 18 secondary tests (66.7%)** are statistically significant after Holm correction within the 18-test secondary family (**7/9 for AUROC**, **5/9 for sensitivity**):

- **Participant-average AUROC (7/9 significant):**
  - Within PCA reconstruction error, **`k=20` achieves the highest overall participant-average AUROC**: it significantly outperforms `k=5` (`−0.0541`, `p_holm = 0.0011`), `k=10` (`−0.0287`, `p_holm = 0.0011`), and `95%` (`+0.0190`, `p_holm = 0.0013`). Both `k=10` and `95%` also significantly outperform `k=5`.
  - Across detectors, **PCA error 95% significantly outperforms IF Full** (`−0.0330`, `r = −0.967`, `p_holm = 0.0018`).
  - `IF Full vs IF PCA 95%` (`−0.0214`, `p_raw = 0.0151`, `p_holm = 0.0754`) and `IF PCA 95% vs PCA error 95%` (`−0.0116`, `p_raw = 0.0103`, `p_holm = 0.0615`) point in the same direction (lower AUROC for IF Full and IF PCA 95%) but **do not remain significant** after Holm correction.
- **Participant-average sensitivity at the calibrated 5% FPR threshold (5/9 significant):**
  - **Both comparisons against IF Full favor the PCA-based representations:**
    - `IF Full vs PCA error 95%`: mean difference = `−0.1143`, meaning PCA error 95% achieves approximately `+0.1143` higher sensitivity (`r = −1.000`, `p_holm = 0.0011`).
    - `IF Full vs IF PCA 95%`: mean difference = `−0.0814`, meaning IF PCA 95% achieves approximately `+0.0814` higher sensitivity (`r = −1.000`, `p_holm = 0.0011`).
  - **Between the two PCA-based representations**, `IF PCA 95% vs PCA error 95%` also favors PCA error 95%: mean difference = `−0.0329`, corresponding to approximately `+0.0329` higher sensitivity (`r = −1.000`, `p_holm = 0.0011`).
  - Within PCA error, `k=20` and `95%` significantly outperform `k=5` (`−0.0126`, `p_holm = 0.0385`; `−0.0155`, `p_holm = 0.0430`), whereas `k=5 vs k=10`, `k=10 vs k=20`, `k=10 vs 95%`, and `k=20 vs 95%` are non-significant after Holm correction.

- **Ranking (AUROC) vs operating-point (sensitivity) divergence:** Several comparisons diverge between the two metrics:
  - `IF Full vs IF PCA 95%` and `IF PCA 95% vs PCA error 95%` are **non-significant on AUROC** after Holm correction, yet **strongly significant on sensitivity** (`r = −1.000`, `p_holm = 0.0011`).
  - Conversely, `PCA error k=20 vs 95%` significantly favors `k=20` on **AUROC** (`+0.0190`, `p_holm = 0.0013`) while showing no significant difference on **sensitivity** (`−0.0029`, `p_holm = 0.7615`).
  - This highlights that global score ranking and detection rate at a fixed participant-balanced 5% FPR threshold are distinct properties.

All secondary findings are **exploratory** and do not replace the protocol-required primary per-activity analysis.

---

## 5. Primary vs Secondary Analysis

| Aspect            | Primary analysis                             | Secondary analysis                            |
| ----------------- | -------------------------------------------- | --------------------------------------------- |
| Number of tests   | 49                                           | 18                                            |
| Comparisons       | 7                                            | 9 (adds 2 cross-detector 95% comparisons)     |
| Metrics           | AUROC only                                   | AUROC and `sensitivity_at_threshold`          |
| Pairing unit      | Participant, separately per unknown activity | Participant, averaged across all 7 activities |
| `activity` column | Specific unknown activity                    | `all_activities`                              |
| Holm correction   | Across 49 tests                              | Separately across 18 tests                    |
| Role              | Protocol-required primary analysis (D10/D18) | Secondary exploratory analysis                |

The two families answer different questions: the **primary family** asks whether two representations differ in ranking quality for _each specific unknown activity_, while the **secondary family** asks whether overall participant-level ranking and thresholded detection differ when averaged across all seven activities. Keeping their Holm corrections separate prevents the exploratory cross-detector and sensitivity tests from altering the multiplicity penalty of the protocol-required primary family.

---

## 6. Important Statistical Interpretation Notes

- **Statistical significance does not imply practical importance:** With unanimous participant signs, even small AUROC gaps (e.g., `jump` `k=5 vs k=10`: `mean diff = +0.0100`, `r = +1.000`) achieve very small p-values. Effect magnitudes and 95% CIs should always be read alongside `p_holm`.
- **Direction convention (`A minus B`):** Positive differences and effect sizes favor representation A; negative values favor representation B.
- **Non-significance is not equivalence:** Failing to reject the null hypothesis after Holm correction does not prove that two representations perform equally (especially with `n = 15` participants and conservative step-down adjustment).
- **AUROC vs sensitivity at threshold:** AUROC summarizes threshold-free ranking separation across all operating points, while `sensitivity_at_threshold` measures true-positive detection at the single threshold calibrated for a 5% training-side participant-balanced FPR.
- **Independence unit:** All tests pair the 15 held-out participants rather than pooling overlapping 2-second windows, avoiding inflated effective sample sizes and artificially narrow confidence intervals.

---

## 7. Limitations

- **Small sample size (`n = 15` participants):** Exact two-sided Wilcoxon tests with `n = 15` have a minimum achievable raw p-value of \(2 / 2^{15} \approx 6.10 \times 10^{-5}\). Under Holm correction across 49 primary tests, the smallest achievable adjusted p-value is \(49 \times 6.10 \times 10^{-5} \approx 0.00299\), which reduces power for moderate effects.
- **Fixed set of 7 activities:** Results apply only to leaving out one of the 7 recorded EPIC Lab activities at a time, among active windows (`features_v2.csv`, `active_fraction >= 0.25`). Idle and transition windows are excluded.
- **Imbalanced activity supports:** Rare activities such as `stairs` and `squats` have fewer windows per participant, which can make per-participant metrics noisier (Section 6 of `docs/protocol/novelty_protocol.md`).
- **Exploratory secondary family:** The 18 overall participant-average tests (including cross-detector comparisons at 95% variance) are exploratory and weight all 7 activities equally regardless of window count.
- **Generalizability:** Findings reflect a single cohort (15 participants), fixed detector hyperparameters (D11), and one sensor setup; generalizing to unseen cohorts, sensor layouts, or activities requires external validation.

---

## 8. Overall Discussion and Conclusion

1. **Does reducing the feature space affect novelty detection performance?**  
   Yes, depending on the detector and activity. For Isolation Forest, PCA 95% ranks `squats` (`0.3723` vs `0.2594`, `−0.1129`) and `ball_toss` (`0.3690` vs `0.2778`, `−0.0913`) less inversely than full features in the primary family (though both remain below chance, with sensitivity `≤ 0.0028`, so neither detects these activities), and significantly improves overall participant-average **sensitivity** (`−0.0814`, `p_holm = 0.0011`) in the secondary family, driven mainly by above-chance activities (especially `jump`).
2. **How does PCA reconstruction dimensionality affect AUROC?**  
   Overall, increasing dimensionality from `k=5` to `k=10` and `k=20` significantly improves participant-average AUROC (`k=20` achieves the highest overall average among PCA error settings). However, moving from `k=20` to `95%` variance produces a **clear activity-dependent trade-off**: among above-chance activities, `k=20` is significantly better on `lift_weight` and `normal_walk`, whereas `95%` is significantly better on `cutting` and `stairs`. On `squats`, `k=20` only ranks less inversely than `95%` (`0.3528` vs `0.2453`, both below chance with sensitivity `0.0000`).
3. **Which representations show stronger performance across unknown activities?**  
   No single representation dominates every individual activity, and **no setting detects `squats` or `ball_toss`** (all six settings have mean AUROC `< 0.5` and sensitivity `≤ 0.0028`). At the overall participant-average level, **PCA reconstruction error** outperforms **IF Full** on both AUROC and sensitivity (`PCA error 95%` vs `IF Full`, `p_holm ≤ 0.0018`), and outperforms **IF PCA 95%** on sensitivity (`p_holm = 0.0011`). Within PCA reconstruction error, `k=20` leads on overall AUROC while `k=20` and `95%` are statistically indistinguishable on overall sensitivity.
4. **Are AUROC improvements accompanied by improvements in sensitivity?**  
   Only partly. Both `IF PCA 95%` and `PCA error 95%` show large, significant sensitivity gains over `IF Full` (`+0.0814` and `+0.1143`), mostly from above-chance activities such as `jump` (sensitivity `0.5863` for IF Full vs `0.7171` for IF PCA 95% and `0.8013` for PCA error 95%). Conversely, the overall AUROC advantage of `PCA error k=20` over `95%` (`+0.0190`) does **not** translate into a significant sensitivity gain (`−0.0029`, `p_holm = 0.7615`).
5. **Which conclusions are statistically supported after multiple-testing correction?**  
   **31/49 primary tests** and **12/18 secondary tests** remain significant at `p_holm < 0.05`. The strongest, most consistent findings are: (a) `k=5` underperforms higher-dimensional PCA error on most activities and overall; (b) `k=20` and `95%` trade off by activity (`lift_weight`/`normal_walk` vs `cutting`/`stairs` above chance; `squats` below chance for both); and (c) on overall participant averages, `PCA error 95%` outperforms `IF Full` on both AUROC and sensitivity, and `IF PCA 95%` outperforms `IF Full` on sensitivity.

Overall, P5-09 provides evidence that **PCA-based representations can improve novelty-detection performance compared with unreduced IF Full** under the evaluated protocol, cohort, and detector configurations — **specifically on activities above chance and in sensitivity gains (mostly `jump`)**. No setting detects `squats` or `ball_toss` (both remain below chance with mean AUROC `< 0.5` and sensitivity near `0` across all six settings), and IF Full, IF PCA 95%, and PCA error `k=5` also fall below chance on `stairs`. Within the above-chance activities, the choice of PCA dimensionality involves activity-dependent trade-offs, particularly between `k=20` and `95%` variance retention. Reporting per-activity primary results alongside overall exploratory averages and thresholded sensitivity is therefore necessary to characterize novelty-detection behavior accurately.
