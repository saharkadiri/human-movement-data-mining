# D20a — Class reweighting preregistration

## Purpose and motivation
This post-hoc extension follows observation that squats is the hardest activity (F1 0.62 for LR and 0.54 for RF), with many errors confused with lift_weight. It tests whether balanced class weighting improves squats without unacceptable loss in overall macro-F1. This is a secondary sensitivity analysis and does not replace the main result unless the adoption rule is met. Any adopted model will later be tested once on Phase 3 under these same adoption rules; this analysis itself uses training participants only and no Phase 3 data.

## Settings
- Dataset: `data/features/features_v2.csv`; training participants only.
- Step 1: project nested LOPO machinery and shared classifier definitions; run only the unweighted BT01 outer fold; compare macro-F1 and balanced accuracy with saved per-participant values using absolute tolerance 1e-9.
- Step 2: nested LOPO with 15 outer folds; 5-fold GroupKFold inner CV; shared LR/RF grids and definitions; macro-F1 inner selection; same preprocessing (median imputation, LR standard scaling, RF unscaled); seed 42. Sole change: clone each shared estimator and set `class_weight='balanced'`.
- No changes to project source and no Phase 3 data.

## Step 3 metrics and tests
- For LR and RF, per participant: macro-F1, balanced accuracy, and squats F1, weighted versus saved unweighted.
- Pooled per-activity precision, recall, and F1; confusion matrices; highlight squats and lift_weight.
- Family 1: paired two-sided Wilcoxon signed-rank tests on 15 per-participant macro-F1 differences, one per model; zero handling as in `src/stats.py`; rank-biserial effect size; participant bootstrap percentile 95% CI (2,000 resamples, seed 42); Holm correction over the two tests.
- Family 2: the same analysis for per-participant squats F1, with a separate Holm family of two tests.

## Adoption rule
Apply separately to LR and RF. Balanced class weighting becomes the MAIN model only if both conditions hold:
1. Mean per-participant macro-F1 is not lower than the unweighted model by more than 0.005.
2. Pooled squats F1 improves by at least 0.05.
Otherwise the unweighted model stays main and the weighted model is reported as a sensitivity result.
