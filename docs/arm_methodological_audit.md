# Association Rules Methodological Audit (2026-12-18)

This audit evaluates the completed Phase 4 Association Rules experiment (`python -m src.association_rules` on `data/features/features_v2.csv`, D16 Revision 2026-12-18) against [`docs/decisions.md`](./decisions.md) and [`docs/association_rules.md`](./association_rules.md), without modifying code or weakening the `0.60` validation precision requirement.

---

## 1. Why all 15 folds failed the `0.60` mean validation precision threshold

Three mechanisms combine to make `mean_val_precision >= 0.60` unreachable across the entire search grid (`0/45` feasible rows in `results/tables/arm_n_selection.csv`, `0/135` feasible rows in `results/tables/arm_threshold_selection.csv`):

1. **Unthresholded confidence + `lift` filter allows low-precision minority rules:** By definition, $\text{confidence} = \text{lift} \times P(A)$. Because minority classes have small shares in `features_v2.csv` (`stairs`: `0.0381`, `squats`: `0.0532`, `ball_toss`: `0.0696`, `cutting`: `0.0806`), requiring `lift >= 2.0` accepts rules with training confidence as low as `0.076` (`stairs`), `0.106` (`squats`), `0.139` (`ball_toss`), and `0.161` (`cutting`). Across all 6,872 outer-fold rule rows in `results/tables/arm_rules_by_fold.csv`, **2,815 rules (41.0%) have training confidence `< 0.20`** (minimum `0.0743`).
2. **Upper grid point `lift = 5.0` is mathematically impossible for the 3 majority classes:** `lift_weight` (`0.2615`), `normal_walk` (`0.2541`), and `jump` (`0.2429`) have theoretical maximum lift $1 / P(A)$ of `3.824`, `3.935`, and `4.117`. At `lift = 5.0`, all three produce `0` rules (`activities_covered = 3`, `mean_val_coverage = 0.278–0.291`), failing the 7-activity feasibility check.
3. **Even at `lift = 3.0`, minority-class union precision caps the 7-activity macro mean at `~0.377`:** From `results/tables/arm_threshold_selection.csv` (`activity_validation_metrics`), mean inner-validation precision at `(class_coverage=0.20, lift=3.0)` is `0.813` (`lift_weight`), `0.757` (`normal_walk`), and `0.592` (`jump`), but only `0.170` (`cutting`), `0.144` (`ball_toss`), `0.098` (`squats`), and `0.065` (`stairs`) — averaging `0.377 < 0.60`. Moreover, `N = 11` at `lift = 3.0` missed `normal_walk` in `>= 2/3` inner splits in folds 3 and 12 (`activities_covered = 6`), so `choose_fallback_option` ([`src/association_rules.py`](../src/association_rules.py#L1454-L1483)), which maximizes `activities_covered` then `mean_val_coverage` *without checking precision*, selected `(class_coverage=0.20, lift=2.0)` in all 15 folds (`mean_val_precision = 0.1968–0.2082`).

---

## 2. Why the union of many rules produces very low held-out precision (`stairs`, `squats`, `cutting`, `ball_toss`)

Comparing individual held-out rule precision (`results/tables/arm_rules_by_fold.csv`) against activity-level union precision (`results/tables/arm_activity_coverage.csv`):

| Activity | Class share | Mean rules/fold | Mean individual rule precision | Union held-out precision | Union held-out coverage |
|---|---:|---:|---:|---:|---:|
| `stairs` | 0.0381 | 61.73 | 0.1157 (max 0.630) | **0.0436** | 0.9890 |
| `squats` | 0.0532 | 75.20 | 0.1668 (max 0.590) | **0.0705** | 1.0000 |
| `ball_toss` | 0.0696 | 69.33 | 0.2117 (max 1.000) | **0.1019** | 1.0000 |
| `cutting` | 0.0806 | 66.40 | 0.2313 (max 0.773) | **0.1105** | 0.9974 |
| `jump` | 0.2429 | 56.47 | 0.6256 (max 0.992) | **0.3103** | 0.9954 |
| `normal_walk` | 0.2541 | 69.27 | 0.5801 (max 0.938) | **0.3371** | 0.9896 |
| `lift_weight` | 0.2615 | 59.73 | 0.6163 (max 1.000) | **0.4104** | 0.9995 |

With `N = 11` (33 tertile items) and `max_len = 3` (`440` 2-item + `30` 1-item rules in Fold 1 = `470` rules), each activity accumulates **56–75 broad rules**. In Fold 1 (`915` held-out windows):

- `stairs`: `25` true windows vs `784` predicted windows (`759` false positives, precision `0.0319`).
- `squats`: `53` true vs `621` predicted (`568` FP, precision `0.0853`).
- `ball_toss`: `66` true vs `626` predicted (`560` FP, precision `0.1054`).
- `cutting`: `63` true vs `762` predicted (`699` FP, precision `0.0827`).

Coarse 3-bin tertiles + `max_len = 3` also impose a structural ceiling on minority-class rule confidence before any union occurs: in `results/tables/arm_diagnostic_summary.csv`, the best single 1- or 2-item tertile antecedent at `coverage >= 0.05` reached median confidence `0.377` (`squats`), `0.536` (`cutting`), and `0.542` (`stairs`), whereas quintiles reached `0.525`, `0.962`, and `0.649`.

---

## 3. Rule overlap, false positives, vs aggregation/evaluation procedure

**Both** low individual minority-rule precision and the unbounded `OR`-union aggregation drive the drop, with the `OR`-union cutting precision roughly in **half** across every activity:

- `evaluate_activity_metrics` ([`src/association_rules.py`](../src/association_rules.py#L952-L1010)) forms `matched = pd.concat(matched_masks, axis=1).any(axis=1)` across *every* qualifying rule for an activity (`56–75` rules/activity).
- As rules are OR'd together, true positives saturate at `98.9%–100%` coverage while non-overlapping false positives keep accumulating until `61%–86%` of all windows match each activity.
- Even for `jump` and `lift_weight` — whose **average individual rule precision exceeds `0.60`** (`0.6256` and `0.6163`) — the 56–60-rule `OR`-union collapses precision to `0.3103` and `0.4104`. Evaluating only the top-3 rules by `training_lift` on Fold 1 raises precision to `0.825` (`jump`), `0.652` (`lift_weight`), `0.602` (`normal_walk`), `0.537` (`squats`), `0.256` (`ball_toss`), `0.180` (`cutting`), and `0.155` (`stairs`).

---

## 4. Handling of windows matching multiple activity rules

- `evaluate_activity_metrics` ([`src/association_rules.py`](../src/association_rules.py#L952-L1010)) evaluates each activity independently as an uncoordinated multi-label `OR` over its own rules. There is **no cross-activity conflict resolution** (such as predicting at most one activity per window by highest confidence).
- Consequently, on Fold 1 (`915` windows), **every window triggers 3 to 7 activities simultaneously** (mean **5.34 activities/window**; `173` windows trigger all 7; `0` windows trigger `0`, `1`, or `2`), totaling `4,886` activity-window predictions for `915` ground-truth labels. By the pigeonhole principle, at least `3,971 / 4,886 = 81.3%` of those predictions must be false positives, capping pooled multi-label precision at `<= 0.187`.
- Resolving conflicts by `training_lift` (checked on Fold 1) starves majority classes (`normal_walk` gets `1` window, `lift_weight` gets `0`) because minority classes have 3–6x higher maximum possible lift.

---

## 5. Interpretation of stable-rule selection (`arm_top_rules.csv`) and activity-level coverage

- **Two different denominators for "precision":** In `results/tables/arm_top_rules.csv`, `mean_heldout_precision` (`0.208–0.921`) is the **per-rule** precision of a single stable rule (`folds_present >= 10`), whereas in `results/tables/arm_activity_coverage.csv`, `heldout_precision` (`0.044–0.410`) is the **union precision of ~60–75 rules**.
- **`heldout_coverage` (`0.989–1.000`) is inflated by lack of specificity:** Firing on `85.7%` of all windows (`stairs` in Fold 1) guarantees near-100% coverage without discriminating the class, and `arm_activity_coverage.csv` reflects the full 60–75-rule set rather than the 3 rules showcased in `arm_top_rules.csv`.
- **Redundancy within `arm_top_rules.csv`:** Ranking strictly by `["mean_heldout_precision", "mean_heldout_class_coverage"]` without diversity/redundancy filtering picks overlapping variants (e.g., all 3 `cutting` rules share `foot_imu_l_accel_magnitude_rms=high`; 2 of 3 `stairs` rules share `foot_imu_l_accel_magnitude_rms=medium` and 2 share `shank_imu_r_accel_x_dominant_frequency=low`).
- **Schema minor defect in `run_analysis` ([`src/association_rules.py`](../src/association_rules.py#L1712-L1713)):** `outer_fold_rows` sets `"class_coverage": float(rule["class_coverage"])` (training coverage) and immediately overwrites it via `**heldout_metrics` (held-out coverage), so `arm_rules_by_fold.csv` drops `training_class_coverage`.

---

## 6. Implementation check against `docs/decisions.md` (D16 & Revision 2026-12-18)

- **Matches Revision 2026-12-18:** [`src/association_rules.py`](../src/association_rules.py) implements the revised `N in {7, 9, 11}` search, two-stage per-activity + global-fill selection, `min_support = 0.002`, `class_coverage` x `lift` filtering (`{0.05, 0.10, 0.20} x {2.0, 3.0, 5.0}`), `NaN` exclusion for undefined precision, 2-of-3 inner-split feasibility, `0.60` macro-precision gate, fallback order, and `arm_top_rules.csv` `stable` / fallback handling.
- **Residual tensions with original D16 (2026-12-17) & Revision 2026-12-18:**
  1. **Binning diagnostic criterion (`lift >= 3.0` and `coverage >= 0.05`) missed the precision bottleneck:** Both tertiles and quintiles scored `7/7` on lift, so tertiles were kept even though quintiles substantially outperformed tertiles on confidence for minority classes (`cutting` `0.962` vs `0.536`, `stairs` `0.649` vs `0.542`, `squats` `0.525` vs `0.377`).
  2. **Fallback ignores precision:** Because `choose_fallback_option` maximizes `activities_covered` then `mean_val_coverage`, all 15 folds defaulted to the **lowest-precision** grid point (`lift = 2.0`, precision `0.200`) rather than `lift = 3.0` (precision `0.377`).
  3. **Precision threshold (`0.60`) vs `OR`-union evaluation mismatch:** The `0.60` precision requirement is evaluated on an unbounded multi-label `OR`-union of ~65 rules/activity rather than on conflict-resolved predictions or capped top-$K$ rule sets.

---

## 7. Git diff breakdown (at time of audit)

Recent commits already landed:
- `c593087`: diagnostic in `src/association_rules.py`, `tests/test_association_rules.py`, `results/tables/arm_diagnostic_*.csv`.
- `5589468`: `src/association_rules.py`, `tests/test_association_rules.py` (D16 revision).
- `a63a5c4`: `src/clustering_stability.py`, `tests/test_clustering_stability.py` (P4-05).

Working tree status at audit time:

| Category | Modified (`M`) | Untracked (`??`) |
|---|---|---|
| **Code** | *(none)* | *(none)* |
| **Notebooks** | `notebooks/02_quality_checks.ipynb` (pre-existing local `DATA_DIR` path change), `notebooks/06_clustering.ipynb`, `notebooks/07_association_rules.ipynb` | *(none)* |
| **Documentation** | `README.md`, `docs/association_rules.md`, `docs/clustering_notebook_guide.md`, `docs/clustering_results.md`, `docs/decisions.md` | *(this file: `docs/arm_methodological_audit.md`)* |
| **Experiment outputs** | `results/figures/arm_*.png` (5), `results/logs/run_v2_arm.txt`, `results/tables/arm_activity_coverage.csv`, `arm_feature_ranking_by_fold.csv`, `arm_feature_selection_frequency.csv`, `arm_n_selection.csv`, `arm_rule_stability.csv`, `arm_rules_by_fold.csv`, `arm_threshold_selection.csv`, `arm_top_rules.csv`, `clustering_stability.csv`, `rules_train.csv` | `results/figures/clustering_stability_vs_k.png`, `results/logs/run_v2_clustering_stability.txt`, `results/tables/arm_item_stability.csv`, `results/tables/clustering_stability_choice.csv`, plus pre-existing `results/tables/clustering_pairwise_stability_summary.csv` & `clustering_stability_summary.csv` |

---

## 8. Recommended corrections (without weakening the `0.60` precision requirement)

1. **Replace unbounded per-activity `OR`-union with a bounded rule-set or single-label conflict resolution:**
   - **For descriptive rule-set evaluation:** Cap rules per activity (e.g., top $K \in \{1, 3, 5\}$ non-redundant rules ranked by `confidence` or regularized lift, or sequential covering that removes already-covered training windows before adding the next rule) so `predicted_windows` does not expand to 61%–86% of the dataset.
   - **For activity-level precision/coverage evaluation (`evaluate_activity_metrics`):** Use **single-label conflict resolution** (assign each window at most once to the matching rule with the highest training `confidence` — *not* `lift`, which favors rare classes — or leave unmatched if no rule fires), and report both multi-label per-rule metrics and exclusive window-level precision/coverage.
2. **Revise the binning diagnostic decision rule to check confidence/precision alongside lift:** Update `--diagnose` so quintiles are selected if they improve minority-class precision/confidence at `coverage >= 0.05` (since tertiles plateau below `0.55` confidence on `stairs`, `squats`, and `cutting`, whereas quintiles reach `0.649–0.962` on `stairs`/`cutting`/`ball_toss`).
3. **Add `max_len = 4` (3-item antecedents) or per-activity class-weighted / higher-lift thresholds for minority classes:** Allow 3-feature antecedents for rare classes (or enforce per-class minimum precision / confidence floors scaled appropriately alongside lift) so individual `stairs` and `squats` rules can actually exceed `0.60` precision instead of being capped at `~0.28–0.40`.
4. **Fix the threshold grid and fallback tie-breaker:** Drop `lift = 5.0` (impossible for majority classes) or make lift class-adaptive (e.g., fraction of max lift $\text{lift} / (1 / P(A))$, or include `lift in {2.0, 2.5, 3.0, 3.5}`), and make `choose_fallback_option` optimize `mean_val_precision` (subject to `activities_covered`) rather than `mean_val_coverage`, preventing automatic selection of the lowest-precision `lift = 2.0` setting.
5. **Preserve `training_class_coverage` separately in `arm_rules_by_fold.csv` and deduplicate `arm_top_rules.csv`:** Rename `"class_coverage"` from `heldout_rule_metrics` to `"heldout_class_coverage"` so `"training_class_coverage"` is not overwritten, and consider filtering redundant rules in `select_top_rules` (e.g., requiring at least one distinct antecedent item or non-overlapping coverage).
6. **Clean up git working tree before committing:** Exclude `notebooks/02_quality_checks.ipynb` (unrelated local `DATA_DIR` change) and the two pre-existing untracked files `results/tables/clustering_pairwise_stability_summary.csv` and `results/tables/clustering_stability_summary.csv` from any future commits of the Phase 4 outputs.
