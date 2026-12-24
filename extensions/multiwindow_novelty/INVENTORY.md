# Novelty extension inventory

Classification rules: KEEP means adopted for the reorganized extension. DROP means not adopted and must not be carried into the new folder. Mixed files are sources that must be filtered to adopted settings/windows before reuse.

## Top-level files

| File | Classification | Reason |
|---|---|---|
| D20b_rules.md | KEEP | Preregistered rules; copy must remain byte-identical. |
| DECISIONS.md | MIXED SOURCE | Contains adopted and later-run decisions; reorganized DECISIONS.md must be rewritten. |
| REPORT.md | MIXED SOURCE | Original report; reorganize/report adopted extension only. |
| case_metrics.csv | MIXED SOURCE | Filter to PCA error 95%, PCA error k20, IF full, IF PCA95 and m=1/m=5. |
| completed_cases.txt | KEEP (context) | Main-run completion checkpoint/log of execution coverage. |
| fig_extension_auroc.png | MIXED SOURCE | Keep/replace only if it shows adopted settings and m=1/m=5; regenerate if dropped settings appear. |
| less_inverse_flags.csv | MIXED SOURCE | Contains exploratory family-flagging; family A adopted rows may be retained, family B/dropped settings removed. |
| oof_calibration_scores.csv | MIXED SOURCE | Filter to four adopted settings and m=1/m=5. |
| parallel_validation.csv | KEEP CHECK | 2-case/parallel validation evidence may be summarized or retained if adopted. |
| per_window_scores.csv | MIXED SOURCE | Filter to four adopted settings and m=1/m=5. |
| quality_bt01_before_after.csv | DROP | Broad original rule-F before/after table. |
| quality_classification_sensitivity.csv | DROP | Original broad rule-F quality analysis. |
| quality_f2_bt01_before_after.csv | KEEP SOURCE | Contains corrected 88-window BT01 F2/quality check; extract adopted corrected check. |
| quality_f2_classification_sensitivity.csv | KEEP SOURCE | Corrected F2 BT01 classification sensitivity evidence. |
| quality_f2_clipped_not_faulty_trials.csv | KEEP | Sensor-range clipped-not-faulty table. |
| quality_f2_fault_trials.csv | KEEP SOURCE | F2 fault/sensor-range evidence if used for corrected check. |
| quality_f2_novelty_case_metrics_after.csv | KEEP SOURCE | Corrected 88-window novelty case metrics after F2. |
| quality_f2_novelty_case_metrics_before.csv | KEEP SOURCE | Corrected 88-window novelty before/after comparison. |
| quality_f2_novelty_summaries.csv | KEEP SOURCE | Corrected F2 summaries. |
| quality_f2_windows.csv | KEEP SOURCE | 88-window corrected F2 window mapping. |
| quality_flagged_trial_channels.csv | DROP | Broad original quality scan/F table. |
| quality_flagged_windows.csv | DROP | Broad original quality scan/F table. |
| quality_novelty_case_metrics_after.csv | DROP | Original broad rule-F quality analysis. |
| quality_novelty_summaries_after.csv | DROP | Original broad rule-F quality analysis. |
| quality_scan.csv | DROP | Original broad rule-F quality scan. |
| registered_tests.csv | MIXED SOURCE | Keep Family A tests; drop Family B/MSP/Mahalanobis tests. |
| regression_check.csv | KEEP | Registered 12-case or run regression check evidence. |
| run.log | KEEP | Main-run log. |
| summary_metrics.csv | MIXED SOURCE | Filter to four adopted settings and m=1/m=5; drop m=3/MSP/Mahalanobis. |

## cases/

There are 212 CSV files: 105 subject/activity `case_*__{activity}_oof/test.csv` pairs plus the BT01 ball_toss validation pair. These are MIXED SOURCES. All 212 may be used only to derive retained m=1/m=5 rows for PCA error 95%, PCA error k20, IF full, and IF PCA95; MSP, Mahalanobis, m=3, and any broad quality products must not be carried forward. Empty or temporary local copies should not be retained.

## code/

| File | Classification |
|---|---|
| run_extension.py | MIXED SOURCE; clean to adopted settings and m=1/m=5. |
| parallel_extension.py | MIXED SOURCE; clean to adopted settings and m=1/m=5. |
| analyze_extension.py | MIXED SOURCE; remove Family B/MSP/Mahalanobis/m=3/broad rule-F logic. |
| report_extension.py | MIXED SOURCE; rewrite adopted-only report generation and remove dropped alternatives/broad rule F/m=3. |
| correct_quality_sensitivity.py | KEEP SOURCE (corrected F2 quality logic), subject to path cleanup and drop of unrelated broad analysis. |
| __pycache__/*.pyc | DROP temporary/debug artifacts. |

## logs/

| File | Classification |
|---|---|
| logs/step0.txt | KEEP source for main-run logs (copy/adopt). |

## Inventory result

- KEEP: preregistered rules; adopted-setting m=1/m=5 results and summaries; Family A tests; regression check; corrected F2 BT01 88-window check; clipped-not-faulty sensor-range table; main-run logs.
- DROP: MSP/Mahalanobis; m=3; broad original rule-F quality analysis/before-after tables; temporary/debug artifacts.
