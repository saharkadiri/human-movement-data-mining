# Step 7 final report

## Reorganization

- Old folder: removed.
- Backup: `C:\Users\BAH\OneDrive\Desktop\Human movements project\Project\novelty-extension-backup-20261223T223954Z.zip`
- Backup size: 905,241,015 bytes.
- Backup verification: archive opened successfully; 251 source files and 251 ZIP
  files, with zero missing or extra files.

## Step 3

The `.venv` rerun passed all 48 comparison rows (2 cases × 4 settings × 2
window counts × 3 metrics). Failures: 0. Maximum absolute difference: 0.0.
The rerun log is `extensions/multiwindow_novelty/logs/step3_check.log`, and
the comparison CSV is `extensions/multiwindow_novelty/results/step3_comparison.csv`.

## D20b

D20b_rules.md SHA-256:
`7A1A8A60E660A6E35FDD1B51107B35C2A86AD9A2A176A1290C10221EAB540324`.

## Git

The branch remains `experiment/improvements`. No tracked-file diff is present.
Other untracked/protected workspaces remain in the status, including
`Phase3_Parsed/`, `results/phase3_external/`, and
`results/sensitivity_classweight/`.

## Extensions tree (bytes)

```text
extensions/README.md 227
extensions/multiwindow_novelty/.gitignore 56
extensions/multiwindow_novelty/D20b_rules.md 4594
extensions/multiwindow_novelty/DECISIONS.md 697
extensions/multiwindow_novelty/INVENTORY.md 4754
extensions/multiwindow_novelty/README.md 1166
extensions/multiwindow_novelty/REPORT.md 2423
extensions/multiwindow_novelty/code/analyze_extension.py 1775
extensions/multiwindow_novelty/code/correct_quality_sensitivity.py 6349
extensions/multiwindow_novelty/code/parallel_extension.py 10326
extensions/multiwindow_novelty/code/report_extension.py 277
extensions/multiwindow_novelty/code/run_extension.py 5845
extensions/multiwindow_novelty/code/step3_check.py 3866
extensions/multiwindow_novelty/code/__pycache__/analyze_extension.cpython-315.pyc 2845
extensions/multiwindow_novelty/code/__pycache__/correct_quality_sensitivity.cpython-315.pyc 12791
extensions/multiwindow_novelty/code/__pycache__/parallel_extension.cpython-315.pyc 23509
extensions/multiwindow_novelty/code/__pycache__/report_extension.cpython-315.pyc 736
extensions/multiwindow_novelty/code/__pycache__/run_extension.cpython-315.pyc 14583
extensions/multiwindow_novelty/data_quality/bt01_f2_before_after.csv 9446
extensions/multiwindow_novelty/data_quality/classification_f2_sensitivity.csv 1492
extensions/multiwindow_novelty/data_quality/clipped_not_faulty_sensor_range_trials.csv 5781
extensions/multiwindow_novelty/data_quality/f2_fault_trials.csv 943
extensions/multiwindow_novelty/data_quality/f2_windows_88.csv 5624
extensions/multiwindow_novelty/data_quality/quality_f2_bt01_before_after.csv 21196
extensions/multiwindow_novelty/data_quality/quality_f2_clipped_not_faulty_trials.csv 5781
extensions/multiwindow_novelty/data_quality/quality_f2_novelty_case_metrics_after.csv 229107
extensions/multiwindow_novelty/data_quality/quality_f2_novelty_summaries.csv 88332
extensions/multiwindow_novelty/data_quality/quality_f2_windows.csv 5624
extensions/multiwindow_novelty/figures/m1_vs_m5_auroc.png 32648
extensions/multiwindow_novelty/logs/main_run.log 16229
extensions/multiwindow_novelty/logs/run.log 16229
extensions/multiwindow_novelty/logs/step0.txt 278
extensions/multiwindow_novelty/logs/step3_check.log 486
extensions/multiwindow_novelty/logs/step3_check.stderr.log 0
extensions/multiwindow_novelty/logs/step3_check.stdout.log 0
extensions/multiwindow_novelty/results/case_metrics_m1_m5.csv 128322
extensions/multiwindow_novelty/results/cases/step3_BT01__jump_oof.csv 9260499
extensions/multiwindow_novelty/results/cases/step3_BT01__jump_test.csv 1652368
extensions/multiwindow_novelty/results/cases/step3_BT06__squats_oof.csv 11391112
extensions/multiwindow_novelty/results/cases/step3_BT06__squats_test.csv 1700447
extensions/multiwindow_novelty/results/clean_oof_validation.csv 19696269
extensions/multiwindow_novelty/results/clean_scores_validation.csv 3299079
extensions/multiwindow_novelty/results/oof_calibration_m1_m5.csv 1107466392
extensions/multiwindow_novelty/results/per_window_scores_m1_m5.csv 153766608
extensions/multiwindow_novelty/results/step3_comparison.csv 3746
extensions/multiwindow_novelty/results/summary_metrics_m1_m5.csv 34317
extensions/multiwindow_novelty/tests/family_a_wilcoxon.csv 589
extensions/multiwindow_novelty/tests/less_inverse_flags.csv 675
extensions/multiwindow_novelty/tests/registered_tests.csv 589
extensions/multiwindow_novelty/tests/regression_check.csv 1054
```
