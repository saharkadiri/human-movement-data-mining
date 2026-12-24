# Class weighting extension

This extension evaluates random forest (RF) with `class_weight='balanced'`
while leaving the other project settings unchanged. Everything else from the
class-weight run is excluded.

## Result

RF was adopted. Mean per-participant macro-F1 changed from 0.883462
(unweighted) to 0.897462 (balanced). Pooled squats F1 changed from 0.535549
to 0.591304.

## Rerun

From the repository root:

```text
.venv\Scripts\python.exe extensions\class_weighting\code\rf_runner.py
```

To confirm imports and syntax without fitting:

```text
.venv\Scripts\python.exe extensions\class_weighting\code\rf_runner.py --parse-only
```

## File map

- `D20a_rules.md`: unchanged preregistration.
- `code/rf_runner.py`: RF-only nested-LOPO runner.
- `results/`: RF weighted predictions and RF-only result tables.
- `tests/`: RF-only paired tests and regression check.
- `REPORT.md`: adopted RF report.
- `DECISIONS.md`: short RF decision record.
