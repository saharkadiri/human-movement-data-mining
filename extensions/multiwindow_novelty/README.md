# Multi-window novelty extension

This extension evaluates whether centred moving-mean novelty scores over one
window (m=1) or five neighbouring windows (m=5) improve the four adopted PCA and
isolation-forest settings. MSP and Mahalanobis comparison results are not part of
this extension.

## Rerun

Run the cleaned scripts from this folder:

```text
python code/run_extension.py
python code/analyze_extension.py
python code/report_extension.py
```

Paths are resolved from the location of the scripts.

## File map

- `D20b_rules.md`: byte-identical preregistered rules.
- `code/`: cleaned m=1/m=5 run and analysis code for the four adopted settings.
- `results/`: adopted m=1/m=5 scores, summaries, and metrics.
- `tests/`: family A tests and regression checks.
- `data_quality/`: corrected BT01 88-window evidence and the gyroscope scan.
  Despite its name, most trials in `quality_f2_clipped_not_faulty_trials.csv` were
  not flagged for clipping, and its `max_saturation` column is the share of samples at
  399 deg/s or more. Of its 55 trials, 10 were flagged for a clipped shank channel
  (limit +/-400 deg/s). The other 45 were flagged only because of foot channels,
  which record up to about 1,147 deg/s: this is fast movement, not a sensor limit.
- `figures/`: adopted m=1 versus m=5 figure.
- `logs/`: main-run logs.
- `REPORT.md`: adopted-extension report.
- `DECISIONS.md`: run and reorganization decisions.

`code/correct_quality_sensitivity.py` documents the BT01 check but cannot be rerun:
its full input tables were not kept. Per-window scores and out-of-fold calibration
scores are ignored by Git because of their size; `code/run_extension.py` recreates them.
