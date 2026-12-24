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

The scripts should be given the repository as their working context and use
paths relative to this folder, not `results/novelty_extension/`.

## File map

- `D20b_rules.md`: byte-identical preregistered rules.
- `code/`: cleaned m=1/m=5 run and analysis code for the four adopted settings.
- `results/`: adopted m=1/m=5 scores, summaries, and metrics.
- `tests/`: family A tests and regression checks.
- `data_quality/`: corrected BT01 88-window and sensor-range evidence.
- `figures/`: adopted m=1 versus m=5 figure.
- `logs/`: main-run logs.
- `REPORT.md`: adopted-extension report.
- `DECISIONS.md`: run and reorganization decisions.
- `INVENTORY.md`: KEEP/DROP source inventory.
