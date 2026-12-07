# Member C: FFT and Frequency-Domain Feature Extraction

## Files created and modified

Created:

- `tests/test_frequency_features.py` — focused correctness and integration
  tests for the new functionality.
- `MEMBER_C_FFT_IMPLEMENTATION_REPORT.md` — this implementation and validation
  report.

Modified:

- `src/features.py` — appended the frequency-domain functions and combined
  local dataset loader after Member B's existing time-domain implementation.
- `tests/test_frequency_features.py` — imports the new functions from
  `src.features`.

The existing time-domain implementation in `src/features.py` was not changed.
An unrelated pre-existing worktree modification to
`notebooks/02_quality_checks.ipynb` was present before implementation and was
left untouched.

## Added functions

- `extract_frequency_domain_features(...)` calculates the three frequency
  features independently for every sensor channel in each window. It accepts a
  single sampling rate or a per-window rate vector, and optionally preserves
  metadata and labels with row-count and duplicate-field consistency checks.
- `extract_combined_features(...)` calls the existing time-domain extractor
  from the existing code in `src.features` and combines its output with
  frequency features. Where a
  label field is also present in metadata, the values must agree and the field
  is included only once.
- `extract_windowed_feature_dataset(...)` loads `windowed_sensors.npy`,
  `windowed_labels.csv`, and `windowed_metadata.csv` from a local directory,
  verifies row alignment and channel metadata, and returns the combined
  feature dataset. An optional `output_path` saves a CSV without overwriting
  any of the input files.

The FFT is calculated once per window/channel, in batches of at most 128
windows to bound temporary memory use. Feature columns follow the
`<channel>_dominant_frequency`, `<channel>_spectral_energy`, and
`<channel>_spectral_entropy` naming convention.

## FFT and feature conventions

The project documentation and windowing implementation set the sampling rate
to 200 Hz, verify it against recording timestamps, and store the measured
frequency for each window in metadata. The local v2 metadata was inspected:
all windows have 36 channels and recorded rates approximately 200 Hz. The
extractor uses each window's recorded rate in the local dataset pipeline; it
does not infer an unrelated sampling rate from the data array.

For each real-valued signal of length `N`, the implementation uses NumPy's
one-sided `rfft`. Frequency bins are `k * fs / N`; magnitudes are the absolute
values of the complex coefficients. The one-sided power weights are one for
DC and (for even `N`) Nyquist, and two for all other positive-frequency bins.
This accounts for the omitted negative-frequency terms.

- **Dominant frequency:** the largest magnitude among non-DC bins, mapped to
  its frequency using the corresponding window's `fs`. If there is no
  non-DC signal content, the result is `0.0`.
- **Spectral energy:** the weighted one-sided squared magnitudes are scaled
  according to Parseval's identity to equal `sum(x[n]**2)` for the window,
  including its DC component. This is the sum of squared samples, not the
  mean-square value; its units are the squared source-signal units.
- **Spectral entropy:** Shannon entropy in bits of the same normalized
  one-sided power distribution, including DC. Zero-probability bins contribute
  zero; a zero-power signal returns `0.0`.

No detrending or spectral window/taper is applied. These choices keep the
features tied directly to the samples provided in each window. Because the
current windows all have a fixed 400-sample length, the sum-of-squares feature
uses the same sample-count convention across rows.

## Integration and predictor separation

`src/features.py` remains the owner of the existing time-domain functions and
calculations. The new combined function imports and calls
`extract_time_domain_features(...)`; it does not duplicate or alter its
calculations. The combined dataset preserves metadata and labels as record
columns, followed by the existing time-domain and new frequency-domain feature
columns. Identifiers, participant/trial fields, sampling details, and activity
labels remain record information and must be excluded from a model's predictor
selection.

The repository had no separate feature-export pipeline or established feature
CSV path. Therefore, the loader returns the combined DataFrame by default and
allows explicit CSV persistence through `output_path`; it does not
automatically create or overwrite a dataset file.

## Tests and results

Added tests cover:

- A bin-aligned 2 Hz sine wave and its expected sum-of-squares energy.
- Zero and constant/DC signals.
- Concentrated versus distributed spectral power and entropy.
- Independent processing of multiple channels and windows, including
  metadata/label row alignment.
- Integration with the existing time-domain features and prevention of
  duplicate metadata/label columns.
- Local input loading, optional feature output, unchanged source array, and
  row-count mismatch rejection.

Commands executed from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_features.py
.\.venv\Scripts\python.exe -m pytest -q tests\test_frequency_features.py
.\.venv\Scripts\python.exe -m pytest -q
```

Results:

- Existing time-domain regression tests before implementation: **17 passed**.
- Focused frequency tests: **8 passed**.
- Full project suite after implementation: **49 passed**.
- Actual local windowed dataset extraction: **14,504 rows**, **36 channels**,
  **108 frequency-feature columns**, and **392 total columns**. Window IDs were
  unique, labels were retained, and the result had no duplicate column names.

## Assumptions, limitations, and remaining tasks

- The local pipeline relies on the documented per-window
  `sampling_frequency` and `sensor_channels` metadata fields; missing or
  inconsistent metadata raises an error rather than silently substituting
  values.
- A window must contain at least two samples. A signal with no non-DC content
  has dominant frequency zero; zero total spectral power has entropy zero.
- This implementation does not generate or commit a feature CSV unless the
  caller supplies an explicit `output_path`.
-   **Member B's time-domain calculations were not modified. The new functions
  were appended to `src/features.py`, as requested.**
