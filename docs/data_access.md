# Dataset access and Phase 2 processing

## Configuration

The mounted processed dataset is selected through `DATA_DIR`. Set it to the mount directory rather than to a personal hard-coded path:

```bash
export DATA_DIR=/path/to/mounted/processed-dataset
```

Windows users may set `DATA_DIR` in their Python environment or notebook session. The implementation does not require rclone or a Google Drive package.

A valid mount has either of these layouts:

```text
$DATA_DIR/
├── sensors/<participant>/<trial>_exo_processed.csv
├── activity_labels/<participant>/
├── metadata/trial_manifest.csv
└── windowed_sensors.npy              # optional existing outputs
```

or the processed dataset may be below:

```text
$DATA_DIR/processed/{sensors,activity_labels,metadata}
```

## Loading

`src/io.py` automatically discovers participant directories, trial sensor CSV files, and matching activity-label CSV files. `discover_participants()` and `discover_trials()` return inventory metadata. `load_recordings()` streams recordings through an iterator, while `load_recording()` loads one sensor and optional label frame. The trial identifier is derived from the actual `<participant>_<trial>_exo_processed.csv` naming convention and can be enriched from `metadata/trial_manifest.csv`.

## Real IMU channel selection

`src/preprocessing.py` selects only exact real-signal channels matching thigh/shank/foot, left/right, accelerometer/gyroscope, and x/y/z. It excludes simulated signals, joints, torque, moment, and insole channels. Participant, trial, and activity identifiers are never predictor channels.

## Missing-value policy

The report separates missing counts, missing percentages, invalid/nonnumeric values, non-finite values, unusable channels, and interpolation decisions. Processed real IMU channels may receive linear interpolation for gaps of at most 2 samples. A completely unusable channel is logged and excluded. Existing data is not deleted merely because an unrelated exoskeleton column has missing values.

The mounted dataset's `missing_values_report.csv` records 761 all-channel dropout rows removed from 5 recordings and 0 interpolated values. Its `Processing Decision` text mentions interpolation for those 5 recordings despite the zero interpolation count; the quality notebook reports this discrepancy rather than treating the text as proof that interpolation occurred. The processed recordings and these reports are treated as source artifacts and are not modified by the notebook.

## Windowing

The proposed and default parameters are:

- Sampling frequency: 200 Hz, verified from each sensor `time` column when available; rates more than 2% from 200 Hz are rejected rather than silently resampled.
- Duration: 2 seconds.
- Window: 400 samples.
- Overlap: 50%.
- Step: 200 samples.

A 2000-sample (10-second) recording therefore produces `floor((2000-400)/200)+1 = 9` complete windows. Complete windows start at 0, 200, ..., 1600. Windows never cross participant or trial boundaries and are discarded if they contain non-finite IMU samples. Left and right activity flags are majority-voted independently; ties use 0 and a window with no valid votes remains missing and fails validation. The semantic activity label is derived from the trial ID, which is constant within a recording. Incomplete tails are discarded consistently. Sensor and activity-label timestamps must be aligned.

## Outputs

Windowing writes:

```text
windowed_sensors.npy       # shape (n_windows, 400, n_real_imu_channels)
windowed_labels.csv        # activity_label, left_active, right_active
windowed_metadata.csv      # window_id, participant_id, trial_id, activity_label,
                           # activity_label, start/end samples, duration, frequency
```

Members B and C consume the array and metadata together. Channel order is recorded for reproducibility.

## Existing-output safety

The mounted dataset's root-level legacy outputs contain 14,495 windows of shape `(400, 36)`, but their labels omit `activity_label` and their metadata lacks required sample/channel/frequency fields. They are not consumed as current pipeline output. The 29 manifest recordings absent from those outputs are all shorter than 400 samples (216–398 rows), so they cannot provide a full two-second window and are expected exclusions; the pipeline reports them separately.

The quality notebook writes new files locally to `data/processed/windowed_v2/`, which is ignored by Git. It reads but never writes to the mounted source directory. Root-level legacy files remain untouched. The notebook audits the full recording manifest, label pairing, timestamp alignment, channel schemas, and sampling rates. Generation is opt-in (`FORCE_REGENERATE = True`) and output replacement stages all files before replacing the current v2 set.

The existing mounted `windowed_labels.xlsx` is zero bytes and is ignored; the CSV and NumPy files are the legacy artifacts.

The legacy window labels have active values in about 72.3% of windows for each side (left: 10,477/14,495; right: 10,476/14,495). This is an observed label prevalence, not a sensor-data defect. Downstream evaluation should report per-label metrics and split by participant or trial rather than randomly splitting overlapping windows, which can leak near-duplicate sensor segments across train and test.

## Running notebooks

From the repository root:

```bash
export DATA_DIR=/path/to/mounted/processed-dataset
.venv/bin/python -m jupyter notebook notebooks/01_data_inventory.ipynb
.venv/bin/python -m jupyter notebook notebooks/02_quality_checks.ipynb
```

Jupyter can also be started with:

```bash
.venv/bin/python -m jupyter notebook
```
