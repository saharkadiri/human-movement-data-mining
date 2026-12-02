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

The report separates missing counts, missing percentages, invalid/nonnumeric values, unusable channels, and interpolation decisions. Processed real IMU channels may receive linear interpolation for gaps of at most 2 samples. A completely unusable channel is logged and excluded. Existing data is not deleted merely because an unrelated exoskeleton column has missing values. This policy follows the observed EPIC processed-data report and remains reproducible in the notebooks.

## Windowing

The proposed and default parameters are:

- Sampling frequency: 200 Hz, verified from the sensor `time` column when available.
- Duration: 2 seconds.
- Window: 400 samples.
- Overlap: 50%.
- Step: 200 samples.

A 2000-sample (10-second) recording therefore produces `floor((2000-400)/200)+1 = 9` complete windows. Complete windows start at 0, 200, ..., 1600. Windows never cross participant or trial boundaries and are discarded if they contain mixed activity labels or non-finite samples. Incomplete tails are discarded consistently.

## Outputs

Windowing writes:

```text
windowed_sensors.npy       # shape (n_windows, 400, n_real_imu_channels)
windowed_labels.csv        # window-level activity fields
windowed_metadata.csv      # window_id, participant_id, trial_id, activity_id,
                           # activity_label, start/end samples, duration, frequency
```

Members B and C consume the array and metadata together. Channel order is recorded for reproducibility.

## Existing-output safety

The notebooks set `FORCE_REGENERATE = False`. If all three expected files already exist, generation is skipped and a clear message is printed. Existing outputs are inspected for shape, window count, 3-D dimensions, channel count, and required metadata fields. Set `FORCE_REGENERATE = True` only to authorize explicit regeneration.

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
