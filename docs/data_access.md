# Dataset access and Phase 2 processing

## Configuration

Set `DATA_DIR` to the mounted processed-dataset directory. Do not hard-code a personal machine path and do not commit dataset files to Git.

```bash
export DATA_DIR=/path/to/mounted/processed-dataset
```

The loader accepts either `DATA_DIR/{sensors,activity_labels,metadata}` or `DATA_DIR/processed/{sensors,activity_labels,metadata}`.

## Dataset files and real IMU channels

The supplied dataset read-me describes real exoskeleton measurements in `exo.csv` and simulated signals separately in `exo_sim.csv` / `imu_sim.csv`. The selected predictor channels are the real thigh, shank, and foot IMU accelerometer and gyroscope axes for both sides. Joint variables, insole variables, participant IDs, trial IDs, and activity IDs are not predictors.

Sensor files are discovered by the documented exoskeleton suffixes (`_exo.csv`, `_exo_processed.csv`). Activity files are matched using the documented `<subject>_<task>_activity_flag.csv` naming convention, with a cautious fallback search.

## Loading

`src/io.py` provides `get_data_dir`, `processed_root`, `discover_participants`, `discover_trials`, `load_recording`, and `load_recordings`. Each loaded recording retains participant and trial identifiers and keeps the sensor frame separate from the activity-flag frame.

## Missing-value policy

Only selected real IMU channels are preprocessed. Nonnumeric sensor values are converted to missing values. Linear interpolation is applied only to complete internal gaps of at most two samples. Longer gaps and edge gaps remain missing; any window containing non-finite sensor values is rejected and counted. Missing left/right activity flags remain unknown rather than being converted to inactive.

## Windowing

The dataset read-me documents the real exoskeleton sensor data at 200 Hz. The project workspace proposes approximately 2-second windows with 50% overlap, so the documented default is 400 samples with a 200-sample step. The sampling rate is estimated from a supported time column when possible; otherwise, the documented 200 Hz rate is recorded as a fallback.

A 2,000-sample recording at 200 Hz produces nine complete windows, starting at samples 0, 200, ..., 1,600. Windows never cross participant or trial boundaries. Incomplete tails are discarded.

## Outputs

- `windowed_sensors.npy`: `(n_windows, window_size, n_real_imu_channels)`
- `windowed_labels.csv`: `activity_label`, `left_active`, `right_active`
- `windowed_metadata.csv`: window ID, participant ID, trial ID, activity ID/label, sample bounds, duration, sampling frequency, and channel order

The metadata and labels row order corresponds exactly to the first dimension of the NumPy array.

## Existing outputs

The notebook does not overwrite existing outputs by default. Existing files are reused only if all three files exist and pass structural and compatibility checks. Set `FORCE_REGENERATE = True` only after the team explicitly authorizes regeneration.

## Running tests and notebooks

```bash
python -m pytest -q
python -m jupyter notebook
```
