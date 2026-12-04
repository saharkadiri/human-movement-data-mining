"""Fixed-length, trial-safe windows for real IMU recordings."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


TIME_COLUMN_CANDIDATES = ("time", "time (sec)", "time_sec", "timestamp")


def resolve_time_column(frame: pd.DataFrame) -> Optional[str]:
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in TIME_COLUMN_CANDIDATES:
        if candidate in lookup:
            return lookup[candidate]
    return None


def infer_sampling_frequency(
    sensor: pd.DataFrame,
    fallback_hz: Optional[float] = 200.0,
) -> tuple[float, dict]:
    """Estimate Hz from positive time deltas; use documented fallback only if needed."""
    time_column = resolve_time_column(sensor)
    if time_column is None:
        if fallback_hz is None:
            raise ValueError("No supported time column; sampling frequency cannot be inferred.")
        return float(fallback_hz), {
            "verified": False,
            "source": "documented_fallback",
            "time_column": None,
            "reason": f"No time column; using documented dataset rate {fallback_hz:g} Hz.",
        }

    times = pd.to_numeric(sensor[time_column], errors="coerce").to_numpy(dtype=float)
    finite = times[np.isfinite(times)]
    diffs = np.diff(finite)
    positive = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(positive) == 0:
        if fallback_hz is None:
            raise ValueError(f"Cannot infer sampling frequency from column {time_column!r}.")
        return float(fallback_hz), {
            "verified": False,
            "source": "documented_fallback",
            "time_column": time_column,
            "reason": f"No positive time intervals; using documented dataset rate {fallback_hz:g} Hz.",
        }

    median_dt = float(np.median(positive))
    frequency = 1.0 / median_dt
    return frequency, {
        "verified": True,
        "source": "measured",
        "time_column": time_column,
        "median_dt_seconds": median_dt,
        "reason": f"Measured from {time_column!r}.",
    }


def calculate_window_count(
    n_samples: int,
    window_size: int,
    step_size: int,
    discard_incomplete: bool = True,
) -> dict:
    if n_samples < 0 or window_size <= 0 or step_size <= 0:
        raise ValueError("n_samples must be >= 0 and window_size/step_size must be positive")
    complete = max(0, (n_samples - window_size) // step_size + 1)
    last_complete_end = (complete - 1) * step_size + window_size if complete else 0
    tail_samples = max(0, n_samples - last_complete_end)
    return {
        "complete_windows": complete,
        "incomplete_tail_samples": tail_samples,
        "discarded_incomplete_windows": int(tail_samples > 0) if discard_incomplete else 0,
    }


def extract_activity_category(trial_id: str) -> str:
    """Get the task category before its first numeric trial/condition component."""
    text = str(trial_id).strip()
    if not text:
        return "unknown"
    parts = text.split("_")
    for index, part in enumerate(parts):
        prefix = part.split("-", 1)[0]
        if prefix and prefix[0].isdigit():
            return "_".join(parts[:index]) if index else text
    return text


def majority_binary_flag(series: pd.Series) -> tuple[int, dict]:
    """Majority-vote valid 0/1 flags; ties/no valid values remain unknown (None in details)."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric[numeric.isin([0, 1])]
    zeros = int((valid == 0).sum())
    ones = int((valid == 1).sum())
    label = 1 if ones > zeros else 0 if zeros > ones else pd.NA
    return label, {
        "count_zero": zeros,
        "count_one": ones,
        "missing_or_invalid": int(len(series) - len(valid)),
        "tie": zeros == ones,
    }


def verify_timestamp_alignment(
    sensor: pd.DataFrame,
    activity: pd.DataFrame,
    tolerance_seconds: float = 1e-6,
) -> dict:
    sensor_column = resolve_time_column(sensor)
    activity_column = resolve_time_column(activity)
    if sensor_column is None or activity_column is None:
        raise ValueError("Sensor and activity files must both contain a supported time column.")

    sensor_time = pd.to_numeric(sensor[sensor_column], errors="coerce").to_numpy(dtype=float)
    activity_time = pd.to_numeric(activity[activity_column], errors="coerce").to_numpy(dtype=float)
    if len(sensor_time) != len(activity_time):
        raise ValueError(
            f"Sensor/activity timestamp length mismatch: {len(sensor_time)} != {len(activity_time)}"
        )
    if not np.isfinite(sensor_time).all() or not np.isfinite(activity_time).all():
        raise ValueError("Sensor or activity timestamps contain missing or nonnumeric values")
    equal = np.isclose(sensor_time, activity_time, rtol=0.0, atol=tolerance_seconds)
    if not equal.all():
        row = int(np.flatnonzero(~equal)[0])
        raise ValueError(
            f"Sensor/activity timestamps are misaligned at row {row}: "
            f"sensor={sensor_time[row]!r}, activity={activity_time[row]!r}"
        )
    return {
        "aligned": True,
        "n_timestamps": len(sensor_time),
        "tolerance_seconds": tolerance_seconds,
    }


def window_recording(
    recording: dict,
    sensor_columns: Iterable[str],
    window_size: int = 400,
    overlap: float = 0.5,
    step_size: Optional[int] = None,
    sampling_frequency: float = 200.0,
    discard_incomplete: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    channels_requested = list(sensor_columns)
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be positive")
    if step_size is None:
        step_size = int(round(window_size * (1 - overlap)))
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if not discard_incomplete:
        raise ValueError(
            "Partial windows are not supported: the project uses fixed-length complete windows. "
            "Set discard_incomplete=True."
        )

    sensor = recording["sensor"]
    missing_channels = [c for c in channels_requested if c not in sensor.columns]
    if missing_channels:
        raise ValueError(
            f"Recording {recording.get('trial_id', 'unknown')} lacks selected channels: "
            f"{missing_channels}"
        )

    values = sensor[channels_requested].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_samples = len(values)
    starts = range(0, max(0, n_samples - window_size + 1), step_size)

    activity = recording.get("activity")
    activity = activity if isinstance(activity, pd.DataFrame) and not activity.empty else None
    alignment = verify_timestamp_alignment(sensor, activity) if activity is not None else None

    trial_id = str(recording.get("trial_id", "unknown"))
    participant_id = str(recording.get("participant_id", "unknown"))
    activity_label = extract_activity_category(trial_id)
    activity_id = recording.get("activity_id", activity_label)
    windows, label_rows, metadata_rows = [], [], []
    rejected_nonfinite = 0
    flag_diagnostics = {"left": 0, "right": 0}
    tie_counts = {"left": 0, "right": 0}

    for start in starts:
        end = start + window_size
        window = values[start:end]
        if not np.isfinite(window).all():
            rejected_nonfinite += 1
            continue

        flags = {}
        if activity is None:
            flags = {"left_active": pd.NA, "right_active": pd.NA}
        else:
            flag_window = activity.iloc[start:end]
            for side in ("left", "right"):
                if side not in activity.columns:
                    flags[f"{side}_active"] = pd.NA
                    continue
                value, details = majority_binary_flag(flag_window[side])
                flags[f"{side}_active"] = value
                flag_diagnostics[side] += details["missing_or_invalid"]
                tie_counts[side] += int(details["tie"])

        windows.append(window)
        label_rows.append({
            "activity_label": activity_label,
            "left_active": flags["left_active"],
            "right_active": flags["right_active"],
        })
        index = len(metadata_rows)
        metadata_rows.append({
            "window_id": f"{participant_id}_{trial_id}_{start:09d}",
            "participant_id": participant_id,
            "trial_id": trial_id,
            "activity_id": activity_id,
            "activity_label": activity_label,
            "start_sample": start,
            "end_sample": end,
            "window_duration": window_size / sampling_frequency,
            "sampling_frequency": sampling_frequency,
            "window_index": index,
            "sensor_channels": "|".join(channels_requested),
        })

    array = (
        np.stack(windows).astype(np.float64)
        if windows else np.empty((0, window_size, len(channels_requested)), dtype=np.float64)
    )
    labels = pd.DataFrame(label_rows, columns=["activity_label", "left_active", "right_active"])
    metadata = pd.DataFrame(metadata_rows)
    count_report = calculate_window_count(n_samples, window_size, step_size)
    log = {
        "participant_id": participant_id,
        "trial_id": trial_id,
        "n_samples": n_samples,
        "n_windows": len(windows),
        "n_rejected_nonfinite_windows": rejected_nonfinite,
        "n_incomplete_tail_samples": count_report["incomplete_tail_samples"],
        "channel_order": channels_requested,
        "window_size": window_size,
        "step_size": step_size,
        "overlap": overlap,
        "sampling_frequency": sampling_frequency,
        "timestamp_alignment": alignment,
        "missing_or_invalid_flag_values": flag_diagnostics,
        "flag_tie_windows": tie_counts,
        "missing_activity_file": activity is None,
    }
    return array, labels, metadata, log


def window_recordings(
    recordings: Iterable[dict],
    sensor_columns: Iterable[str],
    window_size: int = 400,
    overlap: float = 0.5,
    step_size: Optional[int] = None,
    sampling_frequency: float = 200.0,
    discard_incomplete: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    channels = list(sensor_columns)
    arrays, labels_list, metadata_list, logs = [], [], [], []
    next_index = 0

    for recording in recordings:
        array, labels, metadata, log = window_recording(
            recording, channels, window_size, overlap, step_size,
            sampling_frequency, discard_incomplete,
        )
        if not metadata.empty:
            metadata = metadata.copy()
            metadata["window_index"] = np.arange(next_index, next_index + len(metadata))
            next_index += len(metadata)
        arrays.append(array)
        labels_list.append(labels)
        metadata_list.append(metadata)
        logs.append(log)

    nonempty = [array for array in arrays if len(array)]
    result = (
        np.concatenate(nonempty, axis=0)
        if nonempty else np.empty((0, window_size, len(channels)), dtype=np.float64)
    )
    labels = (
        pd.concat(labels_list, ignore_index=True)
        if labels_list else pd.DataFrame(columns=["activity_label", "left_active", "right_active"])
    )
    metadata = pd.concat(metadata_list, ignore_index=True) if metadata_list else pd.DataFrame()
    log = {
        "n_recordings": len(logs),
        "n_windows": len(metadata),
        "n_rejected_nonfinite_windows": sum(x["n_rejected_nonfinite_windows"] for x in logs),
        "n_incomplete_tail_samples": sum(x["n_incomplete_tail_samples"] for x in logs),
        "channel_order": channels,
        "window_size": window_size,
        "step_size": step_size or int(round(window_size * (1 - overlap))),
        "overlap": overlap,
        "sampling_frequency": sampling_frequency,
        "recording_logs": logs,
    }
    return result, labels, metadata, log


def validate_window_outputs(
    array: np.ndarray,
    labels: pd.DataFrame,
    metadata: pd.DataFrame,
    sensor_columns: Iterable[str],
    expected_window_size: Optional[int] = None,
    expected_sampling_frequency: Optional[float] = None,
) -> dict:
    channels = list(sensor_columns)
    issues = []

    if array.ndim != 3:
        issues.append("Sensor array must have three dimensions.")
    else:
        if array.shape[2] != len(channels):
            issues.append("Sensor-array channel count does not match channel order.")
        if expected_window_size is not None and array.shape[1] != expected_window_size:
            issues.append("Sensor-array window length does not match expected window size.")
        if not np.isfinite(array).all():
            issues.append("Sensor array contains non-finite values.")

    if len(labels) != len(metadata):
        issues.append("Labels and metadata row counts differ.")
    if array.ndim == 3 and array.shape[0] != len(metadata):
        issues.append("Array and metadata window counts differ.")

    required_labels = {"activity_label", "left_active", "right_active"}
    missing_labels = required_labels - set(labels.columns)
    if missing_labels:
        issues.append(f"Labels lack columns: {sorted(missing_labels)}")

    required_metadata = {
        "window_id", "participant_id", "trial_id", "activity_id",
        "activity_label", "start_sample", "end_sample",
        "window_duration", "sampling_frequency", "sensor_channels",
    }
    missing_metadata = required_metadata - set(metadata.columns)
    if missing_metadata:
        issues.append(f"Metadata lack columns: {sorted(missing_metadata)}")
    elif not metadata.empty:
        if metadata["window_id"].duplicated().any():
            issues.append("Metadata contains duplicate window_id values.")
        if metadata.duplicated(["participant_id", "trial_id", "start_sample"]).any():
            issues.append("Metadata contains duplicate participant/trial/window-start rows.")
        starts = pd.to_numeric(metadata["start_sample"], errors="coerce")
        ends = pd.to_numeric(metadata["end_sample"], errors="coerce")
        if starts.isna().any() or ends.isna().any() or (ends <= starts).any():
            issues.append("Metadata contains invalid sample bounds.")
        elif array.ndim == 3 and not (ends - starts).eq(array.shape[1]).all():
            issues.append("Metadata sample bounds do not match the array window length.")
        expected_channel_string = "|".join(channels)
        if not metadata["sensor_channels"].astype(str).eq(expected_channel_string).all():
            issues.append("Metadata channel order does not match the expected channel order.")
        if "activity_label" in labels.columns and "activity_label" in metadata.columns:
            if not labels["activity_label"].astype(str).equals(metadata["activity_label"].astype(str)):
                issues.append("Label activity classes do not match metadata activity classes.")
        for flag_column in ("left_active", "right_active"):
            if flag_column in labels.columns:
                valid_flags = labels[flag_column].dropna()
                if not valid_flags.isin([0, 1]).all():
                    issues.append(f"Labels contain values other than 0/1 in {flag_column}.")
        if expected_sampling_frequency is not None:
            rates = pd.to_numeric(metadata["sampling_frequency"], errors="coerce")
            if rates.isna().any() or not np.allclose(rates, expected_sampling_frequency, rtol=0, atol=1e-6):
                issues.append("Metadata sampling frequencies differ from the expected rate.")

    return {
        "valid": not issues,
        "issues": issues,
        "shape": list(array.shape),
        "n_windows": len(metadata),
        "channel_order": channels,
    }


def inspect_existing_outputs(
    output_dir: str | Path,
    expected_channels: Optional[Iterable[str]] = None,
    expected_window_size: Optional[int] = None,
    expected_sampling_frequency: Optional[float] = None,
) -> dict:
    directory = Path(output_dir)
    paths = {
        "sensors": directory / "windowed_sensors.npy",
        "labels": directory / "windowed_labels.csv",
        "metadata": directory / "windowed_metadata.csv",
    }
    exists = {key: path.is_file() for key, path in paths.items()}
    report = {
        "all_exist": all(exists.values()),
        "exists": exists,
        "paths": {key: str(path) for key, path in paths.items()},
        "valid": False,
        "issues": [],
        "shape": None,
    }
    if not report["all_exist"]:
        report["issues"] = [f"Missing output file: {key}" for key, present in exists.items() if not present]
        return report

    try:
        array = np.load(paths["sensors"], mmap_mode="r")
        labels = pd.read_csv(paths["labels"])
        metadata = pd.read_csv(paths["metadata"])
        report["shape"] = list(array.shape)
        report["labels_shape"] = list(labels.shape)
        report["metadata_shape"] = list(metadata.shape)

        if expected_channels is None:
            channels = (
                metadata["sensor_channels"].iloc[0].split("|")
                if "sensor_channels" in metadata.columns and len(metadata)
                else []
            )
        else:
            channels = list(expected_channels)

        validation = validate_window_outputs(
            array, labels, metadata, channels,
            expected_window_size=expected_window_size,
            expected_sampling_frequency=expected_sampling_frequency,
        )
        report["valid"] = validation["valid"]
        report["issues"] = validation["issues"]
        report["channel_order"] = channels
    except Exception as exc:
        report["issues"] = [f"Could not inspect existing outputs: {exc}"]

    return report


def save_window_outputs(
    output_dir: str | Path,
    array: np.ndarray,
    labels: pd.DataFrame,
    metadata: pd.DataFrame,
    allow_overwrite: bool = False,
) -> dict:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "sensors": directory / "windowed_sensors.npy",
        "labels": directory / "windowed_labels.csv",
        "metadata": directory / "windowed_metadata.csv",
    }
    if not allow_overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError(
            "Refusing to overwrite existing windowed outputs; set allow_overwrite=True explicitly."
        )

    # Write temporary files first, then replace the targets.
    temporary = {key: path.with_name(path.name + ".tmp") for key, path in paths.items()}
    try:
        with temporary["sensors"].open("wb") as handle:
            np.save(handle, array)
        labels.to_csv(temporary["labels"], index=False)
        metadata.to_csv(temporary["metadata"], index=False)
        for key in paths:
            temporary[key].replace(paths[key])
    finally:
        for path in temporary.values():
            if path.exists():
                path.unlink()

    return {key: str(path) for key, path in paths.items()}
