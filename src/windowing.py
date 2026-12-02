"""Fixed-length, trial-safe window generation for real IMU recordings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def calculate_window_count(n_samples: int, window_size: int, step_size: int,
                           discard_incomplete: bool = True) -> dict:
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must be positive")
    complete = max(0, (n_samples - window_size) // step_size + 1)
    incomplete = max(0, n_samples - (complete * step_size + window_size - step_size)) if discard_incomplete else 0
    return {"complete_windows": complete, "incomplete_samples": incomplete,
            "discarded_incomplete_windows": 0 if n_samples >= window_size and complete > 0 else
            (1 if n_samples < window_size else 0)}


def extract_activity_category(trial_id: str) -> str:
    """Extract the movement category before the first numeric trial component.

    Examples: ``ball_toss_1_2_center_off`` -> ``ball_toss`` and
    ``lift_weight_2_0lbs-l-c_on`` -> ``lift_weight``.
    """
    trial_id = str(trial_id).strip()
    if not trial_id:
        return "unknown"
    parts = trial_id.split("_")
    for index, part in enumerate(parts):
        if part and (part[0].isdigit() or part.split("-", 1)[0].isdigit()):
            if index:
                return "_".join(parts[:index])
            break
    return trial_id


def majority_binary_flag(series: pd.Series) -> tuple[int, dict]:
    """Majority-vote 0/1 values independently.

    Missing or non-binary values are excluded from the vote. If valid votes
    tie (including a window with no valid votes), the label is 0.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.where(numeric.isin([0, 1])).dropna()
    count_zero = int((valid == 0).sum())
    count_one = int((valid == 1).sum())
    if count_one > count_zero:
        label = 1
    else:
        label = 0
    details = {
        "count_zero": count_zero,
        "count_one": count_one,
        "missing_or_invalid": int(len(series) - len(valid)),
        "tie": count_zero == count_one,
    }
    return label, details


def verify_timestamp_alignment(sensor: pd.DataFrame, activity: pd.DataFrame) -> dict:
    """Verify that sensor and activity time columns have identical aligned timestamps."""
    if "time" not in sensor.columns:
        raise ValueError("Sensor data has no 'time' column; cannot verify activity-label alignment")
    if "time" not in activity.columns:
        raise ValueError("Activity data has no 'time' column; cannot verify activity-label alignment")

    sensor_time = pd.to_numeric(sensor["time"], errors="coerce").to_numpy(dtype=np.float64)
    activity_time = pd.to_numeric(activity["time"], errors="coerce").to_numpy(dtype=np.float64)
    if len(sensor_time) != len(activity_time):
        raise ValueError(
            f"Sensor/activity timestamp length mismatch: {len(sensor_time)} != {len(activity_time)}"
        )
    if not np.isfinite(sensor_time).all() or not np.isfinite(activity_time).all():
        raise ValueError("Sensor or activity timestamps contain missing or nonnumeric values")
    if not np.allclose(sensor_time, activity_time, rtol=0.0, atol=1e-9):
        mismatch = int(np.flatnonzero(~np.isclose(sensor_time, activity_time, rtol=0.0, atol=1e-9))[0])
        raise ValueError(
            f"Sensor/activity timestamps are misaligned at row {mismatch}: "
            f"sensor={sensor_time[mismatch]!r}, activity={activity_time[mismatch]!r}"
        )
    return {"aligned": True, "n_timestamps": len(sensor_time), "tolerance_seconds": 1e-9}


def window_recording(recording: dict,
                     sensor_columns: Iterable[str],
                     window_size: int = 400,
                     overlap: float = 0.5,
                     step_size: Optional[int] = None,
                     sampling_frequency: float = 200.0,
                     discard_incomplete: bool = True) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if step_size is None:
        step_size = int(round(window_size * (1 - overlap)))
    if step_size <= 0:
        raise ValueError("step_size must be positive")

    sensor = recording["sensor"]
    channels = [c for c in sensor_columns if c in sensor.columns]
    missing = [c for c in sensor_columns if c not in sensor.columns]
    if missing:
        raise ValueError(f"Recording {recording['trial_id']} lacks sensor channels: {missing}")

    values = sensor[channels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    n_samples = len(values)
    complete_starts = list(range(0, n_samples - window_size + 1, step_size))
    if n_samples < window_size:
        complete_starts = []

    activity = recording.get("activity")
    activity_labels = activity.copy() if isinstance(activity, pd.DataFrame) and len(activity) else None
    alignment = None
    if activity_labels is not None:
        alignment = verify_timestamp_alignment(sensor, activity_labels)

    windows = []
    metadata = []
    window_label_rows = []
    discarded = 0
    invalid_flag_rows = {"left": 0, "right": 0}
    trial_id = str(recording["trial_id"])
    participant_id = str(recording["participant_id"])

    for start in complete_starts:
        end = start + window_size
        activity_label = extract_activity_category(trial_id)
        left_active = 0
        right_active = 0

        if activity_labels is not None:
            label_window = activity_labels.iloc[start:end]
            for side, current_name in (("left", "left_active"), ("right", "right_active")):
                if side not in activity_labels.columns:
                    continue
                label, vote_details = majority_binary_flag(label_window[side])
                if current_name == "left_active":
                    left_active = label
                else:
                    right_active = label
                invalid_flag_rows[side] += vote_details["missing_or_invalid"]

        window = values[start:end]
        if not np.isfinite(window).all():
            discarded += 1
            continue
        windows.append(window)
        window_label_rows.append({"activity_label": activity_label,
                                  "left_active": int(left_active),
                                  "right_active": int(right_active)})
        metadata.append({"window_id": f"{participant_id}_{trial_id}_{len(metadata):06d}",
                         "participant_id": participant_id,
                         "trial_id": trial_id,
                         "activity_label": activity_label,
                         "start_sample": start,
                         "end_sample": end,
                         "window_duration": window_size / sampling_frequency,
                         "sampling_frequency": sampling_frequency,
                         "window_index": len(metadata),
                         "sensor_channels": "|".join(channels)})

    if discard_incomplete:
        discarded += max(0, n_samples - (range(n_samples)[-1] + 1 if n_samples else 0)) if False else 0

    array = np.stack(windows).astype(np.float64) if windows else np.empty((0, window_size, len(channels)))
    metadata_df = pd.DataFrame(metadata)
    labels_df = pd.DataFrame(window_label_rows, columns=["activity_label", "left_active", "right_active"])
    log = {"n_recordings": 1, "n_windows": len(windows), "n_discarded": discarded,
           "n_incomplete_samples": max(0, n_samples - (max([m["end_sample"] for m in metadata], default=0))),
           "channel_order": channels, "window_size": window_size, "step_size": step_size,
           "overlap": overlap, "sampling_frequency": sampling_frequency,
           "lacks_complete_windows": n_samples < window_size,
           "missing_channels_in_recording": missing,
           "timestamp_alignment": alignment,
           "missing_or_invalid_flags": invalid_flag_rows,
           "tie_policy": "ties and all-invalid windows are labeled 0"}
    return array, labels_df, metadata_df, log


def window_recordings(recordings: Iterable[dict], sensor_columns: Iterable[str],
                      window_size: int = 400, overlap: float = 0.5,
                      step_size: Optional[int] = None, sampling_frequency: float = 200.0,
                      discard_incomplete: bool = True) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    arrays, label_frames, metadata_frames, logs = [], [], [], []
    next_window_index = 0
    for recording in recordings:
        arr, labels, metadata, log = window_recording(recording, sensor_columns, window_size,
                                                      overlap, step_size, sampling_frequency,
                                                      discard_incomplete)
        if len(metadata):
            metadata = metadata.copy()
            metadata["window_index"] = range(next_window_index, next_window_index + len(metadata))
            next_window_index += len(metadata)
        arrays.append(arr); label_frames.append(labels); metadata_frames.append(metadata); logs.append(log)

    if arrays:
        array = np.concatenate([a for a in arrays if len(a)], axis=0) if any(len(a) for a in arrays) else np.empty((0, window_size, len(sensor_columns)))
    else:
        array = np.empty((0, window_size, len(sensor_columns)))
    labels = pd.concat(label_frames, ignore_index=True) if label_frames else pd.DataFrame(columns=["activity_label", "left_active", "right_active"])
    metadata = pd.concat(metadata_frames, ignore_index=True) if metadata_frames else pd.DataFrame()
    log = {"n_recordings": len(logs), "n_windows": len(metadata),
           "n_discarded": sum(x["n_discarded"] for x in logs),
           "n_incomplete_samples": sum(x["n_incomplete_samples"] for x in logs),
           "channel_order": list(sensor_columns),
           "window_size": window_size,
           "step_size": step_size or int(round(window_size * (1 - overlap))),
           "overlap": overlap, "sampling_frequency": sampling_frequency,
           "recording_logs": logs}
    return array, labels, metadata, log


def infer_sampling_frequency(sensor: pd.DataFrame) -> tuple[float, dict]:
    if "time" not in sensor.columns:
        return 200.0, {"verified": False, "reason": "No time column; using proposed default 200 Hz"}
    time = pd.to_numeric(sensor["time"], errors="coerce")
    diffs = time.diff().dropna().to_numpy()
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(diffs) == 0:
        return 200.0, {"verified": False, "reason": "No positive time intervals; using proposed default 200 Hz"}
    median_dt = float(np.median(diffs))
    frequency = 1.0 / median_dt if median_dt > 0 else 200.0
    tolerance = 0.02
    verified = abs(frequency - 200.0) <= tolerance * 200.0
    return float(frequency), {"verified": verified, "median_dt": median_dt,
                              "reason": "Time median interval is consistent with 200 Hz" if verified else
                              f"Measured frequency {frequency:.6g} Hz differs from 200 Hz"}


def validate_window_outputs(array: np.ndarray, labels: pd.DataFrame,
                            metadata: pd.DataFrame, sensor_columns: Iterable[str]) -> dict:
    channel_names = list(sensor_columns)
    issues = []
    if array.ndim != 3:
        issues.append("Sensor array is not 3-D")
    elif array.shape[2] != len(channel_names):
        issues.append("Array channel count does not match channel order")
    if len(labels) != len(metadata):
        issues.append("Labels and metadata row counts differ")
    missing_label_columns = {"activity_label", "left_active", "right_active"} - set(labels.columns)
    if missing_label_columns:
        issues.append("Labels missing required columns: " + ", ".join(sorted(missing_label_columns)))
    if array.ndim == 3 and array.shape[0] != len(metadata):
        issues.append("Array and metadata window counts differ")
    required = {"window_id", "participant_id", "trial_id", "activity_label",
                "start_sample", "end_sample", "window_duration", "sampling_frequency"}
    missing = required - set(metadata.columns)
    if missing:
        issues.append("Metadata missing required columns: " + ", ".join(sorted(missing)))
    return {"valid": not issues, "issues": issues, "shape": list(array.shape),
            "n_windows": len(metadata), "channel_order": channel_names}


def inspect_existing_outputs(output_dir: os.PathLike | str,
                             expected_channel_count: Optional[int] = None) -> dict:
    output_dir = Path(output_dir)
    paths = {"sensors": output_dir / "windowed_sensors.npy",
             "labels": output_dir / "windowed_labels.csv",
             "metadata": output_dir / "windowed_metadata.csv"}
    exists = {k: p.is_file() for k, p in paths.items()}
    report = {"all_exist": all(exists.values()), "exists": exists,
              "paths": {k: str(v) for k, v in paths.items()}, "valid": False,
              "issues": [], "shape": None}
    if not report["all_exist"]:
        report["issues"] = [f"Missing existing output: {k}" for k, v in exists.items() if not v]
        return report

    try:
        array = np.load(paths["sensors"], mmap_mode="r")
        labels = pd.read_csv(paths["labels"])
        metadata = pd.read_csv(paths["metadata"])
        report["shape"] = list(array.shape)
        report["labels_shape"] = list(labels.shape)
        report["metadata_shape"] = list(metadata.shape)
        missing_label_columns = sorted({"activity_label", "left_active", "right_active"} - set(labels.columns))
        if missing_label_columns:
            report["issues"].append("Existing labels lack required schema columns: " + ", ".join(missing_label_columns))
        if array.ndim != 3:
            report["issues"].append("Existing sensor array is not 3-D")
        if expected_channel_count is not None and array.ndim == 3 and array.shape[2] != expected_channel_count:
            report["issues"].append("Existing array channel count is incompatible with current pipeline")
        required = {"window_id", "participant_id", "trial_id", "activity_label",
                    "start_sample", "end_sample", "window_duration", "sampling_frequency"}
        missing = sorted(required - set(metadata.columns))
        if missing:
            report["issues"].append("Existing metadata lacks required compatibility fields: " + ", ".join(missing))
        if array.shape[0] != len(labels) or array.shape[0] != len(metadata):
            report["issues"].append("Existing array, labels, and metadata have inconsistent window counts")
        report["valid"] = not report["issues"]
    except Exception as exc:
        report["issues"].append(f"Could not inspect existing outputs: {exc}")
    return report


def save_window_outputs(output_dir: os.PathLike | str, array: np.ndarray,
                        labels: pd.DataFrame, metadata: pd.DataFrame,
                        allow_overwrite: bool = False) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"sensors": output_dir / "windowed_sensors.npy",
             "labels": output_dir / "windowed_labels.csv",
             "metadata": output_dir / "windowed_metadata.csv"}
    if not allow_overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError("Refusing to overwrite existing windowed outputs; set allow_overwrite=True explicitly")
    np.save(paths["sensors"], array)
    labels.to_csv(paths["labels"], index=False)
    metadata.to_csv(paths["metadata"], index=False)
    return {k: str(v) for k, v in paths.items()}
