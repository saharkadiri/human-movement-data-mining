"""Fixed-length, trial-safe window generation for real IMU recordings."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def calculate_window_count(n_samples: int, window_size: int, step_size: int,
                           discard_incomplete: bool = True) -> dict:
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must be positive")
    complete = max(0, (n_samples - window_size) // step_size + 1)
    last_window_end = (complete - 1) * step_size + window_size if complete else 0
    incomplete = max(0, n_samples - last_window_end) if discard_incomplete else 0
    return {"complete_windows": complete, "incomplete_samples": incomplete,
            "discarded_incomplete_windows": int(
                discard_incomplete and (n_samples < window_size or incomplete > 0)
            )}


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


def majority_binary_flag(series: pd.Series) -> tuple[Optional[int], dict]:
    """Majority-vote 0/1 values independently.

    Missing or non-binary values are excluded from the vote. Valid ties are
    labeled 0; a window with no valid votes is left unlabeled.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.where(numeric.isin([0, 1])).dropna()
    count_zero = int((valid == 0).sum())
    count_one = int((valid == 1).sum())
    if count_zero == count_one and count_zero == 0:
        label = None
    elif count_one > count_zero:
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


def fraction_binary_flag(series: pd.Series) -> float:
    """Return the share of samples in a flag window that are equal to one."""
    numeric = pd.to_numeric(pd.Series(series), errors="coerce")
    if len(numeric) == 0:
        raise ValueError("A flag window must contain at least one sample")
    return float(numeric.eq(1).sum() / len(numeric))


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
    if not discard_incomplete:
        raise ValueError("Partial or padded windows are not supported; discard_incomplete must be True")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if not isinstance(window_size, (int, np.integer)):
        raise ValueError("window_size must be an integer")
    if step_size is not None and not isinstance(step_size, (int, np.integer)):
        raise ValueError("step_size must be an integer")
    if step_size is None:
        step_size = int(round(window_size * (1 - overlap)))
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be finite and positive")

    sensor = recording["sensor"]
    channel_order = list(sensor_columns)
    if not channel_order:
        raise ValueError("At least one sensor channel is required")
    channels = [c for c in channel_order if c in sensor.columns]
    missing = [c for c in channel_order if c not in sensor.columns]
    if missing:
        raise ValueError(f"Recording {recording['trial_id']} lacks sensor channels: {missing}")
    if len(set(channels)) != len(channels):
        raise ValueError("sensor_columns contains duplicate channel names")

    measured_frequency, sampling_info = infer_sampling_frequency(sensor)
    if sampling_info["available"]:
        tolerance = 0.02 * sampling_frequency
        if abs(measured_frequency - sampling_frequency) > tolerance:
            raise ValueError(
                f"Recording {recording['trial_id']} samples at {measured_frequency:.6g} Hz, "
                f"not the configured {sampling_frequency:.6g} Hz; resampling is required"
            )
        recording_frequency = measured_frequency
    else:
        recording_frequency = sampling_frequency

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
    unlabeled_flag_windows = {"left": 0, "right": 0}
    trial_id = str(recording["trial_id"])
    participant_id = str(recording["participant_id"])

    for start in complete_starts:
        end = start + window_size
        activity_label = extract_activity_category(trial_id)
        left_active = None
        right_active = None
        left_active_fraction = None
        right_active_fraction = None
        active_fraction = None

        if activity_labels is not None:
            label_window = activity_labels.iloc[start:end]
            for side, current_name in (("left", "left_active"), ("right", "right_active")):
                if side not in activity_labels.columns:
                    continue
                label, vote_details = majority_binary_flag(label_window[side])
                fraction = fraction_binary_flag(label_window[side])
                if label is None:
                    unlabeled_flag_windows[side] += 1
                if current_name == "left_active":
                    left_active = label
                    left_active_fraction = fraction
                else:
                    right_active = label
                    right_active_fraction = fraction
                invalid_flag_rows[side] += vote_details["missing_or_invalid"]
            if {"left", "right"}.issubset(activity_labels.columns):
                left_values = pd.to_numeric(label_window["left"], errors="coerce")
                right_values = pd.to_numeric(label_window["right"], errors="coerce")
                either_active = (left_values.eq(1) | right_values.eq(1)).fillna(False)
                active_fraction = fraction_binary_flag(either_active.astype("int8"))

        window = values[start:end]
        if not np.isfinite(window).all():
            discarded += 1
            continue
        windows.append(window)
        window_label_rows.append({"activity_label": activity_label,
                                  "left_active": left_active,
                                  "right_active": right_active,
                                  "left_active_fraction": left_active_fraction,
                                  "right_active_fraction": right_active_fraction,
                                  "active_fraction": active_fraction})
        start_time = (float(sensor["time"].iloc[start])
                      if "time" in sensor.columns else np.nan)
        end_time = (float(sensor["time"].iloc[end - 1])
                    if "time" in sensor.columns else np.nan)
        metadata.append({"window_id": f"{participant_id}_{trial_id}_{len(metadata):06d}",
                         "participant_id": participant_id,
                         "trial_id": trial_id,
                         "activity_label": activity_label,
                         "start_sample": start,
                         "end_sample": end,
                         "start_time": start_time,
                         "end_time": end_time,
                         "window_duration": window_size / recording_frequency,
                         "sampling_frequency": recording_frequency,
                         "window_index": len(metadata),
                         "sensor_channels": "|".join(channels)})

    array = np.stack(windows).astype(np.float64) if windows else np.empty((0, window_size, len(channels)))
    metadata_df = pd.DataFrame(metadata, columns=[
        "window_id", "participant_id", "trial_id", "activity_label",
        "start_sample", "end_sample", "start_time", "end_time",
        "window_duration", "sampling_frequency", "window_index",
        "sensor_channels",
    ])
    labels_df = pd.DataFrame(window_label_rows, columns=[
        "activity_label", "left_active", "right_active",
        "left_active_fraction", "right_active_fraction", "active_fraction",
    ])
    for column in ("left_active", "right_active"):
        labels_df[column] = pd.array(labels_df[column], dtype="Int8")
    window_count = calculate_window_count(n_samples, window_size, step_size, discard_incomplete)
    log = {"n_recordings": 1, "n_windows": len(windows), "n_discarded": discarded,
           "n_incomplete_samples": window_count["incomplete_samples"],
           "n_discarded_incomplete_windows": window_count["discarded_incomplete_windows"],
           "channel_order": channels, "window_size": window_size, "step_size": step_size,
           "overlap": overlap, "sampling_frequency": recording_frequency,
           "sampling_frequency_info": sampling_info,
           "lacks_complete_windows": n_samples < window_size,
           "missing_channels_in_recording": missing,
           "timestamp_alignment": alignment,
           "missing_or_invalid_flags": invalid_flag_rows,
           "unlabeled_flag_windows": unlabeled_flag_windows,
           "tie_policy": "valid ties are labeled 0; all-invalid windows remain unlabeled",
           "activity_flag_policy": "majority vote independently for left and right"}
    return array, labels_df, metadata_df, log


def window_recordings(recordings: Iterable[dict], sensor_columns: Iterable[str],
                      window_size: int = 400, overlap: float = 0.5,
                      step_size: Optional[int] = None, sampling_frequency: float = 200.0,
                      discard_incomplete: bool = True) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    arrays, label_frames, metadata_frames, logs = [], [], [], []
    channel_order = list(sensor_columns)
    if not channel_order:
        raise ValueError("At least one sensor channel is required")
    next_window_index = 0
    observed_frequencies = []
    for recording in recordings:
        arr, labels, metadata, log = window_recording(recording, channel_order, window_size,
                                                      overlap, step_size, sampling_frequency,
                                                      discard_incomplete)
        observed_frequencies.append(log["sampling_frequency"])
        if len(metadata):
            metadata = metadata.copy()
            metadata["window_index"] = range(next_window_index, next_window_index + len(metadata))
            next_window_index += len(metadata)
        arrays.append(arr); label_frames.append(labels); metadata_frames.append(metadata); logs.append(log)

    if observed_frequencies:
        frequency_spread = max(observed_frequencies) - min(observed_frequencies)
        if frequency_spread > 0.02 * sampling_frequency:
            raise ValueError(
                "Recordings have inconsistent sampling frequencies; resample them to a "
                "common rate before combining windows"
            )
    if arrays:
        array = np.concatenate([a for a in arrays if len(a)], axis=0) if any(len(a) for a in arrays) else np.empty((0, window_size, len(channel_order)))
    else:
        array = np.empty((0, window_size, len(channel_order)))
    labels = (pd.concat(label_frames, ignore_index=True) if label_frames else
              pd.DataFrame(columns=[
                  "activity_label", "left_active", "right_active",
                  "left_active_fraction", "right_active_fraction", "active_fraction",
              ]))
    metadata_columns = ["window_id", "participant_id", "trial_id", "activity_label",
                        "start_sample", "end_sample", "start_time", "end_time",
                        "window_duration", "sampling_frequency", "window_index",
                        "sensor_channels"]
    metadata = (pd.concat(metadata_frames, ignore_index=True) if metadata_frames
                else pd.DataFrame(columns=metadata_columns))
    log = {"n_recordings": len(logs), "n_windows": len(metadata),
           "n_discarded": sum(x["n_discarded"] for x in logs),
           "n_incomplete_samples": sum(x["n_incomplete_samples"] for x in logs),
           "n_discarded_incomplete_windows": sum(
               x["n_discarded_incomplete_windows"] for x in logs
           ),
           "channel_order": channel_order,
           "window_size": window_size,
           "step_size": step_size if step_size is not None else int(round(window_size * (1 - overlap))),
           "overlap": overlap, "sampling_frequency": sampling_frequency,
           "recording_logs": logs}
    return array, labels, metadata, log


def infer_sampling_frequency(sensor: pd.DataFrame) -> tuple[float, dict]:
    if "time" not in sensor.columns:
        return 200.0, {"verified": False, "available": False,
                        "reason": "No time column; using proposed default 200 Hz"}
    time = pd.to_numeric(sensor["time"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(time).all():
        raise ValueError("Sensor timestamps contain missing or nonnumeric values")
    diffs = np.diff(time)
    if len(diffs) == 0:
        raise ValueError("At least two sensor timestamps are required to infer sampling frequency")
    if not np.isfinite(diffs).all() or np.any(diffs <= 0):
        raise ValueError("Sensor timestamps must be finite and strictly increasing")
    median_dt = float(np.median(diffs))
    gaps = np.flatnonzero(diffs > 1.5 * median_dt)
    if len(gaps):
        index = int(gaps[0])
        raise ValueError(
            f"Sensor timestamps contain a sampling gap at row {index}: "
            f"interval={diffs[index]:.9g}s, median={median_dt:.9g}s"
        )
    frequency = 1.0 / median_dt
    tolerance = 0.02
    verified = abs(frequency - 200.0) <= tolerance * 200.0
    return float(frequency), {"verified": verified, "available": True,
                              "median_dt": median_dt,
                              "n_intervals": len(diffs),
                              "maximum_interval": float(np.max(diffs)),
                              "reason": "Time median interval is consistent with 200 Hz" if verified else
                              f"Measured frequency {frequency:.6g} Hz differs from 200 Hz"}


def validate_window_outputs(array: np.ndarray, labels: pd.DataFrame,
                            metadata: pd.DataFrame, sensor_columns: Iterable[str],
                            expected_recordings: Iterable[tuple[str, str]] | None = None) -> dict:
    channel_names = list(sensor_columns)
    issues = []
    if array.ndim != 3:
        issues.append("Sensor array is not 3-D")
    else:
        if array.shape[1] <= 0:
            issues.append("Array window size must be positive")
        if array.shape[2] != len(channel_names):
            issues.append("Array channel count does not match channel order")
        if not np.issubdtype(array.dtype, np.number):
            issues.append("Sensor array must have a numeric dtype")
        elif not np.isfinite(array).all():
            issues.append("Sensor array contains non-finite values")
    if len(labels) != len(metadata):
        issues.append("Labels and metadata row counts differ")
    missing_label_columns = {"activity_label", "left_active", "right_active"} - set(labels.columns)
    if missing_label_columns:
        issues.append("Labels missing required columns: " + ", ".join(sorted(missing_label_columns)))
    if array.ndim == 3 and array.shape[0] != len(metadata):
        issues.append("Array and metadata window counts differ")
    required = {"window_id", "participant_id", "trial_id", "activity_label",
                "start_sample", "end_sample", "window_duration",
                "sampling_frequency", "window_index", "sensor_channels"}
    missing = required - set(metadata.columns)
    if missing:
        issues.append("Metadata missing required columns: " + ", ".join(sorted(missing)))
    if not missing and len(metadata) and array.ndim == 3:
        if metadata["window_id"].isna().any() or metadata["window_id"].duplicated().any():
            issues.append("Metadata window_id values must be present and unique")
        window_indices = pd.to_numeric(metadata["window_index"], errors="coerce")
        if window_indices.isna().any() or window_indices.duplicated().any():
            issues.append("Metadata window_index values must be present and globally unique")
        if metadata[["participant_id", "trial_id"]].isna().any().any():
            issues.append("Metadata participant_id and trial_id must be present")
        start_samples = pd.to_numeric(metadata["start_sample"], errors="coerce")
        end_samples = pd.to_numeric(metadata["end_sample"], errors="coerce")
        if start_samples.isna().any() or end_samples.isna().any():
            issues.append("Metadata sample bounds must be present")
        elif (end_samples - start_samples != array.shape[1]).any():
            issues.append("Metadata sample bounds do not match the sensor window size")
        frequencies = pd.to_numeric(metadata["sampling_frequency"], errors="coerce")
        durations = pd.to_numeric(metadata["window_duration"], errors="coerce")
        if frequencies.isna().any() or not np.isfinite(frequencies).all() or (frequencies <= 0).any():
            issues.append("Metadata sampling_frequency values must be finite and positive")
        if durations.isna().any() or not np.isfinite(durations).all() or (durations <= 0).any():
            issues.append("Metadata window_duration values must be finite and positive")
        elif frequencies.notna().all() and not np.allclose(
                durations.to_numpy(), array.shape[1] / frequencies.to_numpy(),
                rtol=1e-6, atol=1e-9):
            issues.append("Metadata duration does not match window size and sampling frequency")
        expected_channels = "|".join(channel_names)
        if not metadata["sensor_channels"].eq(expected_channels).all():
            issues.append("Metadata channel order does not match sensor array channel order")
        if "activity_label" in labels and "activity_label" in metadata:
            if not labels["activity_label"].reset_index(drop=True).equals(
                    metadata["activity_label"].reset_index(drop=True)):
                issues.append("Label activity_label values do not match metadata")
    for column in ("left_active", "right_active"):
        if column in labels:
            values = pd.to_numeric(labels[column], errors="coerce")
            if values.isna().any() or not values.isin([0, 1]).all():
                issues.append(f"Labels {column} values must be present and binary")
    if expected_recordings is not None:
        expected = {(str(participant), str(trial)) for participant, trial in expected_recordings}
        actual = set(zip(metadata["participant_id"].astype(str),
                         metadata["trial_id"].astype(str))) if {
                             "participant_id", "trial_id"
                         }.issubset(metadata.columns) else set()
        missing_recordings = sorted(expected - actual)
        if missing_recordings:
            issues.append(
                f"Window output is missing {len(missing_recordings)} expected recordings: "
                f"{missing_recordings[:10]}"
            )
    return {"valid": not issues, "issues": issues, "shape": list(array.shape),
            "n_windows": len(metadata), "channel_order": channel_names}


def inspect_existing_outputs(output_dir: os.PathLike | str,
                             expected_channel_count: Optional[int] = None,
                             expected_window_size: Optional[int] = None,
                             expected_recordings: Iterable[tuple[str, str]] | None = None) -> dict:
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
        if expected_window_size is not None and array.ndim == 3 and array.shape[1] != expected_window_size:
            report["issues"].append("Existing array window size is incompatible with current pipeline")
        required = {"window_id", "participant_id", "trial_id", "activity_label",
                    "start_sample", "end_sample", "window_duration",
                    "sampling_frequency", "window_index", "sensor_channels"}
        missing = sorted(required - set(metadata.columns))
        if missing:
            report["issues"].append("Existing metadata lacks required compatibility fields: " + ", ".join(missing))
        if array.ndim == 3 and (
                array.shape[0] != len(labels) or array.shape[0] != len(metadata)):
            report["issues"].append("Existing array, labels, and metadata have inconsistent window counts")
        for column in ("left_active", "right_active"):
            if column in labels:
                values = pd.to_numeric(labels[column], errors="coerce")
                if values.isna().any() or not values.isin([0, 1]).all():
                    report["issues"].append(f"Existing labels {column} values are not all binary")
        if "window_id" in metadata and (
                metadata["window_id"].isna().any() or metadata["window_id"].duplicated().any()):
            report["issues"].append("Existing metadata window_id values are missing or duplicated")
        if "window_index" in metadata:
            indices = pd.to_numeric(metadata["window_index"], errors="coerce")
            if indices.isna().any() or indices.duplicated().any():
                report["issues"].append("Existing metadata window_index values are missing or duplicated")
        if expected_recordings is not None and {"participant_id", "trial_id"}.issubset(metadata.columns):
            expected = {(str(participant), str(trial)) for participant, trial in expected_recordings}
            actual = set(zip(metadata["participant_id"].astype(str),
                             metadata["trial_id"].astype(str)))
            missing_recordings = sorted(expected - actual)
            if missing_recordings:
                report["issues"].append(
                    f"Existing outputs omit {len(missing_recordings)} expected recordings: "
                    f"{missing_recordings[:10]}"
                )
        if not report["issues"] and array.ndim == 3:
            chunk_size = max(1, min(128, array.shape[0]))
            for start in range(0, array.shape[0], chunk_size):
                if not np.isfinite(array[start:start + chunk_size]).all():
                    report["issues"].append("Existing sensor array contains non-finite values")
                    break
        report["valid"] = not report["issues"]
    except (OSError, ValueError, pd.errors.ParserError) as exc:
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
    with tempfile.TemporaryDirectory(prefix=".windowed-stage-", dir=output_dir) as temp_dir:
        stage = Path(temp_dir)
        staged_paths = {name: stage / path.name for name, path in paths.items()}
        backups = {name: stage / f"previous-{path.name}" for name, path in paths.items()}
        np.save(staged_paths["sensors"], array)
        labels.to_csv(staged_paths["labels"], index=False)
        metadata.to_csv(staged_paths["metadata"], index=False)

        backed_up = []
        installed = []
        try:
            for name, path in paths.items():
                if path.exists():
                    os.replace(path, backups[name])
                    backed_up.append(name)
            for name, path in paths.items():
                os.replace(staged_paths[name], path)
                installed.append(name)
        except OSError:
            for name in installed:
                paths[name].unlink(missing_ok=True)
            for name in backed_up:
                os.replace(backups[name], paths[name])
            raise
    return {k: str(v) for k, v in paths.items()}
