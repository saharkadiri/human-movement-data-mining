"""Data loading utilities for the processed EPIC movement dataset."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd


def get_data_dir(data_dir: Optional[os.PathLike | str] = None) -> Path:
    """Resolve DATA_DIR; never hardcode a machine-specific mounted path."""
    raw = str(data_dir) if data_dir is not None else os.environ.get("DATA_DIR")
    if not raw:
        raise ValueError("DATA_DIR is not set. Set it to the mounted processed-dataset directory.")
    root = Path(raw).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {root}")
    return root


def processed_root(data_dir: Optional[os.PathLike | str] = None) -> Path:
    root = get_data_dir(data_dir)
    if (root / "processed").is_dir():
        return root / "processed"
    return root


def discover_participants(data_dir: Optional[os.PathLike | str] = None) -> list[str]:
    root = processed_root(data_dir)
    sensor_root = root / "sensors"
    if not sensor_root.is_dir():
        return []
    participants = sorted(p.name for p in sensor_root.iterdir()
                          if p.is_dir() and list(p.glob("*.csv")))
    return participants


def discover_trials(participant_id: str,
                    data_dir: Optional[os.PathLike | str] = None) -> list[dict]:
    root = processed_root(data_dir)
    participant_dir = root / "sensors" / participant_id
    if not participant_dir.is_dir():
        raise FileNotFoundError(f"Participant directory not found: {participant_dir}")

    manifest = root / "metadata" / "trial_manifest.csv"
    manifest_rows = None
    if manifest.is_file():
        try:
            manifest_rows = pd.read_csv(manifest)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not read trial manifest {manifest}: {exc}") from exc

    recordings = []
    for path in sorted(participant_dir.glob("*.csv")):
        stem = path.stem
        trial_id = stem
        for prefix in (f"{participant_id}_",):
            if trial_id.startswith(prefix):
                trial_id = trial_id[len(prefix):]
        for suffix in ("_exo_processed", "_exo", "_processed"):
            if trial_id.endswith(suffix):
                trial_id = trial_id[:-len(suffix)]
                break

        activity_path = root / "activity_labels" / participant_id / f"{participant_id}_{trial_id}_activity_flag_processed.csv"
        if not activity_path.is_file():
            candidates = list((root / "activity_labels" / participant_id).glob(f"*{trial_id}*activity*.csv")) if (root / "activity_labels" / participant_id).is_dir() else []
            if len(candidates) > 1:
                raise ValueError(
                    f"Ambiguous activity-label files for {participant_id}/{trial_id}: "
                    f"{[str(path) for path in candidates]}"
                )
            activity_path = candidates[0] if candidates else None

        metadata = {"participant_id": participant_id, "trial_id": trial_id,
                    "sensor_path": str(path), "activity_path": str(activity_path) if activity_path else None}
        if manifest_rows is not None:
            cols = {c.lower(): c for c in manifest_rows.columns}
            pid_col = cols.get("participant id") or cols.get("participant_id")
            tid_col = cols.get("trial id") or cols.get("trial_id")
            if pid_col and tid_col:
                matches = manifest_rows[
                    (manifest_rows[pid_col].astype(str) == str(participant_id)) &
                    (manifest_rows[tid_col].astype(str) == trial_id)
                ]
                if len(matches):
                    metadata.update(matches.iloc[0].to_dict())
        recordings.append(metadata)
    return recordings


def read_sensor_csv(path: os.PathLike | str, nrows: Optional[int] = None) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sensor CSV not found: {path}")
    try:
        return pd.read_csv(path, nrows=nrows)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Empty or invalid CSV: {path}") from exc
    except Exception as exc:
        raise ValueError(f"Could not read CSV {path}: {exc}") from exc


def load_recording(recording: dict, nrows: Optional[int] = None) -> dict:
    sensor_path = Path(recording["sensor_path"])
    sensor = read_sensor_csv(sensor_path, nrows=nrows)
    activity = None
    if recording.get("activity_path"):
        activity_path = Path(recording["activity_path"])
        if activity_path.is_file():
            activity = read_sensor_csv(activity_path, nrows=nrows)
        else:
            raise FileNotFoundError(f"Activity-label file not found: {activity_path}")
    return {**recording, "sensor": sensor, "activity": activity,
            "participant_id": recording["participant_id"],
            "trial_id": recording["trial_id"]}


def load_recordings(data_dir: Optional[os.PathLike | str] = None,
                    participant_ids: Optional[Iterable[str]] = None,
                    trial_ids: Optional[Iterable[str]] = None,
                    nrows: Optional[int] = None) -> Iterator[dict]:
    participants = list(participant_ids) if participant_ids is not None else discover_participants(data_dir)
    trials = set(trial_ids) if trial_ids is not None else None
    for participant in participants:
        for recording in discover_trials(participant, data_dir):
            if trials is not None and recording["trial_id"] not in trials:
                continue
            yield load_recording(recording, nrows=nrows)


# Backward-friendly aliases
discover_sensor_files = discover_trials
