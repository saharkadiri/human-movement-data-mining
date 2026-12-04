
"""Data loading utilities for the processed EPIC movement dataset."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd


SENSOR_SUFFIXES = ("_exo_processed.csv", "_exo.csv", "_processed.csv")


def get_data_dir(data_dir: Optional[os.PathLike | str] = None) -> Path:
    raw = str(data_dir) if data_dir is not None else os.environ.get("DATA_DIR")

    if not raw:
        raise ValueError(
            "DATA_DIR is not set. Set it to the mounted processed-dataset directory."
        )

    root = Path(raw).expanduser()

    if not root.exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {root}")

    return root


def processed_root(data_dir: Optional[os.PathLike | str] = None) -> Path:
    root = get_data_dir(data_dir)
    return root / "processed" if (root / "processed").is_dir() else root


def _is_sensor_file(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and name.endswith(SENSOR_SUFFIXES)


def discover_participants(
    data_dir: Optional[os.PathLike | str] = None,
) -> list[str]:
    sensor_root = processed_root(data_dir) / "sensors"

    if not sensor_root.is_dir():
        return []

    return sorted(
        folder.name
        for folder in sensor_root.iterdir()
        if folder.is_dir() and any(_is_sensor_file(p) for p in folder.iterdir())
    )


def _trial_id_from_filename(path: Path, participant_id: str) -> str:
    stem = path.stem
    prefix = f"{participant_id}_"

    if stem.startswith(prefix):
        stem = stem[len(prefix):]

    for suffix in ("_exo_processed", "_exo", "_processed"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break

    return stem


def _find_activity_file(
    root: Path,
    participant_id: str,
    trial_id: str,
) -> Optional[Path]:
    """
    Find the activity-label file using exact filename matching only.

    Partial filename matching is intentionally avoided because it could
    associate a sensor recording with another trial's activity labels.
    """
    directory = root / "activity_labels" / participant_id

    if not directory.is_dir():
        return None

    exact_candidates = [
        directory / f"{participant_id}_{trial_id}_activity_flag.csv",
        directory / f"{participant_id}_{trial_id}_activity_flag_processed.csv",
    ]

    for candidate in exact_candidates:
        if candidate.is_file():
            return candidate

    return None


def discover_trials(
    participant_id: str,
    data_dir: Optional[os.PathLike | str] = None,
) -> list[dict]:
    root = processed_root(data_dir)
    participant_dir = root / "sensors" / participant_id

    if not participant_dir.is_dir():
        raise FileNotFoundError(
            f"Participant directory not found: {participant_dir}"
        )

    manifest_path = root / "metadata" / "trial_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.is_file() else None

    recordings = []

    for sensor_path in sorted(
        p for p in participant_dir.iterdir() if _is_sensor_file(p)
    ):
        trial_id = _trial_id_from_filename(sensor_path, participant_id)

        activity_path = _find_activity_file(
            root,
            participant_id,
            trial_id,
        )

        metadata = {
            "participant_id": str(participant_id),
            "trial_id": trial_id,
            "sensor_path": str(sensor_path),
            "activity_path": str(activity_path) if activity_path else None,
        }

        if manifest is not None:
            normalized = {
                str(c).strip().lower().replace(" ", "_"): c
                for c in manifest.columns
            }

            pid_col = normalized.get("participant_id")
            tid_col = normalized.get("trial_id")

            if pid_col and tid_col:
                matches = manifest[
                    manifest[pid_col].astype(str).str.strip().eq(
                        str(participant_id)
                    )
                    & manifest[tid_col].astype(str).str.strip().eq(trial_id)
                ]

                if len(matches) > 1:
                    raise ValueError(
                        "Manifest has multiple rows for "
                        f"participant={participant_id}, trial={trial_id}"
                    )

                if len(matches) == 1:
                    for key, value in matches.iloc[0].to_dict().items():
                        metadata.setdefault(str(key), value)

        recordings.append(metadata)

    return recordings


def read_sensor_csv(
    path: os.PathLike | str,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")

    try:
        frame = pd.read_csv(path, nrows=nrows)

    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Empty or invalid CSV: {path}") from exc

    except Exception as exc:
        raise ValueError(f"Could not read CSV {path}: {exc}") from exc

    if frame.empty and len(frame.columns) == 0:
        raise ValueError(f"CSV has no columns: {path}")

    return frame


def load_recording(
    recording: dict,
    nrows: Optional[int] = None,
) -> dict:
    sensor = read_sensor_csv(recording["sensor_path"], nrows=nrows)

    activity = None
    activity_path = recording.get("activity_path")

    if activity_path:
        path = Path(activity_path)

        if path.is_file():
            activity = read_sensor_csv(path, nrows=nrows)
        else:
            raise FileNotFoundError(
                f"Activity-label file listed but not found: {path}"
            )

    return {
        **recording,
        "sensor": sensor,
        "activity": activity,
        "participant_id": str(recording["participant_id"]),
        "trial_id": str(recording["trial_id"]),
    }


def load_recordings(
    data_dir: Optional[os.PathLike | str] = None,
    participant_ids: Optional[Iterable[str]] = None,
    trial_ids: Optional[Iterable[str]] = None,
    nrows: Optional[int] = None,
) -> Iterator[dict]:

    participants = (
        list(participant_ids)
        if participant_ids is not None
        else discover_participants(data_dir)
    )

    selected_trials = set(trial_ids) if trial_ids is not None else None

    for participant in participants:
        for metadata in discover_trials(participant, data_dir):

            if (
                selected_trials is not None
                and metadata["trial_id"] not in selected_trials
            ):
                continue

            yield load_recording(metadata, nrows=nrows)
