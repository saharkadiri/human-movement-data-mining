"""Inventory the raw Phase 1-2 dataset and summarise the 26 activities.

This was the first step of the project: it supports the choice of the 7 activities.
Set ``DATA_DIR`` to the original dataset folder, the one that contains ``Phase 1 and 2/``
(not ``data/raw``, which only holds the 7 selected activities). The trials are read from
``Phase 1 and 2/Parsed/`` or, if it is not extracted, from ``Phase1And2_Parsed.zip``.

    python scripts/investigate_dataset.py

``folders_to_keep.csv`` is not produced by this script.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.io import get_data_dir

OUTPUT_DIR = PROJECT_ROOT / "results" / "data_inventory"
ZIP_NAME = "Phase1And2_Parsed.zip"

ACTIVITY_PREFIXES = sorted([
    "ball_toss", "curb_down", "curb_up", "cutting", "dynamic_walk",
    "incline_walk", "jump", "lift_weight", "lunges", "meander",
    "normal_walk", "obstacle_walk", "poses", "push", "side_shuffle",
    "sit_to_stand", "squats", "stairs", "start_stop", "step_ups",
    "tire_run", "tug_of_war", "turn_and_step", "twister",
    "walk_backward", "weighted_walk",
], key=len, reverse=True)

IMU_COLUMNS = [
    f"{segment}_imu_{side}_{measurement}_{axis}"
    for segment in ("thigh", "shank", "foot")
    for side in ("l", "r")
    for measurement in ("accel", "gyro")
    for axis in ("x", "y", "z")
]

CATEGORIES = {
    "ball_toss": ("Manipulative / upper-body", "Ball tossing involves a throwing task with whole-body coordination."),
    "curb_down": ("Dynamic stepping", "Stepping down from a curb is a discrete lowering task."),
    "curb_up": ("Dynamic stepping", "Stepping up onto a curb is a discrete elevation task."),
    "cutting": ("Directional / change-of-direction", "Cutting combines forward locomotion with a rapid direction change."),
    "dynamic_walk": ("Cyclic locomotion / gait", "Dynamic walking includes variant gait patterns such as kicks and toe/heel walking."),
    "incline_walk": ("Cyclic locomotion / gait", "Walking on incline or decline surfaces is repeated locomotion on a changed surface."),
    "jump": ("Dynamic / jumping", "Jump variants are short explosive whole-body movements."),
    "lift_weight": ("Functional / load handling", "Weight lifting combines reaching, lowering, and raising with a hand load."),
    "lunges": ("Functional / lower-body", "Lunges are repeated weight-transfer and lower-body stepping movements."),
    "meander": ("Cyclic locomotion / gait", "Meandering is continuous walking with a changing path."),
    "normal_walk": ("Cyclic locomotion / gait", "Normal walking is repeated periodic gait at specified speeds."),
    "obstacle_walk": ("Cyclic locomotion / gait", "Obstacle walking is continuous gait with object negotiation."),
    "poses": ("Static / pose", "Poses are stationary or low-movement configurations."),
    "push": ("Functional / force task", "Pushing involves a sustained or force-directed whole-body task."),
    "side_shuffle": ("Cyclic locomotion / lateral movement", "Side shuffling is repeated lateral gait."),
    "sit_to_stand": ("Functional / transition", "Sit-to-stand is a discrete seated-to-standing transition."),
    "squats": ("Functional / lower-body", "Squats are repeated lowering and rising movements."),
    "stairs": ("Dynamic stepping", "Stair trials repeatedly ascend or descend steps."),
    "start_stop": ("Transitional locomotion", "Start-stop combines gait initiation and termination."),
    "step_ups": ("Dynamic stepping", "Step-up trials are repeated discrete elevation movements."),
    "tire_run": ("Cyclic locomotion / gait", "Tire running is repeated running gait around or through obstacles."),
    "tug_of_war": ("Functional / force task", "Tug-of-war is a sustained pulling task involving whole-body force."),
    "turn_and_step": ("Directional / transition", "Turn-and-step combines rotation with a subsequent step."),
    "twister": ("Dynamic / balance", "Twister involves changed limb placements and balance transitions."),
    "walk_backward": ("Cyclic locomotion / gait", "Backward walking is repeated locomotion in the reverse direction."),
    "weighted_walk": ("Cyclic locomotion / loaded gait", "Weighted walking combines periodic gait with an external load."),
}


def base_activity(folder_name):
    for prefix in ACTIVITY_PREFIXES:
        if folder_name == prefix or folder_name.startswith(prefix + "_"):
            return prefix
    return folder_name.split("_")[0]


def find_source(data_dir):
    """Return the extracted Parsed folder, or the archive when it is not extracted."""
    for base in (data_dir / "Phase 1 and 2", data_dir):
        for source in (base / "Parsed", base / ZIP_NAME):
            if source.exists():
                return source
    raise FileNotFoundError(
        f"No 'Phase 1 and 2/Parsed' folder or {ZIP_NAME} in {data_dir}. "
        "Set DATA_DIR to the original dataset folder."
    )


def list_trials(source):
    """Return {participant: [trial folder names]}, in a fixed order."""
    trials = {}
    if source.is_dir():
        for participant_dir in source.iterdir():
            if participant_dir.is_dir():
                trials[participant_dir.name] = {d.name for d in participant_dir.iterdir() if d.is_dir()}
    else:
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                parts = name.split("/")  # Parsed/<participant>/<trial>/<file>
                if len(parts) >= 4:
                    trials.setdefault(parts[1], set()).add(parts[2])
    return {p: sorted(trials[p], key=str.upper) for p in sorted(trials)}


def read_trial_csv(source, archive, participant, trial, suffix, usecols=None):
    """Read one trial file. Return (exists, frame); frame is None if unreadable."""
    name = f"{participant}/{trial}/{participant}_{trial}_{suffix}.csv"
    try:
        if archive is None:
            return True, pd.read_csv(source / name, usecols=usecols)
        with archive.open(f"Parsed/{name}") as handle:
            return True, pd.read_csv(handle, usecols=usecols)
    except (FileNotFoundError, KeyError):
        return False, None
    except Exception as exc:
        print(f"Unreadable: {name}: {type(exc).__name__}: {exc}")
        return True, None


def segmentation_status(frame):
    if frame is None or len(frame) == 0:
        return "Unknown"
    numeric = frame.select_dtypes(include="number")
    if numeric.shape[1] == 0:
        return "Unknown"
    # The time column is included, as in the original inventory.
    active = (numeric.notna() & (numeric != 0)).to_numpy()
    return "Yes" if (active[1:] != active[:-1]).any() else "Partial"


def trial_quality(frame):
    if frame is None:
        return "Poor", "CSV unreadable"
    missing_imu_columns = [c for c in IMU_COLUMNS if c not in frame.columns]
    if missing_imu_columns:
        return "Poor", f"missing {len(missing_imu_columns)} of 36 real-IMU columns"
    available = frame[IMU_COLUMNS]
    missing = int(available.isna().sum().sum())
    total = available.size
    missing_ratio = missing / total if total else 1.0
    finite_ratio = float(available.to_numpy().size - pd.DataFrame(available).isin([float("inf"), float("-inf")]).to_numpy().sum()) / available.to_numpy().size
    if len(frame) < 10:
        return "Poor", f"only {len(frame)} rows"
    if missing_ratio > 0.10 or finite_ratio < 0.90:
        return "Poor", f"IMU missing/invalid ratio={missing_ratio:.3%}"
    if missing_ratio > 0.001:
        return "Flagged", f"IMU missing ratio={missing_ratio:.3%}"
    return "Good", "36 real-IMU columns present; no material missing or invalid values"


def is_needed(column):
    return column == "time" or column in IMU_COLUMNS


def inspect_participant(args):
    """Read every trial of one participant; return (trial records, matrix rows)."""
    source, participant, trials = args
    archive = None if source.is_dir() else zipfile.ZipFile(source)
    trial_records = []
    matrix_rows = []
    grouped = {}
    for trial in trials:
        grouped.setdefault(base_activity(trial), []).append(trial)
    for activity in sorted(grouped):
        durations = []
        qualities = []
        seg_statuses = []
        readable_trials = 0
        for trial in grouped[activity]:
            exists, frame = read_trial_csv(source, archive, participant, trial, "exo", is_needed)
            if not exists:
                qualities.append("Poor")
                seg_statuses.append("Unknown")
                continue
            quality, reason = trial_quality(frame)
            qualities.append(quality)
            duration = None
            if frame is not None:
                readable_trials += 1
                if "time" in frame.columns:
                    times = pd.to_numeric(frame["time"], errors="coerce").dropna()
                    if len(times) >= 2:
                        duration = float(times.iloc[-1] - times.iloc[0])
                        durations.append(duration)
            _, flags = read_trial_csv(source, archive, participant, trial, "activity_flag")
            seg_statuses.append(segmentation_status(flags))
            trial_records.append({
                "participant": participant,
                "activity": activity,
                "trial_folder": trial,
                "duration_seconds": duration,
                "quality": quality,
                "quality_reason": reason,
                "segmentation_status": seg_statuses[-1],
            })
        if qualities:
            if "Good" in qualities and all(q == "Good" for q in qualities):
                combo_quality = "Good"
            elif "Poor" in qualities:
                combo_quality = "Poor" if all(q == "Poor" for q in qualities) else "Flagged"
            else:
                combo_quality = "Flagged"
        else:
            combo_quality = "Not available"
        seg_set = set(seg_statuses)
        if seg_set == {"Yes"}:
            seg_combo = "Yes"
        elif not seg_set or seg_set == {"Unknown"}:
            seg_combo = "Unknown"
        elif "Yes" in seg_set:
            seg_combo = "Partial"
        else:
            seg_combo = "Partial" if "Partial" in seg_set else "Unknown"
        matrix_rows.append({
            "participant": participant,
            "activity": activity,
            "available_trials": readable_trials,
            "total_recording_duration_seconds": sum(durations),
            "segmentation_status": seg_combo,
            "data_quality": combo_quality,
        })
    if archive is not None:
        archive.close()
    return trial_records, matrix_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inventory the raw Phase 1-2 dataset")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    output_dir = args.output_dir

    data_dir = get_data_dir().resolve()
    source = find_source(data_dir)
    print("Reading:", source)
    output_dir.mkdir(parents=True, exist_ok=True)

    trials = list_trials(source)
    participants = list(trials)
    trial_records = []
    matrix_rows = []
    jobs = [(source, participant, trials[participant]) for participant in participants]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for records, rows in executor.map(inspect_participant, jobs):
            trial_records.extend(records)
            matrix_rows.extend(rows)
    for record in trial_records:
        if record["quality"] == "Poor" or record["duration_seconds"] is None:
            print("Not usable:", record["participant"], record["trial_folder"], "-", record["quality_reason"])

    # The matrix must include every participant/activity combination observed in at least one participant.
    activities = sorted(set(r["activity"] for r in matrix_rows))
    matrix_keys = {(r["participant"], r["activity"]) for r in matrix_rows}
    for participant in participants:
        for activity in activities:
            if (participant, activity) not in matrix_keys:
                matrix_rows.append({
                    "participant": participant,
                    "activity": activity,
                    "available_trials": 0,
                    "total_recording_duration_seconds": 0.0,
                    "segmentation_status": "No",
                    "data_quality": "Not available",
                })

    pd.DataFrame(matrix_rows).sort_values(["participant", "activity"]).to_csv(
        output_dir / "activity_availability.csv", index=False
    )

    # Activity summary from actual readable exo trials.
    summary_rows = []
    for activity in activities:
        records = [r for r in trial_records if r["activity"] == activity]
        usable = [r for r in records if r["quality"] in ("Good", "Flagged") and r["duration_seconds"] is not None]
        participant_coverage = len(set(r["participant"] for r in usable))
        durations = [r["duration_seconds"] for r in usable]
        qualities = [r["quality"] for r in usable]
        if qualities and "Good" in qualities and all(q == "Good" for q in qualities):
            quality = "Good"
        elif qualities and all(q == "Poor" for q in qualities):
            quality = "Poor"
        elif qualities:
            quality = "Flagged"
        else:
            quality = "Poor"
        seg_set = set(r["segmentation_status"] for r in records)
        if seg_set == {"Yes"}:
            seg_status = "Yes"
        elif not seg_set or seg_set == {"Unknown"}:
            seg_status = "Unknown"
        elif "Yes" in seg_set:
            seg_status = "Partial"
        else:
            seg_status = "Partial" if "Partial" in seg_set else "Unknown"
        summary_rows.append({
            "activity": activity,
            "movement_category": CATEGORIES.get(activity, ("Unclassified", "No category could be assigned from the available activity name."))[0],
            "participant_coverage": participant_coverage,
            "total_trials": len(records),
            "usable_trials": len(usable),
            "average_duration_seconds": sum(durations) / len(durations) if durations else None,
            "minimum_duration_seconds": min(durations) if durations else None,
            "maximum_duration_seconds": max(durations) if durations else None,
            "segmentation_status": seg_status,
            "data_quality": quality,
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["participant_coverage", "usable_trials", "average_duration_seconds"],
        ascending=[False, False, False]
    )
    summary.to_csv(output_dir / "activity_summary.csv", index=False)

    classification_rows = []
    for activity in activities:
        category, rationale = CATEGORIES.get(activity, ("Unclassified", "No dataset-supported category rationale could be assigned."))
        classification_rows.append({
            "activity": activity,
            "movement_category": category,
            "classification_rationale": rationale,
        })
    pd.DataFrame(classification_rows).sort_values("activity").to_csv(
        output_dir / "activity_classification.csv", index=False
    )

    # Rank by coverage, usable trial count, duration, and quality.
    quality_score = {"Good": 3, "Flagged": 2, "Poor": 1}
    ranked = summary.copy()
    ranked["quality_score"] = ranked["data_quality"].map(quality_score).fillna(0)
    ranked["selection_score"] = (
        ranked["participant_coverage"].fillna(0) * 100
        + ranked["usable_trials"].fillna(0)
        + ranked["average_duration_seconds"].fillna(0).clip(upper=300) / 300
        + ranked["quality_score"]
    )
    selected_names = [
        "stairs",
        "lift_weight",
        "jump",
        "normal_walk",
        "ball_toss",
        "squats",
        "cutting",
    ]
    top7 = ranked.set_index("activity").loc[selected_names].reset_index()

    top_rows = []
    for _, row in top7.iterrows():
        top_rows.append({
            "activity": row["activity"],
            "movement_category": row["movement_category"],
            "participant_coverage": int(row["participant_coverage"]),
            "usable_trials": int(row["usable_trials"]),
            "average_duration_seconds": row["average_duration_seconds"],
            "segmentation_status": row["segmentation_status"],
            "selection_justification": (
                f"Selected from measured data: {int(row['participant_coverage'])} participants, "
                f"{int(row['usable_trials'])} usable exo.csv trials, "
                f"{row['average_duration_seconds']:.3f} s average duration, "
                f"segmentation={row['segmentation_status']}, quality={row['data_quality']}."
            ),
        })
    pd.DataFrame(top_rows).to_csv(output_dir / "top_7_activities.csv", index=False)

    # ZIP inventory facts.
    zip_inventory = []
    for zip_path in sorted(data_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
                zip_inventory.append({
                    "zip_file": str(zip_path.relative_to(data_dir.parent)),
                    "entry_count": len(names),
                    "sample_entries": "; ".join(names[:5]),
                })
        except zipfile.BadZipFile:
            zip_inventory.append({
                "zip_file": str(zip_path.relative_to(data_dir.parent)),
                "entry_count": "Unreadable",
                "sample_entries": "BadZipFile",
            })
    pd.DataFrame(zip_inventory).to_csv(output_dir / "archive_inventory.csv", index=False)

    print(f"Participants: {len(participants)}")
    print(f"Activities: {len(activities)}")
    print(f"Trial records: {len(trial_records)}")
    print(top7[["activity", "participant_coverage", "usable_trials", "average_duration_seconds", "segmentation_status", "data_quality"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
