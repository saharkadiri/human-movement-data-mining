"""Rebuild features_v2 using raw activity-flag fractions."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.io import discover_participants, discover_trials, load_recording
from src.preprocessing import preprocess_imu, select_real_imu_channels
from src.windowing import window_recording


FLAG_COLUMNS = ("left_active", "right_active")
FRACTION_COLUMNS = (
    "left_active_fraction",
    "right_active_fraction",
    "active_fraction",
)
EXPECTED_FEATURE_WINDOW_COUNT = 14_504
DEFAULT_INPUT = Path("data") / "features" / "features_v1.csv"
DEFAULT_OUTPUT = Path("data") / "features" / "features_v2.csv"
DEFAULT_RAW_DATA_DIR = Path("data") / "raw"
DEFAULT_REPORT_DIR = Path("results") / "data_quality"


def _validate_threshold(value: float) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Minimum active fraction must be a number in (0, 1]") from exc
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Minimum active fraction must be in (0, 1]")
    return threshold


def rebuild_activity_fractions(
    data_dir: str | Path = DEFAULT_RAW_DATA_DIR,
) -> pd.DataFrame:
    """Rebuild per-window fractions from project-loaded sensor and flag recordings."""
    data_root = Path(data_dir).expanduser()
    participants = discover_participants(data_root)
    if not participants:
        raise ValueError(f"No participants found in raw data directory: {data_root}")

    channel_order: list[str] | None = None
    fraction_frames = []
    for participant in participants:
        recordings = discover_trials(participant, data_root)
        for recording_info in recordings:
            recording = load_recording(recording_info)
            if recording.get("activity") is None:
                raise ValueError(
                    f"Activity flags are missing for "
                    f"{participant}/{recording['trial_id']}"
                )

            channels = select_real_imu_channels(recording["sensor"].columns)
            if not channels:
                raise ValueError(
                    f"No real IMU channels found for "
                    f"{participant}/{recording['trial_id']}"
                )
            if channel_order is None:
                channel_order = channels
            elif channels != channel_order:
                raise ValueError(
                    f"IMU channel order differs for "
                    f"{participant}/{recording['trial_id']}"
                )

            clean_sensor, preprocessing_log = preprocess_imu(
                recording["sensor"],
                channels,
            )
            excluded = preprocessing_log["excluded_channels"]
            if excluded:
                raise ValueError(
                    f"IMU channels are unusable for "
                    f"{participant}/{recording['trial_id']}: {excluded}"
                )
            recording["sensor"] = clean_sensor

            _, labels, metadata, _ = window_recording(recording, channel_order)
            if metadata.empty:
                continue
            if labels[list(FRACTION_COLUMNS)].isna().any().any():
                raise ValueError(
                    f"Activity fractions could not be calculated for "
                    f"{participant}/{recording['trial_id']}"
                )
            frame = metadata[["window_id"]].reset_index(drop=True).join(
                labels[list(FRACTION_COLUMNS)].reset_index(drop=True)
            )
            fraction_frames.append(frame)

    if not fraction_frames:
        raise ValueError("No complete windows were rebuilt from raw data")
    fractions = pd.concat(fraction_frames, ignore_index=True)
    if fractions["window_id"].duplicated().any():
        duplicates = fractions.loc[
            fractions["window_id"].duplicated(keep=False), "window_id"
        ].head(5).tolist()
        raise ValueError(f"Raw window rebuild produced duplicate window IDs: {duplicates}")
    return fractions


def merge_activity_fractions(
    features: pd.DataFrame,
    fractions: pd.DataFrame,
    expected_window_count: int | None = None,
) -> pd.DataFrame:
    """Join rebuilt fractions to feature rows with strict one-to-one ID matching."""
    if "window_id" not in features or "window_id" not in fractions:
        raise ValueError("Both feature and fraction data require a window_id column")
    missing_columns = [column for column in FRACTION_COLUMNS if column not in fractions]
    if missing_columns:
        raise ValueError(f"Rebuilt fractions are missing columns: {missing_columns}")
    if any(column in features.columns for column in FRACTION_COLUMNS):
        raise ValueError("Input features already contain activity-fraction columns")
    if features["window_id"].isna().any() or fractions["window_id"].isna().any():
        raise ValueError("window_id values must not be missing")
    if features["window_id"].duplicated().any():
        raise ValueError("Feature data contains duplicate window_id values")
    if fractions["window_id"].duplicated().any():
        raise ValueError("Rebuilt fractions contain duplicate window_id values")
    if expected_window_count is not None and len(features) != expected_window_count:
        raise ValueError(
            f"Expected {expected_window_count} feature windows, found {len(features)}"
        )

    feature_ids = set(features["window_id"])
    fraction_ids = set(fractions["window_id"])
    missing = feature_ids - fraction_ids
    extra = fraction_ids - feature_ids
    if missing or extra:
        raise ValueError(
            "Feature/raw window IDs do not match exactly: "
            f"{len(missing)} missing and {len(extra)} extra"
        )

    fraction_values = fractions.loc[:, ["window_id", *FRACTION_COLUMNS]].copy()
    for column in FRACTION_COLUMNS:
        values = pd.to_numeric(fraction_values[column], errors="coerce")
        if values.isna().any() or not values.between(0, 1).all():
            raise ValueError(f"Rebuilt {column} values must be finite and in [0, 1]")
        fraction_values[column] = values

    merged = features.merge(
        fraction_values,
        on="window_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if len(merged) != len(features) or merged["window_id"].tolist() != features[
        "window_id"
    ].tolist():
        raise ValueError("Fraction merge changed feature row count or window order")
    if merged[list(FRACTION_COLUMNS)].isna().any().any():
        raise ValueError("Fraction merge left one or more feature windows unmatched")
    return merged


def sanity_check_majority_flags(data: pd.DataFrame) -> dict[str, float]:
    """Print and enforce side-wise majority-vote parity with raw fractions."""
    match_rates = {}
    for side in ("left", "right"):
        fraction_column = f"{side}_active_fraction"
        flag_column = f"{side}_active"
        fractions = pd.to_numeric(data[fraction_column], errors="coerce")
        flags = pd.to_numeric(data[flag_column], errors="coerce")
        if fractions.isna().any() or flags.isna().any():
            raise ValueError(f"Cannot sanity-check missing {side} flags or fractions")
        matches = fractions.gt(0.5).eq(flags.eq(1))
        rate = float(matches.mean() * 100.0)
        match_rates[side] = rate
        print(
            f"{side}_active_fraction > 0.5 vs {flag_column}: "
            f"{rate:.6f}% ({int(matches.sum())}/{len(matches)})"
        )
        if rate != 100.0:
            raise ValueError(
                f"{side} active-fraction majority check failed: {rate:.6f}% matched"
            )
    return match_rates


def active_mask(
    data: pd.DataFrame,
    min_active_fraction: float = 0.25,
    rule: str | None = None,
) -> pd.Series:
    """Return a mask using the fraction threshold or legacy any-side majority rule."""
    threshold = _validate_threshold(min_active_fraction)
    if rule not in (None, "majority"):
        raise ValueError(f"Unknown active filter rule: {rule!r}")

    if rule == "majority":
        missing = [column for column in FLAG_COLUMNS if column not in data]
        if missing:
            raise ValueError(f"Missing active flag columns: {missing}")
        coerced = {
            column: pd.to_numeric(data[column], errors="coerce")
            for column in FLAG_COLUMNS
        }
        bad_counts = {
            column: int((~values.isin([0, 1])).sum())
            for column, values in coerced.items()
        }
        if any(bad_counts.values()):
            bad_text = ", ".join(
                f"{column}={count}" for column, count in bad_counts.items()
            )
            raise ValueError(
                f"Active flags must contain only 0 or 1; bad values per column: {bad_text}"
            )
        return coerced["left_active"].eq(1) | coerced["right_active"].eq(1)

    if "active_fraction" not in data:
        raise ValueError("Missing active_fraction column")
    fractions = pd.to_numeric(data["active_fraction"], errors="coerce")
    if fractions.isna().any() or not fractions.between(0, 1).all():
        raise ValueError("active_fraction values must be finite and in [0, 1]")
    return fractions.ge(threshold)


def filter_report(data: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Count windows before and after the filter for each participant/activity pair."""
    if len(mask) != len(data):
        raise ValueError("Mask length must match the data length")
    if not pd.api.types.is_bool_dtype(mask.dtype):
        raise ValueError("Mask must contain boolean values")

    working = data.loc[:, ["participant_id", "activity_label"]].copy()
    if working.isna().any().any():
        raise ValueError("Participant and activity labels must not be missing")
    working["_kept"] = mask.to_numpy(dtype=bool)
    grouped = working.groupby(
        ["participant_id", "activity_label"],
        sort=True,
        dropna=False,
    )["_kept"]
    rows = []
    for (participant, activity), kept in grouped:
        before = int(len(kept))
        after = int(kept.sum())
        rows.append({
            "participant_id": participant,
            "activity_label": activity,
            "windows_before": before,
            "windows_after": after,
            "windows_removed": before - after,
            "percent_kept": round(after * 100.0 / before, 6),
        })
    return pd.DataFrame(rows, columns=[
        "participant_id",
        "activity_label",
        "windows_before",
        "windows_after",
        "windows_removed",
        "percent_kept",
    ])


def participant_summary(report: pd.DataFrame) -> pd.DataFrame:
    """Aggregate filtering counts by participant."""
    rows = []
    for participant, group in report.groupby("participant_id", sort=True):
        before = int(group["windows_before"].sum())
        after = int(group["windows_after"].sum())
        rows.append({
            "participant_id": participant,
            "windows_before": before,
            "windows_after": after,
            "windows_removed": before - after,
            "percent_kept": round(after * 100.0 / before, 6) if before else 0.0,
        })
    return pd.DataFrame(rows, columns=[
        "participant_id",
        "windows_before",
        "windows_after",
        "windows_removed",
        "percent_kept",
    ])


def activity_summary(report: pd.DataFrame) -> pd.DataFrame:
    """Aggregate participant/window counts by activity label."""
    rows = []
    for activity, group in report.groupby("activity_label", sort=True):
        before = int(group["windows_before"].sum())
        after = int(group["windows_after"].sum())
        rows.append({
            "activity_label": activity,
            "windows_before": before,
            "windows_after": after,
            "participants_before": int(group["participant_id"].nunique()),
            "participants_after": int(
                group.loc[group["windows_after"] > 0, "participant_id"].nunique()
            ),
            "percent_kept": round(after * 100.0 / before, 6) if before else 0.0,
        })
    return pd.DataFrame(rows, columns=[
        "activity_label",
        "windows_before",
        "windows_after",
        "participants_before",
        "participants_after",
        "percent_kept",
    ])


def filter_active_windows(
    data: pd.DataFrame,
    min_active_fraction: float = 0.25,
    rule: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter windows and ensure every participant retains at least one."""
    if "participant_id" not in data:
        raise ValueError("Missing participant_id column")
    mask = active_mask(data, min_active_fraction, rule)
    counts = (
        pd.DataFrame({
            "participant_id": data["participant_id"],
            "_kept": mask.to_numpy(dtype=bool),
        })
        .groupby("participant_id", sort=True)["_kept"]
        .sum()
    )
    lost = counts[counts == 0].index.tolist()
    if lost:
        raise ValueError(
            "Active filtering would remove all windows for participant(s): "
            + ", ".join(map(str, lost))
        )

    filtered = data.loc[mask.to_numpy(dtype=bool)].reset_index(drop=True)
    report = filter_report(data, mask)
    return filtered, report


def sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build features_v2 from raw activity-flag fractions."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--min-active-fraction", type=float, default=0.25)
    parser.add_argument("--rule", choices=("majority",), default=None)
    args = parser.parse_args(argv)
    try:
        threshold = _validate_threshold(args.min_active_fraction)
    except ValueError as exc:
        parser.error(str(exc))

    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if input_path == output_path:
        raise SystemExit("Input and output paths must be different")

    features = pd.read_csv(input_path)
    if len(features) != EXPECTED_FEATURE_WINDOW_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_WINDOW_COUNT} features_v1 windows, "
            f"found {len(features)}"
        )
    fractions = rebuild_activity_fractions(args.raw_data_dir)
    merged = merge_activity_fractions(
        features,
        fractions,
        expected_window_count=EXPECTED_FEATURE_WINDOW_COUNT,
    )
    sanity_check_majority_flags(merged)
    filtered, pair_report = filter_active_windows(
        merged,
        min_active_fraction=threshold,
        rule=args.rule,
    )
    participant_report = participant_summary(pair_report)
    summary = activity_summary(pair_report)

    output_columns = [*features.columns, *FRACTION_COLUMNS]
    if filtered.columns.tolist() != output_columns:
        raise RuntimeError("Filtered output columns do not match the required schema")
    if not filtered.loc[:, features.columns].equals(
        merged.loc[active_mask(merged, threshold, args.rule), features.columns]
        .reset_index(drop=True)
    ):
        raise RuntimeError("Filtering changed one or more feature values")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = args.report_dir.expanduser()
    report_dir.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_path, index=False)
    participant_report.to_csv(
        report_dir / "active_filter_by_participant.csv",
        index=False,
    )
    summary.to_csv(report_dir / "active_filter_by_activity.csv", index=False)
    pair_report.to_csv(
        report_dir / "active_filter_by_participant_activity.csv",
        index=False,
    )

    before = len(features)
    after = len(filtered)
    percent = after * 100.0 / before
    if args.rule == "majority":
        print("rule: majority (left_active == 1 OR right_active == 1)")
    else:
        print(f"rule: active_fraction >= {threshold:g}")
    print(f"windows: {before} -> {after} ({percent:.6f}% kept)")
    print("per-activity summary:")
    print(summary.to_string(index=False))
    empty_pairs = pair_report.loc[pair_report["windows_after"] == 0]
    if not empty_pairs.empty:
        pairs = ", ".join(
            f"{row.participant_id}/{row.activity_label}"
            for row in empty_pairs.itertuples(index=False)
        )
        print(f"WARNING: participant/activity pairs left with 0 windows: {pairs}")
    print(f"output: {output_path}")
    print(f"SHA-256: {sha256(output_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
