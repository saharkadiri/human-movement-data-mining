"""Filter feature windows whose left and right activity flags are inactive."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Sequence

import pandas as _pd
import pandas as pd


FLAG_COLUMNS = ("left_active", "right_active")
KEEP_RULES = ("either", "both")
DEFAULT_INPUT = Path("data") / "features" / ("features_v" "1.csv")
DEFAULT_OUTPUT = Path("data") / "features" / "features_v2.csv"
DEFAULT_REPORT_DIR = Path("results") / "tables"


def active_mask(data: pd.DataFrame, rule: str = "either") -> pd.Series:
    """Return a boolean window mask for either or both active flags."""
    if rule not in KEEP_RULES:
        raise ValueError(f"Unknown active filter rule: {rule!r}")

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

    left = coerced["left_active"].eq(1)
    right = coerced["right_active"].eq(1)
    return (left | right) if rule == "either" else (left & right)


def filter_report(data: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Count windows before and after the filter for each participant/activity pair."""
    if len(mask) != len(data):
        raise ValueError("Mask length must match the data length")
    if not pd.api.types.is_bool_dtype(mask.dtype):
        raise ValueError("Mask must contain boolean values")

    working = data.loc[:, ["participant_id", "activity_label"]].copy()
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
            "percent_kept": round(after * 100.0 / before, 6) if before else 0.0,
        })
    return pd.DataFrame(rows, columns=[
        "participant_id",
        "activity_label",
        "windows_before",
        "windows_after",
        "windows_removed",
        "percent_kept",
    ])


def activity_summary(report: pd.DataFrame) -> pd.DataFrame:
    """Aggregate participant/window counts by activity label."""
    rows = []
    for activity, group in report.groupby("activity_label", sort=True, dropna=False):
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
    rule: str = "either",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter inactive windows and preserve every participant if possible."""
    mask = active_mask(data, rule)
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
        description="Remove feature windows without active movement."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--rule", choices=KEEP_RULES, default="either")
    args = parser.parse_args(argv)

    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if input_path == output_path:
        raise SystemExit("Input and output paths must be different")

    data = pd.read_csv(input_path)
    filtered, report = filter_active_windows(data, rule=args.rule)
    summary = activity_summary(report)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = args.report_dir.expanduser()
    report_dir.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_path, index=False)
    report.to_csv(report_dir / "active_filter_by_participant.csv", index=False)
    summary.to_csv(report_dir / "active_filter_by_activity.csv", index=False)

    before = len(data)
    after = len(filtered)
    percent = after * 100.0 / before if before else 0.0
    print(f"rule: {args.rule}")
    print(f"windows: {before} -> {after} ({percent:.6f}% kept)")
    print("per-activity summary:")
    print(summary.to_string(index=False))
    empty_pairs = report.loc[report["windows_after"] == 0]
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
