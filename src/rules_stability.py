"""P5-10: Reproducible ARM rule stability deliverable.

Reads ``results/association_rules/arm_top_rules.csv`` and
``results/association_rules/arm_rules_by_fold.csv`` and writes
``results/association_rules/rules_stability.csv``.

Selection preserves the existing rule ordering in ``arm_top_rules.csv``
(first stable rule per activity, ranked by training lift; never by held-out
metrics). If an activity has no stable rule, it is skipped and reported in
both the returned metadata and stdout.

For each selected rule, spread statistics (mean, SD, min, max) of
``heldout_precision``, ``heldout_lift``, and ``heldout_class_coverage`` are
computed strictly from rows in ``arm_rules_by_fold.csv`` with
``valid_heldout == True``. Overall fold means are asserted to match
``arm_top_rules.csv`` within ``1e-9``.

Usage (from the repository root)::

    python -m src.rules_stability
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOP_RULES_PATH = PROJECT_ROOT / "results" / "association_rules" / "arm_top_rules.csv"
DEFAULT_BY_FOLD_PATH = PROJECT_ROOT / "results" / "association_rules" / "arm_rules_by_fold.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "association_rules" / "rules_stability.csv"

EXPECTED_TOTAL_FOLDS = 15
STABLE_FOLD_THRESHOLD = 10
HIGHLY_RECURRENT_THRESHOLD = 14
MEAN_TOLERANCE = 1e-9

ACTIVITIES: tuple[str, ...] = (
    "stairs",
    "squats",
    "ball_toss",
    "cutting",
    "jump",
    "normal_walk",
    "lift_weight",
)

TOP_RULES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "rule",
    "antecedent",
    "consequent",
    "folds_present",
    "recurrence_percent",
    "stable",
    "mean_training_support",
    "mean_training_confidence",
    "mean_training_lift",
    "mean_training_class_coverage",
    "mean_heldout_support",
    "mean_heldout_confidence",
    "mean_heldout_lift",
    "mean_heldout_class_coverage",
    "mean_heldout_precision",
)
BY_FOLD_REQUIRED_COLUMNS: tuple[str, ...] = (
    "fold",
    "held_out_participant",
    "rule",
    "antecedent",
    "consequent",
    "training_support",
    "training_confidence",
    "training_lift",
    "training_class_coverage",
    "heldout_support",
    "heldout_confidence",
    "heldout_lift",
    "heldout_class_coverage",
    "heldout_precision",
    "valid_heldout",
)

TRAINING_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("mean_training_support", "training_support"),
    ("mean_training_confidence", "training_confidence"),
    ("mean_training_lift", "training_lift"),
    ("mean_training_class_coverage", "training_class_coverage"),
)
HELDOUT_MEAN_PAIRS: tuple[tuple[str, str], ...] = (
    ("mean_heldout_support", "heldout_support"),
    ("mean_heldout_confidence", "heldout_confidence"),
    ("mean_heldout_lift", "heldout_lift"),
    ("mean_heldout_class_coverage", "heldout_class_coverage"),
    ("mean_heldout_precision", "heldout_precision"),
)
HELDOUT_SPREAD_METRICS: tuple[str, ...] = (
    "heldout_precision",
    "heldout_lift",
    "heldout_class_coverage",
)

OUTPUT_COLUMNS: list[str] = [
    "activity",
    "rule",
    "antecedent",
    "consequent",
    "folds_present",
    "n_valid_heldout_folds",
    "recurrence_percent",
    "stable",
    "stability_status",
    "mean_training_support",
    "mean_training_confidence",
    "mean_training_lift",
    "mean_training_class_coverage",
    "mean_heldout_support",
    "mean_heldout_confidence",
    "mean_heldout_lift",
    "mean_heldout_class_coverage",
    "mean_heldout_precision",
    "valid_heldout_precision_mean",
    "valid_heldout_precision_std",
    "valid_heldout_precision_min",
    "valid_heldout_precision_max",
    "valid_heldout_lift_mean",
    "valid_heldout_lift_std",
    "valid_heldout_lift_min",
    "valid_heldout_lift_max",
    "valid_heldout_class_coverage_mean",
    "valid_heldout_class_coverage_std",
    "valid_heldout_class_coverage_min",
    "valid_heldout_class_coverage_max",
]


def _check_required_columns(df: pd.DataFrame, required: Sequence[str], label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def describe_stability_status(folds_present: int) -> str:
    """Classify fold recurrence using the D16 stability cut-offs.

    - ``folds_present >= 14``: ``"highly recurrent"``
    - ``10 <= folds_present <= 13``: ``"recurrent"``
    - ``folds_present < 10``: ``"not recurrent"``
    """
    if folds_present >= HIGHLY_RECURRENT_THRESHOLD:
        return "highly recurrent"
    if folds_present >= STABLE_FOLD_THRESHOLD:
        return "recurrent"
    return "not recurrent"


def _is_stable_flag(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() == "true"


def load_arm_inputs(
    top_rules_path: Path = DEFAULT_TOP_RULES_PATH,
    by_fold_path: Path = DEFAULT_BY_FOLD_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the two required ARM input CSV files."""
    paths = [
        (Path(top_rules_path), TOP_RULES_REQUIRED_COLUMNS, "arm_top_rules.csv"),
        (Path(by_fold_path), BY_FOLD_REQUIRED_COLUMNS, "arm_rules_by_fold.csv"),
    ]
    tables: list[pd.DataFrame] = []
    for path, required, label in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"Required input file is empty: {path}")
        _check_required_columns(df, required, label)
        tables.append(df)
    return tables[0], tables[1]


def select_and_summarize_rules(
    top_rules_df: pd.DataFrame,
    by_fold_df: pd.DataFrame,
    activities: Sequence[str] = ACTIVITIES,
    total_folds: int = EXPECTED_TOTAL_FOLDS,
    tolerance: float = MEAN_TOLERANCE,
) -> tuple[pd.DataFrame, list[str], list[dict[str, object]]]:
    """Select the first stable rule per activity and compute held-out spreads.

    Preserves the row order of ``top_rules_df`` (ranked by training lift) and
    never ranks or reorders by held-out metrics. Activities with no stable rule
    are skipped and returned in ``skipped_activities``.
    """
    _check_required_columns(top_rules_df, TOP_RULES_REQUIRED_COLUMNS, "arm_top_rules.csv")
    _check_required_columns(by_fold_df, BY_FOLD_REQUIRED_COLUMNS, "arm_rules_by_fold.csv")

    all_participants = sorted(by_fold_df["held_out_participant"].astype(str).unique().tolist())
    skipped_activities: list[str] = []
    output_rows: list[dict[str, object]] = []
    audit_records: list[dict[str, object]] = []

    for activity in activities:
        consequent = f"activity={activity}"
        activity_rows = top_rules_df.loc[top_rules_df["consequent"] == consequent]
        stable_rows = activity_rows.loc[activity_rows["stable"].map(_is_stable_flag)]

        if stable_rows.empty:
            skipped_activities.append(activity)
            continue

        # Take the first stable rule in arm_top_rules.csv order (training lift ranking).
        row = stable_rows.iloc[0]
        rule = str(row["rule"])

        fold_rows = by_fold_df.loc[by_fold_df["rule"] == rule].sort_values("fold")
        if fold_rows.empty:
            raise ValueError(
                f"Selected rule for '{activity}' has no matching rows in arm_rules_by_fold.csv: {rule}"
            )

        folds_present = int(fold_rows["fold"].nunique())
        if folds_present != int(row["folds_present"]):
            raise ValueError(
                f"folds_present mismatch for '{activity}': "
                f"arm_top_rules={int(row['folds_present'])}, arm_rules_by_fold={folds_present}"
            )

        expected_recurrence = 100.0 * folds_present / total_folds
        if not np.isclose(float(row["recurrence_percent"]), expected_recurrence, atol=tolerance):
            raise ValueError(
                f"recurrence_percent mismatch for '{activity}': "
                f"arm_top_rules={float(row['recurrence_percent'])}, expected={expected_recurrence}"
            )

        # Assert overall fold means match arm_top_rules.csv within tolerance.
        recomputed_means: dict[str, float] = {}
        for mean_col, raw_col in TRAINING_METRIC_PAIRS + HELDOUT_MEAN_PAIRS:
            series = pd.to_numeric(fold_rows[raw_col], errors="coerce").dropna()
            recomputed = float(series.mean()) if not series.empty else float("nan")
            expected = float(row[mean_col])
            if not (np.isnan(expected) and np.isnan(recomputed)):
                if not np.isclose(recomputed, expected, atol=tolerance, rtol=tolerance):
                    raise ValueError(
                        f"Mean mismatch for '{activity}' column '{mean_col}': "
                        f"recomputed={recomputed:.12g} vs arm_top_rules={expected:.12g} "
                        f"(tolerance={tolerance})"
                    )
            recomputed_means[mean_col] = recomputed

        # Compute held-out spread strictly on valid_heldout == True rows.
        valid_mask = fold_rows["valid_heldout"].map(_is_stable_flag)
        valid_rows = fold_rows.loc[valid_mask]
        n_valid = int(valid_rows["fold"].nunique())
        if n_valid == 0:
            raise ValueError(
                f"Selected rule for '{activity}' has 0 valid_heldout folds: {rule}"
            )

        spread_stats: dict[str, float] = {}
        for metric in HELDOUT_SPREAD_METRICS:
            values = pd.to_numeric(valid_rows[metric], errors="coerce").dropna()
            if values.empty:
                spread_stats[f"valid_{metric}_mean"] = float("nan")
                spread_stats[f"valid_{metric}_std"] = float("nan")
                spread_stats[f"valid_{metric}_min"] = float("nan")
                spread_stats[f"valid_{metric}_max"] = float("nan")
            else:
                spread_stats[f"valid_{metric}_mean"] = float(values.mean())
                spread_stats[f"valid_{metric}_std"] = (
                    float(values.std(ddof=1)) if len(values) >= 2 else float("nan")
                )
                spread_stats[f"valid_{metric}_min"] = float(values.min())
                spread_stats[f"valid_{metric}_max"] = float(values.max())

        record: dict[str, object] = {
            "activity": activity,
            "rule": rule,
            "antecedent": str(row["antecedent"]),
            "consequent": str(row["consequent"]),
            "folds_present": folds_present,
            "n_valid_heldout_folds": n_valid,
            "recurrence_percent": float(row["recurrence_percent"]),
            "stable": True,
            "stability_status": describe_stability_status(folds_present),
            **recomputed_means,
            **spread_stats,
        }
        output_rows.append(record)

        present_participants = set(fold_rows["held_out_participant"].astype(str))
        absent_participants = sorted(set(all_participants) - present_participants)
        invalid_participants = sorted(
            fold_rows.loc[~valid_mask, "held_out_participant"].astype(str).tolist()
        )
        audit_records.append(
            {
                "activity": activity,
                "folds_present": folds_present,
                "n_valid_heldout_folds": n_valid,
                "absent_participants": absent_participants,
                "invalid_participants": invalid_participants,
            }
        )

    result_df = pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)
    return result_df, skipped_activities, audit_records


def build_rules_stability(
    top_rules_path: Path = DEFAULT_TOP_RULES_PATH,
    by_fold_path: Path = DEFAULT_BY_FOLD_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    activities: Sequence[str] = ACTIVITIES,
    total_folds: int = EXPECTED_TOTAL_FOLDS,
    tolerance: float = MEAN_TOLERANCE,
) -> tuple[pd.DataFrame, list[str], list[dict[str, object]]]:
    """Load inputs, select rules, verify means, compute spreads, and write CSV."""
    top_rules_df, by_fold_df = load_arm_inputs(
        top_rules_path=top_rules_path,
        by_fold_path=by_fold_path,
    )
    result_df, skipped_activities, audit_records = select_and_summarize_rules(
        top_rules_df=top_rules_df,
        by_fold_df=by_fold_df,
        activities=activities,
        total_folds=total_folds,
        tolerance=tolerance,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    return result_df, skipped_activities, audit_records


def main() -> None:
    """CLI entry point."""
    result_df, skipped_activities, audit_records = build_rules_stability()

    print("P5-10 ARM Rule Stability Deliverable")
    print(f"  Output file      : {DEFAULT_OUTPUT_PATH}")
    print(f"  Rows written     : {len(result_df)} ({len(result_df)} activities, 1 rule each)")
    print(f"  Columns ({len(OUTPUT_COLUMNS)})    : {', '.join(OUTPUT_COLUMNS)}")

    if skipped_activities:
        print(
            "\nSkipped activities (no stable rule with >= "
            f"{STABLE_FOLD_THRESHOLD} folds): {', '.join(skipped_activities)}"
        )
    else:
        print("\nSkipped activities: none (all 7 activities have a stable rule).")

    print("\nSelected rules (first stable rule per activity by training lift):")
    for _, r in result_df.iterrows():
        p_sd = (
            f"{r['valid_heldout_precision_std']:.4f}"
            if pd.notna(r["valid_heldout_precision_std"])
            else "NaN"
        )
        l_sd = (
            f"{r['valid_heldout_lift_std']:.4f}"
            if pd.notna(r["valid_heldout_lift_std"])
            else "NaN"
        )
        print(
            f"  - {r['activity']:12s} | folds={int(r['folds_present']):2d}/{EXPECTED_TOTAL_FOLDS} "
            f"(valid={int(r['n_valid_heldout_folds']):2d}) "
            f"| prec={r['valid_heldout_precision_mean']:.4f} +/- {p_sd} "
            f"| lift={r['valid_heldout_lift_mean']:.4f} +/- {l_sd} "
            f"| status={r['stability_status']}"
        )

    print("\nFold-level audit:")
    for rec in audit_records:
        absent = ", ".join(rec["absent_participants"]) if rec["absent_participants"] else "none"
        invalid = ", ".join(rec["invalid_participants"]) if rec["invalid_participants"] else "none"
        print(
            f"  - {rec['activity']:12s} | absent=[{absent}] | invalid_heldout=[{invalid}]"
        )

    bt = result_df.loc[result_df["activity"] == "ball_toss"]
    if not bt.empty:
        row = bt.iloc[0]
        print("\nSpecial note (ball_toss limitation):")
        print(
            f"  Rule retained with {int(row['folds_present'])}/{EXPECTED_TOTAL_FOLDS} folds "
            f"({row['recurrence_percent']:.2f}% recurrence, {row['stability_status']}). "
            f"Held-out precision ({row['valid_heldout_precision_mean']:.4f}) and lift "
            f"({row['valid_heldout_lift_mean']:.4f}) are computed over only "
            f"{int(row['n_valid_heldout_folds'])} valid held-out folds and must be "
            f"interpreted cautiously."
        )


if __name__ == "__main__":
    main()
