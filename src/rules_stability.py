"""P5-10: Create the final ARM rule stability deliverable (7 representative rules).

Selects the first existing rule for each of the seven activities from
``results/tables/arm_top_rules.csv``, preserving the existing ordering and
metric values without rerunning ARM mining or modifying existing outputs.

Cross-checks the selected rules against:
- ``results/tables/arm_rule_stability.csv``
- ``results/tables/arm_rules_by_fold.csv``

Writes:
- ``results/tables/rules_stability.csv``

Usage (from the repository root)::

    python src/rules_stability.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOP_RULES_PATH = PROJECT_ROOT / "results" / "tables" / "arm_top_rules.csv"
DEFAULT_STABILITY_PATH = PROJECT_ROOT / "results" / "tables" / "arm_rule_stability.csv"
DEFAULT_BY_FOLD_PATH = PROJECT_ROOT / "results" / "tables" / "arm_rules_by_fold.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "tables" / "rules_stability.csv"

EXPECTED_TOTAL_FOLDS = 15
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
STABILITY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "rule",
    "antecedent",
    "consequent",
    "folds_present",
    "recurrence_percent",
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

OUTPUT_COLUMNS: list[str] = [
    "activity",
    "rule",
    "antecedent",
    "consequent",
    "folds_present",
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
]

TRAINING_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("mean_training_support", "training_support"),
    ("mean_training_confidence", "training_confidence"),
    ("mean_training_lift", "training_lift"),
    ("mean_training_class_coverage", "training_class_coverage"),
)
HELDOUT_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("mean_heldout_support", "heldout_support"),
    ("mean_heldout_confidence", "heldout_confidence"),
    ("mean_heldout_lift", "heldout_lift"),
    ("mean_heldout_class_coverage", "heldout_class_coverage"),
    ("mean_heldout_precision", "heldout_precision"),
)


def _check_required_columns(df: pd.DataFrame, required: Sequence[str], label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def describe_stability_status(folds_present: int, total_folds: int = EXPECTED_TOTAL_FOLDS) -> str:
    """Return a descriptive recurrence label without altering the stability definition.

    - 14/15 or 15/15 folds: ``Highly recurrent``
    - 10/15 to 13/15 folds: ``Less recurrent``
    - Fewer than 10/15 folds: ``Not recurrent``
    """
    if folds_present >= max(1, total_folds - 1):
        return "Highly recurrent"
    if folds_present >= 10:
        return "Less recurrent"
    return "Not recurrent"


def load_arm_inputs(
    top_rules_path: Path = DEFAULT_TOP_RULES_PATH,
    stability_path: Path = DEFAULT_STABILITY_PATH,
    by_fold_path: Path = DEFAULT_BY_FOLD_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate the three required ARM input CSV files."""
    paths = [
        (Path(top_rules_path), TOP_RULES_REQUIRED_COLUMNS, "arm_top_rules.csv"),
        (Path(stability_path), STABILITY_REQUIRED_COLUMNS, "arm_rule_stability.csv"),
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

    return tables[0], tables[1], tables[2]


def select_representative_rules(
    top_rules_df: pd.DataFrame,
    activities: Sequence[str] = ACTIVITIES,
    total_folds: int = EXPECTED_TOTAL_FOLDS,
) -> pd.DataFrame:
    """Select the first existing rule for each activity from ``arm_top_rules.csv``."""
    selected_rows: list[dict[str, object]] = []
    for activity in activities:
        consequent = f"activity={activity}"
        matches = top_rules_df.loc[top_rules_df["consequent"] == consequent]
        if matches.empty:
            raise ValueError(f"No rule found in arm_top_rules.csv for activity '{activity}'.")

        row = matches.iloc[0]
        folds_present = int(row["folds_present"])
        selected_rows.append(
            {
                "activity": activity,
                "rule": row["rule"],
                "antecedent": row["antecedent"],
                "consequent": row["consequent"],
                "folds_present": folds_present,
                "recurrence_percent": float(row["recurrence_percent"]),
                "stable": bool(row["stable"]),
                "stability_status": describe_stability_status(folds_present, total_folds),
                "mean_training_support": float(row["mean_training_support"]),
                "mean_training_confidence": float(row["mean_training_confidence"]),
                "mean_training_lift": float(row["mean_training_lift"]),
                "mean_training_class_coverage": float(row["mean_training_class_coverage"]),
                "mean_heldout_support": float(row["mean_heldout_support"]),
                "mean_heldout_confidence": float(row["mean_heldout_confidence"]),
                "mean_heldout_lift": float(row["mean_heldout_lift"]),
                "mean_heldout_class_coverage": float(row["mean_heldout_class_coverage"]),
                "mean_heldout_precision": float(row["mean_heldout_precision"]),
            }
        )

    result = pd.DataFrame(selected_rows)[OUTPUT_COLUMNS]
    return result


def validate_against_sources(
    selected_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    by_fold_df: pd.DataFrame,
    activities: Sequence[str] = ACTIVITIES,
    total_folds: int = EXPECTED_TOTAL_FOLDS,
) -> list[dict[str, object]]:
    """Cross-check selected rules against stability and fold-level evidence.

    Raises ``ValueError`` on any inconsistency rather than silently altering values.
    Returns per-rule audit records documenting fold counts and held-out denominators.
    """
    if len(selected_df) != len(activities):
        raise ValueError(f"Expected {len(activities)} selected rules, got {len(selected_df)}.")
    if list(selected_df["activity"]) != list(activities):
        raise ValueError(
            f"Selected activities {list(selected_df['activity'])} do not match expected {list(activities)}."
        )

    observed_total_folds = int(by_fold_df["fold"].nunique())
    if observed_total_folds != total_folds:
        raise ValueError(
            f"Expected {total_folds} unique folds in arm_rules_by_fold.csv, found {observed_total_folds}."
        )

    all_participants = sorted(by_fold_df["held_out_participant"].astype(str).unique().tolist())
    metric_cols = [m for m, _ in TRAINING_METRIC_PAIRS] + [m for m, _ in HELDOUT_METRIC_PAIRS]

    audit_records: list[dict[str, object]] = []
    for _, sel in selected_df.iterrows():
        rule = str(sel["rule"])
        activity = str(sel["activity"])

        # 1. Cross-check against arm_rule_stability.csv
        stab_matches = stability_df.loc[stability_df["rule"] == rule]
        if len(stab_matches) != 1:
            raise ValueError(
                f"Expected exactly 1 match in arm_rule_stability.csv for '{activity}' rule, "
                f"found {len(stab_matches)}: {rule}"
            )
        stab = stab_matches.iloc[0]

        if int(sel["folds_present"]) != int(stab["folds_present"]):
            raise ValueError(
                f"folds_present mismatch for '{activity}': top={sel['folds_present']}, stability={stab['folds_present']}"
            )
        if not np.isclose(float(sel["recurrence_percent"]), float(stab["recurrence_percent"]), atol=1e-12):
            raise ValueError(
                f"recurrence_percent mismatch for '{activity}': "
                f"top={sel['recurrence_percent']}, stability={stab['recurrence_percent']}"
            )
        for col in metric_cols:
            if not np.isclose(float(sel[col]), float(stab[col]), atol=1e-12, rtol=1e-12):
                raise ValueError(
                    f"Metric '{col}' mismatch for '{activity}' between top_rules "
                    f"({sel[col]}) and stability ({stab[col]})."
                )

        # 2. Cross-check against arm_rules_by_fold.csv
        fold_rows = by_fold_df.loc[by_fold_df["rule"] == rule].sort_values("fold")
        fold_count = int(fold_rows["fold"].nunique())
        if fold_count != int(sel["folds_present"]):
            raise ValueError(
                f"Fold count mismatch for '{activity}': selected={sel['folds_present']}, "
                f"arm_rules_by_fold={fold_count}"
            )
        expected_recurrence = 100.0 * fold_count / total_folds
        if not np.isclose(float(sel["recurrence_percent"]), expected_recurrence, atol=1e-12):
            raise ValueError(
                f"Recurrence calculation mismatch for '{activity}': "
                f"stored={sel['recurrence_percent']}, expected={expected_recurrence}"
            )

        for mean_col, raw_col in TRAINING_METRIC_PAIRS + HELDOUT_METRIC_PAIRS:
            recomputed = float(fold_rows[raw_col].dropna().mean())
            if not np.isclose(float(sel[mean_col]), recomputed, atol=1e-12, rtol=1e-12):
                raise ValueError(
                    f"Fold aggregation mismatch for '{activity}' ({mean_col}): "
                    f"stored={sel[mean_col]}, recomputed={recomputed}"
                )

        present_participants = set(fold_rows["held_out_participant"].astype(str))
        absent_participants = sorted(set(all_participants) - present_participants)
        valid_mask = fold_rows["valid_heldout"].astype(bool)
        invalid_participants = sorted(
            fold_rows.loc[~valid_mask, "held_out_participant"].astype(str).tolist()
        )

        audit_records.append(
            {
                "activity": activity,
                "folds_present": fold_count,
                "absent_participants": absent_participants,
                "valid_heldout_count": int(valid_mask.sum()),
                "invalid_heldout_count": int((~valid_mask).sum()),
                "invalid_participants": invalid_participants,
                "support_denom": int(fold_rows["heldout_support"].notna().sum()),
                "coverage_denom": int(fold_rows["heldout_class_coverage"].notna().sum()),
                "confidence_denom": int(fold_rows["heldout_confidence"].notna().sum()),
                "lift_denom": int(fold_rows["heldout_lift"].notna().sum()),
                "precision_denom": int(fold_rows["heldout_precision"].notna().sum()),
            }
        )

    return audit_records


def build_rules_stability(
    top_rules_path: Path = DEFAULT_TOP_RULES_PATH,
    stability_path: Path = DEFAULT_STABILITY_PATH,
    by_fold_path: Path = DEFAULT_BY_FOLD_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Load inputs, select the 7 representative rules, cross-check, and save CSV."""
    top_rules_df, stability_df, by_fold_df = load_arm_inputs(
        top_rules_path=top_rules_path,
        stability_path=stability_path,
        by_fold_path=by_fold_path,
    )
    selected_df = select_representative_rules(top_rules_df)
    audit_records = validate_against_sources(selected_df, stability_df, by_fold_df)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(output_path, index=False)

    return selected_df, audit_records


def main() -> None:
    """CLI entry point."""
    selected_df, audit_records = build_rules_stability()

    print("P5-10 ARM Rule Stability Deliverable")
    print(f"  Output file      : {DEFAULT_OUTPUT_PATH}")
    print(f"  Rows written     : {len(selected_df)} (7 activities, 1 rule each)")
    print(f"  Columns ({len(OUTPUT_COLUMNS)})    : {', '.join(OUTPUT_COLUMNS)}")
    print("\nFold-level verification & held-out aggregation denominators:")
    for rec in audit_records:
        absent = ", ".join(rec["absent_participants"]) if rec["absent_participants"] else "none"
        invalid = ", ".join(rec["invalid_participants"]) if rec["invalid_participants"] else "none"
        print(
            f"  - {rec['activity']:12s} | folds={rec['folds_present']:2d}/15 "
            f"| valid={rec['valid_heldout_count']:2d}, invalid={rec['invalid_heldout_count']} "
            f"| denom(supp/cov)={rec['support_denom']:2d}, denom(conf/lift/prec)={rec['confidence_denom']:2d} "
            f"| absent=[{absent}] | invalid=[{invalid}]"
        )

    bt = selected_df.loc[selected_df["activity"] == "ball_toss"].iloc[0]
    print("\nSpecial note (ball_toss limitation):")
    print(
        f"  Rule retained with {int(bt['folds_present'])}/15 folds "
        f"({bt['recurrence_percent']:.2f}% recurrence, {bt['stability_status']}). "
        f"Mean held-out support is very low ({bt['mean_heldout_support']:.6f}); "
        f"mean held-out confidence ({bt['mean_heldout_confidence']:.4f}) and lift "
        f"({bt['mean_heldout_lift']:.4f}) are averaged over only 2 valid held-out folds "
        f"(BT03 and BT16) and must be interpreted cautiously."
    )


if __name__ == "__main__":
    main()
