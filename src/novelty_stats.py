"""P5-09: Statistical analysis of novelty detection results (decision D18).

Uses raw participant-level paired observations from:
- ``results/novelty/novelty_if_full.csv``
- ``results/novelty/novelty_if_pca.csv``
- ``results/novelty/novelty_pca_error.csv``

Reuses statistical primitives from ``src/stats.py`` without modifying them:
- ``compute_wilcoxon_test``
- ``compute_rank_biserial_effect_size``
- ``bootstrap_mean_ci``
- ``holm_correction``

Writes a single deterministic output table:
- ``results/statistics/stats_novelty.csv`` (49 primary + 18 secondary = 67 rows)

Usage (from repository root)::

    python -m src.novelty_stats
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.stats import (
    bootstrap_mean_ci,
    compute_rank_biserial_effect_size,
    compute_wilcoxon_test,
    holm_correction,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IF_FULL_PATH = PROJECT_ROOT / "results" / "novelty" / "novelty_if_full.csv"
DEFAULT_IF_PCA_PATH = PROJECT_ROOT / "results" / "novelty" / "novelty_if_pca.csv"
DEFAULT_PCA_ERROR_PATH = PROJECT_ROOT / "results" / "novelty" / "novelty_pca_error.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "statistics" / "stats_novelty.csv"

EXPECTED_ACTIVITIES: tuple[str, ...] = (
    "ball_toss",
    "cutting",
    "jump",
    "lift_weight",
    "normal_walk",
    "squats",
    "stairs",
)
EXPECTED_N_PARTICIPANTS = 15
OVERALL_ACTIVITY_MARKER = "all_activities"

N_BOOTSTRAP = 2_000
RANDOM_SEED = 42
CONFIDENCE = 0.95

REQUIRED_COLUMNS: tuple[str, ...] = (
    "detector",
    "representation",
    "held_out_participant",
    "unknown_activity",
    "auroc",
    "sensitivity_at_threshold",
)

EXPECTED_REPRESENTATIONS: tuple[str, ...] = (
    "if_full",
    "if_pca_95",
    "pca_error_k5",
    "pca_error_k10",
    "pca_error_k20",
    "pca_error_95",
)

PCA_ERROR_REP_MAP: dict[str, str] = {
    "pca_k5": "pca_error_k5",
    "pca_k10": "pca_error_k10",
    "pca_k20": "pca_error_k20",
    "pca_kvar95": "pca_error_95",
}

PRIMARY_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("IF Full vs IF PCA 95%", "if_full", "if_pca_95"),
    ("PCA error k=5 vs k=10", "pca_error_k5", "pca_error_k10"),
    ("PCA error k=5 vs k=20", "pca_error_k5", "pca_error_k20"),
    ("PCA error k=5 vs 95%", "pca_error_k5", "pca_error_95"),
    ("PCA error k=10 vs k=20", "pca_error_k10", "pca_error_k20"),
    ("PCA error k=10 vs 95%", "pca_error_k10", "pca_error_95"),
    ("PCA error k=20 vs 95%", "pca_error_k20", "pca_error_95"),
)

SECONDARY_COMPARISONS: tuple[tuple[str, str, str], ...] = PRIMARY_COMPARISONS + (
    ("IF Full vs PCA error 95%", "if_full", "pca_error_95"),
    ("IF PCA 95% vs PCA error 95%", "if_pca_95", "pca_error_95"),
)

SECONDARY_METRICS: tuple[str, ...] = ("auroc", "sensitivity_at_threshold")

OUTPUT_COLUMNS: list[str] = [
    "family",
    "comparison",
    "metric",
    "activity",
    "n_participants",
    "n_nonzero_differences",
    "mean_difference",
    "ci_lower",
    "ci_upper",
    "wilcoxon_statistic",
    "effect_size",
    "p_raw",
    "p_holm",
]


def _check_required_columns(df: pd.DataFrame, required: Sequence[str], label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _validate_unit_interval_metric(series: pd.Series, metric_name: str, label: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    raw_arr = numeric.to_numpy(dtype=float)
    if numeric.isna().any() or not np.isfinite(raw_arr).all():
        raise ValueError(
            f"{label} contains missing, non-numeric, or non-finite values in '{metric_name}'."
        )
    if ((numeric < 0.0) | (numeric > 1.0)).any():
        raise ValueError(
            f"{label} contains '{metric_name}' values outside [0, 1] "
            f"(min={float(numeric.min()):.6f}, max={float(numeric.max()):.6f})."
        )
    return numeric.astype(float)


def _normalize_single_rep_table(
    df: pd.DataFrame,
    *,
    label: str,
    expected_detector: str,
    expected_raw_rep: str,
    canonical_rep: str,
    expected_activities: Sequence[str],
    expected_n_participants: int,
) -> pd.DataFrame:
    _check_required_columns(df, REQUIRED_COLUMNS, label)
    if df.empty:
        raise ValueError(f"{label} is empty.")

    out = df.copy()
    out["detector"] = out["detector"].astype(str).str.strip()
    out["representation"] = out["representation"].astype(str).str.strip()

    bad_detectors = sorted(set(out["detector"]) - {expected_detector})
    if bad_detectors:
        raise ValueError(
            f"{label} contains unexpected detector(s): {bad_detectors}. "
            f"Expected ['{expected_detector}']."
        )

    bad_reps = sorted(set(out["representation"]) - {expected_raw_rep})
    if bad_reps:
        raise ValueError(
            f"{label} contains unexpected representation(s): {bad_reps}. "
            f"Expected ['{expected_raw_rep}']."
        )

    if out["held_out_participant"].isna().any():
        raise ValueError(f"{label} contains missing held_out_participant values.")
    out["held_out_participant"] = out["held_out_participant"].astype(str).str.strip()
    if (out["held_out_participant"] == "").any():
        raise ValueError(f"{label} contains empty held_out_participant values.")

    if out["unknown_activity"].isna().any():
        raise ValueError(f"{label} contains missing unknown_activity values.")
    out["unknown_activity"] = out["unknown_activity"].astype(str).str.strip()
    if (out["unknown_activity"] == "").any():
        raise ValueError(f"{label} contains empty unknown_activity values.")

    unexpected_acts = sorted(set(out["unknown_activity"]) - set(expected_activities))
    missing_acts = sorted(set(expected_activities) - set(out["unknown_activity"]))
    if unexpected_acts or missing_acts:
        raise ValueError(
            f"{label} activity mismatch: unexpected={unexpected_acts}, missing={missing_acts}."
        )

    out["auroc"] = _validate_unit_interval_metric(out["auroc"], "auroc", label)
    out["sensitivity_at_threshold"] = _validate_unit_interval_metric(
        out["sensitivity_at_threshold"], "sensitivity_at_threshold", label
    )

    if out.duplicated(subset=["held_out_participant", "unknown_activity"]).any():
        dups = out.loc[
            out.duplicated(subset=["held_out_participant", "unknown_activity"], keep=False),
            ["held_out_participant", "unknown_activity"],
        ]
        raise ValueError(
            f"{label} contains duplicate (held_out_participant, unknown_activity) pairs:\n{dups}"
        )

    n_participants = int(out["held_out_participant"].nunique())
    if n_participants != expected_n_participants:
        raise ValueError(
            f"{label} expected {expected_n_participants} unique participants, found {n_participants}."
        )

    # Every participant must have all expected activities for valid secondary averages.
    counts_by_participant = out.groupby("held_out_participant")["unknown_activity"].nunique()
    incomplete = counts_by_participant[counts_by_participant != len(expected_activities)]
    if not incomplete.empty:
        raise ValueError(
            f"{label} has participant(s) without all {len(expected_activities)} activities: "
            f"{incomplete.to_dict()}"
        )

    out["canonical_representation"] = canonical_rep
    keep_cols = [
        "canonical_representation",
        "detector",
        "representation",
        "held_out_participant",
        "unknown_activity",
        "auroc",
        "sensitivity_at_threshold",
    ]
    return (
        out[keep_cols]
        .sort_values(["unknown_activity", "held_out_participant"])
        .reset_index(drop=True)
    )


def load_and_validate_novelty_inputs(
    if_full_path: Path = DEFAULT_IF_FULL_PATH,
    if_pca_path: Path = DEFAULT_IF_PCA_PATH,
    pca_error_path: Path = DEFAULT_PCA_ERROR_PATH,
    expected_n_participants: int = EXPECTED_N_PARTICIPANTS,
    expected_activities: Sequence[str] = EXPECTED_ACTIVITIES,
) -> dict[str, pd.DataFrame]:
    """Load and validate the three raw participant-level novelty CSV files.

    Returns a mapping from canonical representation name to normalized DataFrame:
    ``if_full``, ``if_pca_95``, ``pca_error_k5``, ``pca_error_k10``,
    ``pca_error_k20``, ``pca_error_95``.
    """
    paths = [
        ("if_full", Path(if_full_path)),
        ("if_pca", Path(if_pca_path)),
        ("pca_error", Path(pca_error_path)),
    ]
    for label, path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Novelty input file '{label}' not found: {path}")

    if_full_raw = pd.read_csv(if_full_path)
    if_pca_raw = pd.read_csv(if_pca_path)
    pca_error_raw = pd.read_csv(pca_error_path)

    _check_required_columns(pca_error_raw, REQUIRED_COLUMNS, f"PCA error ({Path(pca_error_path).name})")
    pca_raw_reps = sorted(pca_error_raw["representation"].astype(str).str.strip().unique().tolist())
    expected_pca_raw_reps = sorted(PCA_ERROR_REP_MAP.keys())
    if pca_raw_reps != expected_pca_raw_reps:
        raise ValueError(
            f"PCA error input representations mismatch: found {pca_raw_reps}, "
            f"expected {expected_pca_raw_reps}."
        )

    rep_tables: dict[str, pd.DataFrame] = {
        "if_full": _normalize_single_rep_table(
            if_full_raw,
            label="if_full",
            expected_detector="isolation_forest",
            expected_raw_rep="full",
            canonical_rep="if_full",
            expected_activities=expected_activities,
            expected_n_participants=expected_n_participants,
        ),
        "if_pca_95": _normalize_single_rep_table(
            if_pca_raw,
            label="if_pca_95",
            expected_detector="isolation_forest",
            expected_raw_rep="pca",
            canonical_rep="if_pca_95",
            expected_activities=expected_activities,
            expected_n_participants=expected_n_participants,
        ),
    }

    for raw_rep, canonical_rep in PCA_ERROR_REP_MAP.items():
        subset = pca_error_raw.loc[
            pca_error_raw["representation"].astype(str).str.strip() == raw_rep
        ]
        rep_tables[canonical_rep] = _normalize_single_rep_table(
            subset,
            label=canonical_rep,
            expected_detector="pca_reconstruction_error",
            expected_raw_rep=raw_rep,
            canonical_rep=canonical_rep,
            expected_activities=expected_activities,
            expected_n_participants=expected_n_participants,
        )

    # Verify identical (held_out_participant, unknown_activity) keys across all 6 representations.
    reference_keys = set(
        zip(
            rep_tables["if_full"]["held_out_participant"],
            rep_tables["if_full"]["unknown_activity"],
        )
    )
    for rep_name, table in rep_tables.items():
        keys = set(zip(table["held_out_participant"], table["unknown_activity"]))
        if keys != reference_keys:
            only_ref = sorted(reference_keys - keys)
            only_rep = sorted(keys - reference_keys)
            raise ValueError(
                f"Participant/activity key mismatch for '{rep_name}': "
                f"missing={only_ref[:5]}, extra={only_rep[:5]}."
            )

    return rep_tables


def compute_participant_activity_averages(
    rep_tables: Mapping[str, pd.DataFrame],
    expected_activities: Sequence[str] = EXPECTED_ACTIVITIES,
) -> dict[str, pd.DataFrame]:
    """Compute per-participant means across all 7 unknown activities per representation."""
    averages: dict[str, pd.DataFrame] = {}
    for rep_name, df in rep_tables.items():
        counts = df.groupby("held_out_participant")["unknown_activity"].nunique()
        incomplete = counts[counts != len(expected_activities)]
        if not incomplete.empty:
            raise ValueError(
                f"Representation '{rep_name}' has incomplete activity counts for participant(s): "
                f"{incomplete.to_dict()}"
            )
        avg_df = (
            df.groupby("held_out_participant", as_index=False)[
                ["auroc", "sensitivity_at_threshold"]
            ]
            .mean()
            .sort_values("held_out_participant")
            .reset_index(drop=True)
        )
        averages[rep_name] = avg_df
    return averages


def _run_paired_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
    confidence: float,
) -> dict[str, float | int]:
    """Compute paired A-minus-B Wilcoxon test, effect size, and bootstrap CI."""
    if len(values_a) != len(values_b) or len(values_a) == 0:
        raise ValueError("Paired arrays must be non-empty and have equal length.")

    diffs = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    n_participants = int(len(diffs))
    n_nonzero = int(np.count_nonzero(diffs != 0.0))
    mean_diff = float(np.mean(diffs))

    stat, w_plus, w_minus, p_raw, effect_size = compute_wilcoxon_test(diffs)
    # Cross-check rank-biserial effect size via the imported helper.
    checked_effect = compute_rank_biserial_effect_size(w_plus, w_minus)
    if not np.isclose(effect_size, checked_effect, atol=1e-12):
        raise ValueError("Inconsistent rank-biserial effect size computation.")

    ci_lower, ci_upper = bootstrap_mean_ci(
        diffs,
        n_iterations=n_bootstrap,
        seed=seed,
        confidence=confidence,
    )

    return {
        "n_participants": n_participants,
        "n_nonzero_differences": n_nonzero,
        "mean_difference": mean_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "wilcoxon_statistic": stat,
        "effect_size": effect_size,
        "p_raw": p_raw,
        "p_holm": float("nan"),
    }


def run_primary_analysis(
    rep_tables: Mapping[str, pd.DataFrame],
    *,
    activities: Sequence[str] = EXPECTED_ACTIVITIES,
    comparisons: Sequence[tuple[str, str, str]] = PRIMARY_COMPARISONS,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
    confidence: float = CONFIDENCE,
) -> pd.DataFrame:
    """Run the 49 primary per-activity AUROC paired Wilcoxon tests (unadjusted)."""
    rows: list[dict[str, object]] = []
    for comp_label, rep_a, rep_b in comparisons:
        df_a = rep_tables[rep_a]
        df_b = rep_tables[rep_b]
        for activity in activities:
            sub_a = df_a.loc[df_a["unknown_activity"] == activity, ["held_out_participant", "auroc"]]
            sub_b = df_b.loc[df_b["unknown_activity"] == activity, ["held_out_participant", "auroc"]]
            merged = sub_a.merge(
                sub_b,
                on="held_out_participant",
                how="inner",
                suffixes=("_a", "_b"),
                validate="one_to_one",
            ).sort_values("held_out_participant")

            if len(merged) != len(sub_a) or len(merged) != len(sub_b):
                raise ValueError(
                    f"Participant mismatch in primary test '{comp_label}' ({activity})."
                )

            stats_dict = _run_paired_test(
                merged["auroc_a"].to_numpy(dtype=float),
                merged["auroc_b"].to_numpy(dtype=float),
                n_bootstrap=n_bootstrap,
                seed=seed,
                confidence=confidence,
            )
            rows.append(
                {
                    "family": "primary",
                    "comparison": comp_label,
                    "metric": "auroc",
                    "activity": activity,
                    **stats_dict,
                }
            )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def run_secondary_analysis(
    rep_tables: Mapping[str, pd.DataFrame],
    *,
    activities: Sequence[str] = EXPECTED_ACTIVITIES,
    comparisons: Sequence[tuple[str, str, str]] = SECONDARY_COMPARISONS,
    metrics: Sequence[str] = SECONDARY_METRICS,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
    confidence: float = CONFIDENCE,
) -> pd.DataFrame:
    """Run the 18 secondary participant-average tests (unadjusted)."""
    avg_tables = compute_participant_activity_averages(
        rep_tables, expected_activities=activities
    )

    rows: list[dict[str, object]] = []
    for comp_label, rep_a, rep_b in comparisons:
        avg_a = avg_tables[rep_a]
        avg_b = avg_tables[rep_b]
        for metric in metrics:
            merged = avg_a[["held_out_participant", metric]].merge(
                avg_b[["held_out_participant", metric]],
                on="held_out_participant",
                how="inner",
                suffixes=("_a", "_b"),
                validate="one_to_one",
            ).sort_values("held_out_participant")

            if len(merged) != len(avg_a) or len(merged) != len(avg_b):
                raise ValueError(
                    f"Participant mismatch in secondary test '{comp_label}' ({metric})."
                )

            stats_dict = _run_paired_test(
                merged[f"{metric}_a"].to_numpy(dtype=float),
                merged[f"{metric}_b"].to_numpy(dtype=float),
                n_bootstrap=n_bootstrap,
                seed=seed,
                confidence=confidence,
            )
            rows.append(
                {
                    "family": "secondary",
                    "comparison": comp_label,
                    "metric": metric,
                    "activity": OVERALL_ACTIVITY_MARKER,
                    **stats_dict,
                }
            )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def apply_family_holm_correction(results_df: pd.DataFrame) -> pd.DataFrame:
    """Apply Holm-Bonferroni correction independently within each analysis family."""
    out = results_df.copy()
    families = sorted(out["family"].unique().tolist())
    for family in families:
        mask = out["family"] == family
        raw_p = out.loc[mask, "p_raw"].to_numpy(dtype=float)
        out.loc[mask, "p_holm"] = holm_correction(raw_p)
    return out


def build_novelty_stats_table(
    if_full_path: Path = DEFAULT_IF_FULL_PATH,
    if_pca_path: Path = DEFAULT_IF_PCA_PATH,
    pca_error_path: Path = DEFAULT_PCA_ERROR_PATH,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
    *,
    expected_n_participants: int = EXPECTED_N_PARTICIPANTS,
    expected_activities: Sequence[str] = EXPECTED_ACTIVITIES,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
    confidence: float = CONFIDENCE,
) -> pd.DataFrame:
    """Load inputs, run primary & secondary analyses, apply separate Holm corrections, and save."""
    rep_tables = load_and_validate_novelty_inputs(
        if_full_path=if_full_path,
        if_pca_path=if_pca_path,
        pca_error_path=pca_error_path,
        expected_n_participants=expected_n_participants,
        expected_activities=expected_activities,
    )
    primary_df = run_primary_analysis(
        rep_tables,
        activities=expected_activities,
        n_bootstrap=n_bootstrap,
        seed=seed,
        confidence=confidence,
    )
    secondary_df = run_secondary_analysis(
        rep_tables,
        activities=expected_activities,
        n_bootstrap=n_bootstrap,
        seed=seed,
        confidence=confidence,
    )

    combined = pd.concat([primary_df, secondary_df], ignore_index=True)
    combined = apply_family_holm_correction(combined)
    combined = combined[OUTPUT_COLUMNS]

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)

    return combined


def main() -> None:
    """CLI entry point."""
    result_df = build_novelty_stats_table()
    n_primary = int((result_df["family"] == "primary").sum())
    n_secondary = int((result_df["family"] == "secondary").sum())
    sig_primary = int(
        ((result_df["family"] == "primary") & (result_df["p_holm"] < 0.05)).sum()
    )
    sig_secondary = int(
        ((result_df["family"] == "secondary") & (result_df["p_holm"] < 0.05)).sum()
    )

    print("P5-09 Novelty Detection Statistical Analysis")
    print(f"  Output file       : {DEFAULT_OUTPUT_PATH}")
    print(f"  Total test rows   : {len(result_df)} ({n_primary} primary + {n_secondary} secondary)")
    print(f"  Bootstrap config  : n={N_BOOTSTRAP}, seed={RANDOM_SEED}, CI={int(CONFIDENCE * 100)}%")
    print(f"  Significant (Holm < 0.05): primary={sig_primary}/{n_primary}, secondary={sig_secondary}/{n_secondary}")
    print("\nSecondary family summary:")
    sec = result_df.loc[result_df["family"] == "secondary"]
    for _, r in sec.iterrows():
        print(
            f"  - {r['comparison']:30s} | {r['metric']:24s} "
            f"| diff={r['mean_difference']:+.4f} [{r['ci_lower']:+.4f}, {r['ci_upper']:+.4f}] "
            f"| p_raw={r['p_raw']:.4g} | p_holm={r['p_holm']:.4g}"
        )


if __name__ == "__main__":
    main()
