"""Unit tests for P5-09 novelty detection statistical analysis (src/novelty_stats.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.novelty_stats import (
    DEFAULT_OUTPUT_PATH,
    EXPECTED_ACTIVITIES,
    OUTPUT_COLUMNS,
    OVERALL_ACTIVITY_MARKER,
    apply_family_holm_correction,
    build_novelty_stats_table,
    compute_participant_activity_averages,
    load_and_validate_novelty_inputs,
    run_primary_analysis,
    run_secondary_analysis,
)
from src.stats import (
    bootstrap_mean_ci,
    compute_wilcoxon_test,
    holm_correction,
)


def _write_synthetic_novelty_inputs(
    tmp_path: Path,
    *,
    n_participants: int = 15,
    activities: tuple[str, ...] = EXPECTED_ACTIVITIES,
) -> tuple[Path, Path, Path]:
    participants = [f"P{i:02d}" for i in range(1, n_participants + 1)]
    rng = np.random.default_rng(123)

    def _make_rows(detector: str, raw_rep: str, offset: float) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for p_idx, p in enumerate(participants):
            for a_idx, act in enumerate(activities):
                base = 0.55 + 0.015 * p_idx + 0.02 * a_idx
                auroc = float(np.clip(base + offset + rng.normal(0.0, 0.01), 0.0, 1.0))
                sens = float(np.clip(0.30 + 0.02 * p_idx + offset + rng.normal(0.0, 0.01), 0.0, 1.0))
                rows.append(
                    {
                        "detector": detector,
                        "representation": raw_rep,
                        "held_out_participant": p,
                        "unknown_activity": act,
                        "auroc": auroc,
                        "sensitivity_at_threshold": sens,
                    }
                )
        return rows

    if_full_path = tmp_path / "novelty_if_full.csv"
    if_pca_path = tmp_path / "novelty_if_pca.csv"
    pca_error_path = tmp_path / "novelty_pca_error.csv"

    pd.DataFrame(_make_rows("isolation_forest", "full", 0.08)).to_csv(if_full_path, index=False)
    pd.DataFrame(_make_rows("isolation_forest", "pca", 0.02)).to_csv(if_pca_path, index=False)
    pca_rows = (
        _make_rows("pca_reconstruction_error", "pca_k5", -0.05)
        + _make_rows("pca_reconstruction_error", "pca_k10", 0.00)
        + _make_rows("pca_reconstruction_error", "pca_k20", 0.04)
        + _make_rows("pca_reconstruction_error", "pca_kvar95", 0.07)
    )
    pd.DataFrame(pca_rows).to_csv(pca_error_path, index=False)
    return if_full_path, if_pca_path, pca_error_path


# ---------------------------------------------------------------------------
# Step 2: Loading & validation tests
# ---------------------------------------------------------------------------


def test_load_and_validate_succeeds_for_valid_inputs(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    rep_tables = load_and_validate_novelty_inputs(if_full, if_pca, pca_err)

    assert set(rep_tables.keys()) == {
        "if_full",
        "if_pca_95",
        "pca_error_k5",
        "pca_error_k10",
        "pca_error_k20",
        "pca_error_95",
    }
    for df in rep_tables.values():
        assert len(df) == 15 * 7


def test_validation_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_and_validate_novelty_inputs(
            tmp_path / "missing_full.csv",
            tmp_path / "missing_pca.csv",
            tmp_path / "missing_err.csv",
        )


def test_validation_rejects_missing_column(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    df = pd.read_csv(if_full).drop(columns=["auroc"])
    df.to_csv(if_full, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_and_validate_novelty_inputs(if_full, if_pca, pca_err)


def test_validation_rejects_out_of_range_and_nonfinite_metrics(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    df = pd.read_csv(if_full)
    df.loc[0, "auroc"] = 1.05
    df.to_csv(if_full, index=False)
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        load_and_validate_novelty_inputs(if_full, if_pca, pca_err)

    df.loc[0, "auroc"] = 0.5
    df.loc[0, "sensitivity_at_threshold"] = np.nan
    df.to_csv(if_full, index=False)
    with pytest.raises(ValueError, match="missing, non-numeric, or non-finite"):
        load_and_validate_novelty_inputs(if_full, if_pca, pca_err)


def test_validation_rejects_duplicate_participant_activity(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    df = pd.read_csv(if_full)
    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dup_df.to_csv(if_full, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_and_validate_novelty_inputs(if_full, if_pca, pca_err)


def test_validation_rejects_participant_mismatch_across_representations(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    df = pd.read_csv(if_pca)
    df.loc[df["held_out_participant"] == "P01", "held_out_participant"] = "P99"
    df.to_csv(if_pca, index=False)

    with pytest.raises(ValueError, match="key mismatch"):
        load_and_validate_novelty_inputs(if_full, if_pca, pca_err)


def test_secondary_average_rejects_incomplete_activities(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    rep_tables = load_and_validate_novelty_inputs(if_full, if_pca, pca_err)
    rep_tables["if_full"] = rep_tables["if_full"].iloc[1:].reset_index(drop=True)

    with pytest.raises(ValueError, match="incomplete activity counts"):
        compute_participant_activity_averages(rep_tables)


# ---------------------------------------------------------------------------
# Step 3: Primary analysis tests (49 tests)
# ---------------------------------------------------------------------------


def test_primary_analysis_counts_pairing_and_matches_stats_helpers(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    rep_tables = load_and_validate_novelty_inputs(if_full, if_pca, pca_err)
    primary = run_primary_analysis(rep_tables, n_bootstrap=2_000, seed=42)

    assert len(primary) == 49
    assert list(primary.columns) == OUTPUT_COLUMNS
    assert (primary["family"] == "primary").all()
    assert (primary["metric"] == "auroc").all()
    assert (primary["n_participants"] == 15).all()
    assert primary["p_holm"].isna().all()

    # Cross-check first comparison/activity directly against src.stats functions.
    a = rep_tables["if_full"].loc[rep_tables["if_full"]["unknown_activity"] == "ball_toss"]
    b = rep_tables["if_pca_95"].loc[rep_tables["if_pca_95"]["unknown_activity"] == "ball_toss"]
    merged = a.merge(b, on="held_out_participant", suffixes=("_a", "_b")).sort_values(
        "held_out_participant"
    )
    diffs = merged["auroc_a"].to_numpy() - merged["auroc_b"].to_numpy()
    stat, _, _, p_raw, eff = compute_wilcoxon_test(diffs)
    ci_lo, ci_hi = bootstrap_mean_ci(diffs, n_iterations=2_000, seed=42, confidence=0.95)

    row = primary.loc[
        (primary["comparison"] == "IF Full vs IF PCA 95%")
        & (primary["activity"] == "ball_toss")
    ].iloc[0]
    assert np.isclose(row["mean_difference"], float(np.mean(diffs)))
    assert row["mean_difference"] > 0.0  # A (if_full) > B (if_pca_95)
    assert np.isclose(row["wilcoxon_statistic"], stat)
    assert np.isclose(row["effect_size"], eff)
    assert np.isclose(row["p_raw"], p_raw)
    assert np.isclose(row["ci_lower"], ci_lo)
    assert np.isclose(row["ci_upper"], ci_hi)


# ---------------------------------------------------------------------------
# Step 4: Secondary analysis tests (18 tests)
# ---------------------------------------------------------------------------


def test_secondary_analysis_uses_participant_averages(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    rep_tables = load_and_validate_novelty_inputs(if_full, if_pca, pca_err)
    secondary = run_secondary_analysis(rep_tables, n_bootstrap=2_000, seed=42)

    assert len(secondary) == 18
    assert (secondary["family"] == "secondary").all()
    assert set(secondary["metric"].unique()) == {"auroc", "sensitivity_at_threshold"}
    assert (secondary["activity"] == OVERALL_ACTIVITY_MARKER).all()
    assert (secondary["n_participants"] == 15).all()
    assert secondary["p_holm"].isna().all()
    assert "IF Full vs PCA error 95%" in set(secondary["comparison"])
    assert "IF PCA 95% vs PCA error 95%" in set(secondary["comparison"])


# ---------------------------------------------------------------------------
# Step 5: Independent Holm correction tests
# ---------------------------------------------------------------------------


def test_holm_correction_is_applied_independently_per_family() -> None:
    primary_p = [0.001 * (i + 1) for i in range(49)]
    secondary_p = [0.002 * (i + 1) for i in range(18)]

    df = pd.DataFrame(
        {
            "family": ["primary"] * 49 + ["secondary"] * 18,
            "p_raw": primary_p + secondary_p,
            "p_holm": [np.nan] * 67,
        }
    )
    adjusted = apply_family_holm_correction(df)

    expected_primary = holm_correction(primary_p)
    expected_secondary = holm_correction(secondary_p)
    pooled = holm_correction(primary_p + secondary_p)

    np.testing.assert_allclose(
        adjusted.loc[adjusted["family"] == "primary", "p_holm"].to_numpy(),
        expected_primary,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        adjusted.loc[adjusted["family"] == "secondary", "p_holm"].to_numpy(),
        expected_secondary,
        atol=1e-12,
    )
    # Must differ from pooling all 67 p-values into one correction family.
    assert not np.allclose(
        adjusted["p_holm"].to_numpy(),
        pooled,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Step 6: End-to-end determinism & real output CSV schema tests
# ---------------------------------------------------------------------------


def test_build_novelty_stats_table_deterministic(tmp_path: Path) -> None:
    if_full, if_pca, pca_err = _write_synthetic_novelty_inputs(tmp_path)
    out_a = tmp_path / "stats_a.csv"
    out_b = tmp_path / "stats_b.csv"
    df_a = build_novelty_stats_table(if_full, if_pca, pca_err, out_a)
    df_b = build_novelty_stats_table(if_full, if_pca, pca_err, out_b)

    assert len(df_a) == 67
    pd.testing.assert_frame_equal(df_a, df_b)
    assert out_a.read_bytes() == out_b.read_bytes()


def test_generated_stats_novelty_csv_schema_and_counts() -> None:
    if not DEFAULT_OUTPUT_PATH.is_file():
        pytest.skip("stats_novelty.csv not generated yet.")

    df = pd.read_csv(DEFAULT_OUTPUT_PATH)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert len(df) == 67
    assert int((df["family"] == "primary").sum()) == 49
    assert int((df["family"] == "secondary").sum()) == 18
    assert (df["n_participants"] == 15).all()
    assert (df.loc[df["family"] == "secondary", "activity"] == OVERALL_ACTIVITY_MARKER).all()
    assert df["p_raw"].between(0.0, 1.0).all()
    assert df["p_holm"].between(0.0, 1.0).all()
    assert (df["p_holm"] >= df["p_raw"] - 1e-12).all()


def test_novelty_stats_doc_flags_below_chance_activities() -> None:
    doc_path = Path(__file__).resolve().parent.parent / "docs" / "results" / "novelty_stats.md"
    text = doc_path.read_text(encoding="utf-8")
    assert "large, statistically significant AUROC gains" not in text
    assert "below chance" in text.lower()
