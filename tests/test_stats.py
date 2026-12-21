"""Unit tests for P5-08 classification statistical analysis (src/stats.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stats import (
    EXPECTED_MODELS,
    PARTICIPANT_OUTPUT_COLUMNS,
    SUMMARY_OUTPUT_COLUMNS,
    bootstrap_mean_ci,
    build_paired_table,
    build_summary_table,
    compute_rank_biserial_effect_size,
    compute_signed_ranks,
    compute_wilcoxon_test,
    holm_correction,
    load_and_validate_inputs,
)


def _write_synthetic_inputs(tmp_path, *, k_values=None, participants=None):
    if participants is None:
        participants = [f"BT{i:02d}" for i in range(1, 16)]
    if k_values is None:
        k_values = [97 if i % 4 else 96 for i in range(len(participants))]

    full_rows = []
    pca_rows = []
    for model in EXPECTED_MODELS:
        for idx, participant in enumerate(participants):
            full_score = 0.85 + 0.005 * idx
            pca_score = full_score - 0.02 - (0.002 if model == "rf" else 0.0)
            full_rows.append(
                {
                    "model": model.upper(),
                    "model_name": model,
                    "feature_representation": "full",
                    "held_out_participant": participant,
                    "macro_f1": full_score,
                }
            )
            pca_rows.append(
                {
                    "model": model,
                    "representation": "pca_v95",
                    "held_out_participant": participant,
                    "n_components": k_values[idx],
                    "outer_macro_f1": pca_score,
                }
            )
            # Distractor row that must be ignored
            pca_rows.append(
                {
                    "model": model,
                    "representation": "pca_k10",
                    "held_out_participant": participant,
                    "n_components": 10,
                    "outer_macro_f1": 0.5,
                }
            )

    full_path = tmp_path / "clf_final_full.csv"
    pca_path = tmp_path / "clf_pca_sweep.csv"
    pd.DataFrame(full_rows).to_csv(full_path, index=False)
    pd.DataFrame(pca_rows).to_csv(pca_path, index=False)
    return full_path, pca_path


def test_participant_matching_and_paired_difference(tmp_path):
    full_path, pca_path = _write_synthetic_inputs(tmp_path)
    full_df, pca_df = load_and_validate_inputs(full_path, pca_path)
    paired = build_paired_table(full_df, pca_df)

    assert list(paired.columns) == PARTICIPANT_OUTPUT_COLUMNS
    assert len(paired) == 30
    assert not paired.duplicated(subset=["participant_id", "model"]).any()
    np.testing.assert_allclose(
        paired["difference"].to_numpy(),
        (paired["macro_f1_pca"] - paired["macro_f1_full"]).to_numpy(),
        atol=1e-12,
    )
    assert set(paired["k_pca"].unique()) == {96, 97}


def test_signed_ranks_with_ties_and_zeros():
    # Nonzero diffs: -1 (rank 1.5), +1 (rank 1.5), +2 (rank 3), -4 (rank 4)
    diffs = [0.0, -1.0, 1.0, 2.0, -4.0, 0.0]
    w_plus, w_minus = compute_signed_ranks(diffs)
    assert w_plus == pytest.approx(4.5)
    assert w_minus == pytest.approx(5.5)

    effect = compute_rank_biserial_effect_size(w_plus, w_minus)
    assert effect == pytest.approx((4.5 - 5.5) / 10.0)


def test_all_zero_differences_handled_without_division_by_zero():
    diffs = [0.0, 0.0, 0.0, 0.0, 0.0]
    stat, w_plus, w_minus, p_val, effect = compute_wilcoxon_test(diffs)
    assert stat == 0.0
    assert w_plus == 0.0
    assert w_minus == 0.0
    assert p_val == 1.0
    assert effect == 0.0


def test_wilcoxon_statistic_matches_min_signed_rank():
    diffs = np.array([-0.03, -0.02, -0.05, 0.01, -0.04, -0.015, 0.005, -0.06])
    stat, w_plus, w_minus, p_val, effect = compute_wilcoxon_test(diffs)
    assert stat == pytest.approx(min(w_plus, w_minus))
    assert 0.0 <= p_val <= 1.0
    assert effect < 0.0


def test_holm_correction_two_tests_and_capping():
    assert holm_correction([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm_correction([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert holm_correction([0.03, 0.02]) == pytest.approx([0.04, 0.04])
    assert holm_correction([0.6, 0.8]) == pytest.approx([1.0, 1.0])


def test_bootstrap_ci_reproducible_with_fixed_seed():
    diffs = np.array([-0.03, -0.01, 0.005, -0.02, -0.04, -0.015, -0.025, 0.002])
    ci_a = bootstrap_mean_ci(diffs, n_iterations=10_000, seed=42)
    ci_b = bootstrap_mean_ci(diffs, n_iterations=10_000, seed=42)
    assert ci_a == ci_b
    assert ci_a[0] <= np.mean(diffs) <= ci_a[1]


def test_summary_table_schema(tmp_path):
    full_path, pca_path = _write_synthetic_inputs(tmp_path)
    full_df, pca_df = load_and_validate_inputs(full_path, pca_path)
    paired = build_paired_table(full_df, pca_df)
    summary = build_summary_table(paired, n_bootstrap=2_000, seed=42)

    assert list(summary.columns) == SUMMARY_OUTPUT_COLUMNS
    assert len(summary) == 2
    assert list(summary["model"]) == ["lr", "rf"]


def test_validation_warns_on_unexpected_k_pca(tmp_path):
    full_path, pca_path = _write_synthetic_inputs(tmp_path, k_values=[95] * 15)
    with pytest.warns(UserWarning, match="Unexpected PCA component count"):
        load_and_validate_inputs(full_path, pca_path)


def test_validation_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_validate_inputs(tmp_path / "missing_full.csv", tmp_path / "missing_pca.csv")


def test_validation_rejects_out_of_range_macro_f1(tmp_path):
    full_path, pca_path = _write_synthetic_inputs(tmp_path)
    df = pd.read_csv(full_path)
    df.loc[0, "macro_f1"] = 1.2
    df.to_csv(full_path, index=False)
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        load_and_validate_inputs(full_path, pca_path)
