"""Unit tests for src/rules_stability.py using synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.rules_stability import (
    describe_stability_status,
    select_and_summarize_rules,
)


def _make_synthetic_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rule_a = "IF feat_a=high THEN activity=alpha"
    rule_b = "IF feat_b=low THEN activity=alpha"
    rule_c = "IF feat_c=high THEN activity=beta"

    # rule_a appears first (higher training lift) even though rule_b has higher held-out precision.
    by_fold_rows = [
        # rule_a: 2 valid held-out folds + 1 invalid held-out fold
        {
            "fold": 1,
            "held_out_participant": "P01",
            "rule": rule_a,
            "antecedent": "feat_a=high",
            "consequent": "activity=alpha",
            "training_support": 0.10,
            "training_confidence": 0.80,
            "training_lift": 4.0,
            "training_class_coverage": 0.40,
            "heldout_support": 0.10,
            "heldout_confidence": 0.50,
            "heldout_lift": 2.0,
            "heldout_class_coverage": 0.20,
            "heldout_precision": 0.50,
            "valid_heldout": True,
        },
        {
            "fold": 2,
            "held_out_participant": "P02",
            "rule": rule_a,
            "antecedent": "feat_a=high",
            "consequent": "activity=alpha",
            "training_support": 0.12,
            "training_confidence": 0.82,
            "training_lift": 4.2,
            "training_class_coverage": 0.44,
            "heldout_support": 0.14,
            "heldout_confidence": 0.70,
            "heldout_lift": 4.0,
            "heldout_class_coverage": 0.40,
            "heldout_precision": 0.70,
            "valid_heldout": True,
        },
        {
            "fold": 3,
            "held_out_participant": "P03",
            "rule": rule_a,
            "antecedent": "feat_a=high",
            "consequent": "activity=alpha",
            "training_support": 0.08,
            "training_confidence": 0.78,
            "training_lift": 3.8,
            "training_class_coverage": 0.36,
            "heldout_support": 0.0,
            "heldout_confidence": float("nan"),
            "heldout_lift": float("nan"),
            "heldout_class_coverage": 0.0,
            "heldout_precision": float("nan"),
            "valid_heldout": False,
        },
        # rule_b: higher held-out precision, lower training lift
        {
            "fold": 1,
            "held_out_participant": "P01",
            "rule": rule_b,
            "antecedent": "feat_b=low",
            "consequent": "activity=alpha",
            "training_support": 0.05,
            "training_confidence": 0.60,
            "training_lift": 2.5,
            "training_class_coverage": 0.25,
            "heldout_support": 0.05,
            "heldout_confidence": 0.99,
            "heldout_lift": 9.0,
            "heldout_class_coverage": 0.30,
            "heldout_precision": 0.99,
            "valid_heldout": True,
        },
        # rule_c: unstable rule for beta
        {
            "fold": 1,
            "held_out_participant": "P01",
            "rule": rule_c,
            "antecedent": "feat_c=high",
            "consequent": "activity=beta",
            "training_support": 0.05,
            "training_confidence": 0.50,
            "training_lift": 2.0,
            "training_class_coverage": 0.15,
            "heldout_support": 0.05,
            "heldout_confidence": 0.50,
            "heldout_lift": 2.0,
            "heldout_class_coverage": 0.15,
            "heldout_precision": 0.50,
            "valid_heldout": True,
        },
    ]
    by_fold_df = pd.DataFrame(by_fold_rows)

    def _agg(rule: str, folds_present: int, stable: bool) -> dict[str, object]:
        sub = by_fold_df.loc[by_fold_df["rule"] == rule]
        return {
            "rule": rule,
            "antecedent": sub["antecedent"].iloc[0],
            "consequent": sub["consequent"].iloc[0],
            "folds_present": folds_present,
            "recurrence_percent": 100.0 * folds_present / 3,
            "stable": stable,
            "mean_training_support": float(sub["training_support"].dropna().mean()),
            "mean_training_confidence": float(sub["training_confidence"].dropna().mean()),
            "mean_training_lift": float(sub["training_lift"].dropna().mean()),
            "mean_training_class_coverage": float(sub["training_class_coverage"].dropna().mean()),
            "mean_heldout_support": float(sub["heldout_support"].dropna().mean()),
            "mean_heldout_confidence": float(sub["heldout_confidence"].dropna().mean()),
            "mean_heldout_lift": float(sub["heldout_lift"].dropna().mean()),
            "mean_heldout_class_coverage": float(sub["heldout_class_coverage"].dropna().mean()),
            "mean_heldout_precision": float(sub["heldout_precision"].dropna().mean()),
        }

    top_rules_df = pd.DataFrame(
        [
            _agg(rule_a, folds_present=3, stable=True),
            _agg(rule_b, folds_present=1, stable=True),
            _agg(rule_c, folds_present=1, stable=False),
        ]
    )
    return top_rules_df, by_fold_df


def test_selection_keeps_first_stable_rule_and_skips_unstable_activity() -> None:
    top_rules_df, by_fold_df = _make_synthetic_tables()
    result_df, skipped, audit_records = select_and_summarize_rules(
        top_rules_df=top_rules_df,
        by_fold_df=by_fold_df,
        activities=("alpha", "beta"),
        total_folds=3,
    )

    assert list(result_df["activity"]) == ["alpha"]
    assert skipped == ["beta"]
    assert result_df["rule"].iloc[0] == "IF feat_a=high THEN activity=alpha"
    assert "explanation" not in result_df.columns
    assert "explanation" not in audit_records[0]


def test_spreads_use_only_valid_heldout_rows_and_match_top_rules_means() -> None:
    top_rules_df, by_fold_df = _make_synthetic_tables()
    result_df, _, _ = select_and_summarize_rules(
        top_rules_df=top_rules_df,
        by_fold_df=by_fold_df,
        activities=("alpha",),
        total_folds=3,
    )
    row = result_df.iloc[0]

    assert row["folds_present"] == 3
    assert row["n_valid_heldout_folds"] == 2
    assert np.isclose(row["valid_heldout_precision_mean"], 0.60)
    assert np.isclose(row["valid_heldout_precision_std"], np.std([0.50, 0.70], ddof=1))
    assert np.isclose(row["valid_heldout_precision_min"], 0.50)
    assert np.isclose(row["valid_heldout_precision_max"], 0.70)

    # Invalid fold has heldout_class_coverage=0.0; valid-only spread must exclude it.
    assert np.isclose(row["valid_heldout_class_coverage_mean"], 0.30)
    assert np.isclose(row["valid_heldout_class_coverage_min"], 0.20)
    assert np.isclose(row["valid_heldout_class_coverage_max"], 0.40)
    # Overall mean matches arm_top_rules.csv across all 3 folds (mean of 0.20, 0.40, 0.0).
    assert np.isclose(row["mean_heldout_class_coverage"], 0.20)


def test_mean_mismatch_raises_value_error() -> None:
    top_rules_df, by_fold_df = _make_synthetic_tables()
    top_rules_df.loc[0, "mean_heldout_precision"] = 0.999

    with pytest.raises(ValueError, match="Mean mismatch"):
        select_and_summarize_rules(
            top_rules_df=top_rules_df,
            by_fold_df=by_fold_df,
            activities=("alpha",),
            total_folds=3,
        )


@pytest.mark.parametrize(
    ("folds_present", "expected"),
    [
        (15, "highly recurrent"),
        (14, "highly recurrent"),
        (13, "recurrent"),
        (10, "recurrent"),
        (9, "not recurrent"),
        (0, "not recurrent"),
    ],
)
def test_stability_status_cutoffs(folds_present: int, expected: str) -> None:
    assert describe_stability_status(folds_present) == expected
