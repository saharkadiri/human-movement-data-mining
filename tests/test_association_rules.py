"""Focused tests for helper functions used by the Association Rules notebook."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.leakage_checks import assert_outer_split


NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "07_association_rules.ipynb"
)


def load_notebook_helpers():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    helper_names = {
        "discretize_with_training_quantiles",
        "create_transaction_matrix",
        "filter_rules_by_thresholds",
        "mine_training_rules",
        "calculate_rule_metrics",
    }
    helper_nodes = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell.get("source", [])), filename=str(NOTEBOOK_PATH))
        helper_nodes.extend(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in helper_names
        )

    found_names = {node.name for node in helper_nodes}
    assert found_names == helper_names
    namespace = {
        "np": np,
        "pd": pd,
        "fpgrowth": fpgrowth,
        "association_rules": association_rules,
    }
    module = ast.Module(body=helper_nodes, type_ignores=[])
    exec(compile(module, str(NOTEBOOK_PATH), "exec"), namespace)
    return namespace


HELPERS = load_notebook_helpers()


def test_quantiles_are_fitted_on_training_values_and_applied_to_heldout_values():
    training = pd.DataFrame({"movement": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    heldout = pd.DataFrame({"movement": [-1000.0, 1000.0]})

    training_binned, heldout_binned, boundaries = (
        HELPERS["discretize_with_training_quantiles"](
            training,
            heldout,
            ["movement"],
            [1 / 3, 2 / 3],
            ["low", "medium", "high"],
            fold_number=1,
        )
    )

    expected_cuts = np.quantile(training["movement"], [1 / 3, 2 / 3])
    np.testing.assert_allclose(boundaries["movement"], expected_cuts)
    assert training_binned["movement"].tolist() == [
        "low", "low", "medium", "medium", "high", "high"
    ]
    assert heldout_binned["movement"].tolist() == ["low", "high"]


def test_quantile_discretization_rejects_non_distinct_training_bins():
    training = pd.DataFrame({"movement": [1.0, 1.0, 1.0, 2.0]})
    heldout = pd.DataFrame({"movement": [1.5]})

    with pytest.raises(ValueError, match="do not define"):
        HELPERS["discretize_with_training_quantiles"](
            training,
            heldout,
            ["movement"],
            [1 / 3, 2 / 3],
            ["low", "medium", "high"],
            fold_number=2,
        )


def test_transactions_include_only_selected_feature_levels():
    binned = pd.DataFrame(
        {
            "movement_a": ["low", "high"],
            "movement_b": ["medium", "low"],
            "participant_id": ["P1", "P2"],
            "trial_id": ["T1", "T2"],
            "activity_label": ["walk", "run"],
        }
    )

    transactions = HELPERS["create_transaction_matrix"](
        binned,
        ["movement_a", "movement_b"],
        ["low", "medium", "high"],
    )

    assert transactions.columns.tolist() == [
        f"movement_{feature}={level}"
        for feature in ["a", "b"]
        for level in ["low", "medium", "high"]
    ]
    assert all(pd.api.types.is_bool_dtype(dtype) for dtype in transactions.dtypes)
    assert transactions.sum(axis=1).tolist() == [2, 2]
    assert not any(
        column.startswith(("participant_id=", "trial_id=", "activity_label="))
        for column in transactions.columns
    )


def test_transaction_creation_rejects_rows_without_one_level_per_feature():
    binned = pd.DataFrame({"movement_a": ["low", "unknown"]})

    with pytest.raises(ValueError, match="exactly one level"):
        HELPERS["create_transaction_matrix"](
            binned,
            ["movement_a"],
            ["low", "medium", "high"],
        )


def test_lopo_split_validation_rejects_participant_overlap():
    data = pd.DataFrame(
        {
            "participant_id": ["P1", "P1", "P2", "P2"],
            "trial_id": ["T1", "T1", "T1", "T1"],
        }
    )

    with pytest.raises(AssertionError, match="participant IDs overlap"):
        assert_outer_split(data, np.array([0, 2]), np.array([1, 3]))

    assert_outer_split(data, np.array([0, 1]), np.array([2, 3]))


def test_rule_mining_call_uses_training_transactions_only():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    settings_cell = next(
        cell for cell in notebook["cells"]
        if cell.get("id") == "arm-data-and-features"
    )
    settings_tree = ast.parse("".join(settings_cell["source"]))
    threshold_values = {
        target.id: ast.literal_eval(node.value)
        for node in settings_tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id in {"MIN_SUPPORT", "MIN_CONFIDENCE", "MIN_LIFT"}
    }
    assert threshold_values == {
        "MIN_SUPPORT": 0.05,
        "MIN_CONFIDENCE": 0.60,
        "MIN_LIFT": 1.00,
    }

    mining_cell = next(
        cell for cell in notebook["cells"]
        if cell.get("id") == "arm-fold-mining"
    )
    tree = ast.parse("".join(mining_cell["source"]))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "mine_training_rules"
    ]

    assert len(calls) == 1
    assert isinstance(calls[0].args[0], ast.Name)
    assert calls[0].args[0].id == "train_transactions"
    mining_kwargs = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    assert isinstance(mining_kwargs["min_lift"], ast.Name)
    assert mining_kwargs["min_lift"].id == "MIN_LIFT"
    assert "test_transactions" not in {
        node.id for node in ast.walk(calls[0]) if isinstance(node, ast.Name)
    }
    association_rule_calls = [
        node for node in ast.walk(settings_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "association_rules"
    ]
    assert len(association_rule_calls) == 1
    association_kwargs = {
        keyword.arg: keyword.value for keyword in association_rule_calls[0].keywords
    }
    assert ast.literal_eval(association_kwargs["metric"]) == "confidence"
    assert isinstance(association_kwargs["min_threshold"], ast.Name)
    assert association_kwargs["min_threshold"].id == "min_confidence"
    threshold_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_threshold_experiment_table"
    ]
    assert len(threshold_calls) == 1
    assert isinstance(threshold_calls[0].args[0], ast.Name)
    assert threshold_calls[0].args[0].id == "candidate_rules"
    assert "test_transactions" not in {
        node.id for node in ast.walk(threshold_calls[0]) if isinstance(node, ast.Name)
    }


def test_rule_thresholds_filter_on_support_confidence_and_lift():
    rules = pd.DataFrame({
        "support": [0.04, 0.06, 0.08, 0.10],
        "confidence": [0.80, 0.55, 0.75, 0.90],
        "lift": [1.50, 1.80, 0.90, 2.20],
    })

    filtered = HELPERS["filter_rules_by_thresholds"](
        rules,
        min_support=0.05,
        min_confidence=0.60,
        min_lift=1.00,
    )

    assert filtered.index.tolist() == [3]
    assert (filtered["support"] >= 0.05).all()
    assert (filtered["confidence"] >= 0.60).all()
    assert (filtered["lift"] >= 1.00).all()


def test_rule_metrics_match_contingency_counts():
    transactions = pd.DataFrame(
        {
            "antecedent": [True, True, True, False],
            "consequent": [True, True, False, True],
        }
    )

    metrics = HELPERS["calculate_rule_metrics"](
        transactions,
        {"antecedent"},
        {"consequent"},
    )

    assert metrics["test_support"] == pytest.approx(0.5)
    assert metrics["test_confidence"] == pytest.approx(2 / 3)
    assert metrics["test_lift"] == pytest.approx(8 / 9)
    assert metrics["valid_heldout_evaluation"] is True


def test_rule_metrics_mark_unobserved_antecedents_invalid():
    transactions = pd.DataFrame(
        {
            "antecedent": [False, False],
            "consequent": [True, False],
        }
    )

    metrics = HELPERS["calculate_rule_metrics"](
        transactions,
        {"antecedent"},
        {"consequent"},
    )

    assert metrics["test_support"] == 0.0
    assert np.isnan(metrics["test_confidence"])
    assert np.isnan(metrics["test_lift"])
    assert metrics["valid_heldout_evaluation"] is False
