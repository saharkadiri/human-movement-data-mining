import numpy as np
import pandas as pd
import pytest

from src.association_rules_plots import (
    THRESHOLD_PLOT_FILENAMES,
    build_threshold_experiment_table,
    save_threshold_selection_plots,
)


def _candidate_rules():
    return pd.DataFrame({
        "support": [0.03, 0.06, 0.10, 0.12],
        "confidence": [0.80, 0.55, 0.75, 0.90],
        "lift": [1.50, 1.80, 0.90, 2.20],
    })


def test_threshold_experiment_applies_all_three_minimums_using_one_rule_grid():
    experiments = build_threshold_experiment_table(
        _candidate_rules(),
        fold=2,
        support_thresholds=[0.02, 0.05, 0.10],
        confidence_thresholds=[0.50, 0.60, 0.80],
        lift_thresholds=[1.0, 1.5, 2.0],
        min_support=0.05,
        min_confidence=0.60,
        min_lift=1.0,
    )

    support_selected = experiments.loc[
        (experiments["threshold_name"] == "support")
        & (experiments["threshold"] == 0.05)
    ].iloc[0]
    assert support_selected["n_rules"] == 1
    assert support_selected["mean_training_support"] == pytest.approx(0.12)
    assert support_selected["mean_training_confidence"] == pytest.approx(0.90)
    assert support_selected["mean_training_lift"] == pytest.approx(2.20)

    confidence_selected = experiments.loc[
        (experiments["threshold_name"] == "confidence")
        & (experiments["threshold"] == 0.60)
    ].iloc[0]
    lift_selected = experiments.loc[
        (experiments["threshold_name"] == "lift")
        & (experiments["threshold"] == 1.0)
    ].iloc[0]
    assert confidence_selected["n_rules"] == 1
    assert lift_selected["n_rules"] == 1
    assert set(experiments["fold"]) == {2}


def test_threshold_experiment_handles_empty_or_undefined_rule_metrics():
    empty = build_threshold_experiment_table(
        pd.DataFrame(),
        fold=1,
        support_thresholds=[0.05],
        confidence_thresholds=[0.60],
        lift_thresholds=[1.0],
        min_support=0.05,
        min_confidence=0.60,
        min_lift=1.0,
    )
    assert len(empty) == 3
    assert empty["n_rules"].eq(0).all()
    assert empty["mean_training_lift"].isna().all()

    rules = _candidate_rules().copy()
    rules.loc[0, "lift"] = np.inf
    filtered = build_threshold_experiment_table(
        rules,
        fold=1,
        support_thresholds=[0.05],
        confidence_thresholds=[0.60],
        lift_thresholds=[1.0],
        min_support=0.05,
        min_confidence=0.60,
        min_lift=1.0,
    )
    assert filtered.loc[filtered["threshold_name"] == "lift", "n_rules"].iloc[0] == 1


def test_threshold_plots_save_exactly_three_files(tmp_path):
    rows = []
    for fold in (1, 2):
        rows.extend([
            {
                "fold": fold,
                "threshold_name": name,
                "threshold": threshold,
                "selected_threshold": selected,
                "n_rules": 10 - index,
                "mean_training_support": 0.1 + index * 0.01,
                "mean_training_confidence": 0.6 + index * 0.02,
                "mean_training_lift": 1.2 + index * 0.1,
            }
            for name, thresholds, selected in (
                ("support", [0.02, 0.05, 0.1], 0.05),
                ("confidence", [0.4, 0.6, 0.8], 0.6),
                ("lift", [1.0, 1.5, 2.0], 1.0),
            )
            for index, threshold in enumerate(thresholds)
        ])
    experiments = pd.DataFrame(rows)

    outputs = save_threshold_selection_plots(experiments, tmp_path)

    assert set(outputs) == set(THRESHOLD_PLOT_FILENAMES.values())
    assert {path.name for path in tmp_path.glob("*.png")} == set(
        THRESHOLD_PLOT_FILENAMES.values()
    )
    assert all(path.is_file() for path in outputs.values())


def test_threshold_experiment_requires_selected_values_in_candidate_grids():
    with pytest.raises(ValueError, match="Selected minimum support"):
        build_threshold_experiment_table(
            _candidate_rules(),
            fold=1,
            support_thresholds=[0.02, 0.10],
            confidence_thresholds=[0.60],
            lift_thresholds=[1.0],
            min_support=0.05,
            min_confidence=0.60,
            min_lift=1.0,
        )
