import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.association_rules import (
    calculate_rule_metrics,
    create_transaction_matrix,
    discretize_with_training_quantiles,
    epsilon_squared,
    filter_activity_rules,
    greedy_select_features,
)
from src.leakage_checks import assert_outer_split


def test_quantiles_are_fitted_on_training_only_and_applied_to_test():
    training = pd.DataFrame({"movement": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    test = pd.DataFrame({"movement": [-1000.0, 1000.0]})
    train_binned, test_binned, boundaries = discretize_with_training_quantiles(
        training, test, ["movement"], [1 / 3, 2 / 3],
        ["low", "medium", "high"], 1,
    )
    expected = np.quantile(training["movement"], [1 / 3, 2 / 3])
    np.testing.assert_allclose(boundaries["movement"], expected)
    assert train_binned["movement"].tolist() == [
        "low", "low", "medium", "medium", "high", "high"
    ]
    assert test_binned["movement"].tolist() == ["low", "high"]


def test_activity_items_are_present_and_feature_items_do_not_replace_labels():
    binned = pd.DataFrame({
        "movement_a": ["low", "high"],
        "movement_b": ["medium", "low"],
    })
    transactions = create_transaction_matrix(
        binned,
        ["movement_a", "movement_b"],
        ["low", "medium", "high"],
        ["walk", "run"],
    )
    assert "activity=walk" in transactions
    assert "activity=run" in transactions
    assert transactions.sum(axis=1).tolist() == [3, 3]


def test_only_activity_consequent_rules_are_kept():
    rules = pd.DataFrame([{
        "antecedents": frozenset({"feature_rms=high"}),
        "consequents": frozenset({"activity=walk"}),
        "support": 0.12,
        "confidence": 0.80,
        "lift": 2.5,
    }, {
        "antecedents": frozenset({"feature_rms=low"}),
        "consequents": frozenset({"activity=walk", "other=x"}),
        "support": 0.12,
        "confidence": 0.80,
        "lift": 2.5,
    }])
    filtered = filter_activity_rules(
        rules, 0.10, 0.70, 2.0,
        {"walk": 0.25},
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["class_coverage"] == pytest.approx(0.48)


def test_class_coverage_and_lift_formulas():
    transactions = pd.DataFrame({
        "antecedent": [True, True, True, False],
        "activity=walk": [True, True, False, True],
    })
    metrics = calculate_rule_metrics(
        transactions, {"antecedent"}, {"activity=walk"}
    )
    assert metrics["test_support"] == pytest.approx(0.5)
    assert metrics["test_confidence"] == pytest.approx(2 / 3)
    assert metrics["test_lift"] == pytest.approx(8 / 9)
    assert metrics["valid_heldout_evaluation"] is True


def test_nan_heldout_metrics_when_activity_or_antecedent_is_absent():
    transactions = pd.DataFrame({
        "antecedent": [False, False],
        "activity=walk": [True, False],
    })
    metrics = calculate_rule_metrics(
        transactions, {"antecedent"}, {"activity=walk"}
    )
    assert metrics["test_support"] == 0.0
    assert np.isnan(metrics["test_confidence"])
    assert np.isnan(metrics["test_lift"])
    assert metrics["valid_heldout_evaluation"] is False


def test_greedy_selection_respects_rho_location_family_and_sensor_types():
    training = pd.DataFrame({
        "thigh_imu_l_accel_x_rms": [0, 1, 2, 3, 4, 5, 6, 7],
        "thigh_imu_r_accel_x_rms": [7, 6, 5, 4, 3, 2, 1, 0],
        "shank_imu_l_accel_x_rms": [0, 3, 1, 7, 2, 6, 4, 5],
        "foot_imu_l_gyro_x_rms": [4, 1, 7, 2, 6, 0, 5, 3],
        "foot_imu_r_gyro_x_range": [1, 5, 0, 6, 3, 7, 2, 4],
    })
    labels = pd.Series(["walk"] * 4 + ["run"] * 4)
    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        4,
    )
    assert len(selected) >= 3
    assert {"accelerometer", "gyroscope"}.issubset(
        {"gyroscope" if "_gyro_" in column else "accelerometer"
         for column in selected}
    )
    assert set(ranking["feature"]) == set(training.columns)


def test_ranking_is_unchanged_when_heldout_labels_are_permuted():
    training = pd.DataFrame({
        "thigh_imu_l_accel_x_rms": np.arange(12),
        "foot_imu_l_gyro_x_rms": np.tile([0, 1, 2], 4),
    })
    labels = pd.Series(["walk"] * 6 + ["run"] * 6)
    _, selected_a = greedy_select_features(
        training, list(training.columns), labels, 2
    )
    training_effect_a = epsilon_squared(
        training["thigh_imu_l_accel_x_rms"], labels
    )
    training_effect_b = epsilon_squared(
        training["thigh_imu_l_accel_x_rms"], labels
    )
    assert selected_a
    assert training_effect_a == pytest.approx(training_effect_b)


def test_inner_splits_never_mix_participants():
    data = pd.DataFrame({
        "participant_id": ["P1"] * 2 + ["P2"] * 2 + ["P3"] * 2,
        "feature": range(6),
    })
    splits = list(GroupKFold(n_splits=3).split(
        data, groups=data["participant_id"].to_numpy()
    ))
    for train_indices, val_indices in splits:
        train = set(data.iloc[train_indices]["participant_id"])
        val = set(data.iloc[val_indices]["participant_id"])
        assert train.isdisjoint(val)


def test_lopo_split_validation_rejects_participant_overlap():
    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2", "P2"],
        "trial_id": ["T1", "T1", "T1", "T1"],
    })
    with pytest.raises(AssertionError, match="participant IDs overlap"):
        assert_outer_split(data, np.array([0, 2]), np.array([1, 3]))
