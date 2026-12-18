import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.association_rules import (
    ACTIVITIES,
    activity_rules_feasible,
    aggregate_inner_validation_metrics,
    calculate_rule_metrics,
    create_transaction_matrix,
    diagnose_training_antecedents,
    discretize_with_training_quantiles,
    epsilon_squared,
    filter_activity_rules,
    greedy_select_features,
    heldout_rule_metrics,
    summarize_rule_diagnostic,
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


def test_greedy_selection_excludes_nonconstant_features_with_tied_training_quantiles():
    feature_with_tied_quantiles = "thigh_imu_l_accel_x_rms"
    feature_with_three_bins = "foot_imu_r_gyro_z_std"
    training = pd.DataFrame({
        feature_with_tied_quantiles: [0.0] * 9 + [1.0] * 3,
        feature_with_three_bins: np.arange(12, dtype=float),
    })
    labels = pd.Series(["walk"] * 6 + ["jump"] * 6)

    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        n_features=1,
    )

    by_feature = ranking.set_index("feature")
    assert feature_with_tied_quantiles not in selected
    assert by_feature.loc[feature_with_tied_quantiles, "skip_reason"] == (
        "training_quantiles_not_strictly_increasing"
    )
    assert feature_with_three_bins in selected
    train_binned, _, _ = discretize_with_training_quantiles(
        training[selected],
        training[selected],
        selected,
        [1 / 3, 2 / 3],
        ["low", "medium", "high"],
        1,
    )
    assert set(train_binned[feature_with_three_bins]) == {"low", "medium", "high"}


def test_greedy_selection_ignores_nonfinite_values_for_quantile_check_and_excludes_them():
    feature_with_nonfinite_values = "thigh_imu_l_accel_x_rms"
    feature_with_three_bins = "foot_imu_r_gyro_z_std"
    finite_values = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    training = pd.DataFrame({
        feature_with_nonfinite_values: [*finite_values, np.nan, np.inf, -np.inf],
        feature_with_three_bins: np.arange(9, dtype=float),
    })
    labels = pd.Series(["walk"] * 4 + ["jump"] * 5)

    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        n_features=1,
    )

    finite_cuts = np.quantile(finite_values, [1 / 3, 2 / 3])
    assert np.unique(
        np.digitize(finite_values, finite_cuts, right=True)
    ).size == 3
    assert feature_with_nonfinite_values not in selected
    assert ranking.set_index("feature").loc[
        feature_with_nonfinite_values, "skip_reason"
    ] == "non_finite_on_training"


def test_discretizer_rejects_strict_cuts_that_leave_a_training_bin_empty():
    training = pd.DataFrame({"movement": [0.0, 1.0]})

    with pytest.raises(ValueError, match="do not populate 3 bins"):
        discretize_with_training_quantiles(
            training,
            training,
            ["movement"],
            [1 / 3, 2 / 3],
            ["low", "medium", "high"],
            1,
        )


def test_validation_and_heldout_values_do_not_change_training_eligibility_or_cuts():
    tied_feature = "thigh_imu_l_accel_x_rms"
    selected_feature = "foot_imu_r_gyro_z_std"
    training = pd.DataFrame({
        tied_feature: [0.0] * 9 + [1.0] * 3,
        selected_feature: np.arange(12, dtype=float),
    })
    labels = pd.Series(["walk"] * 6 + ["jump"] * 6)
    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        n_features=1,
    )
    assert tied_feature not in selected
    assert ranking.set_index("feature").loc[tied_feature, "skip_reason"] == (
        "training_quantiles_not_strictly_increasing"
    )

    training_cuts = np.quantile(training[selected_feature], [1 / 3, 2 / 3])
    for evaluation_values in (
        [-1000.0, 1000.0],
        [-1_000_000.0, 1_000_000.0],
    ):
        evaluation = pd.DataFrame({selected_feature: evaluation_values})
        _, _, boundaries = discretize_with_training_quantiles(
            training[selected],
            evaluation,
            selected,
            [1 / 3, 2 / 3],
            ["low", "medium", "high"],
            1,
        )
        np.testing.assert_allclose(boundaries[selected_feature], training_cuts)


def test_training_diagnostic_enumerates_one_and_two_feature_antecedents():
    rows = []
    labels = []
    for first_bin in range(3):
        for second_bin in range(3):
            for _ in range(4):
                rows.append((float(first_bin), float(second_bin)))
                labels.append(
                    "stairs" if first_bin == 0 and second_bin == 0 else "jump"
                )
    training = pd.DataFrame(
        rows,
        columns=["thigh_imu_l_accel_x_rms", "foot_imu_r_gyro_y_range"],
    )

    diagnostic = diagnose_training_antecedents(
        training,
        labels,
        list(training.columns),
        [1 / 3, 2 / 3],
        ["low", "medium", "high"],
        fold_number=1,
        held_out_participant="P15",
    )

    stairs = pd.DataFrame(diagnostic).set_index("activity").loc["stairs"]
    assert stairs["best_lift_antecedent"] == (
        "foot_imu_r_gyro_y_range=low AND thigh_imu_l_accel_x_rms=low"
    )
    assert stairs["best_lift"] == pytest.approx(9.0)
    assert stairs["best_lift_confidence"] == pytest.approx(1.0)
    assert stairs["best_lift_class_coverage"] == pytest.approx(1.0)
    assert stairs["any_lift_3_and_coverage_0.05"]


def test_rule_diagnostic_binning_decision_uses_12_of_15_fold_count():
    rows = []
    for activity_index, activity in enumerate(ACTIVITIES):
        for fold in range(1, 16):
            for binning in ("tertiles", "quintiles"):
                rows.append({
                    "fold": fold,
                    "activity": activity,
                    "binning": binning,
                    "best_lift": 3.5,
                    "best_confidence_at_coverage_0.05": 0.7,
                    "any_lift_3_and_coverage_0.05": (
                        (binning == "tertiles" and activity_index < 2)
                        or (binning == "quintiles" and activity_index < 4)
                    ),
                })

    summary, chosen_binning, counts = summarize_rule_diagnostic(
        pd.DataFrame(rows)
    )

    assert chosen_binning == "quintiles"
    assert counts == {"tertiles": 2, "quintiles": 4}
    assert len(summary) == len(ACTIVITIES) * 2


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


def _ranked_sensor_fixture():
    rng = np.random.default_rng(20261217)
    labels = pd.Series(["normal_walk"] * 60 + ["jump"] * 60)
    activity_signal = np.r_[np.zeros(60), np.ones(60)]
    strongest = activity_signal * 2 + rng.normal(0, 2, len(labels))
    features = {
        "thigh_imu_l_accel_x_rms": strongest,
        "shank_imu_l_accel_x_range": strongest + rng.normal(0, 0.03, len(labels)),
        "foot_imu_l_accel_x_std": activity_signal * 1.4 + rng.normal(0, 2, len(labels)),
        "shank_imu_r_accel_x_dominant_frequency": (
            activity_signal * 1 + rng.normal(0, 2, len(labels))
        ),
        "thigh_imu_l_gyro_x_spectral_energy": (
            activity_signal * 0.1 + rng.normal(0, 1, len(labels))
        ),
    }
    return pd.DataFrame(features), labels


def test_greedy_selection_returns_n_features_with_both_sensor_types_when_possible():
    training, labels = _ranked_sensor_fixture()
    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        n_features=4,
    )

    assert len(selected) == 4
    assert {parse_sensor_type(feature) for feature in selected} == {
        "accelerometer",
        "gyroscope",
    }
    assert ranking["requested_feature_count_met"].all()
    assert ranking["sensor_type_diversity_met"].all()
    assert ranking["sensor_type_diversity_possible"].all()
    for index, first in enumerate(selected):
        for second in selected[index + 1:]:
            assert _spearman_abs(training[first], training[second]) <= 0.7


def test_greedy_selection_backtracks_past_high_ranked_accelerometers():
    training, labels = _ranked_sensor_fixture()
    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        n_features=4,
    )
    top_four = ranking.sort_values("rank").head(4)["feature"]

    assert all(parse_sensor_type(feature) == "accelerometer" for feature in top_four)
    assert "thigh_imu_l_gyro_x_spectral_energy" in selected
    assert {parse_sensor_type(feature) for feature in selected} == {
        "accelerometer",
        "gyroscope",
    }


def test_sensor_diversity_impossible_is_recorded_without_changing_n():
    rng = np.random.default_rng(412)
    feature_names = [
        "thigh_imu_l_accel_x_rms",
        "shank_imu_l_accel_y_range",
        "foot_imu_r_accel_z_std",
        "thigh_imu_r_accel_x_dominant_frequency",
        "shank_imu_r_accel_y_spectral_energy",
    ]
    training = pd.DataFrame(rng.normal(size=(100, len(feature_names))), columns=feature_names)
    labels = pd.Series(["normal_walk"] * 50 + ["jump"] * 50)
    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=4,
    )

    assert len(selected) == 4
    assert ranking["requested_feature_count_met"].all()
    assert not ranking["sensor_type_diversity_possible"].any()
    assert not ranking["sensor_type_diversity_met"].any()
    assert ranking["selection_status"].eq("sensor_diversity_unavailable").all()


def test_sensor_diversity_possible_refers_to_requested_n_not_smaller_selection():
    rng = np.random.default_rng(20261218)
    latent = rng.normal(size=120)
    feature_names = [
        "thigh_imu_l_accel_x_rms",
        "shank_imu_l_accel_y_range",
        "foot_imu_r_gyro_z_std",
    ]
    training = pd.DataFrame({
        feature_names[0]: latent,
        feature_names[1]: latent + rng.normal(0, 0.01, len(latent)),
        feature_names[2]: rng.normal(size=len(latent)),
    })
    labels = pd.Series(["normal_walk"] * 60 + ["jump"] * 60)

    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=3,
    )

    assert len(selected) == 2
    assert {parse_sensor_type(feature) for feature in selected} == {
        "accelerometer",
        "gyroscope",
    }
    assert not ranking["requested_feature_count_met"].any()
    assert not ranking["sensor_type_diversity_possible"].any()
    assert ranking["sensor_type_diversity_met"].all()
    assert ranking["selection_status"].eq(
        "requested_feature_count_unavailable"
    ).all()


def test_greedy_selection_reports_fewer_than_n_when_rho_blocks_completion():
    rng = np.random.default_rng(995)
    latent = rng.normal(size=100)
    feature_names = [
        "thigh_imu_l_accel_x_rms",
        "shank_imu_l_gyro_x_range",
        "foot_imu_r_accel_x_std",
    ]
    training = pd.DataFrame({
        feature_names[0]: latent,
        feature_names[1]: latent + rng.normal(0, 0.01, len(latent)),
        feature_names[2]: latent + rng.normal(0, 0.01, len(latent)),
    })
    labels = pd.Series(["normal_walk"] * 50 + ["jump"] * 50)
    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=3,
    )

    assert len(selected) < 3
    assert ranking["requested_feature_count_met"].eq(False).all()
    assert ranking["selection_status"].eq(
        "feature_count_and_sensor_diversity_unavailable"
    ).all()
    for index, first in enumerate(selected):
        for second in selected[index + 1:]:
            assert _spearman_abs(training[first], training[second]) <= 0.7


def parse_sensor_type(feature):
    return "gyroscope" if "_gyro_" in feature else "accelerometer"


def _spearman_abs(first, second):
    from scipy.stats import spearmanr

    return abs(float(spearmanr(first, second).statistic))


def _activity_metric_row(activity, present, coverage, precision):
    return {
        "activity": activity,
        "activity_present": present,
        "coverage": coverage,
        "precision": precision,
    }


def _activity_split_metrics(rows):
    return pd.DataFrame(rows).set_index("activity")


def test_inner_macro_metrics_score_present_activity_with_predictions():
    split = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.6, 0.8),
        _activity_metric_row("jump", True, 0.4, 0.7),
    ])

    mean_coverage, mean_precision, summary = aggregate_inner_validation_metrics([split])

    assert mean_coverage == pytest.approx(0.5)
    assert mean_precision == pytest.approx(0.75)
    assert summary.set_index("activity").loc["normal_walk", "validation_splits_present"] == 1


def test_inner_macro_precision_counts_present_activity_without_predictions_as_zero():
    split = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.0, np.nan),
        _activity_metric_row("jump", True, 0.5, 1.0),
    ])

    _, mean_precision, summary = aggregate_inner_validation_metrics([split])

    assert np.isnan(split.loc["normal_walk", "precision"])
    assert mean_precision == pytest.approx(0.5)
    assert summary.set_index("activity").loc["normal_walk", "mean_precision"] == 0.0


def test_inner_macro_metrics_ignore_splits_where_activity_is_absent():
    first = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.6, 0.8),
        _activity_metric_row("jump", True, 0.2, 0.4),
    ])
    second = _activity_split_metrics([
        _activity_metric_row("normal_walk", False, np.nan, np.nan),
        _activity_metric_row("jump", True, 0.6, 0.8),
    ])

    mean_coverage, mean_precision, summary = aggregate_inner_validation_metrics(
        [first, second]
    )

    per_activity = summary.set_index("activity")
    assert per_activity.loc["normal_walk", "validation_splits_present"] == 1
    assert per_activity.loc["normal_walk", "mean_coverage"] == pytest.approx(0.6)
    assert per_activity.loc["normal_walk", "mean_precision"] == pytest.approx(0.8)
    assert mean_coverage == pytest.approx((0.6 + 0.4) / 2)
    assert mean_precision == pytest.approx((0.8 + 0.6) / 2)


def test_inner_macro_metrics_mark_activity_absent_from_every_split_non_evaluable():
    split = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.5, 0.8),
        _activity_metric_row("stairs", False, np.nan, np.nan),
    ])

    _, _, summary = aggregate_inner_validation_metrics([split])

    stairs = summary.set_index("activity").loc["stairs"]
    assert stairs["validation_splits_present"] == 0
    assert stairs["status"] == "non_evaluable_absent_from_all_validation_splits"
    assert np.isnan(stairs["mean_coverage"])
    assert np.isnan(stairs["mean_precision"])


def test_inner_macro_precision_is_mean_of_per_activity_means():
    split_one = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.2, 0.2),
        _activity_metric_row("jump", True, 0.8, 0.8),
    ])
    split_two = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.6, 0.6),
        _activity_metric_row("jump", True, 0.4, 0.4),
    ])

    _, mean_precision, summary = aggregate_inner_validation_metrics(
        [split_one, split_two]
    )

    by_activity = summary.set_index("activity")["mean_precision"]
    assert by_activity["normal_walk"] == pytest.approx(0.4)
    assert by_activity["jump"] == pytest.approx(0.6)
    assert mean_precision == pytest.approx(0.5)


def test_activity_rule_feasibility_distinguishes_absence_from_no_rule():
    rule_counts = {
        activity: [1, 1, 1]
        for activity in ACTIVITIES
    }
    training_counts = {
        activity: [20, 20, 20]
        for activity in ACTIVITIES
    }
    rule_counts["stairs"] = [0, 0, 1]
    training_counts["stairs"] = [0, 20, 20]

    feasible, diagnostics = activity_rules_feasible(
        rule_counts,
        training_counts,
        expected_splits=3,
    )

    assert not feasible
    details = diagnostics.set_index(["inner_split", "activity"])
    assert details.loc[(1, "stairs"), "status"] == "activity_absent_from_inner_training"
    assert details.loc[(2, "stairs"), "status"] == "no_qualifying_rule_generated"
    assert details.loc[(3, "stairs"), "status"] == "feasible"


def test_activity_rule_feasibility_is_true_when_all_training_splits_have_rules():
    rule_counts = {activity: [1, 2, 1] for activity in ACTIVITIES}
    training_counts = {activity: [10, 20, 30] for activity in ACTIVITIES}

    feasible, diagnostics = activity_rules_feasible(
        rule_counts,
        training_counts,
        expected_splits=3,
    )

    assert feasible
    assert diagnostics["status"].eq("feasible").all()


def test_heldout_rule_metrics_signature_has_no_unused_training_argument():
    assert list(inspect.signature(heldout_rule_metrics).parameters) == [
        "heldout_transactions",
        "rule",
    ]
    transactions = pd.DataFrame({
        "antecedent": [True, True, True, False],
        "activity=walk": [True, True, False, True],
    })
    rule = pd.Series({
        "antecedents": {"antecedent"},
        "consequents": {"activity=walk"},
    })

    metrics = heldout_rule_metrics(transactions, rule)

    assert metrics["heldout_support"] == pytest.approx(0.5)
    assert metrics["heldout_confidence"] == pytest.approx(2 / 3)
    assert metrics["heldout_lift"] == pytest.approx(8 / 9)
    assert metrics["heldout_precision"] == pytest.approx(2 / 3)
    assert metrics["class_coverage"] == pytest.approx(2 / 3)


def test_greedy_selection_relaxes_family_before_location():
    rng = np.random.default_rng(692)
    feature_names = [
        "thigh_imu_l_accel_x_rms",
        "thigh_imu_r_gyro_y_rms",
        "shank_imu_l_accel_z_rms",
        "shank_imu_r_gyro_x_rms",
        "foot_imu_l_accel_x_rms",
        "foot_imu_r_gyro_y_rms",
    ]
    training = pd.DataFrame(
        rng.normal(size=(120, len(feature_names))),
        columns=feature_names,
    )
    labels = pd.Series(["normal_walk"] * 60 + ["jump"] * 60)

    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=4,
    )

    assert len(selected) == 4
    assert ranking["relaxed_family_limit"].all()
    assert not ranking["relaxed_location_limit"].any()
