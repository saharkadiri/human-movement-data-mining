import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.association_rules import (
    ACTIVITIES,
    LEVELS,
    QUANTILES,
    activity_rules_feasible,
    add_option_feasibility,
    aggregate_inner_validation_metrics,
    build_item_stability,
    calculate_rule_metrics,
    choose_fallback_option,
    choose_inner_option,
    choose_inner_option_with_fixed_n,
    create_transaction_matrix,
    diagnose_training_antecedents,
    discretize_with_training_quantiles,
    epsilon_squared,
    evaluate_activity_metrics,
    filter_activity_rules,
    greedy_select_features,
    heldout_rule_metrics,
    inner_validation_result,
    run_analysis,
    select_activity_rule_set,
    select_top_rules,
    summarize_rule_diagnostic,
    write_selection_plots,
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
    feature_with_all_bins = "foot_imu_r_gyro_z_std"
    training = pd.DataFrame({
        feature_with_tied_quantiles: [0.0] * 9 + [1.0] * 3,
        feature_with_all_bins: np.arange(12, dtype=float),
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
    assert feature_with_all_bins in selected
    train_binned, _, _ = discretize_with_training_quantiles(
        training[selected],
        training[selected],
        selected,
        QUANTILES,
        LEVELS,
        1,
    )
    assert set(train_binned[feature_with_all_bins]) == set(LEVELS)


def test_greedy_selection_ignores_nonfinite_values_for_quantile_check_and_excludes_them():
    feature_with_nonfinite_values = "thigh_imu_l_accel_x_rms"
    feature_with_all_bins = "foot_imu_r_gyro_z_std"
    finite_values = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    training = pd.DataFrame({
        feature_with_nonfinite_values: [*finite_values, np.nan, np.inf, -np.inf],
        feature_with_all_bins: np.arange(13, dtype=float),
    })
    labels = pd.Series(["walk"] * 6 + ["jump"] * 7)

    ranking, selected = greedy_select_features(
        training,
        list(training.columns),
        labels,
        n_features=1,
    )

    finite_cuts = np.quantile(finite_values, QUANTILES)
    assert np.unique(
        np.digitize(finite_values, finite_cuts, right=True)
    ).size == len(LEVELS)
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

    training_cuts = np.quantile(training[selected_feature], QUANTILES)
    for evaluation_values in (
        [-1000.0, 1000.0],
        [-1_000_000.0, 1_000_000.0],
    ):
        evaluation = pd.DataFrame({selected_feature: evaluation_values})
        _, _, boundaries = discretize_with_training_quantiles(
            training[selected],
            evaluation,
            selected,
            QUANTILES,
            LEVELS,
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


def test_rule_diagnostic_binning_decision_compares_median_best_confidence():
    rows = []
    for activity_index, activity in enumerate(ACTIVITIES):
        for fold in range(1, 16):
            for binning in ("tertiles", "quintiles"):
                if activity_index == 0:
                    conf = 0.70 if binning == "tertiles" else 0.70  # tie
                elif activity_index <= 2:
                    conf = 0.65 if binning == "tertiles" else 0.55  # tertiles higher (2)
                else:
                    conf = 0.50 if binning == "tertiles" else 0.85  # quintiles higher (4)
                rows.append({
                    "fold": fold,
                    "activity": activity,
                    "binning": binning,
                    "best_lift": 3.5,
                    "best_confidence_at_coverage_0.05": conf,
                    "any_lift_3_and_coverage_0.05": True,
                })

    summary, chosen_binning, counts = summarize_rule_diagnostic(
        pd.DataFrame(rows)
    )

    assert chosen_binning == "quintiles"
    assert counts == {"tertiles": 2, "quintiles": 4}
    assert len(summary) == len(ACTIVITIES) * 2

    tie_rows = [
        {
            "fold": fold,
            "activity": activity,
            "binning": binning,
            "best_lift": 4.0,
            "best_confidence_at_coverage_0.05": 0.7,
            "any_lift_3_and_coverage_0.05": True,
        }
        for activity in ACTIVITIES
        for fold in range(1, 16)
        for binning in ("tertiles", "quintiles")
    ]
    _, tie_binning, tie_counts = summarize_rule_diagnostic(pd.DataFrame(tie_rows))
    assert tie_binning == "tertiles"
    assert tie_counts == {"tertiles": 0, "quintiles": 0}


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
        "confidence": 0.40,
        "lift": 2.5,
    }, {
        "antecedents": frozenset({"feature_rms=low"}),
        "consequents": frozenset({"activity=walk", "other=x"}),
        "support": 0.12,
        "confidence": 0.80,
        "lift": 2.5,
    }])
    filtered = filter_activity_rules(
        rules, 0.10, 2.0,
        {"walk": 0.25},
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["class_coverage"] == pytest.approx(0.48)
    assert filtered.iloc[0]["confidence"] == pytest.approx(0.40)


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
    rng = np.random.default_rng(20261220)
    feature_names = [
        "thigh_imu_l_accel_x_rms",
        "foot_imu_l_gyro_x_rms",
        "shank_imu_r_accel_magnitude_std",
    ]
    training = pd.DataFrame(
        rng.normal(size=(60, len(feature_names))),
        columns=feature_names,
    )
    training_labels = pd.Series(["normal_walk"] * 30 + ["jump"] * 30)
    heldout = pd.DataFrame(
        rng.normal(size=(20, len(feature_names))),
        columns=feature_names,
    )
    heldout_labels = pd.Series(["normal_walk"] * 10 + ["jump"] * 10)
    permuted_heldout_labels = heldout_labels.sample(
        frac=1.0, random_state=7
    ).reset_index(drop=True)
    assert not heldout_labels.equals(permuted_heldout_labels)

    combined_a = pd.concat([training, heldout], ignore_index=True)
    labels_a = pd.concat([training_labels, heldout_labels], ignore_index=True)
    combined_b = pd.concat([training, heldout], ignore_index=True)
    labels_b = pd.concat(
        [training_labels, permuted_heldout_labels], ignore_index=True
    )

    train_slice = slice(0, len(training))
    ranking_a, selected_a = greedy_select_features(
        combined_a.iloc[train_slice],
        feature_names,
        labels_a.iloc[train_slice],
        2,
    )
    ranking_b, selected_b = greedy_select_features(
        combined_b.iloc[train_slice],
        feature_names,
        labels_b.iloc[train_slice],
        2,
    )
    assert selected_a == selected_b
    pd.testing.assert_frame_equal(ranking_a, ranking_b)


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


def _activity_metric_row(activity, present, coverage, precision, set_lift=None):
    if set_lift is None:
        set_lift = precision / 0.25 if np.isfinite(precision) else np.nan
    return {
        "activity": activity,
        "activity_present": present,
        "coverage": coverage,
        "precision": precision,
        "set_lift": set_lift,
    }


def _activity_split_metrics(rows):
    return pd.DataFrame(rows).set_index("activity")


def test_inner_macro_metrics_score_present_activity_with_predictions():
    split = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.6, 0.8, 3.2),
        _activity_metric_row("jump", True, 0.4, 0.7, 2.8),
    ])

    mean_set_lift, mean_coverage, mean_precision, count_060, summary = aggregate_inner_validation_metrics([split])

    assert mean_set_lift == pytest.approx(3.0)
    assert mean_coverage == pytest.approx(0.5)
    assert mean_precision == pytest.approx(0.75)
    assert count_060 == 2
    assert summary.set_index("activity").loc["normal_walk", "validation_splits_present"] == 1


def test_inner_macro_precision_excludes_undefined_splits_and_tracks_evaluable_count():
    split = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.0, np.nan),
        _activity_metric_row("jump", True, 0.5, 1.0),
    ])

    _, _, mean_precision, _, summary = aggregate_inner_validation_metrics([split])

    per_activity = summary.set_index("activity")
    assert np.isnan(split.loc["normal_walk", "precision"])
    assert mean_precision == pytest.approx(1.0)
    assert np.isnan(per_activity.loc["normal_walk", "mean_precision"])
    assert per_activity.loc["normal_walk", "precision_splits_evaluable"] == 0
    assert per_activity.loc["normal_walk", "status"] == (
        "precision_undefined_in_all_present_splits"
    )

    second = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.2, 0.6),
        _activity_metric_row("jump", True, 0.5, 0.8),
    ])
    _, _, mean_precision_two, _, summary_two = aggregate_inner_validation_metrics([split, second])
    per_activity_two = summary_two.set_index("activity")
    assert per_activity_two.loc["normal_walk", "precision_splits_evaluable"] == 1
    assert per_activity_two.loc["normal_walk", "mean_precision"] == pytest.approx(0.6)
    assert mean_precision_two == pytest.approx((0.6 + 0.9) / 2)

    eval_transactions = pd.DataFrame({
        "f=high": [False, False, False],
        "activity=normal_walk": [True, False, True],
    })
    eval_rules = pd.DataFrame([{
        "antecedents": frozenset({"f=high"}),
        "consequents": frozenset({"activity=normal_walk"}),
    }])
    eval_metrics, _ = evaluate_activity_metrics(
        eval_transactions, eval_rules, activity_names=["normal_walk"]
    )
    assert np.isnan(eval_metrics.iloc[0]["precision"])
    assert np.isnan(eval_metrics.iloc[0]["set_lift"])
    assert eval_metrics.iloc[0]["coverage"] == pytest.approx(0.0)


def test_inner_macro_metrics_ignore_splits_where_activity_is_absent():
    first = _activity_split_metrics([
        _activity_metric_row("normal_walk", True, 0.6, 0.8),
        _activity_metric_row("jump", True, 0.2, 0.4),
    ])
    second = _activity_split_metrics([
        _activity_metric_row("normal_walk", False, np.nan, np.nan),
        _activity_metric_row("jump", True, 0.6, 0.8),
    ])

    _, mean_coverage, mean_precision, _, summary = aggregate_inner_validation_metrics(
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

    _, _, _, _, summary = aggregate_inner_validation_metrics([split])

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

    _, _, mean_precision, _, summary = aggregate_inner_validation_metrics(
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
    assert metrics["heldout_class_coverage"] == pytest.approx(2 / 3)
    assert "class_coverage" not in metrics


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


def test_greedy_selection_prioritizes_per_activity_and_handles_non_range_index():
    rng = np.random.default_rng(20261219)
    n_per_activity = 30
    labels = pd.Series(
        [activity for activity in ACTIVITIES for _ in range(n_per_activity)]
    )
    feature_names = [
        "thigh_imu_l_accel_magnitude_rms",
        "shank_imu_l_accel_magnitude_std",
        "foot_imu_l_accel_magnitude_range",
        "thigh_imu_r_gyro_x_rms",
        "shank_imu_r_gyro_x_range",
        "foot_imu_r_gyro_x_dominant_frequency",
        "thigh_imu_l_accel_x_spectral_energy",
        "shank_imu_r_accel_x_spectral_entropy",
    ]
    data = {
        name: rng.normal(0.0, 1.0, len(labels))
        for name in feature_names
    }
    # Give the rarest activity (or specific activity) a clear one-vs-rest signal
    # on a feature that has minimal global separation across the other classes.
    stairs_mask = (labels == "stairs").to_numpy()
    data["shank_imu_r_accel_x_spectral_entropy"] = np.where(
        stairs_mask,
        5.0 + rng.normal(0.0, 0.2, len(labels)),
        rng.normal(0.0, 1.0, len(labels)),
    )
    training = pd.DataFrame(data)
    # Slice with a non-0-based, non-contiguous index matching LOPO/inner splits.
    keep_indices = np.arange(len(labels)) * 2 + 100
    training.index = keep_indices
    labels.index = keep_indices

    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=7,
    )

    assert len(selected) == 7
    assert "shank_imu_r_accel_x_spectral_entropy" in selected
    by_feature = ranking.set_index("feature")
    assert "stairs" in by_feature.loc[
        "shank_imu_r_accel_x_spectral_entropy", "chosen_for_activity"
    ].split(";")
    assert by_feature.loc[
        "shank_imu_r_accel_x_spectral_entropy", "selection_stage"
    ] == "per_activity"
    assert by_feature.loc[selected, "selection_stage"].isin(
        ["per_activity", "global_fill"]
    ).all()


def test_activity_rule_feasibility_requires_at_least_two_qualifying_splits():
    rule_counts = {activity: [1, 1, 1] for activity in ACTIVITIES}
    training_counts = {activity: [20, 20, 20] for activity in ACTIVITIES}
    rule_counts["stairs"] = [0, 1, 1]

    feasible, diagnostics = activity_rules_feasible(
        rule_counts,
        training_counts,
        expected_splits=3,
    )

    assert feasible
    stairs = diagnostics[diagnostics["activity"] == "stairs"]
    assert stairs["qualifying_rule_splits"].eq(2).all()
    assert stairs["activity_rule_feasible"].all()


def test_add_option_feasibility_gates_on_set_lift_not_precision():
    options = pd.DataFrame([
        {"mean_val_precision": 0.25, "mean_val_set_lift": 2.4, "every_activity_two_splits": True},
        {"mean_val_precision": 0.90, "mean_val_set_lift": 2.8, "every_activity_two_splits": False},
        {"mean_val_precision": 0.90, "mean_val_set_lift": np.nan, "every_activity_two_splits": True},
    ])

    checked = add_option_feasibility(options)

    assert checked["feasible"].tolist() == [True, False, False]
    assert checked["fallback_reason"].tolist() == [
        "feasible",
        "activity_set_lift_below_2_or_missing",
        "undefined_set_lift",
    ]


def test_choose_fallback_option_prefers_most_activities_then_set_lift_never_coverage():
    n_options = pd.DataFrame([
        {"N": 7, "activities_covered": 6, "mean_val_set_lift": 4.0, "mean_val_coverage": 0.90},
        {"N": 9, "activities_covered": 7, "mean_val_set_lift": 2.52, "mean_val_coverage": 0.20},
        {"N": 11, "activities_covered": 7, "mean_val_set_lift": 2.55, "mean_val_coverage": 0.80},
    ])
    chosen_n = choose_fallback_option(n_options, n_selection=True)
    assert chosen_n["N"] == 9

    threshold_options = pd.DataFrame([
        {"class_coverage": 0.05, "lift": 2.0, "activities_covered": 6, "mean_val_set_lift": 4.0, "mean_val_coverage": 0.90},
        {"class_coverage": 0.05, "lift": 3.0, "activities_covered": 7, "mean_val_set_lift": 2.42, "mean_val_coverage": 0.20},
        {"class_coverage": 0.10, "lift": 3.0, "activities_covered": 7, "mean_val_set_lift": 2.44, "mean_val_coverage": 0.25},
        {"class_coverage": 0.20, "lift": 2.0, "activities_covered": 7, "mean_val_set_lift": 2.10, "mean_val_coverage": 0.99},
    ])
    chosen_t = choose_fallback_option(threshold_options, n_selection=False)
    assert chosen_t["lift"] == 3.0
    assert chosen_t["class_coverage"] == 0.10


def test_select_top_rules_handles_stable_fallback_and_placeholder_rows():
    stability = pd.DataFrame([
        {
            "rule": f"IF f{i}=high THEN activity=stairs",
            "antecedent": f"f{i}=high",
            "consequent": "activity=stairs",
            "folds_present": 12,
            "recurrence_percent": 80.0,
            "mean_training_lift": 5.0 + i,
            "mean_training_class_coverage": 0.20,
            "mean_heldout_precision": 0.70 - 0.05 * i,
            "mean_heldout_class_coverage": 0.20,
        }
        for i in range(4)
    ] + [
        {
            "rule": "IF g1=low THEN activity=squats",
            "antecedent": "g1=low",
            "consequent": "activity=squats",
            "folds_present": 8,
            "recurrence_percent": 53.3,
            "mean_training_lift": 4.0,
            "mean_training_class_coverage": 0.25,
            "mean_heldout_precision": 0.65,
            "mean_heldout_class_coverage": 0.25,
        },
        {
            "rule": "IF g2=low THEN activity=squats",
            "antecedent": "g2=low",
            "consequent": "activity=squats",
            "folds_present": 5,
            "recurrence_percent": 33.3,
            "mean_training_lift": 9.0,
            "mean_training_class_coverage": 0.30,
            "mean_heldout_precision": 0.90,
            "mean_heldout_class_coverage": 0.10,
        },
    ])

    top = select_top_rules(stability)

    stairs_rows = top[top["consequent"] == "activity=stairs"]
    assert len(stairs_rows) == 3
    assert stairs_rows["stable"].all()
    assert stairs_rows["fallback_reason"].eq("").all()
    # Ranked by mean_training_lift descending (f3, f2, f1), even though heldout precision goes the opposite way
    assert stairs_rows["antecedent"].tolist() == ["f3=high", "f2=high", "f1=high"]

    squats_rows = top[top["consequent"] == "activity=squats"]
    assert len(squats_rows) == 1
    assert not squats_rows.iloc[0]["stable"]
    assert squats_rows.iloc[0]["antecedent"] == "g1=low"
    assert squats_rows.iloc[0]["fallback_reason"] == "no_rule_met_10_of_15_folds"

    jump_rows = top[top["consequent"] == "activity=jump"]
    assert len(jump_rows) == 1
    assert not jump_rows.iloc[0]["stable"]
    assert jump_rows.iloc[0]["folds_present"] == 0
    assert jump_rows.iloc[0]["fallback_reason"] == "no_rule_generated"
    assert set(top["consequent"]) == {f"activity={activity}" for activity in ACTIVITIES}


def test_build_item_stability_deduplicates_items_within_fold():
    rules_by_fold = pd.DataFrame([
        {"fold": 1, "consequent": "activity=stairs", "antecedent": "a=low AND b=high"},
        {"fold": 1, "consequent": "activity=stairs", "antecedent": "a=low AND c=medium"},
        {"fold": 2, "consequent": "activity=stairs", "antecedent": "a=low"},
    ])

    item_stability = build_item_stability(rules_by_fold, total_folds=15)

    by_item = item_stability.set_index(["activity", "item"])
    assert by_item.loc[("stairs", "a=low"), "folds_present"] == 2
    assert by_item.loc[("stairs", "a=low"), "recurrence_percent"] == pytest.approx(200 / 15)
    assert by_item.loc[("stairs", "b=high"), "folds_present"] == 1


def test_write_selection_plots_uses_class_coverage_and_lift_heatmap(tmp_path):
    n_options = pd.DataFrame([
        {"N": 7, "mean_val_coverage": 0.30, "mean_val_precision": 0.65},
        {"N": 9, "mean_val_coverage": 0.40, "mean_val_precision": 0.70},
    ])
    threshold_options = pd.DataFrame([
        {"class_coverage": 0.05, "lift": 2.0, "mean_val_coverage": 0.45},
        {"class_coverage": 0.05, "lift": 3.0, "mean_val_coverage": 0.35},
        {"class_coverage": 0.10, "lift": 2.0, "mean_val_coverage": 0.40},
        {"class_coverage": 0.10, "lift": 3.0, "mean_val_coverage": 0.30},
    ])
    coverage = pd.DataFrame([
        {"fold": "mean", "activity": "stairs", "heldout_coverage": 0.4, "heldout_precision": 0.7},
        {"fold": "mean", "activity": "jump", "heldout_coverage": 0.8, "heldout_precision": 0.85},
    ])
    feature_frequency = pd.DataFrame([
        {"feature": "f1", "selection_percent": 100.0},
        {"feature": "f2", "selection_percent": 80.0},
    ])

    write_selection_plots(
        n_options,
        threshold_options,
        coverage,
        feature_frequency,
        tmp_path,
    )

    for filename in (
        "arm_feature_selection_frequency.png",
        "arm_coverage_vs_n.png",
        "arm_precision_vs_n.png",
        "arm_threshold_heatmap.png",
        "arm_activity_coverage.png",
    ):
        assert (tmp_path / filename).is_file()


def test_greedy_selection_shared_activity_feature_triggers_global_fill():
    rng = np.random.default_rng(20261221)
    # With n_features=8 (> 7 activities), Stage A assigns at most 7 features
    # across the 7 activities and Stage B fills the remaining slot(s) using
    # the global epsilon-squared ranking.
    labels = pd.Series(
        [activity for activity in ACTIVITIES for _ in range(25)]
    )
    feature_names = [
        "thigh_imu_l_accel_magnitude_rms",
        "shank_imu_l_accel_magnitude_std",
        "foot_imu_l_accel_magnitude_range",
        "thigh_imu_r_gyro_x_rms",
        "shank_imu_r_gyro_x_range",
        "foot_imu_r_gyro_x_dominant_frequency",
        "thigh_imu_l_accel_x_spectral_energy",
        "shank_imu_r_accel_x_spectral_entropy",
        "foot_imu_l_accel_x_dominant_frequency",
    ]
    data = {name: rng.normal(0.0, 1.0, len(labels)) for name in feature_names}
    # Give two activities identical peak separation on the same feature so
    # Stage A can also share a feature across activities.
    shared_mask = labels.isin(["stairs", "squats"]).to_numpy()
    data["thigh_imu_l_accel_magnitude_rms"] = np.where(
        shared_mask,
        6.0 + rng.normal(0.0, 0.1, len(labels)),
        rng.normal(0.0, 1.0, len(labels)),
    )
    training = pd.DataFrame(data)

    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=8,
    )

    assert len(selected) == 8
    by_feature = ranking.set_index("feature")
    assert "stairs" in by_feature.loc[
        "thigh_imu_l_accel_magnitude_rms", "chosen_for_activity"
    ].split(";")
    assert "squats" in by_feature.loc[
        "thigh_imu_l_accel_magnitude_rms", "chosen_for_activity"
    ].split(";")
    fill_rows = by_feature[by_feature["selection_stage"] == "global_fill"]
    assert not fill_rows.empty
    assert fill_rows["chosen_for_activity"].eq("").all()


def test_inner_validation_records_failed_activities_and_fallback_reason():
    rng = np.random.default_rng(20261222)
    rows = []
    # Create 3 participants with 7 activities where 'stairs' spans the full
    # range uniformly so it cannot achieve lift >= 3.0 at coverage >= 0.10.
    for participant in ("P01", "P02", "P03"):
        for activity_index, activity in enumerate(ACTIVITIES):
            count = 15 if activity == "stairs" else 25
            for _ in range(count):
                if activity == "stairs":
                    signal = rng.uniform(0.0, 30.0)
                else:
                    signal = float(activity_index * 5) + rng.normal(0, 0.2)
                rows.append({
                    "participant_id": participant,
                    "activity_label": activity,
                    "thigh_imu_l_accel_magnitude_rms": signal,
                    "shank_imu_r_gyro_x_rms": signal,
                    "foot_imu_l_accel_x_dominant_frequency": rng.normal(0, 1.0),
                    "foot_imu_r_gyro_x_range": rng.normal(0, 1.0),
                    "thigh_imu_r_accel_magnitude_std": rng.normal(0, 1.0),
                    "shank_imu_l_accel_x_spectral_energy": rng.normal(0, 1.0),
                    "foot_imu_l_gyro_x_spectral_entropy": rng.normal(0, 1.0),
                })
    outer_training = pd.DataFrame(rows)
    candidates = [
        column for column in outer_training.columns
        if column not in {"participant_id", "activity_label"}
    ]

    _, _, checks = inner_validation_result(
        outer_training,
        candidates,
        n_features=7,
        thresholds=(0.10, 3.0),
    )
    assert "stairs" in checks["failed_activities"]
    assert not checks["every_activity_two_splits"]

    _, _, options = choose_inner_option_with_fixed_n(
        outer_training,
        candidates,
        n_features=7,
    )
    assert not options["feasible"].any()
    assert options["fallback_reason"].eq("activity_set_lift_below_2_or_missing").any()
    assert options["failed_activities"].str.contains("stairs").any()

    nan_guard = pd.DataFrame([
        {"N": 7, "activities_covered": 7, "mean_val_set_lift": np.nan},
        {"N": 9, "activities_covered": 7, "mean_val_set_lift": 2.40},
    ])
    assert choose_fallback_option(nan_guard, n_selection=True)["N"] == 9


def test_select_top_rules_boundary_at_10_folds_and_empty_input():
    boundary_stability = pd.DataFrame([
        {
            "rule": "IF a=high THEN activity=stairs",
            "antecedent": "a=high",
            "consequent": "activity=stairs",
            "folds_present": 10,
            "recurrence_percent": 1000 / 15,
            "mean_training_lift": 4.0,
            "mean_training_class_coverage": 0.30,
            "mean_heldout_precision": 0.80,
            "mean_heldout_class_coverage": 0.30,
        },
        {
            "rule": "IF b=high THEN activity=squats",
            "antecedent": "b=high",
            "consequent": "activity=squats",
            "folds_present": 9,
            "recurrence_percent": 60.0,
            "mean_training_lift": 6.0,
            "mean_training_class_coverage": 0.30,
            "mean_heldout_precision": 0.90,
            "mean_heldout_class_coverage": 0.30,
        },
    ])
    top = select_top_rules(boundary_stability).set_index("consequent")
    assert bool(top.loc["activity=stairs", "stable"]) is True
    assert bool(top.loc["activity=squats", "stable"]) is False
    assert top.loc["activity=squats", "fallback_reason"] == "no_rule_met_10_of_15_folds"

    empty_top = select_top_rules(pd.DataFrame())
    assert len(empty_top) == len(ACTIVITIES)
    assert (~empty_top["stable"]).all()
    assert empty_top["fallback_reason"].eq("no_rule_generated").all()


def test_quintile_cut_points_are_fitted_on_training_only_and_applied_to_test():
    training = pd.DataFrame({"movement": np.arange(10, dtype=float)})
    test = pd.DataFrame({"movement": [-1000.0, 1000.0]})
    quintiles = [0.2, 0.4, 0.6, 0.8]
    levels = ["very_low", "low", "medium", "high", "very_high"]

    train_binned, test_binned, boundaries = discretize_with_training_quantiles(
        training,
        test,
        ["movement"],
        quintiles,
        levels,
        fold_number=1,
    )

    expected = np.quantile(training["movement"], quintiles)
    np.testing.assert_allclose(boundaries["movement"], expected)
    assert train_binned["movement"].tolist() == [
        "very_low", "very_low",
        "low", "low",
        "medium", "medium",
        "high", "high",
        "very_high", "very_high",
    ]
    assert test_binned["movement"].tolist() == ["very_low", "very_high"]


def test_per_activity_selection_selects_one_per_activity_respecting_all_constraints():
    rng = np.random.default_rng(20261223)
    labels = pd.Series([activity for activity in ACTIVITIES for _ in range(30)])
    # Seven distinct activities; provide clean per-activity features across
    # locations/sensors/families, plus a duplicate high-rho feature and a
    # location-overloaded candidate.
    feature_names = [
        "thigh_imu_l_accel_magnitude_rms",
        "thigh_imu_r_accel_magnitude_std",  # redundant copy for stairs (rho > 0.7)
        "shank_imu_l_accel_magnitude_std",
        "foot_imu_l_accel_magnitude_range",
        "thigh_imu_r_gyro_x_rms",
        "shank_imu_r_gyro_x_range",
        "foot_imu_r_gyro_x_dominant_frequency",
        "shank_imu_l_accel_x_spectral_energy",
        "foot_imu_r_gyro_x_spectral_entropy",
    ]
    data = {name: rng.normal(0.0, 0.2, len(labels)) for name in feature_names}
    per_activity_features = [
        ("stairs", "thigh_imu_l_accel_magnitude_rms"),
        ("squats", "shank_imu_l_accel_magnitude_std"),
        ("ball_toss", "foot_imu_l_accel_magnitude_range"),
        ("cutting", "thigh_imu_r_gyro_x_rms"),
        ("jump", "shank_imu_r_gyro_x_range"),
        ("normal_walk", "foot_imu_r_gyro_x_dominant_frequency"),
        ("lift_weight", "shank_imu_l_accel_x_spectral_energy"),
    ]
    for activity, feat in per_activity_features:
        data[feat] = np.where(
            (labels == activity).to_numpy(),
            6.0 + rng.normal(0.0, 0.1, len(labels)),
            rng.normal(0.0, 0.2, len(labels)),
        )
    # Near-duplicate of stairs' feature -> lower AUC than stairs' primary feature
    # (1 overlap) while still having rho > 0.7 so it must be blocked.
    data["thigh_imu_r_accel_magnitude_std"] = (
        data["thigh_imu_l_accel_magnitude_rms"] + rng.normal(0.0, 0.02, len(labels))
    )
    non_stairs_idx = int(np.flatnonzero((labels != "stairs").to_numpy())[0])
    data["thigh_imu_r_accel_magnitude_std"][non_stairs_idx] = 6.5
    training = pd.DataFrame(data)

    ranking, selected = greedy_select_features(
        training,
        feature_names,
        labels,
        n_features=7,
    )

    assert len(selected) == 7
    assert "thigh_imu_r_accel_magnitude_std" not in selected
    assert "thigh_imu_l_accel_magnitude_rms" in selected
    assert ranking.set_index("feature").loc[
        "thigh_imu_r_accel_magnitude_std", "skip_reason"
    ] == "rho>0.7"
    assert ranking["requested_feature_count_met"].all()
    assert ranking["sensor_type_diversity_met"].all()
    assert not ranking["relaxed_family_limit"].any()
    assert not ranking["relaxed_location_limit"].any()
    for i, first in enumerate(selected):
        for second in selected[i + 1:]:
            assert _spearman_abs(training[first], training[second]) <= 0.7
    by_feature = ranking.set_index("feature")
    for _, feat in per_activity_features:
        assert feat in selected
        assert by_feature.loc[feat, "selection_stage"] == "per_activity"


def test_inner_option_selection_tie_break_and_fallback_order(monkeypatch):
    from src import association_rules as arm

    # 1. Feasible N selection: 0.05 objective (mean_val_set_lift) tolerance favors smaller N.
    n_scores = {
        (7, (0.10, 2.5)): (3.20, 0.40, 0.35, 1, True, 7, []),
        (9, (0.10, 2.5)): (3.24, 0.70, 0.80, 7, True, 7, []),
        (11, (0.10, 2.5)): (4.50, 0.90, 0.95, 7, False, 6, ["stairs"]),  # missing activity -> infeasible
    }

    def fake_inner_n(outer_training, candidate_features, n_features, thresholds):
        set_lift, cov, prec, ge060, every_two, covered, failed = n_scores[(n_features, thresholds)]
        return cov, prec, {
            "mean_val_set_lift": set_lift,
            "activities_precision_ge_060": ge060,
            "every_activity_two_splits": every_two,
            "activities_covered": covered,
            "failed_activities": failed,
            "activity_rule_diagnostics": pd.DataFrame(),
            "activity_validation_metrics": pd.DataFrame(),
        }

    monkeypatch.setattr(arm, "inner_validation_result", fake_inner_n)
    chosen_n, fixed_thresh, n_table = choose_inner_option(pd.DataFrame(), [], n_selection=True)
    assert chosen_n == 7
    assert fixed_thresh == (0.10, 2.5)
    assert n_table.set_index("N").loc[11, "fallback_reason"] == "activity_set_lift_below_2_or_missing"

    # 2. Feasible threshold selection: within 0.05 of top objective, larger lift then larger class_coverage wins.
    threshold_scores = {
        (0.05, 2.0): (3.54, 0.80, 0.50, True, 7),
        (0.05, 3.0): (3.50, 0.40, 0.72, True, 7),
        (0.10, 3.0): (3.51, 0.42, 0.74, True, 7),
        (0.20, 3.0): (3.20, 0.45, 0.80, False, 6),
    }

    def fake_inner_thresh(outer_training, candidate_features, n_features, thresholds):
        set_lift, cov, prec, every_two, covered = threshold_scores.get(
            thresholds, (2.20, 0.20, 0.65, True, 7)
        )
        return cov, prec, {
            "mean_val_set_lift": set_lift,
            "activities_precision_ge_060": 3,
            "every_activity_two_splits": every_two,
            "activities_covered": covered,
            "failed_activities": [] if every_two else ["stairs"],
            "activity_rule_diagnostics": pd.DataFrame(),
            "activity_validation_metrics": pd.DataFrame(),
        }

    monkeypatch.setattr(arm, "inner_validation_result", fake_inner_thresh)
    _, chosen_thresholds, t_table = choose_inner_option_with_fixed_n(
        pd.DataFrame(), [], n_features=7
    )
    assert set(t_table["lift"]) == {2.0, 2.5, 3.0}
    assert set(t_table["class_coverage"]) == {0.05, 0.10, 0.20}
    assert chosen_thresholds == (0.10, 3.0)


def test_rule_set_selects_top_three_by_training_lift_with_no_shared_items_and_never_uses_union():
    # Five candidate rules for stairs; r1..r5 share items so the greedy disjoint-item
    # selector must skip r2 (shares a=high with r1), keep r3, skip r4 (shares c=low with r3),
    # and keep r5 — stopping at 3 rules and never including r6 (would create a union).
    rules = pd.DataFrame([
        {
            "antecedents": frozenset({"a=high"}),
            "consequents": frozenset({"activity=stairs"}),
            "lift": 6.0,
            "class_coverage": 0.20,
        },
        {
            "antecedents": frozenset({"a=high", "b=low"}),
            "consequents": frozenset({"activity=stairs"}),
            "lift": 5.8,
            "class_coverage": 0.30,
        },
        {
            "antecedents": frozenset({"c=low"}),
            "consequents": frozenset({"activity=stairs"}),
            "lift": 5.0,
            "class_coverage": 0.15,
        },
        {
            "antecedents": frozenset({"c=low", "d=medium"}),
            "consequents": frozenset({"activity=stairs"}),
            "lift": 4.9,
            "class_coverage": 0.25,
        },
        {
            "antecedents": frozenset({"e=very_high"}),
            "consequents": frozenset({"activity=stairs"}),
            "lift": 4.0,
            "class_coverage": 0.20,
        },
        {
            "antecedents": frozenset({"f=low"}),
            "consequents": frozenset({"activity=stairs"}),
            "lift": 3.0,
            "class_coverage": 0.50,
        },
    ])

    selected_set = select_activity_rule_set(rules, max_rules_per_activity=3)
    assert [set(x) for x in selected_set["antecedents"]] == [
        {"a=high"},
        {"c=low"},
        {"e=very_high"},
    ]

    # Verify tie-breaking by higher training class_coverage when training lift is equal.
    tied = pd.DataFrame([
        {
            "antecedents": frozenset({"x=low"}),
            "consequents": frozenset({"activity=squats"}),
            "lift": 4.0,
            "class_coverage": 0.10,
        },
        {
            "antecedents": frozenset({"x=low", "y=high"}),
            "consequents": frozenset({"activity=squats"}),
            "lift": 4.0,
            "class_coverage": 0.35,
        },
    ])
    tied_set = select_activity_rule_set(tied, max_rules_per_activity=3)
    assert len(tied_set) == 1
    assert set(tied_set.iloc[0]["antecedents"]) == {"x=low", "y=high"}

    # Verify evaluate_activity_metrics evaluates ONLY the disjoint top-3 set (never f=low),
    # computes set_lift = precision / activity_share, and allows multi-activity windows (no conflict resolution).
    tx = pd.DataFrame({
        "a=high":        [True,  False, False, False, False, False, False, False],
        "b=low":         [False, False, False, False, False, False, False, False],
        "c=low":         [False, True,  False, False, False, False, False, False],
        "d=medium":      [False, False, False, False, False, False, False, False],
        "e=very_high":   [False, False, True,  True,  False, False, False, False],
        "f=low":         [False, False, False, False, True,  True,  True,  True],  # excluded 4th rule -> must not fire!
        "g=very_low":    [True,  False, False, False, False, False, False, False],  # fires for jump on row 0 too
        "activity=stairs": [True, True, False, False, True, False, False, False],  # 3 of 8 = 0.375
        "activity=jump":   [False, False, False, True, True, True, False, False],  # 3 of 8 = 0.375
    })
    two_act_rules = pd.concat([
        rules,
        pd.DataFrame([{
            "antecedents": frozenset({"g=very_low"}),
            "consequents": frozenset({"activity=jump"}),
            "lift": 3.5,
            "class_coverage": 0.20,
        }]),
    ], ignore_index=True)

    metrics, _ = evaluate_activity_metrics(
        tx, two_act_rules, activity_names=["stairs", "jump"]
    )
    by_act = metrics.set_index("activity")
    # For stairs: rows 0, 1, 2, 3 match (TP=2: rows 0,1; FP=2: rows 2,3). Row 4 (f=low) NOT matched!
    assert by_act.loc["stairs", "number_of_rules"] == 3
    assert by_act.loc["stairs", "predicted_windows"] == 4
    assert by_act.loc["stairs", "coverage"] == pytest.approx(2 / 3)
    assert by_act.loc["stairs", "precision"] == pytest.approx(2 / 4)
    assert by_act.loc["stairs", "set_lift"] == pytest.approx((2 / 4) / (3 / 8))
    # Row 0 matched BOTH stairs (a=high) and jump (g=very_low), confirming one-vs-rest without conflict resolution.
    assert by_act.loc["jump", "predicted_windows"] == 1


def test_top_rules_ranked_by_training_only_with_no_shared_items():
    stability = pd.DataFrame([
        {
            "rule": "IF a=high THEN activity=stairs",
            "antecedent": "a=high",
            "consequent": "activity=stairs",
            "folds_present": 14,
            "recurrence_percent": 1400 / 15,
            "mean_training_lift": 7.0,
            "mean_training_class_coverage": 0.20,
            "mean_heldout_precision": 0.10,  # worst heldout, best training
            "mean_heldout_class_coverage": 0.10,
        },
        {
            "rule": "IF a=high AND b=low THEN activity=stairs",
            "antecedent": "a=high AND b=low",
            "consequent": "activity=stairs",
            "folds_present": 15,
            "recurrence_percent": 100.0,
            "mean_training_lift": 6.5,
            "mean_training_class_coverage": 0.30,
            "mean_heldout_precision": 0.99,  # shares a=high -> skipped!
            "mean_heldout_class_coverage": 0.90,
        },
        {
            "rule": "IF c=medium THEN activity=stairs",
            "antecedent": "c=medium",
            "consequent": "activity=stairs",
            "folds_present": 12,
            "recurrence_percent": 80.0,
            "mean_training_lift": 6.0,
            "mean_training_class_coverage": 0.25,
            "mean_heldout_precision": 0.20,
            "mean_heldout_class_coverage": 0.15,
        },
        {
            "rule": "IF d=very_low THEN activity=stairs",
            "antecedent": "d=very_low",
            "consequent": "activity=stairs",
            "folds_present": 11,
            "recurrence_percent": 1100 / 15,
            "mean_training_lift": 5.0,
            "mean_training_class_coverage": 0.20,
            "mean_heldout_precision": 0.15,
            "mean_heldout_class_coverage": 0.12,
        },
        {
            "rule": "IF e=high THEN activity=stairs",
            "antecedent": "e=high",
            "consequent": "activity=stairs",
            "folds_present": 15,
            "recurrence_percent": 100.0,
            "mean_training_lift": 4.0,
            "mean_training_class_coverage": 0.50,
            "mean_heldout_precision": 0.95,  # high heldout, lower training -> 4th -> excluded
            "mean_heldout_class_coverage": 0.50,
        },
    ])

    top = select_top_rules(stability)
    stairs_top = top[top["consequent"] == "activity=stairs"]
    assert stairs_top["antecedent"].tolist() == ["a=high", "c=medium", "d=very_low"]
    assert stairs_top["stable"].all()


def test_run_analysis_preserves_training_and_heldout_class_coverage_separately(tmp_path):
    rng = np.random.default_rng(20261224)
    rows = []
    feature_cols = [
        "thigh_imu_l_accel_magnitude_rms",
        "shank_imu_l_accel_magnitude_std",
        "foot_imu_l_accel_magnitude_range",
        "thigh_imu_r_gyro_x_rms",
        "shank_imu_r_gyro_x_range",
        "foot_imu_r_gyro_x_dominant_frequency",
        "thigh_imu_l_accel_x_spectral_energy",
        "shank_imu_r_accel_x_spectral_entropy",
    ]
    for p_idx in range(1, 5):
        participant = f"P{p_idx:02d}"
        for act_idx, activity in enumerate(ACTIVITIES):
            for _ in range(15):
                vals = rng.normal(0.0, 0.25, size=len(feature_cols))
                vals[act_idx] = 5.0 + rng.normal(0.0, 0.25)
                row = {
                    "participant_id": participant,
                    "trial_id": f"{participant}_{activity}_01",
                    "activity_label": activity,
                }
                for col, val in zip(feature_cols, vals):
                    row[col] = float(val)
                rows.append(row)

    features_path = tmp_path / "synthetic_features.csv"
    pd.DataFrame(rows).to_csv(features_path, index=False)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    run_analysis(
        str(features_path),
        str(tables_dir),
        str(figures_dir),
        seed=42,
    )

    rbf = pd.read_csv(tables_dir / "arm_rules_by_fold.csv")
    assert "training_class_coverage" in rbf.columns
    assert "heldout_class_coverage" in rbf.columns
    assert "class_coverage" not in rbf.columns
    assert not np.allclose(
        rbf["training_class_coverage"].to_numpy(),
        rbf["heldout_class_coverage"].fillna(-1.0).to_numpy(),
    )

    cov = pd.read_csv(tables_dir / "arm_activity_coverage.csv")
    assert "heldout_set_lift" in cov.columns
    assert (cov[cov["fold"] != "mean"]["number_of_rules"] <= 3).all()
