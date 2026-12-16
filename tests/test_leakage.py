import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.leakage_checks import (
    METADATA_COLUMNS,
    assert_inner_split,
    assert_outer_split,
    assert_participant_trials_stay_together,
    assert_trial_no_overlap,
    get_predictor_columns,
    validate_predictor_columns,
)
from src.model_selection import build_pipeline


def test_predictors_exclude_identifiers_metadata_and_targets():
    data = pd.DataFrame({
        "window_id": ["W1"],
        "participant_id": ["P1"],
        "trial_id": ["T1"],
        "activity_label": ["walk"],
        "start_sample": [0],
        "end_sample": [400],
        "start_time": [0.0],
        "end_time": [2.0],
        "window_duration": [2.0],
        "sampling_frequency": [200.0],
        "window_index": [0],
        "sensor_channels": ["channel"],
        "left_active": [1],
        "right_active": [1],
        "left_active_fraction": [1.0],
        "right_active_fraction": [1.0],
        "active_fraction": [1.0],
        "feature_mean": [1.5],
    })
    predictors = get_predictor_columns(data)
    assert predictors == ["feature_mean"]
    assert set(predictors).isdisjoint(METADATA_COLUMNS)
    assert {
        "left_active_fraction",
        "right_active_fraction",
        "active_fraction",
    }.isdisjoint(predictors)


def test_predictors_reject_missing_target_and_missing_feature_candidates():
    with pytest.raises(ValueError, match="Missing target"):
        get_predictor_columns(pd.DataFrame({"feature": [1.0]}))
    with pytest.raises(ValueError, match="No numeric predictor"):
        get_predictor_columns(
            pd.DataFrame({"activity_label": ["walk"], "participant_id": ["P1"]})
        )


def test_inner_split_rejects_participant_overlap_and_outer_test_participant():
    data = pd.DataFrame({
        "participant_id": ["P1", "P2", "P3"],
        "trial_id": ["T1", "T2", "T3"],
    })
    with pytest.raises(AssertionError, match="overlap"):
        assert_inner_split(data, [0, 1], [1, 2], set())
    with pytest.raises(AssertionError, match="Outer test participant"):
        assert_inner_split(data, [0, 2], [1], {"P1"})


def test_trial_overlap_uses_participant_and_trial_combination():
    left = pd.DataFrame({
        "participant_id": ["P1", "P1"],
        "trial_id": ["walk", "jump"],
    })
    right = pd.DataFrame({
        "participant_id": ["P2", "P2"],
        "trial_id": ["walk", "jump"],
    })
    assert_trial_no_overlap(left, right)

    right_shared = pd.DataFrame({
        "participant_id": ["P1", "P2"],
        "trial_id": ["walk", "jump"],
    })
    with pytest.raises(AssertionError, match="Participant/trial leakage"):
        assert_trial_no_overlap(left, right_shared)


def test_model_pipeline_imputes_and_scales_only_as_fitted_steps():
    pipeline = build_pipeline(LogisticRegression(max_iter=100), scale=True, impute=True)
    steps = dict(pipeline.steps)
    assert isinstance(steps["imputer"], SimpleImputer)
    assert steps["imputer"].strategy == "median"
    assert isinstance(steps["scaler"], StandardScaler)


def test_explicit_predictor_validation_rejects_invalid_columns():
    data = pd.DataFrame({
        "feature": [1.0, 2.0],
        "participant_id": ["P1", "P1"],
        "trial_id": ["T1", "T1"],
        "window_id": ["W1", "W2"],
        "activity_label": ["walk", "jump"],
        "text_feature": ["a", "b"],
    })
    with pytest.raises(ValueError, match="missing"):
        validate_predictor_columns(data, ["missing_feature"], "activity_label")
    with pytest.raises(ValueError, match="Target"):
        validate_predictor_columns(data, ["activity_label"], "activity_label")
    with pytest.raises(ValueError, match="Metadata or identifier"):
        validate_predictor_columns(data, ["participant_id"], "activity_label")
    with pytest.raises(ValueError, match="numeric"):
        validate_predictor_columns(data, ["text_feature"], "activity_label")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_predictor_columns(data, ["feature", "feature"], "activity_label")
    with pytest.raises(ValueError, match="empty"):
        validate_predictor_columns(data, [], "activity_label")


def test_outer_split_rejects_invalid_and_overlapping_indices():
    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2", "P2"],
        "trial_id": ["T1", "T1", "T2", "T2"],
    })
    with pytest.raises(ValueError, match="outside"):
        assert_outer_split(data, [0, 1], [3, 4])
    with pytest.raises(AssertionError, match="overlap"):
        assert_outer_split(data, [0, 1], [1, 2])
    assert_outer_split(data, [0, 1], [2, 3])
    with pytest.raises(AssertionError, match="omits"):
        assert_outer_split(data, [0, 1], [2])


def test_inner_split_rejects_missing_row_coverage():
    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2", "P2"],
        "trial_id": ["T1", "T1", "T2", "T2"],
    })
    with pytest.raises(AssertionError, match="omits"):
        assert_inner_split(data, [0, 1], [2], set())


def test_trial_checks_reject_missing_ids_and_split_combinations():
    missing_participant = pd.DataFrame({
        "participant_id": ["P1", None],
        "trial_id": ["T1", "T2"],
    })
    complete = pd.DataFrame({
        "participant_id": ["P2", "P2"],
        "trial_id": ["T1", "T2"],
    })
    with pytest.raises(ValueError, match="missing participant"):
        assert_trial_no_overlap(missing_participant, complete)

    missing_trial = pd.DataFrame({
        "participant_id": ["P1", "P1"],
        "trial_id": ["T1", None],
    })
    with pytest.raises(ValueError, match="missing trial"):
        assert_trial_no_overlap(missing_trial, complete)

    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2", "P2"],
        "trial_id": ["T1", "T1", "T1", "T1"],
    })
    with pytest.raises(AssertionError, match="participant/trial"):
        assert_participant_trials_stay_together(data, [0, 1], [1, 2])
