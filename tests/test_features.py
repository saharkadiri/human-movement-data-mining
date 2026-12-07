import numpy as np
import pandas as pd
import pytest

from src.features import (
    calculate_acceleration_magnitude,
    calculate_axis_correlations,
    extract_statistical_features,
    extract_time_domain_features,
)


def test_constant_signal_statistics():
    result = extract_statistical_features(np.full(100, 5.0), "signal")

    assert result["signal_mean"] == 5.0
    assert result["signal_std"] == 0.0
    assert result["signal_min"] == 5.0
    assert result["signal_max"] == 5.0
    assert result["signal_range"] == 0.0
    assert result["signal_rms"] == 5.0


def test_sine_signal_statistics():
    signal = 2.0 * np.sin(np.linspace(0, 20 * np.pi, 2000))
    result = extract_statistical_features(signal, "sine")

    assert abs(result["sine_mean"]) < 1e-12
    assert abs(result["sine_rms"] - 2.0 / np.sqrt(2.0)) < 1e-3
    assert abs(result["sine_range"] - 4.0) < 1e-3


def test_acceleration_magnitude():
    x = np.array([3.0, 0.0])
    y = np.array([4.0, 0.0])
    z = np.array([0.0, 12.0])

    result = calculate_acceleration_magnitude(x, y, z)

    np.testing.assert_allclose(result, [5.0, 12.0])


def test_axis_correlations_known_relationships_and_constant_edge():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 4.0, 6.0, 8.0])
    z = np.array([-1.0, -2.0, -3.0, -4.0])
    result = calculate_axis_correlations(x, y, z)

    assert result["acc_x_corr_acc_y"] == 1.0
    assert np.isclose(result["acc_x_corr_acc_z"], -1.0)
    assert np.isclose(result["acc_y_corr_acc_z"], -1.0)

    constant = np.ones(4)
    edge = calculate_axis_correlations(constant, y, z)
    assert np.isnan(edge["acc_x_corr_acc_y"])
    assert np.isnan(edge["acc_x_corr_acc_z"])


def test_axis_correlations_return_nan_when_first_or_second_axis_is_constant():
    varying = np.arange(31, dtype=np.float64)
    other_varying = np.square(varying)

    constant_first = calculate_axis_correlations(
        np.full(31, 0.1), varying, other_varying
    )
    assert np.isnan(constant_first["acc_x_corr_acc_y"])
    assert np.isnan(constant_first["acc_x_corr_acc_z"])

    constant_second = calculate_axis_correlations(
        varying, np.full(31, 0.3), other_varying
    )
    assert np.isnan(constant_second["acc_x_corr_acc_y"])
    assert np.isnan(constant_second["acc_y_corr_acc_z"])


def test_axis_correlations_return_nan_for_distinct_constant_float_axes():
    result = calculate_axis_correlations(
        np.full(31, 0.1),
        np.full(31, 0.3),
        np.arange(31, dtype=np.float64),
    )

    assert np.isnan(result["acc_x_corr_acc_y"])
    assert np.isnan(result["acc_x_corr_acc_z"])
    assert np.isnan(result["acc_y_corr_acc_z"])


def test_window_extraction_includes_magnitudes_metadata_and_axis_grouping():
    channels = [
        "thigh_imu_l_accel_x",
        "thigh_imu_l_accel_y",
        "thigh_imu_l_accel_z",
        "thigh_imu_l_gyro_x",
    ]
    windows = np.array([[
        [3.0, 4.0, 0.0, 1.0],
        [0.0, 0.0, 12.0, 2.0],
    ]], dtype=np.float64)
    metadata = pd.DataFrame({"participant_id": ["P1"], "trial_id": ["T1"]})

    features = extract_time_domain_features(windows, channels, metadata)

    assert len(features) == 1
    assert features.loc[0, "participant_id"] == "P1"
    assert features.loc[0, "thigh_imu_l_accel_x_mean"] == 1.5
    assert features.loc[0, "thigh_imu_l_accel_magnitude_mean"] == 8.5
    assert features.loc[0, "thigh_imu_l_accel_x_corr_thigh_imu_l_accel_y"] == 1.0


def test_multiple_windows_produce_corresponding_rows():
    windows = np.array([[[1.0], [3.0]], [[10.0], [14.0]]])

    features = extract_time_domain_features(windows, ["sensor"])

    assert len(features) == 2
    assert features["sensor_mean"].tolist() == [2.0, 12.0]
    assert features["sensor_min"].tolist() == [1.0, 10.0]
    assert features["sensor_max"].tolist() == [3.0, 14.0]


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_non_finite_window_values_raise_clear_error(invalid):
    windows = np.array([[[1.0], [invalid]]])

    with pytest.raises(ValueError, match="missing or non-finite"):
        extract_time_domain_features(windows, ["sensor"])


def test_channel_order_count_must_match_window_channels():
    windows = np.ones((1, 4, 2))

    with pytest.raises(ValueError, match="channel_order length"):
        extract_time_domain_features(windows, ["only_one_channel"])


def test_metadata_and_labels_keep_row_alignment():
    windows = np.array([[[1.0]], [[9.0]]])
    metadata = pd.DataFrame({"window_id": ["first", "second"]}, index=[10, 4])
    labels = pd.DataFrame({"activity_label": ["walk", "jump"]}, index=[8, 2])

    features = extract_time_domain_features(
        windows, ["sensor"], metadata=metadata, labels=labels
    )

    assert features["window_id"].tolist() == ["first", "second"]
    assert features["activity_label"].tolist() == ["walk", "jump"]
    assert features["sensor_mean"].tolist() == [1.0, 9.0]


@pytest.mark.parametrize("argument", ["metadata", "labels"])
def test_metadata_or_label_row_count_mismatch_raises(argument):
    windows = np.ones((2, 4, 1))
    kwargs = {argument: pd.DataFrame({"value": [1]})}

    with pytest.raises(ValueError, match=f"{argument} row count"):
        extract_time_domain_features(windows, ["sensor"], **kwargs)


def test_incomplete_acceleration_triad_has_only_channel_statistics():
    channels = ["thigh_imu_l_accel_x", "thigh_imu_l_accel_z"]
    windows = np.array([[[1.0, 2.0], [3.0, 4.0]]])

    features = extract_time_domain_features(windows, channels)

    assert features.loc[0, "thigh_imu_l_accel_x_mean"] == 2.0
    assert features.loc[0, "thigh_imu_l_accel_z_mean"] == 3.0
    assert not any("magnitude" in column for column in features.columns)
    assert not any("_corr_" in column for column in features.columns)


def test_dataframe_inference_selects_only_real_imu_channels():
    data = pd.DataFrame({
        "time": [0.0, 0.1],
        "participant_id": ["P1", "P1"],
        "trial_id": ["T1", "T1"],
        "activity_label": ["walk", "walk"],
        "left_active": [0, 1],
        "sampling_frequency": [10, 10],
        "custom_metadata": [100, 200],
        "thigh_imu_l_accel_x": [1.0, 3.0],
        "thigh_imu_l_gyro_z": [5.0, 7.0],
        "simulated_thigh_imu_l_accel_y": [20.0, 40.0],
    })

    features = extract_time_domain_features(data)

    assert features.loc[0, "thigh_imu_l_accel_x_mean"] == 2.0
    assert features.loc[0, "thigh_imu_l_gyro_z_mean"] == 6.0
    assert not any("custom_metadata" in column for column in features.columns)
    assert not any("sampling_frequency_mean" in column for column in features.columns)
    assert not any("simulated" in column for column in features.columns)
    with pytest.raises(ValueError, match="Could not infer sensor channels"):
        extract_time_domain_features(data.drop(columns=[
            "thigh_imu_l_accel_x",
            "thigh_imu_l_gyro_z",
        ]))


def test_generator_input_is_supported_for_statistical_features():
    result = extract_statistical_features((value for value in [1.0, 3.0]), "generated")

    assert result["generated_mean"] == 2.0


def test_empty_windows_include_complete_feature_schema_and_validate_alignment():
    channels = [
        "thigh_imu_l_accel_x",
        "thigh_imu_l_accel_y",
        "thigh_imu_l_accel_z",
        "thigh_imu_l_gyro_x",
    ]
    windows = np.empty((0, 4, len(channels)))

    features = extract_time_domain_features(windows, channels)

    assert "thigh_imu_l_accel_magnitude_rms" in features.columns
    assert "thigh_imu_l_accel_x_corr_thigh_imu_l_accel_y" in features.columns
    assert "thigh_imu_l_gyro_x_mean" in features.columns
    assert features.empty
    with pytest.raises(ValueError, match="metadata row count"):
        extract_time_domain_features(
            windows, channels, metadata=pd.DataFrame({"window_id": ["extra"]})
        )
