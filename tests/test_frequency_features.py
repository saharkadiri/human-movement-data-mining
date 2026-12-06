import numpy as np
import pandas as pd
import pytest

from src.features import (
    extract_combined_features,
    extract_frequency_domain_features,
    extract_windowed_feature_dataset,
)


def test_dominant_frequency_finds_bin_aligned_sine_and_energy_matches_parseval():
    sampling_frequency = 32.0
    samples = np.arange(32)
    signal = 2.0 * np.sin(2.0 * np.pi * 2.0 * samples / sampling_frequency)

    features = extract_frequency_domain_features(
        signal[:, np.newaxis],
        ["sensor"],
        sampling_frequency=sampling_frequency,
    )

    assert features.loc[0, "sensor_dominant_frequency"] == 2.0
    assert features.loc[0, "sensor_spectral_energy"] == pytest.approx(
        np.sum(np.square(signal))
    )


@pytest.mark.parametrize("n_samples", [15, 16])
def test_spectral_energy_matches_parseval_for_odd_and_even_windows(n_samples):
    signal = np.random.default_rng(42).normal(size=n_samples)

    features = extract_frequency_domain_features(
        signal[:, np.newaxis],
        ["sensor"],
        sampling_frequency=50.0,
    )

    assert features.loc[0, "sensor_spectral_energy"] == pytest.approx(
        np.sum(np.square(signal))
    )


def test_zero_and_constant_signals_have_zero_dominant_frequency():
    signals = np.stack(
        [
            np.zeros(31),
            np.full(31, 0.1),
        ],
        axis=1,
    )

    features = extract_frequency_domain_features(
        signals,
        ["zero", "constant"],
        sampling_frequency=16.0,
    )

    assert features.loc[0, "zero_dominant_frequency"] == 0.0
    assert features.loc[0, "zero_spectral_energy"] == 0.0
    assert features.loc[0, "zero_spectral_entropy"] == 0.0
    assert features.loc[0, "constant_dominant_frequency"] == 0.0
    assert features.loc[0, "constant_spectral_energy"] == pytest.approx(
        np.sum(np.square(np.full(31, 0.1)))
    )
    assert features.loc[0, "constant_spectral_entropy"] == pytest.approx(0.0)


def test_dataframe_inference_uses_only_real_imu_channels():
    samples = np.arange(32)
    sensor = np.sin(2.0 * np.pi * 2.0 * samples / 32.0)
    windows = pd.DataFrame(
        {
            "time": samples,
            "activity_label": ["walk"] * len(samples),
            "sampling_frequency": [32.0] * len(samples),
            "thigh_imu_l_accel_x": sensor,
            "simulated_thigh_imu_l_accel_y": sensor,
        }
    )

    features = extract_frequency_domain_features(
        windows,
        sampling_frequency=32.0,
    )

    assert features["thigh_imu_l_accel_x_dominant_frequency"].iloc[0] == 2.0
    assert "time_dominant_frequency" not in features
    assert "activity_label_dominant_frequency" not in features
    assert "sampling_frequency_dominant_frequency" not in features
    assert "simulated_thigh_imu_l_accel_y_dominant_frequency" not in features


def test_dataframe_inference_rejects_missing_real_imu_channels():
    windows = pd.DataFrame(
        {
            "time": np.arange(8),
            "activity_label": ["walk"] * 8,
            "sampling_frequency": [8.0] * 8,
        }
    )

    with pytest.raises(ValueError, match="Could not infer sensor channels"):
        extract_frequency_domain_features(windows, sampling_frequency=8.0)


def test_sampling_frequency_is_required_and_can_vary_by_window():
    samples = np.arange(32)
    signal = np.sin(2.0 * np.pi * 2.0 * samples / 32.0)
    windows = np.stack([signal, signal])[:, :, np.newaxis]

    with pytest.raises(ValueError, match="sampling_frequency is required"):
        extract_frequency_domain_features(windows, ["sensor"])

    features = extract_frequency_domain_features(
        windows,
        ["sensor"],
        sampling_frequency=[32.0, 64.0],
    )

    np.testing.assert_allclose(
        features["sensor_dominant_frequency"], [2.0, 4.0]
    )


@pytest.mark.parametrize("sampling_frequency", [0.0, -1.0, np.nan, np.inf])
def test_invalid_sampling_frequencies_are_rejected(sampling_frequency):
    with pytest.raises(ValueError, match="finite and positive"):
        extract_frequency_domain_features(
            np.ones((1, 8, 1)),
            ["sensor"],
            sampling_frequency=sampling_frequency,
        )


@pytest.mark.parametrize(
    "signal",
    [
        np.array([1.0, np.nan, 2.0]),
        np.array([1.0, np.inf, 2.0]),
        np.array([1.0 + 1.0j, 2.0 + 0.0j, 3.0 + 0.0j]),
    ],
)
def test_invalid_sensor_values_are_rejected(signal):
    with pytest.raises(ValueError, match="non-finite|real-valued"):
        extract_frequency_domain_features(
            signal[:, np.newaxis],
            ["sensor"],
            sampling_frequency=10.0,
        )


def test_spectral_entropy_is_lower_for_concentrated_power():
    sampling_frequency = 32.0
    samples = np.arange(32)
    concentrated = np.sin(2.0 * np.pi * samples / 32.0)
    distributed = (
        np.sin(2.0 * np.pi * samples / 32.0)
        + np.sin(2.0 * np.pi * 2.0 * samples / 32.0)
    )
    windows = np.stack([concentrated, distributed])[:, :, np.newaxis]

    features = extract_frequency_domain_features(
        windows, ["sensor"], sampling_frequency=sampling_frequency
    )

    assert features.loc[0, "sensor_spectral_entropy"] == pytest.approx(0.0)
    assert features.loc[1, "sensor_spectral_entropy"] == pytest.approx(1.0)
    assert (
        features.loc[0, "sensor_spectral_entropy"]
        < features.loc[1, "sensor_spectral_entropy"]
    )


def test_channels_and_windows_are_processed_independently_and_aligned():
    sampling_frequency = 32.0
    samples = np.arange(32)
    windows = np.empty((2, 32, 2))
    windows[0, :, 0] = np.sin(2.0 * np.pi * samples / 32.0)
    windows[0, :, 1] = np.sin(2.0 * np.pi * 3.0 * samples / 32.0)
    windows[1, :, 0] = np.sin(2.0 * np.pi * 2.0 * samples / 32.0)
    windows[1, :, 1] = np.sin(2.0 * np.pi * 4.0 * samples / 32.0)
    metadata = pd.DataFrame(
        {"window_id": ["w0", "w1"], "sampling_frequency": [32.0, 32.0]},
        index=[9, 3],
    )
    labels = pd.DataFrame(
        {"activity_label": ["walk", "jump"], "left_active": [0, 1]},
        index=[6, 2],
    )

    features = extract_frequency_domain_features(
        windows,
        ["first", "second"],
        sampling_frequency=metadata["sampling_frequency"].to_numpy(),
        metadata=metadata,
        labels=labels,
    )

    frequency_columns = [
        column for column in features if column.endswith(
            ("dominant_frequency", "spectral_energy", "spectral_entropy")
        )
    ]
    assert len(features) == 2
    assert len(frequency_columns) == 6
    assert features["window_id"].tolist() == ["w0", "w1"]
    assert features["activity_label"].tolist() == ["walk", "jump"]
    np.testing.assert_allclose(
        features["first_dominant_frequency"], [1.0, 2.0]
    )
    np.testing.assert_allclose(
        features["second_dominant_frequency"], [3.0, 4.0]
    )


def test_combined_features_keep_existing_time_features_and_record_fields():
    sampling_frequency = 32.0
    samples = np.arange(32)
    windows = np.stack(
        [
            np.sin(2.0 * np.pi * samples / 32.0),
            np.sin(2.0 * np.pi * 2.0 * samples / 32.0),
        ]
    )[:, :, np.newaxis]
    metadata = pd.DataFrame(
        {
            "window_id": ["first", "second"],
            "activity_label": ["walk", "run"],
            "sampling_frequency": [sampling_frequency, sampling_frequency],
        }
    )
    labels = pd.DataFrame(
        {"activity_label": ["walk", "run"], "left_active": [0, 1]}
    )

    features = extract_combined_features(
        windows,
        ["sensor"],
        metadata=metadata,
        labels=labels,
    )

    assert features["window_id"].tolist() == ["first", "second"]
    assert features["activity_label"].tolist() == ["walk", "run"]
    assert features["left_active"].tolist() == [0, 1]
    assert features["sensor_mean"].abs().max() < 1e-12
    assert features["sensor_rms"].tolist() == pytest.approx(
        [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)]
    )
    assert features["sensor_dominant_frequency"].tolist() == [1.0, 2.0]
    assert not features.columns.duplicated().any()


def test_combined_features_reject_conflicting_label_metadata():
    with pytest.raises(ValueError, match="disagree on shared column"):
        extract_combined_features(
            np.ones((1, 4, 1)),
            ["sensor"],
            metadata=pd.DataFrame(
                {"activity_label": ["walk"], "sampling_frequency": [4.0]}
            ),
            labels=pd.DataFrame({"activity_label": ["run"]}),
        )


def test_windowed_dataset_loader_validates_and_preserves_input_alignment(tmp_path):
    channels = ["sensor_a", "sensor_b"]
    windows = np.zeros((2, 8, 2), dtype=np.float64)
    windows[0, :, 0] = np.sin(2.0 * np.pi * np.arange(8) / 8.0)
    windows[1, :, 1] = np.sin(2.0 * np.pi * 2.0 * np.arange(8) / 8.0)
    np.save(tmp_path / "windowed_sensors.npy", windows)
    pd.DataFrame(
        {"activity_label": ["walk", "jump"], "left_active": [0, 1]}
    ).to_csv(tmp_path / "windowed_labels.csv", index=False)
    pd.DataFrame(
        {
            "window_id": ["w0", "w1"],
            "activity_label": ["walk", "jump"],
            "sampling_frequency": [8.0, 8.0],
            "sensor_channels": ["|".join(channels)] * 2,
        }
    ).to_csv(tmp_path / "windowed_metadata.csv", index=False)
    output_path = tmp_path / "features.csv"

    features = extract_windowed_feature_dataset(tmp_path, output_path)

    assert len(features) == 2
    assert features["window_id"].tolist() == ["w0", "w1"]
    assert features["left_active"].tolist() == [0, 1]
    assert features["sensor_a_dominant_frequency"].iloc[0] == 1.0
    assert features["sensor_b_dominant_frequency"].iloc[1] == 2.0
    assert output_path.is_file()
    np.testing.assert_array_equal(
        np.load(tmp_path / "windowed_sensors.npy"), windows
    )


def test_windowed_dataset_loader_rejects_misaligned_rows(tmp_path):
    np.save(tmp_path / "windowed_sensors.npy", np.zeros((2, 8, 1)))
    pd.DataFrame({"activity_label": ["walk"]}).to_csv(
        tmp_path / "windowed_labels.csv", index=False
    )
    pd.DataFrame(
        {
            "sampling_frequency": [8.0, 8.0],
            "sensor_channels": ["sensor", "sensor"],
        }
    ).to_csv(tmp_path / "windowed_metadata.csv", index=False)

    with pytest.raises(ValueError, match="row counts must match"):
        extract_windowed_feature_dataset(tmp_path)
