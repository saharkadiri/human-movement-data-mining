import numpy as np
import pandas as pd
import pytest

from src.io import discover_participants, discover_trials, read_sensor_csv
from src.preprocessing import preprocess_imu, select_real_imu_channels, sensor_quality_report
from src.windowing import (
    calculate_window_count, extract_activity_category, infer_sampling_frequency,
    inspect_existing_outputs, validate_window_outputs, verify_timestamp_alignment,
    window_recording, window_recordings,
)


def imu_columns():
    return [f"thigh_imu_l_accel_{axis}" for axis in "xyz"] + [
        f"thigh_imu_l_gyro_{axis}" for axis in "xyz"
    ]


def make_recording(n=2000, participant="P1", trial="walk_1", with_activity=True):
    channels = imu_columns()
    sensor = pd.DataFrame({c: np.arange(n, dtype=float) + i for i, c in enumerate(channels)})
    sensor.insert(0, "time", np.arange(n) / 200.0)
    activity = None
    if with_activity:
        activity = pd.DataFrame({
            "time": np.arange(n) / 200.0,
            "left": [0] * (n // 2) + [1] * (n - n // 2),
            "right": [0] * n,
        })
    return {
        "participant_id": participant, "trial_id": trial,
        "sensor": sensor, "activity": activity,
    }


def test_loader_discovers_only_sensor_files_and_activity_flags(tmp_path):
    root = tmp_path / "processed"
    sensor_dir = root / "sensors" / "P1"
    label_dir = root / "activity_labels" / "P1"
    sensor_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    pd.DataFrame({"time": [0, .005], "thigh_imu_l_accel_x": [1, 2]}).to_csv(
        sensor_dir / "P1_walk_1_exo.csv", index=False
    )
    pd.DataFrame({"time": [0, .005], "left": [0, 1], "right": [0, 0]}).to_csv(
        label_dir / "P1_walk_1_activity_flag.csv", index=False
    )
    pd.DataFrame({"x": [1]}).to_csv(sensor_dir / "unrelated.csv", index=False)

    assert discover_participants(root) == ["P1"]
    rows = discover_trials("P1", root)
    assert len(rows) == 1
    assert rows[0]["trial_id"] == "walk_1"
    assert rows[0]["activity_path"].endswith("P1_walk_1_activity_flag.csv")
    assert read_sensor_csv(rows[0]["sensor_path"]).shape == (2, 2)


def test_empty_csv_raises_clear_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="Empty or invalid"):
        read_sensor_csv(path)


def test_real_imu_selection_excludes_simulated_and_non_imu():
    columns = imu_columns() + [
        "joint_angle_knee", "insole_pressure",
        "simulated_thigh_imu_l_accel_x", "participant_id",
    ]
    assert set(select_real_imu_channels(columns)) == set(imu_columns())


def test_interpolation_only_fills_complete_short_gaps():
    frame = pd.DataFrame({
        "thigh_imu_l_accel_x": [0.0, np.nan, np.nan, 3.0, np.nan, np.nan, np.nan, 7.0]
    })
    clean, log = preprocess_imu(frame, ["thigh_imu_l_accel_x"], max_interpolation_gap=2)
    assert clean["thigh_imu_l_accel_x"].iloc[1:3].tolist() == [1.0, 2.0]
    assert clean["thigh_imu_l_accel_x"].iloc[4:7].isna().all()
    assert log["interpolation_counts"]["thigh_imu_l_accel_x"] == 2


def test_quality_report_counts_nonnumeric_values():
    frame = pd.DataFrame({"thigh_imu_l_accel_x": [1, "bad", np.nan]})
    report = sensor_quality_report(frame)
    assert report["n_nonnumeric"] == 1
    assert report["n_missing"] == 1


def test_window_count_and_incomplete_tail():
    result = calculate_window_count(2000, 400, 200)
    assert result["complete_windows"] == 9
    assert result["incomplete_tail_samples"] == 0
    assert calculate_window_count(450, 400, 200)["incomplete_tail_samples"] == 50


def test_window_shapes_metadata_and_activity_flags():
    recording = make_recording()
    array, labels, metadata, log = window_recording(
        recording, imu_columns(), window_size=400, overlap=.5, sampling_frequency=200
    )
    assert array.shape == (9, 400, 6)
    assert len(labels) == len(metadata) == 9
    assert metadata["activity_id"].eq("walk").all()
    assert metadata["start_sample"].tolist() == [0, 200, 400, 600, 800, 1000, 1200, 1400, 1600]
    assert set(labels["right_active"].dropna()).issubset({0, 1})


def test_missing_activity_flags_are_unknown_not_inactive():
    recording = make_recording(with_activity=False)
    _, labels, _, log = window_recording(recording, imu_columns())
    assert labels["left_active"].isna().all()
    assert labels["right_active"].isna().all()
    assert log["missing_activity_file"]


def test_timestamp_aliases_and_alignment():
    sensor = pd.DataFrame({"time (sec)": [0, .005, .010], "x": [1, 2, 3]})
    activity = pd.DataFrame({"time": [0, .0050001, .010], "left": [0, 1, 0]})
    assert verify_timestamp_alignment(sensor, activity)["aligned"]
    rate, info = infer_sampling_frequency(sensor)
    assert rate == pytest.approx(200)
    assert info["verified"]


def test_timestamp_mismatch_is_rejected():
    sensor = pd.DataFrame({"time": [0, .005], "x": [1, 2]})
    activity = pd.DataFrame({"time": [0, .02], "left": [0, 1]})
    with pytest.raises(ValueError, match="misaligned"):
        verify_timestamp_alignment(sensor, activity)


def test_windows_do_not_cross_recordings_and_validate():
    first = make_recording(n=2000, participant="P1", trial="walk_1", with_activity=False)
    second = make_recording(n=1000, participant="P2", trial="stairs_1", with_activity=False)
    array, labels, metadata, _ = window_recordings([first, second], imu_columns())
    assert len(array) == len(labels) == len(metadata) == 13
    assert set(metadata["participant_id"]) == {"P1", "P2"}
    report = validate_window_outputs(array, labels, metadata, imu_columns(), 400, 200)
    assert report["valid"]


def test_incomplete_tail_is_discarded():
    recording = make_recording(n=450, with_activity=False)
    array, _, metadata, log = window_recording(recording, imu_columns(), window_size=400)
    assert array.shape == (1, 400, 6)
    assert metadata.iloc[0]["end_sample"] == 400
    assert log["n_incomplete_tail_samples"] == 50


def test_sampling_rate_fallback_is_explicit():
    sensor = pd.DataFrame({"x": [1, 2, 3]})
    rate, info = infer_sampling_frequency(sensor, fallback_hz=200)
    assert rate == 200
    assert not info["verified"]
    assert info["source"] == "documented_fallback"


def test_existing_output_schema_is_checked(tmp_path):
    array, labels, metadata, _ = window_recording(
        make_recording(), imu_columns(), window_size=400, sampling_frequency=200
    )
    from src.windowing import save_window_outputs
    save_window_outputs(tmp_path, array, labels, metadata)
    report = inspect_existing_outputs(
        tmp_path, expected_channels=imu_columns(),
        expected_window_size=400, expected_sampling_frequency=200,
    )
    assert report["valid"]
    assert report["shape"] == [9, 400, 6]


def test_existing_outputs_reject_wrong_channel_order(tmp_path):
    from src.windowing import save_window_outputs
    array, labels, metadata, _ = window_recording(
        make_recording(), imu_columns(), window_size=400, sampling_frequency=200
    )
    save_window_outputs(tmp_path, array, labels, metadata)
    wrong_order = list(reversed(imu_columns()))
    report = inspect_existing_outputs(
        tmp_path, expected_channels=wrong_order,
        expected_window_size=400, expected_sampling_frequency=200,
    )
    assert not report["valid"]
    assert any("channel order" in issue.lower() for issue in report["issues"])
