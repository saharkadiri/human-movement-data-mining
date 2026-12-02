import os
from pathlib import Path

import numpy as np
import pandas as np_pd
import pandas as pd
import pytest

from src.io import discover_participants, discover_trials, load_recording, read_sensor_csv
from src.preprocessing import select_real_imu_channels, sensor_quality_report, preprocess_imu
from src.windowing import (calculate_window_count, extract_activity_category,
                           infer_sampling_frequency, majority_binary_flag,
                           validate_window_outputs, verify_timestamp_alignment,
                           window_recording, window_recordings,
                           inspect_existing_outputs)


def imu_columns():
    return [f"thigh_imu_l_accel_{axis}" for axis in "xyz"] + [
        f"thigh_imu_l_gyro_{axis}" for axis in "xyz"]


def make_recording(n=2000, participant="P1", trial="T1", with_activity=True):
    cols = imu_columns()
    sensor = pd.DataFrame({c: np.arange(n, dtype=float) + i for i, c in enumerate(cols)})
    sensor.insert(0, "time", np.arange(n) / 200.0)
    activity = None
    if with_activity:
        activity = pd.DataFrame({"time": np.arange(n) / 200.0,
                                 "left": [0] * (n // 2) + [1] * (n - n // 2),
                                 "right": [0] * n})
    return {"participant_id": participant, "trial_id": trial,
            "sensor": sensor, "activity": activity,
            "sensor_path": "synthetic.csv", "activity_path": None}


def test_loader_discovery_and_invalid_csv(tmp_path):
    root = tmp_path / "processed"
    sensor_dir = root / "sensors" / "P1"
    sensor_dir.mkdir(parents=True)
    pd.DataFrame({"time": [0, .005], "thigh_imu_l_accel_x": [1, 2]}).to_csv(sensor_dir / "P1_walk_1_exo_processed.csv", index=False)
    (root / "activity_labels" / "P1").mkdir(parents=True)

    assert discover_participants(root) == ["P1"]
    trials = discover_trials("P1", root)
    assert trials[0]["trial_id"] == "walk_1"
    assert read_sensor_csv(trials[0]["sensor_path"]).shape == (2, 2)
    with pytest.raises(FileNotFoundError):
        read_sensor_csv(tmp_path / "missing.csv")


def test_loader_rejects_invalid_csv(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("")
    with pytest.raises(ValueError):
        read_sensor_csv(p)


def test_real_imu_selection_excludes_simulated_and_non_imu():
    columns = imu_columns() + [
        "joint_angle_knee", "insole_pressure", "simulated_thigh_imu_l_accel_x",
        "participant_id", "trial_id", "activity_id"]
    selected = select_real_imu_channels(columns)
    assert set(selected) == set(imu_columns())


def test_missing_values_and_interpolation_preserve_metadata():
    df = pd.DataFrame({"thigh_imu_l_accel_x": [1.0, np.nan, np.nan, 4.0],
                       "participant_id": [1, 1, 1, 1],
                       "trial_id": ["a", "a", "a", "a"]})
    clean, report = preprocess_imu(df, ["thigh_imu_l_accel_x"])
    assert clean["participant_id"].tolist() == [1, 1, 1, 1]
    assert report["interpolation_counts"]["thigh_imu_l_accel_x"] == 2
    quality = sensor_quality_report(df)
    assert quality["n_missing"] == 2


def test_window_formula_for_ten_seconds():
    result = calculate_window_count(2000, 400, 200)
    assert result["complete_windows"] == 9


def test_window_size_overlap_array_dimensions_and_channel_order():
    recording = make_recording(n=2000, with_activity=False)
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5, sampling_frequency=200)
    assert arr.shape == (9, 400, 6)
    assert len(labels) == 9
    assert len(meta) == 9
    assert log["channel_order"] == imu_columns()
    assert meta["start_sample"].is_monotonic_increasing


def test_activity_category_and_three_column_labels():
    assert extract_activity_category("ball_toss_1_2_center_off") == "ball_toss"
    assert extract_activity_category("lift_weight_2_0lbs-l-c_on") == "lift_weight"

    recording = make_recording(n=2000, trial="ball_toss_1_2_center_off")
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5, sampling_frequency=200)
    assert list(labels.columns) == ["activity_label", "left_active", "right_active"]
    assert set(labels["activity_label"]) == {"ball_toss"}
    assert set(labels["left_active"]).issubset({0, 1})
    assert set(labels["right_active"]).issubset({0, 1})


def test_changing_activation_flags_use_majority_and_do_not_discard_windows():
    recording = make_recording(n=2000)
    recording["activity"] = pd.DataFrame({
        "time": np.arange(2000) / 200.0,
        "left": ([0] * 300 + [1] * 100) * 5,
        "right": ([1] * 200 + [0] * 200) * 5,
    })
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5, sampling_frequency=200)
    assert arr.shape[0] == 9
    assert len(labels) == 9
    assert log["n_discarded"] == 0


def test_majority_voting_ties_and_invalid_values():
    label, details = majority_binary_flag(pd.Series([0, 1, 0, 1]))
    assert label == 0
    assert details["tie"]

    label, details = majority_binary_flag(pd.Series([1, 1, np.nan, -1]))
    assert label == 1
    assert details["count_one"] == 2
    assert details["missing_or_invalid"] == 2


def test_timestamp_alignment_and_mismatch_detection():
    sensor = pd.DataFrame({"time": np.arange(4) * 0.005, "x": np.zeros(4)})
    activity = pd.DataFrame({"time": np.arange(4) * 0.005, "left": np.zeros(4), "right": np.zeros(4)})
    assert verify_timestamp_alignment(sensor, activity)["aligned"]

    activity["time"] += 0.01
    with pytest.raises(ValueError, match="misaligned"):
        verify_timestamp_alignment(sensor, activity)

    with pytest.raises(ValueError, match="timestamp length mismatch"):
        verify_timestamp_alignment(sensor, activity.iloc[:3])


def test_no_crossing_participant_or_trial_and_metadata_consistency():
    r1 = make_recording(n=2000, participant="P1", trial="T1", with_activity=False)
    r2 = make_recording(n=1000, participant="P2", trial="T2", with_activity=False)
    arr, labels, meta, log = window_recordings([r1, r2], imu_columns())
    assert arr.ndim == 3
    assert set(meta["participant_id"]) == {"P1", "P2"}
    assert len(meta) == len(labels) == arr.shape[0]
    validation = validate_window_outputs(arr, labels, meta, imu_columns())
    assert validation["valid"]


def test_incomplete_windows_are_discarded():
    recording = make_recording(n=450, with_activity=False)
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5)
    assert arr.shape == (1, 400, 6)
    assert meta.iloc[0]["end_sample"] == 400


def test_sampling_frequency_from_time_column():
    sensor = pd.DataFrame({"time": np.arange(100) * 0.005,
                           "thigh_imu_l_accel_x": np.zeros(100)})
    rate, info = infer_sampling_frequency(sensor)
    assert abs(rate - 200) < 1e-6
    assert info["verified"]


def test_existing_output_validation_reports_missing_schema(tmp_path):
    np.save(tmp_path / "windowed_sensors.npy", np.zeros((3, 400, 36)))
    pd.DataFrame({"activity_label": ["walk"] * 3,
                  "left_active": [0, 0, 0],
                  "right_active": [0, 0, 0]}).to_csv(tmp_path / "windowed_labels.csv", index=False)
    pd.DataFrame({"participant_id": ["P1"] * 3, "trial_id": ["T1"] * 3,
                  "window_index": [0, 1, 2], "start_time": [0, 1, 2],
                  "end_time": [2, 3, 4]}).to_csv(tmp_path / "windowed_metadata.csv", index=False)
    report = inspect_existing_outputs(tmp_path, expected_channel_count=36)
    assert report["all_exist"]
    assert not report["valid"]
    assert any("required compatibility fields" in x for x in report["issues"])
