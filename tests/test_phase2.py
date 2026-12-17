import os
from pathlib import Path

import numpy as np
import pandas as np_pd
import pandas as pd
import pytest

from src.io import discover_participants, discover_trials, load_recording, read_sensor_csv
from src.preprocessing import select_real_imu_channels, sensor_quality_report, preprocess_imu
from src.windowing import (calculate_window_count, extract_activity_category,
                           fraction_binary_flag, infer_sampling_frequency,
                           majority_binary_flag,
                           validate_window_outputs, verify_timestamp_alignment,
                           window_recording, window_recordings,
                           inspect_existing_outputs, save_window_outputs)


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


def test_loader_rejects_ambiguous_activity_label_matches(tmp_path):
    root = tmp_path / "processed"
    sensor_dir = root / "sensors" / "P1"
    label_dir = root / "activity_labels" / "P1"
    sensor_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    (sensor_dir / "P1_walk_1_exo_processed.csv").write_text("time,value\n0,1\n")
    (label_dir / "P1_walk_1_a_activity.csv").write_text("time,left,right\n0,0,0\n")
    (label_dir / "P1_walk_1_b_activity.csv").write_text("time,left,right\n0,0,0\n")

    with pytest.raises(ValueError, match="Ambiguous activity-label files"):
        discover_trials("P1", root)


def test_loader_raises_for_missing_listed_activity_file(tmp_path):
    sensor_path = tmp_path / "sensor.csv"
    pd.DataFrame({"time": [0.0], "thigh_imu_l_accel_x": [1.0]}).to_csv(sensor_path, index=False)
    recording = {"sensor_path": sensor_path,
                 "activity_path": tmp_path / "missing_activity.csv",
                 "participant_id": "P1", "trial_id": "walk_1"}
    with pytest.raises(FileNotFoundError, match="Activity-label file not found"):
        load_recording(recording)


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
    assert result["incomplete_samples"] == 0
    assert calculate_window_count(300, 400, 200)["incomplete_samples"] == 300
    partial = calculate_window_count(450, 400, 200)
    assert partial["incomplete_samples"] == 50
    assert partial["discarded_incomplete_windows"] == 1


def test_window_size_overlap_array_dimensions_and_channel_order():
    recording = make_recording(n=2000, with_activity=False)
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5, sampling_frequency=200)
    assert arr.shape == (9, 400, 6)
    assert len(labels) == 9
    assert len(meta) == 9
    assert log["channel_order"] == imu_columns()
    assert meta["start_sample"].is_monotonic_increasing


def test_activity_category_and_label_columns_include_fractions():
    assert extract_activity_category("ball_toss_1_2_center_off") == "ball_toss"
    assert extract_activity_category("lift_weight_2_0lbs-l-c_on") == "lift_weight"

    recording = make_recording(n=2000, trial="ball_toss_1_2_center_off")
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5, sampling_frequency=200)
    assert list(labels.columns) == [
        "activity_label", "left_active", "right_active",
        "left_active_fraction", "right_active_fraction", "active_fraction",
    ]
    assert set(labels["activity_label"]) == {"ball_toss"}
    assert set(labels["left_active"]).issubset({0, 1})
    assert set(labels["right_active"]).issubset({0, 1})


def test_fraction_binary_flag_for_zero_one_and_tied_windows():
    assert fraction_binary_flag(pd.Series([0] * 4)) == 0.0
    assert fraction_binary_flag(pd.Series([1] * 4)) == 1.0
    assert fraction_binary_flag(pd.Series([0, 0, 1, 1])) == 0.5


def test_window_recording_reports_side_and_either_fractions():
    recording = make_recording(n=24)
    recording["activity"] = pd.DataFrame({
        "time": np.arange(24) / 200.0,
        "left": [0] * 4 + [1] * 4 + [0, 0, 1, 1] + [1] * 4 + [0] * 4 + [1, 1, 0, 0],
        "right": [0] * 4 + [1] * 4 + [0] * 4 + [0] * 4 + [1] * 4 + [0, 1, 1, 0],
    })

    _, labels, _, _ = window_recording(
        recording,
        imu_columns(),
        window_size=4,
        overlap=0,
        step_size=4,
        sampling_frequency=200,
    )

    assert labels[[
        "left_active_fraction", "right_active_fraction", "active_fraction"
    ]].values.tolist() == [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.5, 0.0, 0.5],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 0.5, 0.75],
    ]
    assert labels[["left_active", "right_active"]].values.tolist() == [
        [0, 0], [1, 1], [0, 0], [1, 0], [0, 1], [0, 0]
    ]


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
    assert log["activity_flag_policy"] == "majority vote independently for left and right"


def test_majority_voting_ties_and_invalid_values():
    label, details = majority_binary_flag(pd.Series([0, 1, 0, 1]))
    assert label == 0
    assert details["tie"]

    label, details = majority_binary_flag(pd.Series([1, 1, np.nan, -1]))
    assert label == 1
    assert details["count_one"] == 2
    assert details["missing_or_invalid"] == 2
    label, details = majority_binary_flag(pd.Series([np.nan, -1]))
    assert label is None
    assert details["tie"]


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
    r1 = make_recording(n=2000, participant="P1", trial="T1")
    r2 = make_recording(n=1000, participant="P2", trial="T2")
    arr, labels, meta, log = window_recordings([r1, r2], imu_columns())
    assert arr.ndim == 3
    assert set(meta["participant_id"]) == {"P1", "P2"}
    assert len(meta) == len(labels) == arr.shape[0]
    validation = validate_window_outputs(arr, labels, meta, imu_columns())
    assert validation["valid"]


def test_output_validation_detects_missing_recordings_and_bad_values():
    recording = make_recording(n=800, participant="P1", trial="walk_1")
    arr, labels, meta, _ = window_recording(recording, imu_columns())
    report = validate_window_outputs(arr, labels, meta, imu_columns(),
                                     expected_recordings=[("P1", "walk_1"), ("P2", "stairs_1")])
    assert not report["valid"]
    assert any("missing 1 expected recordings" in issue for issue in report["issues"])

    labels.loc[0, "left_active"] = pd.NA
    report = validate_window_outputs(arr, labels, meta, imu_columns())
    assert not report["valid"]
    assert any("left_active" in issue for issue in report["issues"])


def test_window_outputs_are_staged_and_validated_before_reuse(tmp_path):
    recording = make_recording(n=800, participant="P1", trial="walk_1")
    arr, labels, meta, _ = window_recording(recording, imu_columns())
    saved = save_window_outputs(tmp_path, arr, labels, meta)
    assert set(saved) == {"sensors", "labels", "metadata"}
    report = inspect_existing_outputs(
        tmp_path, expected_channel_count=len(imu_columns()), expected_window_size=400,
        expected_recordings=[("P1", "walk_1")],
    )
    assert report["valid"]

    with pytest.raises(FileExistsError):
        save_window_outputs(tmp_path, arr, labels, meta)


def test_incomplete_windows_are_discarded():
    recording = make_recording(n=450, with_activity=False)
    arr, labels, meta, log = window_recording(recording, imu_columns(), window_size=400,
                                               overlap=0.5)
    assert arr.shape == (1, 400, 6)
    assert meta.iloc[0]["end_sample"] == 400
    assert log["n_incomplete_samples"] == 50
    assert log["n_discarded_incomplete_windows"] == 1
    with pytest.raises(ValueError, match="Partial or padded windows are not supported"):
        window_recording(recording, imu_columns(), discard_incomplete=False)


def test_recording_shorter_than_window_is_a_valid_empty_result():
    recording = make_recording(n=330, trial="stairs_1_10_down_off")
    arr, labels, meta, log = window_recording(recording, imu_columns())
    assert arr.shape == (0, 400, len(imu_columns()))
    assert labels.empty and meta.empty
    assert len(meta.columns) > 0
    assert log["n_incomplete_samples"] == 330
    assert log["n_discarded_incomplete_windows"] == 1
    assert validate_window_outputs(arr, labels, meta, imu_columns(),
                                   expected_recordings=[])["valid"]


def test_sampling_frequency_from_time_column():
    sensor = pd.DataFrame({"time": np.arange(100) * 0.005,
                           "thigh_imu_l_accel_x": np.zeros(100)})
    rate, info = infer_sampling_frequency(sensor)
    assert abs(rate - 200) < 1e-6
    assert info["verified"]


def test_sampling_frequency_rejects_nonmonotonic_and_mismatched_data():
    sensor = pd.DataFrame({"time": np.arange(100) / 100.0,
                           "thigh_imu_l_accel_x": np.zeros(100)})
    with pytest.raises(ValueError, match="resampling is required"):
        window_recording(
            {"sensor": sensor, "activity": None, "participant_id": "P", "trial_id": "T"},
            ["thigh_imu_l_accel_x"],
        )

    sensor.loc[2, "time"] = sensor.loc[1, "time"]
    with pytest.raises(ValueError, match="strictly increasing"):
        infer_sampling_frequency(sensor)

    sensor["time"] = np.arange(100) / 200.0
    sensor.loc[50:, "time"] += 0.01
    with pytest.raises(ValueError, match="sampling gap"):
        infer_sampling_frequency(sensor)


def test_non_finite_sensor_values_are_reported_and_interpolated():
    data = pd.DataFrame({"thigh_imu_l_accel_x": [1.0, np.inf, 3.0]})
    quality = sensor_quality_report(data)
    assert quality["n_nonfinite"] == 1
    clean, report = preprocess_imu(data)
    assert clean["thigh_imu_l_accel_x"].tolist() == [1.0, 2.0, 3.0]
    assert report["interpolation_counts"]["thigh_imu_l_accel_x"] == 1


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
