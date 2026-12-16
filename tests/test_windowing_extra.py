import numpy as np
import pandas as pd

from src.preprocessing import preprocess_imu, select_real_imu_channels
from src.windowing import window_recording


def test_unusable_channel_is_excluded_and_metadata_remains():
    df = pd.DataFrame({"thigh_imu_l_accel_x": [1, 2, np.nan, 4],
                       "participant_id": ["P"] * 4,
                       "trial_id": ["T"] * 4})
    clean, report = preprocess_imu(df, unusable_missing_percent=20)
    assert "thigh_imu_l_accel_x" not in clean.columns
    assert report["excluded_channels"] == ["thigh_imu_l_accel_x"]
    assert clean[["participant_id", "trial_id"]].shape == (4, 2)


def test_windows_have_no_duplicate_or_misaligned_metadata():
    channels = [f"thigh_imu_l_accel_{a}" for a in "xyz"]
    sensor = pd.DataFrame({c: np.arange(800) + i for i, c in enumerate(channels)})
    recording = {"sensor": sensor, "activity": None,
                 "participant_id": "P", "trial_id": "T"}
    arr, labels, meta, log = window_recording(recording, channels, window_size=400,
                                               overlap=0.5)
    assert arr.shape == (3, 400, 3)
    assert meta["window_id"].is_unique
    assert len(meta) == len(labels)
    assert list(labels.columns) == [
        "activity_label", "left_active", "right_active",
        "left_active_fraction", "right_active_fraction", "active_fraction",
    ]


def test_missing_activity_columns_remain_unlabeled():
    channels = [f"thigh_imu_l_accel_{a}" for a in "xyz"]
    sensor = pd.DataFrame({c: np.arange(800) + i for i, c in enumerate(channels)})
    sensor.insert(0, "time", np.arange(800) / 200.0)
    recording = {"sensor": sensor, "activity": None,
                 "participant_id": "P", "trial_id": "normal_walk_1_1-2_on"}
    arr, labels, meta, log = window_recording(recording, channels, window_size=400,
                                               overlap=0.5)
    assert set(labels["activity_label"]) == {"normal_walk"}
    assert labels["left_active"].isna().all()
    assert labels["right_active"].isna().all()
