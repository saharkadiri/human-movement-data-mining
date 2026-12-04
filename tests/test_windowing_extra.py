import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess_imu
from src.windowing import window_recording


def test_unusable_channel_is_excluded():
    frame = pd.DataFrame({"thigh_imu_l_accel_x": [np.nan, np.nan, np.nan]})
    clean, log = preprocess_imu(frame)
    assert "thigh_imu_l_accel_x" not in clean.columns
    assert log["excluded_channels"] == ["thigh_imu_l_accel_x"]


def test_missing_requested_channel_fails_with_context():
    sensor = pd.DataFrame({"thigh_imu_l_accel_x": np.arange(400)})
    recording = {"sensor": sensor, "participant_id": "P1", "trial_id": "walk_1"}
    with pytest.raises(ValueError, match="lacks selected channels"):
        window_recording(recording, ["thigh_imu_l_accel_x", "thigh_imu_l_accel_y"])


def test_partial_windows_are_not_silently_accepted():
    sensor = pd.DataFrame({"thigh_imu_l_accel_x": np.arange(450)})
    recording = {"sensor": sensor, "participant_id": "P1", "trial_id": "walk_1"}
    with pytest.raises(ValueError, match="Partial windows are not supported"):
        window_recording(recording, ["thigh_imu_l_accel_x"], discard_incomplete=False)
