import subprocess
import sys

import pandas as pd
import pytest

from src.active_filter import (
    active_mask,
    activity_summary,
    filter_active_windows,
    filter_report,
)


@pytest.fixture
def synthetic_data():
    return pd.DataFrame({
        "window_id": ["w1", "w2", "w3", "w4", "w5", "w6"],
        "participant_id": ["BT01", "BT01", "BT01", "BT02", "BT02", "BT02"],
        "trial_id": ["t1", "t1", "t1", "t2", "t2", "t2"],
        "activity_label": ["jump", "jump", "walk", "jump", "walk", "walk"],
        "left_active": [1, 0, 0, 1, 0, 0],
        "right_active": [0, 1, 0, 1, 1, 0],
        "feat": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })


def test_either_and_both_masks(synthetic_data):
    assert active_mask(synthetic_data, "either").tolist() == [
        True, True, False, True, True, False
    ]
    assert active_mask(synthetic_data, "both").tolist() == [
        False, False, False, True, False, False
    ]


def test_filter_preserves_features_and_reports_counts(synthetic_data):
    filtered, report = filter_active_windows(synthetic_data, "either")

    assert filtered["feat"].tolist() == [10.0, 20.0, 40.0, 50.0]
    assert filtered["feat"].tolist() == [10.0, 20.0, 40.0, 50.0]
    assert report.set_index(["participant_id", "activity_label"])[
        "windows_before"
    ].to_dict() == {
        ("BT01", "jump"): 2,
        ("BT01", "walk"): 1,
        ("BT02", "jump"): 1,
        ("BT02", "walk"): 2,
    }
    assert report.set_index(["participant_id", "activity_label"])[
        "windows_after"
    ].to_dict() == {
        ("BT01", "jump"): 2,
        ("BT01", "walk"): 0,
        ("BT02", "jump"): 1,
        ("BT02", "walk"): 1,
    }
    summary = activity_summary(report)
    assert summary.set_index("activity_label")["participants_before"].to_dict() == {
        "jump": 2,
        "walk": 2,
    }
    assert summary.set_index("activity_label")["participants_after"].to_dict() == {
        "jump": 2,
        "walk": 1,
    }


def test_float_and_string_flags_are_accepted(synthetic_data):
    data = synthetic_data.copy()
    data["left_active"] = data["left_active"].astype(float).astype(str)
    data["right_active"] = data["right_active"].astype(float).astype(str)

    assert active_mask(data).tolist() == [
        True, True, False, True, True, False
    ]


@pytest.mark.parametrize("bad_value", [None, 2, "yes"])
def test_invalid_flags_raise(synthetic_data, bad_value):
    data = synthetic_data.copy()
    data["left_active"] = data["left_active"].astype(object)
    data.loc[0, "left_active"] = bad_value

    with pytest.raises(ValueError, match="0 or 1"):
        active_mask(data)


def test_participant_losing_all_windows_names_participant():
    data = pd.DataFrame({
        "participant_id": ["BT01", "BT01", "BT02"],
        "activity_label": ["jump", "walk", "walk"],
        "left_active": [0, 0, 1],
        "right_active": [0, 0, 1],
    })

    with pytest.raises(ValueError, match="BT01"):
        filter_active_windows(data)


def test_cli_writes_reports_and_refuses_input_overwrite(tmp_path, synthetic_data):
    input_path = tmp_path / "v1.csv"
    output_path = tmp_path / "v2.csv"
    report_dir = tmp_path / "reports"
    synthetic_data.to_csv(input_path, index=False)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.active_filter",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--report-dir",
            str(report_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert output_path.is_file()
    assert (report_dir / "active_filter_by_participant.csv").is_file()
    assert (report_dir / "active_filter_by_activity.csv").is_file()
    assert "SHA-256:" in completed.stdout

    refused = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.active_filter",
            "--input",
            str(input_path),
            "--output",
            str(input_path),
        ],
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0
