import pandas as pd
import pytest

import src.active_filter as active_filter
from src.active_filter import (
    FRACTION_COLUMNS,
    active_mask,
    activity_summary,
    filter_active_windows,
    merge_activity_fractions,
    participant_summary,
)
from src.leakage_checks import get_predictor_columns


@pytest.fixture
def synthetic_features():
    return pd.DataFrame({
        "window_id": ["w1", "w2", "w3", "w4", "w5", "w6"],
        "participant_id": ["BT01", "BT01", "BT01", "BT02", "BT02", "BT02"],
        "trial_id": ["t1", "t1", "t2", "t3", "t3", "t4"],
        "activity_label": [
            "ball_toss", "ball_toss", "cutting", "jump", "jump", "stairs",
        ],
        "left_active": [0, 0, 0, 1, 0, 0],
        "right_active": [0, 0, 0, 0, 1, 0],
        "feat": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })


@pytest.fixture
def synthetic_fractions():
    return pd.DataFrame({
        "window_id": ["w1", "w2", "w3", "w4", "w5", "w6"],
        "left_active_fraction": [0.24, 0.25, 0.15, 0.70, 0.0, 0.0],
        "right_active_fraction": [0.0, 0.0, 0.15, 0.0, 0.70, 0.0],
        "active_fraction": [0.24, 0.25, 0.30, 0.70, 0.70, 0.0],
    })


def test_default_fraction_rule_drops_024_and_keeps_025(
    synthetic_features,
    synthetic_fractions,
):
    merged = merge_activity_fractions(synthetic_features, synthetic_fractions)
    assert active_mask(merged).tolist() == [
        False, True, True, True, True, False
    ]


def test_legacy_majority_rule_uses_either_side(
    synthetic_features,
    synthetic_fractions,
):
    merged = merge_activity_fractions(synthetic_features, synthetic_fractions)
    assert active_mask(merged, rule="majority").tolist() == [
        False, False, False, True, True, False
    ]


@pytest.mark.parametrize("threshold", [0, -0.1, 1.01, float("nan"), float("inf")])
def test_invalid_threshold_is_rejected(synthetic_features, threshold):
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        active_mask(synthetic_features.assign(active_fraction=0.5), threshold)


def test_merge_fails_for_missing_raw_window(synthetic_features, synthetic_fractions):
    with pytest.raises(ValueError, match="1 missing"):
        merge_activity_fractions(synthetic_features, synthetic_fractions.iloc[:-1])


def test_merge_fails_for_extra_raw_window(synthetic_features, synthetic_fractions):
    extra = pd.concat([
        synthetic_fractions,
        pd.DataFrame({
            "window_id": ["extra"],
            "left_active_fraction": [0.5],
            "right_active_fraction": [0.0],
            "active_fraction": [0.5],
        }),
    ], ignore_index=True)
    with pytest.raises(ValueError, match="1 extra"):
        merge_activity_fractions(synthetic_features, extra)


def test_merge_fails_for_duplicate_window_ids(synthetic_features, synthetic_fractions):
    duplicate = pd.concat([synthetic_fractions, synthetic_fractions.iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        merge_activity_fractions(synthetic_features, duplicate)


def test_merge_enforces_requested_window_count(synthetic_features, synthetic_fractions):
    with pytest.raises(ValueError, match="Expected 7 feature windows"):
        merge_activity_fractions(
            synthetic_features,
            synthetic_fractions,
            expected_window_count=7,
        )


def test_filter_reports_participant_and_activity_counts(
    synthetic_features,
    synthetic_fractions,
):
    merged = merge_activity_fractions(synthetic_features, synthetic_fractions)
    filtered, pair_report = filter_active_windows(merged)

    assert filtered["window_id"].tolist() == ["w2", "w3", "w4", "w5"]
    assert filtered["feat"].tolist() == [20.0, 30.0, 40.0, 50.0]
    pair_counts = pair_report.set_index(
        ["participant_id", "activity_label"]
    )["windows_after"].to_dict()
    assert pair_counts[("BT02", "stairs")] == 0

    by_participant = participant_summary(pair_report)
    assert by_participant.set_index("participant_id")[
        "windows_after"
    ].to_dict() == {"BT01": 2, "BT02": 2}
    by_activity = activity_summary(pair_report)
    assert by_activity.set_index("activity_label")[
        "windows_after"
    ].to_dict() == {
        "ball_toss": 1,
        "cutting": 1,
        "jump": 2,
        "stairs": 0,
    }


def test_participant_losing_all_windows_is_rejected():
    data = pd.DataFrame({
        "participant_id": ["BT01", "BT02"],
        "activity_label": ["jump", "jump"],
        "active_fraction": [0.0, 0.5],
    })
    with pytest.raises(ValueError, match="BT01"):
        filter_active_windows(data)


def test_cli_rebuilds_output_with_monkeypatched_raw_step(
    tmp_path,
    monkeypatch,
    capsys,
    synthetic_features,
    synthetic_fractions,
):
    input_path = tmp_path / "features_v1.csv"
    output_path = tmp_path / "features_v2.csv"
    report_dir = tmp_path / "reports"
    synthetic_features.to_csv(input_path, index=False)
    input_bytes = input_path.read_bytes()

    monkeypatch.setattr(
        active_filter,
        "EXPECTED_FEATURE_WINDOW_COUNT",
        len(synthetic_features),
    )
    monkeypatch.setattr(
        active_filter,
        "rebuild_activity_fractions",
        lambda data_dir: synthetic_fractions.copy(),
    )
    result = active_filter.main([
        "--input", str(input_path),
        "--output", str(output_path),
        "--raw-data-dir", str(tmp_path / "not-used"),
        "--report-dir", str(report_dir),
    ])

    assert result == 0
    output = pd.read_csv(output_path)
    assert output.columns.tolist() == [
        *synthetic_features.columns,
        *FRACTION_COLUMNS,
    ]
    assert output["window_id"].tolist() == ["w2", "w3", "w4", "w5"]
    pd.testing.assert_frame_equal(
        output[synthetic_features.columns],
        synthetic_features.iloc[[1, 2, 3, 4]].reset_index(drop=True),
        check_dtype=False,
    )
    assert get_predictor_columns(output) == ["feat"]
    assert input_path.read_bytes() == input_bytes
    assert (report_dir / "active_filter_by_participant.csv").is_file()
    assert (report_dir / "active_filter_by_activity.csv").is_file()
    assert (report_dir / "active_filter_by_participant_activity.csv").is_file()

    stdout = capsys.readouterr().out
    assert "left_active_fraction > 0.5 vs left_active: 100.000000%" in stdout
    assert "right_active_fraction > 0.5 vs right_active: 100.000000%" in stdout
    assert "WARNING: participant/activity pairs left with 0 windows: BT02/stairs" in stdout
    assert "SHA-256:" in stdout


def test_cli_refuses_to_overwrite_input(tmp_path):
    input_path = tmp_path / "features_v1.csv"
    input_path.write_text("window_id\nw1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Input and output paths must be different"):
        active_filter.main(["--input", str(input_path), "--output", str(input_path)])
