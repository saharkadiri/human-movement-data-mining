"""Tests for stable feature-dataset fingerprints."""

import pandas as pd

from scripts.dataset_fingerprint import fingerprint_csv


def test_fingerprint_ignores_row_column_order_and_csv_line_endings(tmp_path):
    data = pd.DataFrame(
        {
            "window_id": ["w2", "w1"],
            "feature_b": [2.5, 1.25],
            "feature_a": [20.0, 10.0],
        }
    )
    lf_path = tmp_path / "lf.csv"
    row_order_path = tmp_path / "row_order.csv"
    column_order_path = tmp_path / "column_order.csv"
    crlf_path = tmp_path / "crlf.csv"
    data.to_csv(lf_path, index=False, lineterminator="\n")
    data.iloc[::-1].to_csv(row_order_path, index=False, lineterminator="\n")
    data.loc[:, ["feature_a", "window_id", "feature_b"]].to_csv(
        column_order_path, index=False, lineterminator="\n"
    )
    data.to_csv(crlf_path, index=False, lineterminator="\r\n")

    expected = fingerprint_csv(lf_path).sha256
    assert fingerprint_csv(row_order_path).sha256 == expected
    assert fingerprint_csv(column_order_path).sha256 == expected
    assert fingerprint_csv(crlf_path).sha256 == expected


def test_fingerprint_changes_when_a_value_changes(tmp_path):
    original = pd.DataFrame(
        {"window_id": ["w1", "w2"], "feature": [1.0, 2.0]}
    )
    changed = original.copy()
    changed.loc[1, "feature"] = 2.1
    original_path = tmp_path / "original.csv"
    changed_path = tmp_path / "changed.csv"
    original.to_csv(original_path, index=False)
    changed.to_csv(changed_path, index=False)

    assert fingerprint_csv(original_path).sha256 != fingerprint_csv(changed_path).sha256
