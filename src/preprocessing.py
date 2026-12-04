"""Real-IMU channel selection, quality reporting, and conservative gap repair."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd


REAL_IMU_PATTERN = re.compile(
    r"^(thigh|shank|foot)_imu_(l|r|left|right)_(accel|gyro)_(x|y|z)$",
    re.IGNORECASE,
)


def select_real_imu_channels(columns: Iterable[str]) -> list[str]:
    """Return real thigh/shank/foot IMU accelerometer and gyroscope axes only."""
    selected = []
    for column in columns:
        name = str(column).strip()
        lowered = name.lower()
        if REAL_IMU_PATTERN.fullmatch(lowered) and "sim" not in lowered:
            selected.append(name)
    return selected


def sensor_quality_report(
    data: pd.DataFrame,
    sensor_columns: Iterable[str] | None = None,
) -> dict:
    columns = (
        list(sensor_columns) if sensor_columns is not None
        else select_real_imu_channels(data.columns)
    )
    existing = [column for column in columns if column in data.columns]

    missing_counts = {}
    missing_percent = {}
    nonnumeric_counts = {}
    unusable = []
    for column in existing:
        original = data[column]
        numeric = pd.to_numeric(original, errors="coerce")
        missing_counts[column] = int(original.isna().sum())
        missing_percent[column] = float(100 * numeric.isna().mean()) if len(data) else 0.0
        nonnumeric_counts[column] = int((original.notna() & numeric.isna()).sum())
        if numeric.notna().sum() == 0:
            unusable.append(column)

    return {
        "n_rows": int(len(data)),
        "n_channels": len(existing),
        "n_missing": int(sum(missing_counts.values())),
        "n_nonnumeric": int(sum(nonnumeric_counts.values())),
        "missing_counts": missing_counts,
        "missing_percent": missing_percent,
        "nonnumeric_counts": nonnumeric_counts,
        "unusable_channels": unusable,
    }


def _interpolate_only_short_internal_gaps(
    values: pd.Series,
    max_gap: int,
) -> tuple[pd.Series, int]:
    """Fill only complete internal NaN runs whose length is <= max_gap."""
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    result = numeric.copy()
    missing = numeric.isna().to_numpy()
    filled = 0
    index = 0

    while index < len(missing):
        if not missing[index]:
            index += 1
            continue

        start = index
        while index < len(missing) and missing[index]:
            index += 1
        end = index  # exclusive
        gap_length = end - start

        if (
            gap_length <= max_gap
            and start > 0
            and end < len(missing)
            and np.isfinite(numeric.iloc[start - 1])
            and np.isfinite(numeric.iloc[end])
        ):
            left = float(numeric.iloc[start - 1])
            right = float(numeric.iloc[end])
            for offset in range(gap_length):
                fraction = (offset + 1) / (gap_length + 1)
                result.iloc[start + offset] = left + fraction * (right - left)
                filled += 1

    return result, filled


def preprocess_imu(
    data: pd.DataFrame,
    sensor_columns: Iterable[str] | None = None,
    max_interpolation_gap: int = 2,
    unusable_missing_percent: float = 100.0,
) -> tuple[pd.DataFrame, dict]:
    """Convert selected channels to numeric and repair only short internal gaps."""
    if max_interpolation_gap < 0:
        raise ValueError("max_interpolation_gap must be non-negative")
    if not 0 < unusable_missing_percent <= 100:
        raise ValueError("unusable_missing_percent must be in (0, 100]")

    columns = (
        list(sensor_columns) if sensor_columns is not None
        else select_real_imu_channels(data.columns)
    )
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Selected sensor channels are absent: {missing_columns}")

    before = sensor_quality_report(data, columns)
    clean = data.copy()
    excluded = []
    interpolation_counts = {}
    remaining_missing = {}

    for column in columns:
        numeric = pd.to_numeric(clean[column], errors="coerce").astype(float)
        missing_percent = 100 * numeric.isna().mean() if len(numeric) else 100.0

        if numeric.notna().sum() == 0 or missing_percent >= unusable_missing_percent:
            excluded.append(column)
            clean = clean.drop(columns=[column])
            interpolation_counts[column] = 0
            remaining_missing[column] = int(numeric.isna().sum())
            continue

        repaired, count = _interpolate_only_short_internal_gaps(
            numeric, max_interpolation_gap
        )
        clean[column] = repaired
        interpolation_counts[column] = count
        remaining_missing[column] = int(repaired.isna().sum())

    usable = [column for column in columns if column not in excluded]
    after = sensor_quality_report(clean, usable)
    log = {
        "selected_channels": usable,
        "excluded_channels": excluded,
        "interpolation_counts": interpolation_counts,
        "remaining_missing_counts": remaining_missing,
        "before": before,
        "after": after,
        "max_interpolation_gap": max_interpolation_gap,
        "policy": (
            f"Interpolate only internal gaps of at most {max_interpolation_gap} samples; "
            "leave longer and edge gaps missing for window-level rejection."
        ),
    }
    return clean, log
