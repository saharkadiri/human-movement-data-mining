"""Reusable sensor selection and missing-value preprocessing."""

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
    """Select only explicit real thigh/shank/foot accelerometer/gyroscope channels."""
    selected = []
    for column in columns:
        name = str(column).strip()
        if REAL_IMU_PATTERN.match(name.lower()) and "sim" not in name.lower():
            selected.append(name)
    return selected


def sensor_quality_report(data: pd.DataFrame,
                         sensor_columns: Iterable[str] | None = None) -> dict:
    columns = list(sensor_columns) if sensor_columns is not None else select_real_imu_channels(data.columns)
    existing = [c for c in columns if c in data.columns]
    if not existing:
        return {"n_missing": 0, "missing_counts": {}, "missing_percent": {},
                "nonnumeric_counts": {}, "unusable_channels": []}

    missing_counts = data[existing].isna().sum().to_dict()
    missing_percent = (100 * data[existing].isna().mean()).to_dict()
    nonnumeric_counts = {}
    nonfinite_counts = {}
    unusable = []
    for column in existing:
        numeric = pd.to_numeric(data[column], errors="coerce")
        invalid = int(numeric.isna().sum() - data[column].isna().sum())
        nonnumeric_counts[column] = max(invalid, 0)
        finite = np.isfinite(numeric.to_numpy(dtype=np.float64, na_value=np.nan))
        nonfinite_counts[column] = int((~finite & numeric.notna().to_numpy()).sum())
        if not finite.any() or missing_percent[column] >= 100:
            unusable.append(column)
    return {"n_missing": int(data[existing].isna().sum().sum()),
            "missing_counts": missing_counts,
            "missing_percent": missing_percent,
            "nonnumeric_counts": nonnumeric_counts,
            "n_nonfinite": int(sum(nonfinite_counts.values())),
            "nonfinite_counts": nonfinite_counts,
            "unusable_channels": unusable}


def preprocess_imu(data: pd.DataFrame,
                   sensor_columns: Iterable[str] | None = None,
                   max_interpolation_gap: int = 2,
                   unusable_missing_percent: float = 100.0) -> tuple[pd.DataFrame, dict]:
    """Coerce selected channels, interpolate short gaps, and report exclusions."""
    if max_interpolation_gap < 0:
        raise ValueError("max_interpolation_gap must be non-negative")
    if not 0 <= unusable_missing_percent <= 100:
        raise ValueError("unusable_missing_percent must be between 0 and 100")

    columns = list(sensor_columns) if sensor_columns is not None else select_real_imu_channels(data.columns)
    existing = [c for c in columns if c in data.columns]
    before = sensor_quality_report(data, existing)

    clean = data.copy()
    excluded = []
    interpolation_counts = {}
    for column in existing:
        numeric = pd.to_numeric(clean[column], errors="coerce")
        numeric = numeric.where(np.isfinite(numeric.to_numpy(dtype=np.float64, na_value=np.nan)))
        missing_percent = 100 * numeric.isna().mean()
        if missing_percent >= unusable_missing_percent:
            excluded.append(column)
            clean = clean.drop(columns=[column])
            interpolation_counts[column] = 0
            continue
        interpolated = numeric.interpolate(method="linear", limit=max_interpolation_gap,
                                           limit_area="inside")
        interpolation_counts[column] = int((numeric.isna() & interpolated.notna()).sum())
        clean[column] = interpolated

    usable_columns = [c for c in existing if c not in excluded]
    after = sensor_quality_report(clean, usable_columns)
    log = {"selected_channels": usable_columns,
           "excluded_channels": excluded,
           "interpolation_counts": interpolation_counts,
           "before": before,
           "after": after,
           "max_interpolation_gap": max_interpolation_gap}
    return clean, log
