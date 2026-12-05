"""Time-domain feature extraction for fixed-length IMU windows."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from src.preprocessing import select_real_imu_channels


STATISTIC_SUFFIXES = ("mean", "std", "min", "max", "range", "rms")


def _as_finite_1d(signal: Iterable[float], name: str = "signal") -> np.ndarray:
    values = np.asarray(list(signal), dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional signal")
    if values.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains missing or non-finite values")
    return values


def extract_statistical_features(signal: Iterable[float],
                                 name: str = "signal") -> dict[str, float]:
    """Calculate population mean, standard deviation, extrema, range, and RMS."""
    values = _as_finite_1d(signal, name)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    return {
        f"{name}_mean": float(np.mean(values)),
        f"{name}_std": float(np.std(values, ddof=0)),
        f"{name}_min": minimum,
        f"{name}_max": maximum,
        f"{name}_range": float(maximum - minimum),
        f"{name}_rms": float(np.sqrt(np.mean(np.square(values)))),
    }


def calculate_acceleration_magnitude(acc_x: Iterable[float],
                                     acc_y: Iterable[float],
                                     acc_z: Iterable[float]) -> np.ndarray:
    """Calculate sqrt(x^2 + y^2 + z^2) sample-wise for three acceleration axes."""
    x = _as_finite_1d(acc_x, "acc_x")
    y = _as_finite_1d(acc_y, "acc_y")
    z = _as_finite_1d(acc_z, "acc_z")
    if not (x.size == y.size == z.size):
        raise ValueError("Acceleration axes must have the same length")
    return np.sqrt(np.square(x) + np.square(y) + np.square(z))


def calculate_axis_correlations(acc_x: Iterable[float],
                                acc_y: Iterable[float],
                                acc_z: Iterable[float],
                                prefix: str = "acc") -> dict[str, float]:
    """Calculate pairwise Pearson correlations for three acceleration axes."""
    x = _as_finite_1d(acc_x, f"{prefix}_x")
    y = _as_finite_1d(acc_y, f"{prefix}_y")
    z = _as_finite_1d(acc_z, f"{prefix}_z")
    if not (x.size == y.size == z.size):
        raise ValueError("Acceleration axes must have the same length")

    def correlation(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2:
            return float("nan")
        a_centered = a - np.mean(a)
        b_centered = b - np.mean(b)
        denominator = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
        if denominator == 0.0:
            return float("nan")
        value = float(np.dot(a_centered, b_centered) / denominator)
        value = float(np.clip(value, -1.0, 1.0))
        if abs(value) >= 1.0 - 1e-12:
            value = float(np.sign(value))
        return value

    return {
        f"{prefix}_x_corr_{prefix}_y": correlation(x, y),
        f"{prefix}_x_corr_{prefix}_z": correlation(x, z),
        f"{prefix}_y_corr_{prefix}_z": correlation(y, z),
    }


# Short aliases for callers that use the task names directly.
statistical_features = extract_statistical_features
acceleration_magnitude = calculate_acceleration_magnitude
axis_correlations = calculate_axis_correlations


def _acceleration_triads(channel_order: Sequence[str]) -> list[tuple[str, str, str, str]]:
    """Discover acceleration groups from actual dataset channel names."""
    triads: dict[str, dict[str, str]] = {}
    pattern = re.compile(r"^(?P<prefix>.+)_accel_(?P<axis>[xyz])$", re.IGNORECASE)
    for channel in channel_order:
        match = pattern.match(str(channel).strip())
        if match:
            prefix = match.group("prefix")
            triads.setdefault(prefix, {})[match.group("axis").lower()] = str(channel)

    return [
        (prefix, axes["x"], axes["y"], axes["z"])
        for prefix, axes in triads.items()
        if set(axes) == {"x", "y", "z"}
    ]


def extract_time_domain_features(
    windows: np.ndarray | pd.DataFrame,
    channel_order: Iterable[str] | None = None,
    metadata: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Extract one time-domain feature row per window.

    Constant-axis correlations are undefined and are returned as ``NaN``.
    Participant, trial, and activity fields are preserved only as record
    metadata; they are never included in the statistical feature input.
    """
    if isinstance(windows, pd.DataFrame):
        if channel_order is None:
            channel_order = select_real_imu_channels(windows.columns)
            if not channel_order:
                raise ValueError(
                    "Could not infer sensor channels from DataFrame; provide channel_order "
                    "or include columns matching the project's real IMU channel convention"
                )
        values = windows[list(channel_order)].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
        array = values[np.newaxis, :, :]
    else:
        array = np.asarray(windows, dtype=np.float64)
        if array.ndim == 2:
            array = array[np.newaxis, :, :]
        if array.ndim != 3:
            raise ValueError("windows must have shape (n_windows, n_samples, n_channels)")

    if channel_order is None:
        channel_order = [f"channel_{index}" for index in range(array.shape[2])]
    else:
        channel_order = list(channel_order)
    if len(channel_order) != array.shape[2]:
        raise ValueError("channel_order length must match the window array channel count")
    if metadata is not None and len(metadata) != len(array):
        raise ValueError("metadata row count must match the window count")
    if labels is not None and len(labels) != len(array):
        raise ValueError("labels row count must match the window count")
    triads = _acceleration_triads(channel_order)
    if array.shape[0] == 0:
        feature_columns = [f"{channel}_{suffix}" for channel in channel_order
                           for suffix in STATISTIC_SUFFIXES]
        for prefix, _, _, _ in triads:
            magnitude_name = f"{prefix}_accel_magnitude"
            feature_columns.extend(
                f"{magnitude_name}_{suffix}" for suffix in STATISTIC_SUFFIXES
            )
            correlation_prefix = f"{prefix}_accel"
            feature_columns.extend([
                f"{correlation_prefix}_x_corr_{correlation_prefix}_y",
                f"{correlation_prefix}_x_corr_{correlation_prefix}_z",
                f"{correlation_prefix}_y_corr_{correlation_prefix}_z",
            ])
        columns = list(metadata.columns) if metadata is not None else []
        columns.extend(feature_columns)
        if labels is not None:
            columns.extend(labels.columns)
        return pd.DataFrame(columns=columns)
    if not np.isfinite(array).all():
        raise ValueError("Window data contains missing or non-finite sensor values")

    feature_rows: list[dict[str, float]] = []

    for window in array:
        row: dict[str, float] = {}
        for channel_index, channel in enumerate(channel_order):
            row.update(extract_statistical_features(window[:, channel_index], channel))

        for prefix, x_channel, y_channel, z_channel in triads:
            channel_to_index = {channel: index for index, channel in enumerate(channel_order)}
            x = window[:, channel_to_index[x_channel]]
            y = window[:, channel_to_index[y_channel]]
            z = window[:, channel_to_index[z_channel]]

            magnitude_name = f"{prefix}_accel_magnitude"
            magnitude = calculate_acceleration_magnitude(x, y, z)
            row.update(extract_statistical_features(magnitude, magnitude_name))
            row.update(calculate_axis_correlations(x, y, z, f"{prefix}_accel"))

        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)

    if metadata is not None:
        features = pd.concat(
            [metadata.reset_index(drop=True), features],
            axis=1,
        )
    if labels is not None:
        features = pd.concat(
            [features.reset_index(drop=True), labels.reset_index(drop=True)],
            axis=1,
        )
    return features


extract_features = extract_time_domain_features
time_domain_features = extract_time_domain_features
