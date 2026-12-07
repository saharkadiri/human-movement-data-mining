"""Time- and frequency-domain feature extraction for fixed-length IMU windows."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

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
        if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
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


_FFT_BATCH_SIZE = 128


def _as_window_array(
    windows: np.ndarray | pd.DataFrame,
    channel_order: Sequence[str] | None,
) -> tuple[np.ndarray, list[str]]:
    if isinstance(windows, pd.DataFrame):
        if channel_order is None:
            channel_order = select_real_imu_channels(windows.columns)
            if not channel_order:
                raise ValueError(
                    "Could not infer sensor channels from DataFrame; provide "
                    "channel_order or include columns matching the project's "
                    "real IMU channel convention"
                )
        values = windows[list(channel_order)].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
        array = values[np.newaxis, :, :]
    else:
        array = np.asarray(windows)
        if array.ndim == 2:
            array = array[np.newaxis, :, :]
        if array.ndim != 3:
            raise ValueError(
                "windows must have shape (n_windows, n_samples, n_channels)"
            )
        if array.dtype.kind == "c":
            raise ValueError("Window data must contain real-valued sensor values")
        if array.dtype.kind not in "iuf":
            try:
                array = np.asarray(windows, dtype=np.float64)
                if array.ndim == 2:
                    array = array[np.newaxis, :, :]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Window data must contain real-valued numeric sensor values"
                ) from exc
        if channel_order is None:
            channel_order = [
                f"channel_{index}" for index in range(array.shape[2])
            ]

    channels = [str(channel) for channel in channel_order]
    if len(channels) != array.shape[2]:
        raise ValueError(
            "channel_order length must match the window array channel count"
        )
    if array.shape[1] < 2:
        raise ValueError("Each window must contain at least two samples")
    for start in range(0, array.shape[0], _FFT_BATCH_SIZE):
        if not np.isfinite(array[start:start + _FFT_BATCH_SIZE]).all():
            raise ValueError(
                "Window data contains missing or non-finite sensor values"
            )
    return array, channels


def _frequency_values(
    sampling_frequency: float | Sequence[float] | np.ndarray | None,
    n_windows: int,
) -> np.ndarray:
    if sampling_frequency is None:
        raise ValueError(
            "sampling_frequency is required; supply the measured window rate"
        )
    rates = np.asarray(sampling_frequency, dtype=np.float64)
    if rates.ndim == 0:
        rates = np.full(n_windows, float(rates), dtype=np.float64)
    if rates.ndim != 1 or rates.size != n_windows:
        raise ValueError(
            "sampling_frequency must be a scalar or one value per window"
        )
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError("sampling_frequency values must be finite and positive")
    return rates


def _attach_frequency_records(
    features: pd.DataFrame,
    metadata: pd.DataFrame | None,
    labels: pd.DataFrame | None,
    n_windows: int,
) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    if metadata is not None:
        if len(metadata) != n_windows:
            raise ValueError("metadata row count must match the window count")
        records.append(metadata.reset_index(drop=True))
    if labels is not None:
        if len(labels) != n_windows:
            raise ValueError("labels row count must match the window count")
        labels = labels.reset_index(drop=True)
        if metadata is not None:
            overlapping = [column for column in labels if column in metadata]
            for column in overlapping:
                if not labels[column].equals(
                    metadata[column].reset_index(drop=True)
                ):
                    raise ValueError(
                        f"labels and metadata disagree on shared column {column!r}"
                    )
            labels = labels.drop(columns=overlapping)
        records.append(labels)
    if records:
        return pd.concat([*records[:1], features, *records[1:]], axis=1)
    return features


def extract_frequency_domain_features(
    windows: np.ndarray | pd.DataFrame,
    channel_order: Sequence[str] | None = None,
    sampling_frequency: float | Sequence[float] | np.ndarray | None = None,
    metadata: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Extract dominant frequency, spectral energy, and entropy per channel.

    Spectral energy is the one-sided Parseval sum divided by ``N`` and equals
    the sum of squared sample values. DC is included in energy and entropy,
    but excluded when identifying a non-DC dominant frequency. A zero-power
    spectrum has entropy zero, and a signal without non-DC content has
    dominant frequency zero.
    """
    array, channels = _as_window_array(windows, channel_order)
    rates = _frequency_values(sampling_frequency, array.shape[0])

    n_windows, n_samples, n_channels = array.shape
    n_bins = n_samples // 2 + 1
    one_sided_weights = np.full(n_bins, 2.0, dtype=np.float64)
    one_sided_weights[0] = 1.0
    if n_samples % 2 == 0:
        one_sided_weights[-1] = 1.0

    dominant_frequency = np.zeros((n_windows, n_channels), dtype=np.float64)
    energy = np.zeros_like(dominant_frequency)
    entropy = np.zeros_like(dominant_frequency)
    for start in range(0, n_windows, _FFT_BATCH_SIZE):
        end = min(start + _FFT_BATCH_SIZE, n_windows)
        batch = np.asarray(array[start:end], dtype=np.float64)
        magnitude = np.abs(np.fft.rfft(batch, axis=1))
        if not np.isfinite(magnitude).all():
            raise ValueError(
                "Window values are too large for finite frequency features"
            )
        if magnitude.shape[1] > 1:
            non_dc_magnitude = magnitude[:, 1:, :]
            dominant_bins = np.argmax(non_dc_magnitude, axis=1) + 1
            no_non_dc_power = (
                (np.max(non_dc_magnitude, axis=1) == 0)
                | np.all(batch == batch[:, :1, :], axis=1)
            )
            batch_dominant_frequency = (
                rates[start:end, np.newaxis] * (dominant_bins / n_samples)
            )
            batch_dominant_frequency[no_non_dc_power] = 0.0
            dominant_frequency[start:end] = batch_dominant_frequency

        with np.errstate(over="ignore", invalid="ignore"):
            magnitude /= n_samples
            np.square(magnitude, out=magnitude)
            magnitude *= one_sided_weights[np.newaxis, :, np.newaxis]
            power = magnitude
        if not np.isfinite(power).all():
            raise ValueError(
                "Window values are too large for finite frequency features"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            batch_energy = np.sum(power, axis=1) * n_samples
            totals = np.sum(power, axis=1, keepdims=True)
        if not np.isfinite(batch_energy).all() or not np.isfinite(totals).all():
            raise ValueError(
                "Window values are too large for finite frequency features"
            )
        np.divide(
            power,
            totals,
            out=power,
            where=totals > 0,
        )
        log_proportions = np.zeros_like(power)
        np.log2(power, out=log_proportions, where=power > 0)
        log_proportions *= power
        energy[start:end] = batch_energy
        entropy[start:end] = -np.sum(log_proportions, axis=1)

    feature_rows: dict[str, np.ndarray] = {}
    for channel_index, channel in enumerate(channels):
        feature_rows[f"{channel}_dominant_frequency"] = dominant_frequency[
            :, channel_index
        ]
        feature_rows[f"{channel}_spectral_energy"] = energy[:, channel_index]
        feature_rows[f"{channel}_spectral_entropy"] = entropy[:, channel_index]

    features = pd.DataFrame(feature_rows)
    return _attach_frequency_records(features, metadata, labels, n_windows)


def extract_combined_features(
    windows: np.ndarray | pd.DataFrame,
    channel_order: Sequence[str] | None = None,
    metadata: pd.DataFrame | None = None,
    labels: pd.DataFrame | None = None,
    sampling_frequency: float | Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Combine the existing time-domain extractor with frequency features."""
    array, channels = _as_window_array(windows, channel_order)
    if sampling_frequency is None:
        if metadata is None or "sampling_frequency" not in metadata:
            raise ValueError(
                "sampling_frequency is required unless metadata contains it"
            )
        sampling_frequency = pd.to_numeric(
            metadata["sampling_frequency"], errors="coerce"
        ).to_numpy(dtype=np.float64)

    labels_to_add = labels
    if labels is not None and metadata is not None:
        overlap = [column for column in labels if column in metadata]
        for column in overlap:
            if not labels[column].reset_index(drop=True).equals(
                metadata[column].reset_index(drop=True)
            ):
                raise ValueError(
                    f"labels and metadata disagree on shared column {column!r}"
                )
        labels_to_add = labels.drop(columns=overlap)

    time_domain = extract_time_domain_features(
        array,
        channels,
        metadata=metadata,
        labels=labels_to_add,
    )
    record_columns = set(metadata.columns) if metadata is not None else set()
    if labels_to_add is not None:
        record_columns.update(labels_to_add.columns)
    time_feature_columns = [
        column for column in time_domain.columns if column not in record_columns
    ]
    frequency = extract_frequency_domain_features(
        array,
        channels,
        sampling_frequency=sampling_frequency,
    )
    return pd.concat(
        [
            time_domain.reset_index(drop=True),
            frequency.reset_index(drop=True),
        ],
        axis=1,
    ).loc[:, [
        *[column for column in time_domain if column in record_columns],
        *time_feature_columns,
        *frequency.columns,
    ]]


def extract_windowed_feature_dataset(
    windowed_dir: str | Path = Path("data") / "processed" / "windowed_v2",
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load local windowed inputs, validate their alignment, and extract features."""
    windowed_dir = Path(windowed_dir).expanduser()
    sensor_path = windowed_dir / "windowed_sensors.npy"
    labels_path = windowed_dir / "windowed_labels.csv"
    metadata_path = windowed_dir / "windowed_metadata.csv"
    for path in (sensor_path, labels_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Windowed input file not found: {path}")

    windows = np.load(sensor_path, mmap_mode="r")
    labels = pd.read_csv(labels_path)
    metadata = pd.read_csv(metadata_path)
    if windows.ndim != 3:
        raise ValueError(
            "windowed_sensors.npy must have shape "
            "(n_windows, n_samples, n_channels)"
        )
    if windows.shape[0] != len(labels) or windows.shape[0] != len(metadata):
        raise ValueError(
            "Window, label, and metadata row counts must match "
            f"({windows.shape[0]}, {len(labels)}, {len(metadata)})"
        )
    if "sensor_channels" not in metadata:
        raise ValueError("windowed_metadata.csv must include sensor_channels")
    channel_schemas = metadata["sensor_channels"].drop_duplicates()
    if len(channel_schemas) != 1:
        raise ValueError("All windows must have the same sensor channel order")
    channels = str(channel_schemas.iloc[0]).split("|")
    if len(channels) != windows.shape[2]:
        raise ValueError(
            "sensor_channels metadata does not match the sensor array channel count"
        )
    if "sampling_frequency" not in metadata:
        raise ValueError(
            "windowed_metadata.csv must include sampling_frequency"
        )

    feature_dataset = extract_combined_features(
        windows,
        channels,
        metadata=metadata,
        labels=labels,
    )
    if output_path is not None:
        output_path = Path(output_path).expanduser()
        if output_path.resolve() in {
            sensor_path.resolve(),
            labels_path.resolve(),
            metadata_path.resolve(),
        }:
            raise ValueError("Feature output path must not overwrite windowed inputs")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        feature_dataset.to_csv(output_path, index=False)
    return feature_dataset
