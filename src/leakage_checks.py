"""Explicit leakage assertions for participant-based model evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


METADATA_COLUMNS = {
    "window_id",
    "participant_id",
    "trial_id",
    "activity_label",
    "start_sample",
    "end_sample",
    "start_time",
    "end_time",
    "window_duration",
    "sampling_frequency",
    "window_index",
    "sensor_channels",
    "left_active",
    "right_active",
    "left_active_fraction",
    "right_active_fraction",
    "active_fraction",
}


def get_predictor_columns(
    data: pd.DataFrame,
    target_column: str = "activity_label",
) -> list[str]:
    """Select numeric feature columns while excluding metadata and all identifier columns."""
    if target_column not in data.columns:
        raise ValueError(f"Missing target column: {target_column}")
    excluded = METADATA_COLUMNS | {target_column}
    predictors = [
        column
        for column in data.select_dtypes(include=[np.number]).columns
        if column not in excluded
    ]
    if not predictors:
        raise ValueError("No numeric predictor columns remain after metadata exclusion")
    return predictors


def validate_predictor_columns(
    data: pd.DataFrame,
    predictor_columns: list[str] | tuple[str, ...] | np.ndarray,
    target_column: str = "activity_label",
) -> list[str]:
    """Validate explicitly supplied predictor names and reject identifier leakage."""
    predictors = list(predictor_columns)
    if not predictors:
        raise ValueError("Predictor list is empty")
    if len(predictors) != len(set(predictors)):
        raise ValueError("Duplicate predictor names are not allowed")
    missing = [column for column in predictors if column not in data.columns]
    if missing:
        raise ValueError(f"Requested predictor columns are missing: {missing}")
    if target_column in predictors:
        raise ValueError("Target column must not be included in predictor columns")
    excluded = METADATA_COLUMNS
    leaked = [column for column in predictors if column in excluded]
    if leaked:
        raise ValueError(
            f"Metadata or identifier columns cannot be predictors: {leaked}"
        )
    for column in ("participant_id", "trial_id", "window_id"):
        if column in predictors:
            raise ValueError(f"Identifier column cannot be used as predictor: {column}")
    nonnumeric = [
        column for column in predictors
        if not is_numeric_dtype(data[column].dtype)
    ]
    if nonnumeric:
        raise ValueError(f"Predictor columns must be numeric: {nonnumeric}")
    return predictors


def _validate_indices(
    data: pd.DataFrame,
    indices: np.ndarray,
    set_name: str,
) -> np.ndarray:
    """Convert one positional split index array and validate its bounds and shape."""
    try:
        result = np.asarray(indices)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{set_name} indices are invalid") from exc
    if result.ndim != 1:
        raise ValueError(f"{set_name} indices must be one-dimensional")
    if result.size == 0:
        raise AssertionError(f"{set_name} set cannot be empty")
    if not np.issubdtype(result.dtype, np.integer):
        raise ValueError(f"{set_name} indices must be integer positional indices")
    if np.any(result < 0) or np.any(result >= len(data)):
        raise ValueError(f"{set_name} indices are outside the supplied DataFrame")
    if len(set(result.tolist())) != len(result):
        raise AssertionError(f"{set_name} indices contain duplicates")
    return result


def assert_outer_split(
    data: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    participant_column: str = "participant_id",
) -> None:
    """Validate one LOPO outer split."""
    if participant_column not in data.columns:
        raise ValueError(f"Missing participant column: {participant_column}")
    if data[participant_column].isna().any():
        raise ValueError(f"{participant_column} contains missing values")
    train_indices = _validate_indices(data, train_indices, "Outer training")
    test_indices = _validate_indices(data, test_indices, "Outer test")
    if set(train_indices.tolist()) & set(test_indices.tolist()):
        raise AssertionError("Outer training and test indices overlap")
    if set(train_indices.tolist()) | set(test_indices.tolist()) != set(range(len(data))):
        raise AssertionError("Outer split omits one or more rows")
    train = data.iloc[train_indices]
    test = data.iloc[test_indices]
    train_participants = set(train[participant_column].dropna().unique())
    test_participants = set(test[participant_column].dropna().unique())
    if train_participants & test_participants:
        raise AssertionError("Outer training and test participant IDs overlap")
    if len(test_participants) != 1:
        raise AssertionError("Outer test set must contain exactly one participant")
    if len(train) == 0 or len(test) == 0:
        raise AssertionError("Outer split cannot contain an empty training or test set")
    held_out = next(iter(test_participants))
    held_out_positions = set(
        np.flatnonzero(data[participant_column].to_numpy() == held_out).tolist()
    )
    if set(test_indices.tolist()) != held_out_positions:
        raise AssertionError("Outer test set does not contain all held-out participant rows")
    if len(train[train[participant_column] == held_out]) != 0:
        raise AssertionError("Held-out participant appears in outer training")


def assert_every_participant_held_out(
    data: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    participant_column: str = "participant_id",
) -> None:
    """Validate that every eligible participant is held out exactly once."""
    if not splits:
        raise AssertionError("At least one outer split is required")
    if participant_column not in data.columns:
        raise ValueError(f"Missing participant column: {participant_column}")
    if data[participant_column].isna().any():
        raise ValueError(f"{participant_column} contains missing values")
    held_out = []
    for _, test_indices in splits:
        test_indices = _validate_indices(data, test_indices, "Outer test")
        test_participants = set(
            data.iloc[test_indices][participant_column].dropna().unique()
        )
        if len(test_participants) != 1:
            raise AssertionError("Outer test set must contain exactly one participant")
        held_out.extend(test_participants)

    expected = set(data[participant_column].dropna().unique())
    actual = set(held_out)
    if actual != expected:
        raise AssertionError("Outer splits do not hold out every eligible participant")
    counts = pd.Series(held_out).value_counts()
    if not (counts == 1).all():
        raise AssertionError("A participant was held out more than once")


def assert_inner_split(
    outer_training_data: pd.DataFrame,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    outer_test_participants: set[object],
    participant_column: str = "participant_id",
) -> None:
    """Validate one inner participant split and absence of the outer held-out participant."""
    if participant_column not in outer_training_data.columns:
        raise ValueError(f"Missing participant column: {participant_column}")
    if outer_training_data[participant_column].isna().any():
        raise ValueError(f"{participant_column} contains missing values")
    train_indices = _validate_indices(outer_training_data, train_indices, "Inner training")
    validation_indices = _validate_indices(
        outer_training_data,
        validation_indices,
        "Inner validation",
    )
    if set(train_indices.tolist()) & set(validation_indices.tolist()):
        raise AssertionError("Inner training and validation indices overlap")
    if (
        set(train_indices.tolist()) | set(validation_indices.tolist())
        != set(range(len(outer_training_data)))
    ):
        raise AssertionError("Inner split omits one or more rows")
    train = outer_training_data.iloc[train_indices]
    validation = outer_training_data.iloc[validation_indices]
    train_participants = set(train[participant_column].dropna().unique())
    validation_participants = set(validation[participant_column].dropna().unique())
    if train_participants & validation_participants:
        raise AssertionError("Inner training and validation participant IDs overlap")
    if train_participants & outer_test_participants:
        raise AssertionError("Outer test participant appears in inner training")
    if validation_participants & outer_test_participants:
        raise AssertionError("Outer test participant appears in inner validation")


def assert_trial_no_overlap(
    data_a: pd.DataFrame,
    data_b: pd.DataFrame,
    trial_column: str = "trial_id",
    participant_column: str = "participant_id",
) -> None:
    """Reject shared participant/trial keys and require trial rows to remain together."""
    required = {participant_column, trial_column}
    if not required.issubset(data_a.columns) or not required.issubset(data_b.columns):
        raise ValueError("Participant and trial columns are required")
    for name, frame in (("First", data_a), ("Second", data_b)):
        if frame[participant_column].isna().any():
            raise ValueError(f"{name} split contains missing participant IDs")
        if frame[trial_column].isna().any():
            raise ValueError(f"{name} split contains missing trial IDs")

    keys_a = set(
        zip(
            data_a[participant_column],
            data_a[trial_column],
        )
    )
    keys_b = set(
        zip(
            data_b[participant_column],
            data_b[trial_column],
        )
    )
    overlap = keys_a & keys_b
    if overlap:
        raise AssertionError(f"Participant/trial leakage detected: {sorted(overlap)}")


def assert_participant_trials_stay_together(
    data: pd.DataFrame,
    indices_a: np.ndarray,
    indices_b: np.ndarray,
    participant_column: str = "participant_id",
    trial_column: str = "trial_id",
) -> None:
    """Ensure no participant/trial key is split across two groups."""
    required = {participant_column, trial_column}
    if not required.issubset(data.columns):
        raise ValueError("Participant and trial columns are required")
    if data[participant_column].isna().any():
        raise ValueError("Participant IDs contain missing values")
    if data[trial_column].isna().any():
        raise ValueError("Trial IDs contain missing values")
    indices_a = _validate_indices(data, indices_a, "First")
    indices_b = _validate_indices(data, indices_b, "Second")
    split_a = set(
        zip(
            data.iloc[indices_a][participant_column],
            data.iloc[indices_a][trial_column],
        )
    )
    split_b = set(
        zip(
            data.iloc[indices_b][participant_column],
            data.iloc[indices_b][trial_column],
        )
    )
    if split_a & split_b:
        raise AssertionError("A participant/trial key is present in both split groups")

