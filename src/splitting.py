"""Participant-level splitting utilities for participant-independent evaluation."""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut


def outer_lopo_splits(
    data: pd.DataFrame,
    participant_column: str = "participant_id",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return reusable row-index train/test splits for outer Leave-One-Participant-Out."""
    if participant_column not in data.columns:
        raise ValueError(f"Missing participant column: {participant_column}")
    if data.empty:
        raise ValueError("Cannot split empty data")
    participants = data[participant_column]
    if participants.isna().any():
        raise ValueError(f"{participant_column} contains missing values")
    if participants.nunique() < 2:
        raise ValueError("LOPO requires at least two unique participants")

    return list(LeaveOneGroupOut().split(data, groups=participants))


split_outer_lopo = outer_lopo_splits
generate_lopo_splits = outer_lopo_splits


def inner_group_kfold_splits(
    outer_training_data: pd.DataFrame,
    n_splits: int = 5,
    participant_column: str = "participant_id",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return row-index inner splits; participant groups never cross split boundaries."""
    if participant_column not in outer_training_data.columns:
        raise ValueError(f"Missing participant column: {participant_column}")
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2")
    if outer_training_data.empty:
        raise ValueError("Cannot split empty outer training data")

    participants = outer_training_data[participant_column]
    if participants.isna().any():
        raise ValueError(f"{participant_column} contains missing values")
    n_participants = int(participants.nunique())
    if n_splits > n_participants:
        raise ValueError(
            f"n_splits={n_splits} exceeds the "
            f"{n_participants} available outer-training participants"
        )

    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(outer_training_data, groups=participants))


split_inner_group_kfold = inner_group_kfold_splits
generate_inner_splits = inner_group_kfold_splits

