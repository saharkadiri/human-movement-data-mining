import pandas as pd
import pytest

from src.leakage_checks import (
    assert_every_participant_held_out,
    assert_outer_split,
)
from src.splitting import inner_group_kfold_splits, outer_lopo_splits


def synthetic_data():
    rows = []
    for participant in ["P1", "P2", "P3", "P4", "P5"]:
        for trial in ["T1", "T2"]:
            for window in range(3):
                rows.append({
                    "window_id": f"{participant}_{trial}_{window}",
                    "participant_id": participant,
                    "trial_id": trial,
                    "activity_label": "walk",
                    "feature": float(window),
                })
    return pd.DataFrame(rows)


def test_lopo_has_one_outer_fold_per_participant():
    data = synthetic_data()
    splits = outer_lopo_splits(data)
    assert len(splits) == 5
    assert_every_participant_held_out(data, splits)
    for train_indices, test_indices in splits:
        assert_outer_split(data, train_indices, test_indices)


def test_lopo_keeps_participants_and_windows_together():
    data = synthetic_data()
    for train_indices, test_indices in outer_lopo_splits(data):
        train = data.iloc[train_indices]
        test = data.iloc[test_indices]
        assert set(train["participant_id"]).isdisjoint(test["participant_id"])
        held_out = set(test["participant_id"])
        assert len(held_out) == 1
        participant = next(iter(held_out))
        assert len(test) == len(data[data["participant_id"] == participant])
        assert not set(train["window_id"]) & set(test["window_id"])


def test_inner_splits_are_participant_disjoint_and_outer_test_is_absent():
    data = synthetic_data()
    outer_train_indices, outer_test_indices = outer_lopo_splits(data)[0]
    outer_train = data.iloc[outer_train_indices]
    held_out = set(data.iloc[outer_test_indices]["participant_id"])

    inner_splits = inner_group_kfold_splits(outer_train, n_splits=2)
    assert len(inner_splits) == 2
    for inner_train_indices, inner_validation_indices in inner_splits:
        train = outer_train.iloc[inner_train_indices]
        validation = outer_train.iloc[inner_validation_indices]
        assert set(train["participant_id"]).isdisjoint(validation["participant_id"])
        assert held_out.isdisjoint(train["participant_id"])
        assert held_out.isdisjoint(validation["participant_id"])


def test_inner_fold_count_must_not_exceed_outer_training_participants():
    data = synthetic_data()
    outer_train_indices, _ = outer_lopo_splits(data)[0]
    outer_train = data.iloc[outer_train_indices]
    with pytest.raises(ValueError, match="exceeds"):
        inner_group_kfold_splits(outer_train, n_splits=5)


def test_inner_fold_count_requires_valid_integer():
    data = synthetic_data()
    with pytest.raises(ValueError, match="at least 2"):
        inner_group_kfold_splits(data, n_splits=1)


def test_lopo_rejects_empty_data():
    with pytest.raises(ValueError, match="empty"):
        outer_lopo_splits(pd.DataFrame(columns=["participant_id"]))


def test_lopo_rejects_missing_participant_ids():
    data = pd.DataFrame({
        "participant_id": ["P1", None, "P2"],
        "trial_id": ["T1", "T1", "T2"],
    })
    with pytest.raises(ValueError, match="missing values"):
        outer_lopo_splits(data)


def test_lopo_rejects_fewer_than_two_participants():
    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P1"],
        "trial_id": ["T1", "T1", "T2"],
    })
    with pytest.raises(ValueError, match="at least two"):
        outer_lopo_splits(data)
