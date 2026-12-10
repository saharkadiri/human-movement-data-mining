"""Tests for the participant-balanced sampler defined in the clustering notebook."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def load_notebook_sampler():
    notebook_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "06_clustering.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        module = ast.parse(source, filename=str(notebook_path))
        sampler_node = next(
            (
                node for node in module.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "participant_balanced_sample_indices"
            ),
            None,
        )
        if sampler_node is None:
            continue

        namespace = {"np": np, "pd": pd}
        sampler_module = ast.Module(body=[sampler_node], type_ignores=[])
        exec(compile(sampler_module, str(notebook_path), "exec"), namespace)
        return namespace["participant_balanced_sample_indices"]

    raise AssertionError("Notebook does not define participant_balanced_sample_indices")


participant_balanced_sample_indices = load_notebook_sampler()


def test_sample_contributions_are_approximately_equal():
    participants = np.repeat(["P1", "P2", "P3", "P4"], 100)

    sampled_indices = participant_balanced_sample_indices(
        participants,
        max_sample_size=41,
        seed=7,
    )
    sampled_counts = pd.Series(participants[sampled_indices]).value_counts()

    assert len(sampled_indices) == 41
    assert len(np.unique(sampled_indices)) == 41
    assert set(sampled_counts.index) == {"P1", "P2", "P3", "P4"}
    assert sampled_counts.max() - sampled_counts.min() <= 1


def test_sampling_is_reproducible_for_the_same_seed():
    participants = np.repeat(["P1", "P2", "P3"], [20, 25, 30])

    first = participant_balanced_sample_indices(participants, 30, seed=19)
    second = participant_balanced_sample_indices(participants, 30, seed=19)

    np.testing.assert_array_equal(first, second)


def test_numpy_integer_sample_size_is_supported():
    participants = np.repeat(["P1", "P2"], 10)

    sampled_indices = participant_balanced_sample_indices(
        participants,
        max_sample_size=np.int64(12),
        seed=3,
    )

    assert len(sampled_indices) == 12


def test_unequal_participant_sizes_are_capped_and_remaining_budget_redistributed():
    participants = np.repeat(["small", "large_a", "large_b"], [2, 20, 20])

    sampled_indices = participant_balanced_sample_indices(
        participants,
        max_sample_size=21,
        seed=42,
    )
    sampled_counts = pd.Series(participants[sampled_indices]).value_counts()

    assert len(sampled_indices) == 21
    assert len(np.unique(sampled_indices)) == 21
    assert sampled_counts["small"] == 2
    assert sampled_counts["large_a"] + sampled_counts["large_b"] == 19
    assert abs(sampled_counts["large_a"] - sampled_counts["large_b"]) <= 1

    all_indices = participant_balanced_sample_indices(
        participants,
        max_sample_size=100,
        seed=42,
    )
    np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(participants)))


@pytest.mark.parametrize(
    ("participant_ids", "max_sample_size", "error_message"),
    [
        ([], 5, "non-empty"),
        ([["P1", "P2"]], 1, "1D"),
        (["P1", None], 1, "missing"),
        (["P1"], 0, "positive"),
        (["P1"], -1, "positive"),
        (["P1"], None, "positive integer"),
        (["P1"], 1.5, "positive integer"),
        (["P1"], "1", "positive integer"),
        (["P1"], True, "positive integer"),
    ],
)
def test_invalid_inputs_raise_clear_value_errors(
    participant_ids,
    max_sample_size,
    error_message,
):
    with pytest.raises(ValueError, match=error_message):
        participant_balanced_sample_indices(
            participant_ids,
            max_sample_size=max_sample_size,
            seed=42,
        )
