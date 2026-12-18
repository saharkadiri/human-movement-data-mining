"""Synthetic-data unit tests for src.clustering_stability (P4-05)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src.clustering_stability import (
    choose_stable_k,
    evaluate_k_stability,
    fit_kmeans,
    fit_preprocess,
    generate_participant_resamples,
    participant_balanced_sample_indices,
    prepare_clustering_inputs,
    prepare_lopo_folds,
    prepare_resampling_draws,
    run_clustering_stability,
)


def _synthetic_15_participant_dataset(
    *,
    seed: int = 123,
    windows_per_participant: int = 24,
    n_features: int = 8,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    activities = ["normal_walk", "jump", "squats", "stairs"]
    centers = {
        "normal_walk": np.full(n_features, -3.0),
        "jump": np.full(n_features, 3.0),
        "squats": np.concatenate([np.full(n_features // 2, -3.0), np.full(n_features - n_features // 2, 3.0)]),
        "stairs": np.concatenate([np.full(n_features // 2, 3.0), np.full(n_features - n_features // 2, -3.0)]),
    }
    rows = []
    for p_idx in range(1, 16):
        participant = f"P{p_idx:02d}"
        for w_idx in range(windows_per_participant):
            activity = activities[w_idx % len(activities)]
            signal = centers[activity] + rng.normal(0.0, 0.35, size=n_features)
            row = {
                "participant_id": participant,
                "trial_id": f"{participant}_{activity}_01",
                "activity_label": activity,
            }
            for f_idx in range(n_features):
                row[f"thigh_imu_l_accel_f{f_idx}_rms"] = float(signal[f_idx])
            rows.append(row)
    return pd.DataFrame(rows)


def test_participant_balanced_sampler_matches_clustering_notebook():
    notebook_path = (
        Path(__file__).resolve().parents[1] / "notebooks" / "06_clustering.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    notebook_sampler = None
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        module = ast.parse(source, filename=str(notebook_path))
        node = next(
            (
                item
                for item in module.body
                if isinstance(item, ast.FunctionDef)
                and item.name == "participant_balanced_sample_indices"
            ),
            None,
        )
        if node is not None:
            namespace = {"np": np, "pd": pd}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook_path), "exec"), namespace)
            notebook_sampler = namespace["participant_balanced_sample_indices"]
            break

    assert notebook_sampler is not None
    participants = np.repeat([f"P{i:02d}" for i in range(1, 15)], 15)
    np.testing.assert_array_equal(
        participant_balanced_sample_indices(participants, 100, seed=42),
        notebook_sampler(participants, 100, seed=42),
    )


def test_generate_participant_resamples_uses_12_of_15_without_replacement_and_is_seeded():
    participants = np.array([f"P{i:02d}" for i in range(1, 16)] * 4)

    draws_a = generate_participant_resamples(
        participants, n_draws=30, subsample_size=12, seed=42
    )
    draws_b = generate_participant_resamples(
        participants, n_draws=30, subsample_size=12, seed=42
    )
    draws_other_seed = generate_participant_resamples(
        participants, n_draws=30, subsample_size=12, seed=99
    )

    assert len(draws_a) == 30
    assert draws_a == draws_b
    assert draws_a != draws_other_seed
    all_participants = set(participants.tolist())
    for draw in draws_a:
        assert len(draw) == 12
        assert len(set(draw)) == 12
        assert set(draw).issubset(all_participants)

    with pytest.raises(ValueError, match="subsample_size"):
        generate_participant_resamples(participants, n_draws=5, subsample_size=15, seed=42)


def test_resampling_assigns_all_windows_and_computes_ari_against_full_fit_on_same_windows():
    data = _synthetic_15_participant_dataset(windows_per_participant=16)
    X, _ = prepare_clustering_inputs(data)
    activity_labels = data["activity_label"].to_numpy()
    _, _, X_full_scaled = fit_preprocess(X)
    folds = prepare_lopo_folds(data, X, silhouette_sample_size=120, seed=42)
    resamples = prepare_resampling_draws(
        data, X, n_draws=6, subsample_participants=12, seed=42
    )

    assert len(resamples) == 6
    for draw in resamples:
        assert len(draw.sampled_participants) == 12
        expected_rows = int(data["participant_id"].isin(draw.sampled_participants).sum())
        assert draw.X_draw_scaled.shape == (expected_rows, X.shape[1])
        assert draw.X_all_scaled.shape == (len(data), X.shape[1])

    table = evaluate_k_stability(
        k_values=[4, 5],
        X_full_scaled=X_full_scaled,
        activity_labels=activity_labels,
        folds=folds,
        resamples=resamples,
        seeds=(0, 11, 42),
        n_init=5,
        reference_seed=42,
    )

    assert list(table["k"]) == [4, 5]
    assert list(table["n_draws"]) == [6, 6]

    # Verify ARI is computed on all len(data) windows against the full-data seed=42 fit.
    full_k4 = fit_kmeans(X_full_scaled, 4, n_init=5, seed=42).labels_
    expected_aris = []
    for draw in resamples:
        draw_model = fit_kmeans(draw.X_draw_scaled, 4, n_init=5, seed=42)
        draw_all_labels = draw_model.predict(draw.X_all_scaled)
        assert len(draw_all_labels) == len(full_k4) == len(data)
        expected_aris.append(adjusted_rand_score(full_k4, draw_all_labels))

    row_k4 = table.set_index("k").loc[4]
    assert row_k4["resampling_ari_mean"] == pytest.approx(np.mean(expected_aris))
    assert row_k4["resampling_ari_p05"] == pytest.approx(np.percentile(expected_aris, 5))
    assert row_k4["resampling_ari_p95"] == pytest.approx(np.percentile(expected_aris, 95))
    assert row_k4["resampling_ari_median"] == pytest.approx(np.median(expected_aris))


def test_choose_stable_k_follows_silhouette_and_p05_rule_and_median_fallback():
    primary_table = pd.DataFrame([
        {
            "k": 4,
            "silhouette_mean": 0.45,
            "silhouette_std": 0.01,
            "seed_ari_mean": 0.99,
            "seed_ari_std": 0.01,
            "resampling_ari_mean": 0.55,
            "resampling_ari_std": 0.05,
            "resampling_ari_p05": 0.50,  # below 0.60 despite highest silhouette
            "resampling_ari_p95": 0.62,
            "resampling_ari_median": 0.55,
            "activity_ari": 0.30,
            "activity_nmi": 0.40,
        },
        {
            "k": 5,
            "silhouette_mean": 0.38,
            "silhouette_std": 0.02,
            "seed_ari_mean": 0.98,
            "seed_ari_std": 0.01,
            "resampling_ari_mean": 0.72,
            "resampling_ari_std": 0.04,
            "resampling_ari_p05": 0.63,  # eligible and highest eligible silhouette
            "resampling_ari_p95": 0.80,
            "resampling_ari_median": 0.72,
            "activity_ari": 0.35,
            "activity_nmi": 0.45,
        },
        {
            "k": 6,
            "silhouette_mean": 0.31,
            "silhouette_std": 0.02,
            "seed_ari_mean": 0.99,
            "seed_ari_std": 0.01,
            "resampling_ari_mean": 0.80,
            "resampling_ari_std": 0.03,
            "resampling_ari_p05": 0.74,  # eligible, higher p05, lower silhouette
            "resampling_ari_p95": 0.85,
            "resampling_ari_median": 0.80,
            "activity_ari": 0.32,
            "activity_nmi": 0.42,
        },
    ])
    primary_choice = choose_stable_k(primary_table).iloc[0]
    assert primary_choice["chosen_k"] == 5
    assert bool(primary_choice["fallback_used"]) is False
    assert primary_choice["eligible_k_values"] == "5,6"
    assert primary_choice["selection_rule"] == (
        "largest_silhouette_with_resampling_ari_p05_ge_0.60"
    )

    fallback_table = primary_table.copy()
    fallback_table["resampling_ari_p05"] = [0.40, 0.50, 0.59]
    fallback_table["resampling_ari_median"] = [0.55, 0.76, 0.70]
    fallback_choice = choose_stable_k(fallback_table).iloc[0]
    assert fallback_choice["chosen_k"] == 5
    assert bool(fallback_choice["fallback_used"]) is True
    assert fallback_choice["selection_rule"] == "fallback_highest_resampling_ari_median"
    assert "resampling_ari_p05 >= 0.60" in fallback_choice["note"]


def test_run_clustering_stability_end_to_end_writes_artifacts(tmp_path):
    data = _synthetic_15_participant_dataset(windows_per_participant=16)
    features_path = tmp_path / "synthetic_features.csv"
    data.to_csv(features_path, index=False)
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    stability, choice = run_clustering_stability(
        features_path=features_path,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        k_values=[4, 5],
        n_draws=4,
        subsample_participants=12,
        seeds=(0, 42),
        n_init=3,
        silhouette_sample_size=100,
        seed=42,
    )

    assert len(stability) == 2
    assert len(choice) == 1
    assert (tables_dir / "clustering_stability.csv").is_file()
    assert (tables_dir / "clustering_stability_choice.csv").is_file()
    assert (figures_dir / "clustering_stability_vs_k.png").is_file()
    expected_columns = {
        "k",
        "silhouette_mean",
        "silhouette_std",
        "seed_ari_mean",
        "seed_ari_std",
        "resampling_ari_mean",
        "resampling_ari_std",
        "resampling_ari_p05",
        "resampling_ari_p95",
        "resampling_ari_median",
        "activity_ari",
        "activity_nmi",
        "n_draws",
        "runtime_seconds",
    }
    assert expected_columns.issubset(stability.columns)
