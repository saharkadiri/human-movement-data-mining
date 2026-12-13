import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
)

from src.clustering_stability import (
    PAIRWISE_STABILITY_COLUMNS,
    SEEDS,
    calculate_internal_cluster_metrics,
    calculate_pairwise_seed_comparisons,
    calculate_seed_pairwise_metrics,
    calculate_pairwise_summary,
    pairwise_ari,
    pairwise_nmi,
    run_repeated_clustering,
    save_pairwise_stability_outputs,
    save_stability_outputs,
    summarize_pairwise_stability,
)


def _synthetic_lopo_data() -> pd.DataFrame:
    rows = []
    for participant_index in range(6):
        participant = f"P{participant_index + 1}"
        for trial_index in range(2):
            for window_index in range(8):
                activity = ("walk", "jump")[window_index % 2]
                rows.append({
                    "window_id": f"{participant}_{trial_index}_{window_index}",
                    "participant_id": participant,
                    "trial_id": f"{participant}_{trial_index}",
                    "activity_label": activity,
                    "feature_a": float(participant_index + window_index % 2),
                    "feature_b": float(window_index),
                    "feature_c": float(participant_index * 2 + trial_index),
                })
    data = pd.DataFrame(rows)
    data.loc[0, "feature_a"] = np.nan
    return data


def test_pairwise_ari_calculates_all_unique_pairs():
    scores = pairwise_ari([
        np.array([0, 0, 1, 1]),
        np.array([0, 0, 1, 1]),
        np.array([1, 1, 0, 0]),
    ])
    assert len(scores) == 3
    np.testing.assert_allclose(scores, [1.0, 1.0, 1.0])


def test_pairwise_summary_rejects_misaligned_assignment_lengths():
    with pytest.raises(ValueError, match="same number"):
        calculate_pairwise_summary([
            np.array([0, 1]),
            np.array([0, 1, 0]),
        ])


def test_internal_quality_metrics_match_sklearn_and_report_cluster_sizes():
    features = np.array([
        [0.0, 0.0],
        [0.1, 0.1],
        [10.0, 10.0],
        [10.1, 10.1],
    ])
    assignments = np.array([0, 0, 1, 1])

    metrics = calculate_internal_cluster_metrics(features, assignments)

    assert metrics["davies_bouldin_score"] == pytest.approx(
        davies_bouldin_score(features, assignments)
    )
    assert metrics["calinski_harabasz_score"] == pytest.approx(
        calinski_harabasz_score(features, assignments)
    )
    assert metrics["n_clusters_actual"] == 2
    assert metrics["cluster_size_min"] == 2
    assert metrics["cluster_size_max"] == 2


def test_kmeans_inertia_is_calculated_from_the_same_model():
    features = np.array([[0.0], [0.1], [9.0], [9.1]])
    model = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
    assignments = model.fit_predict(features)

    metrics = calculate_internal_cluster_metrics(features, assignments)

    assert np.isfinite(model.inertia_)
    assert metrics["n_clusters_actual"] == 2
    assert model.inertia_ >= 0.0


def test_invalid_internal_configuration_returns_undefined_quality_values():
    features = np.array([[0.0], [1.0], [2.0]])
    single_cluster = calculate_internal_cluster_metrics(features, np.zeros(3, dtype=int))
    separate_clusters = calculate_internal_cluster_metrics(
        features,
        np.array([0, 1, 2]),
    )

    assert np.isnan(single_cluster["davies_bouldin_score"])
    assert np.isnan(single_cluster["calinski_harabasz_score"])
    assert single_cluster["n_clusters_actual"] == 1

    assert np.isnan(separate_clusters["davies_bouldin_score"])
    assert np.isnan(separate_clusters["calinski_harabasz_score"])
    assert separate_clusters["n_clusters_actual"] == 3
    assert separate_clusters["cluster_size_min"] == 1
    assert separate_clusters["cluster_size_max"] == 1


def test_pairwise_seed_metrics_calculate_ari_and_nmi_without_self_comparison():
    assignments = {
        0: np.array([0, 0, 1, 1]),
        11: np.array([0, 0, 1, 1]),
        21: np.array([1, 1, 0, 0]),
    }

    ari_nmi = calculate_seed_pairwise_metrics(assignments, seed=0)

    expected_ari = (
        adjusted_rand_score(assignments[0], assignments[11])
        + adjusted_rand_score(assignments[0], assignments[21])
    ) / 2
    expected_nmi = (
        normalized_mutual_info_score(
            assignments[0],
            assignments[11],
            average_method="arithmetic",
        )
        + normalized_mutual_info_score(
            assignments[0],
            assignments[21],
            average_method="arithmetic",
        )
    ) / 2
    assert ari_nmi["pairwise_ari"] == pytest.approx(expected_ari)
    assert ari_nmi["pairwise_nmi"] == pytest.approx(expected_nmi)


def test_relabelled_identical_partitions_have_perfect_pairwise_scores():
    first = np.array([0, 0, 1, 1, 2, 2])
    relabelled = np.array([7, 7, 3, 3, 9, 9])
    sample_ids = np.arange(len(first))

    comparisons = calculate_pairwise_seed_comparisons(
        fold=1,
        held_out_participant="P1",
        n_clusters=3,
        assignments_by_seed={0: first, 11: relabelled},
        sample_ids_by_seed={0: sample_ids, 11: sample_ids.copy()},
    )

    assert len(comparisons) == 1
    assert comparisons.loc[0, "seed_a"] != comparisons.loc[0, "seed_b"]
    assert comparisons.loc[0, "pairwise_ari"] == pytest.approx(1.0)
    assert comparisons.loc[0, "pairwise_nmi"] == pytest.approx(1.0)


def test_pairwise_comparisons_require_identical_ordered_sample_ids():
    assignments = {
        0: np.array([0, 0, 1, 1]),
        11: np.array([0, 0, 1, 1]),
        21: np.array([0, 1, 0, 1]),
    }
    sample_ids = {
        0: np.array([1, 2, 3, 4]),
        11: np.array([1, 2, 3, 4]),
        21: np.array([2, 1, 3, 4]),
    }

    comparisons = calculate_pairwise_seed_comparisons(
        fold=1,
        held_out_participant="P1",
        n_clusters=2,
        assignments_by_seed=assignments,
        sample_ids_by_seed=sample_ids,
    )

    assert len(comparisons) == 1
    assert (comparisons[["seed_a", "seed_b"]].iloc[0].tolist()) == [0, 11]


def test_missing_seeds_and_invalid_assignments_are_excluded():
    comparisons = calculate_pairwise_seed_comparisons(
        fold=1,
        held_out_participant="P1",
        n_clusters=2,
        assignments_by_seed={
            0: np.array([0, 0, 1, 1]),
            11: np.array([0, np.nan, 1, 1]),
            21: np.array([1, 1, 0, 0]),
        },
        sample_ids_by_seed={
            0: np.arange(4),
            11: np.arange(4),
        },
    )

    assert len(comparisons) == 0


def test_pairwise_summary_aggregates_seed_pairs_within_folds_first():
    frames = []
    for fold, participant, scores in (
        (1, "P1", [1.0, 0.5, 0.5]),
        (2, "P2", [0.0, 0.0, 0.0]),
    ):
        for pair_index, score in enumerate(scores):
            frames.append({
                "fold": fold,
                "held_out_participant": participant,
                "K": 4,
                "seed_a": pair_index,
                "seed_b": pair_index + 1,
                "pairwise_ari": score,
                "pairwise_nmi": score,
            })
    summary = summarize_pairwise_stability(pd.DataFrame(frames))
    k4 = summary.loc[summary["K"] == 4].iloc[0]

    assert k4["n_seed_pairs"] == 6
    assert k4["n_folds"] == 2
    assert k4["pairwise_ari_mean"] == pytest.approx((2 / 3 + 0) / 2)
    assert k4["pairwise_ari_std"] == pytest.approx(np.std([2 / 3, 0], ddof=1))
    assert k4["pairwise_nmi_mean"] == pytest.approx(k4["pairwise_ari_mean"])


def test_pairwise_summary_excludes_invalid_and_duplicate_seed_pairs():
    pairwise = pd.DataFrame([
        {
            "fold": 1,
            "held_out_participant": "P1",
            "K": 4,
            "seed_a": 0,
            "seed_b": 11,
            "pairwise_ari": 0.8,
            "pairwise_nmi": 0.9,
        },
        {
            "fold": 1,
            "held_out_participant": "P1",
            "K": 4,
            "seed_a": 11,
            "seed_b": 0,
            "pairwise_ari": 0.8,
            "pairwise_nmi": 0.9,
        },
        {
            "fold": 1,
            "held_out_participant": "P1",
            "K": 4,
            "seed_a": 0,
            "seed_b": 21,
            "pairwise_ari": np.nan,
            "pairwise_nmi": 0.6,
        },
        {
            "fold": 1,
            "held_out_participant": "P1",
            "K": 4,
            "seed_a": 21,
            "seed_b": 21,
            "pairwise_ari": 1.0,
            "pairwise_nmi": 1.0,
        },
    ])

    summary = summarize_pairwise_stability(pairwise)
    k4 = summary.loc[summary["K"] == 4].iloc[0]
    k5 = summary.loc[summary["K"] == 5].iloc[0]

    assert k4["n_seed_pairs"] == 1
    assert k4["n_folds"] == 1
    assert k4["pairwise_ari_mean"] == pytest.approx(0.8)
    assert k5["n_seed_pairs"] == 0
    assert np.isnan(k5["pairwise_ari_mean"])


def test_pairwise_assignment_functions_preserve_lengths_and_reject_misalignment():
    with pytest.raises(ValueError, match="same number"):
        pairwise_nmi([np.array([0, 1]), np.array([0, 1, 0])])

    with pytest.raises(ValueError, match="same number"):
        calculate_seed_pairwise_metrics(
            {0: np.array([0, 1]), 11: np.array([0, 1, 0])},
            seed=0,
        )


def test_pairwise_metrics_do_not_cross_folds_or_participants():
    fold_a_participant_a = {0: np.array([0, 0, 1]), 11: np.array([0, 1, 1])}
    fold_b_participant_b = {0: np.array([0, 1, 1, 0]), 11: np.array([0, 0, 1, 1])}

    first = calculate_seed_pairwise_metrics(fold_a_participant_a, seed=0)
    second = calculate_seed_pairwise_metrics(fold_b_participant_b, seed=0)

    assert set(first) == {"pairwise_ari", "pairwise_nmi"}
    assert set(second) == {"pairwise_ari", "pairwise_nmi"}


def test_repeated_clustering_requires_exact_k_and_seeds(monkeypatch):
    data = _synthetic_lopo_data()
    with pytest.raises(ValueError, match="exactly K"):
        run_repeated_clustering(data, n_clusters=(4,), seeds=SEEDS)
    with pytest.raises(ValueError, match="Seeds"):
        run_repeated_clustering(data, seeds=(42,))


def test_stability_csv_excludes_pairwise_columns(tmp_path):
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()
    obsolete_plot = figures_dir / "clustering_stability_silhouette.png"
    obsolete_plot.write_bytes(b"obsolete")
    data = pd.DataFrame([
        {
            "fold": 1,
            "held_out_participant": "P1",
            "K": 4,
            "seed": 0,
            "silhouette_score": 0.2,
            "activity_ari": 0.3,
            "activity_nmi": 0.4,
            "davies_bouldin_score": 0.5,
            "calinski_harabasz_score": 100.0,
            "inertia": 12.0,
            "pairwise_ari": 0.8,
            "pairwise_nmi": 0.7,
            "n_clusters_actual": 4,
            "cluster_size_min": 10,
            "cluster_size_max": 20,
            **dict.fromkeys(PAIRWISE_STABILITY_COLUMNS, 0.5),
        }
    ])

    save_stability_outputs(
        data,
        tables_dir=tmp_path,
        figures_dir=figures_dir,
    )

    saved = pd.read_csv(tmp_path / "clustering_stability.csv")
    assert not set(PAIRWISE_STABILITY_COLUMNS).intersection(saved.columns)
    assert {
        "davies_bouldin_score",
        "calinski_harabasz_score",
        "inertia",
        "pairwise_ari",
        "pairwise_nmi",
        "n_clusters_actual",
        "cluster_size_min",
        "cluster_size_max",
    }.issubset(saved.columns)
    assert not obsolete_plot.exists()
    assert {path.name for path in figures_dir.glob("*.png")} == {
        "clustering_stability_k4_seed_silhouette.png",
        "clustering_stability_k4_seed_ari.png",
        "clustering_stability_k4_seed_nmi.png",
    }


def test_pairwise_outputs_write_summary_columns_and_all_plots(tmp_path):
    pairwise = pd.DataFrame([
        {
            "fold": fold,
            "held_out_participant": f"P{fold}",
            "K": k,
            "seed_a": 0,
            "seed_b": 11,
            "pairwise_ari": 0.8 - fold / 100,
            "pairwise_nmi": 0.9 - fold / 100,
        }
        for fold in (1, 2)
        for k in (4, 5)
    ])
    outputs = save_pairwise_stability_outputs(
        pairwise,
        tables_dir=tmp_path / "tables",
        figures_dir=tmp_path / "figures",
    )

    summary = pd.read_csv(outputs["pairwise_summary_csv"])
    assert summary.columns.tolist() == [
        "K",
        "n_seed_pairs",
        "pairwise_ari_mean",
        "pairwise_ari_std",
        "pairwise_nmi_mean",
        "pairwise_nmi_std",
        "n_folds",
    ]
    assert summary["n_seed_pairs"].tolist() == [2, 2]
    assert summary["n_folds"].tolist() == [2, 2]
    expected_plots = {
        "clustering_pairwise_stability_comparison.png",
        "clustering_pairwise_stability_heatmap.png",
    }
    assert set(outputs).difference({"pairwise_summary_csv"}) == expected_plots
    assert all(outputs[name].is_file() for name in expected_plots)
    assert {
        path.name for path in (tmp_path / "figures").glob("*.png")
    } == expected_plots
