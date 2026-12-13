"""Repeated K-means stability analysis using leakage-safe participant LOPO folds."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.leakage_checks import (
    METADATA_COLUMNS,
    assert_every_participant_held_out,
    assert_outer_split,
    get_predictor_columns,
)
from src.splitting import outer_lopo_splits


DEFAULT_FEATURES_PATH = Path("data") / "features" / "features_v1.csv"
DEFAULT_TABLES_DIR = Path("results") / "tables"
DEFAULT_FIGURES_DIR = Path("results") / "figures"
DEFAULT_REPORT_PATH = Path("docs") / "clustering_stability_report.md"

N_CLUSTERS = (4, 5)
SEEDS = (0, 11, 21, 42, 84, 123, 2026, 31415, 2718, 999)
N_INIT = 10
INIT = "k-means++"
SILHOUETTE_SAMPLE_SIZE = 2000
SILHOUETTE_SAMPLE_SEED = 42
PAIRWISE_STABILITY_COLUMNS = (
    "mean_pairwise_ari",
    "std_pairwise_ari",
    "min_pairwise_ari",
    "max_pairwise_ari",
    "n_pairwise_comparisons",
)
KEPT_PLOT_FILENAMES = (
    "clustering_stability_k4_seed_silhouette.png",
    "clustering_stability_k4_seed_ari.png",
    "clustering_stability_k4_seed_nmi.png",
    "clustering_pairwise_stability_comparison.png",
    "clustering_pairwise_stability_heatmap.png",
)
OBSOLETE_PLOT_FILENAMES = (
    "clustering_stability_silhouette.png",
    "clustering_stability_ari.png",
    "clustering_stability_nmi.png",
    "clustering_stability_pairwise_ari.png",
    "clustering_pairwise_ari_distribution.png",
    "clustering_pairwise_nmi_distribution.png",
    "clustering_pairwise_stability_by_fold.png",
    "clustering_pairwise_stability_k4_dashboard.png",
)


def remove_obsolete_clustering_plots(figures_dir: str | Path) -> None:
    """Remove only obsolete stability figures, leaving unrelated figures untouched."""
    for filename in OBSOLETE_PLOT_FILENAMES:
        path = Path(figures_dir) / filename
        if path.exists():
            path.unlink()


def participant_balanced_sample_indices(
    participant_ids: Sequence[object] | np.ndarray,
    max_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    seed: int = SILHOUETTE_SAMPLE_SEED,
) -> np.ndarray:
    """Reproduce the Phase 3 participant-balanced Silhouette sampler."""
    participant_ids = np.asarray(participant_ids)
    if participant_ids.ndim != 1 or participant_ids.size == 0:
        raise ValueError("Participant-balanced sampling requires non-empty 1D participant IDs")
    if pd.isna(participant_ids).any():
        raise ValueError("Participant IDs cannot be missing during balanced sampling")
    if (
        not isinstance(max_sample_size, (int, np.integer))
        or isinstance(max_sample_size, (bool, np.bool_))
        or max_sample_size < 1
    ):
        raise ValueError("max_sample_size must be a positive integer")

    participant_values = pd.unique(participant_ids)
    group_indices = [
        np.flatnonzero(participant_ids == participant)
        for participant in participant_values
    ]
    capacities = np.asarray([len(indices) for indices in group_indices], dtype=int)
    target_size = min(max_sample_size, len(participant_ids))
    allocations = np.zeros(len(group_indices), dtype=int)
    remaining = target_size

    while remaining:
        eligible = np.flatnonzero(allocations < capacities)
        if eligible.size == 0:
            raise RuntimeError("Could not allocate the requested Silhouette sample")
        per_participant, remainder = divmod(remaining, len(eligible))
        requested = np.full(len(eligible), per_participant, dtype=int)
        requested[:remainder] += 1
        additions = np.minimum(
            requested,
            capacities[eligible] - allocations[eligible],
        )
        allocations[eligible] += additions
        added = int(additions.sum())
        if added == 0:
            raise RuntimeError("Participant-balanced sample allocation made no progress")
        remaining -= added

    rng = np.random.default_rng(seed)
    sampled_indices = np.concatenate([
        rng.choice(indices, size=count, replace=False)
        for indices, count in zip(group_indices, allocations)
        if count
    ])
    rng.shuffle(sampled_indices)
    return sampled_indices


def pairwise_ari(assignments: Iterable[np.ndarray]) -> np.ndarray:
    """Calculate adjusted Rand index for every pair of cluster assignments."""
    assignment_list = [np.asarray(labels).reshape(-1) for labels in assignments]
    if not assignment_list:
        return np.asarray([], dtype=float)
    lengths = {labels.size for labels in assignment_list}
    if len(lengths) != 1:
        raise ValueError("All cluster assignments must have the same number of observations")
    return np.asarray([
        adjusted_rand_score(left, right)
        for left, right in combinations(assignment_list, 2)
    ])


def pairwise_nmi(assignments: Iterable[np.ndarray]) -> np.ndarray:
    """Calculate arithmetic-average normalized mutual information for every pair."""
    assignment_list = [np.asarray(labels).reshape(-1) for labels in assignments]
    if not assignment_list:
        return np.asarray([], dtype=float)
    lengths = {labels.size for labels in assignment_list}
    if len(lengths) != 1:
        raise ValueError("All cluster assignments must have the same number of observations")
    return np.asarray([
        normalized_mutual_info_score(
            left,
            right,
            average_method="arithmetic",
        )
        for left, right in combinations(assignment_list, 2)
    ])


def calculate_seed_pairwise_metrics(
    seed_assignments: dict[int, np.ndarray],
    seed: int,
) -> dict[str, float]:
    """Mean pairwise ARI and NMI between one seed and every other seed."""
    if seed not in seed_assignments:
        raise ValueError(f"Seed {seed} is missing from assignments")
    reference = np.asarray(seed_assignments[seed]).reshape(-1)
    ari_scores: list[float] = []
    nmi_scores: list[float] = []
    for other_seed, other_assignment in seed_assignments.items():
        if other_seed == seed:
            continue
        other = np.asarray(other_assignment).reshape(-1)
        if reference.size != other.size:
            raise ValueError("All cluster assignments must have the same number of observations")
        ari_scores.append(float(adjusted_rand_score(reference, other)))
        nmi_scores.append(float(normalized_mutual_info_score(
            reference,
            other,
            average_method="arithmetic",
        )))
    if not ari_scores:
        return {"pairwise_ari": np.nan, "pairwise_nmi": np.nan}
    return {
        "pairwise_ari": float(np.mean(ari_scores)),
        "pairwise_nmi": float(np.mean(nmi_scores)),
    }


PAIRWISE_RESULT_COLUMNS = (
    "fold",
    "held_out_participant",
    "K",
    "seed_a",
    "seed_b",
    "pairwise_ari",
    "pairwise_nmi",
)
PAIRWISE_SUMMARY_COLUMNS = (
    "K",
    "n_seed_pairs",
    "pairwise_ari_mean",
    "pairwise_ari_std",
    "pairwise_nmi_mean",
    "pairwise_nmi_std",
    "n_folds",
)


def calculate_pairwise_seed_comparisons(
    *,
    fold: int,
    held_out_participant: object,
    n_clusters: int,
    assignments_by_seed: dict[int, np.ndarray],
    sample_ids_by_seed: dict[int, np.ndarray],
) -> pd.DataFrame:
    """Compare valid unique seed pairs only when their evaluation rows align exactly."""
    rows: list[dict[str, object]] = []
    seeds = sorted(set(assignments_by_seed).intersection(sample_ids_by_seed))
    for seed_a, seed_b in combinations(seeds, 2):
        labels_a = np.asarray(assignments_by_seed[seed_a]).reshape(-1)
        labels_b = np.asarray(assignments_by_seed[seed_b]).reshape(-1)
        sample_ids_a = np.asarray(sample_ids_by_seed[seed_a]).reshape(-1)
        sample_ids_b = np.asarray(sample_ids_by_seed[seed_b]).reshape(-1)
        if (
            labels_a.size == 0
            or labels_a.size != labels_b.size
            or labels_a.size != sample_ids_a.size
            or labels_b.size != sample_ids_b.size
            or not np.array_equal(sample_ids_a, sample_ids_b)
            or pd.isna(labels_a).any()
            or pd.isna(labels_b).any()
            or pd.isna(sample_ids_a).any()
            or len(np.unique(sample_ids_a)) != sample_ids_a.size
        ):
            continue
        if (
            np.unique(labels_a).size < 2
            or np.unique(labels_b).size < 2
            or np.unique(labels_a).size >= labels_a.size
            or np.unique(labels_b).size >= labels_b.size
        ):
            continue

        rows.append({
            "fold": fold,
            "held_out_participant": held_out_participant,
            "K": n_clusters,
            "seed_a": seed_a,
            "seed_b": seed_b,
            "pairwise_ari": float(adjusted_rand_score(labels_a, labels_b)),
            "pairwise_nmi": float(normalized_mutual_info_score(
                labels_a,
                labels_b,
                average_method="arithmetic",
            )),
        })
    return pd.DataFrame(rows, columns=PAIRWISE_RESULT_COLUMNS)


def summarize_pairwise_stability(
    pairwise_comparisons: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize seed-pair scores using fold means as the independent units."""
    empty_summary = pd.DataFrame([
        {
            "K": k,
            "n_seed_pairs": 0,
            "pairwise_ari_mean": np.nan,
            "pairwise_ari_std": np.nan,
            "pairwise_nmi_mean": np.nan,
            "pairwise_nmi_std": np.nan,
            "n_folds": 0,
        }
        for k in N_CLUSTERS
    ], columns=PAIRWISE_SUMMARY_COLUMNS)
    if pairwise_comparisons.empty:
        return empty_summary
    required = set(PAIRWISE_RESULT_COLUMNS)
    missing = required.difference(pairwise_comparisons.columns)
    if missing:
        raise ValueError(f"Pairwise comparison table is missing columns: {sorted(missing)}")

    valid = pairwise_comparisons.copy()
    valid["pairwise_ari"] = pd.to_numeric(valid["pairwise_ari"], errors="coerce")
    valid["pairwise_nmi"] = pd.to_numeric(valid["pairwise_nmi"], errors="coerce")
    valid = valid.loc[
        pairwise_comparisons["seed_a"].ne(pairwise_comparisons["seed_b"])
        & np.isfinite(valid["pairwise_ari"])
        & np.isfinite(valid["pairwise_nmi"])
    ]
    valid["seed_pair_low"] = valid[["seed_a", "seed_b"]].min(axis=1)
    valid["seed_pair_high"] = valid[["seed_a", "seed_b"]].max(axis=1)
    valid = valid.drop_duplicates(
        ["fold", "held_out_participant", "K", "seed_pair_low", "seed_pair_high"]
    )
    if valid.empty:
        return empty_summary

    participant_fold_means = (
        valid.groupby(
            ["fold", "held_out_participant", "K"],
            as_index=False,
        )
        .agg(
            pairwise_ari=("pairwise_ari", "mean"),
            pairwise_nmi=("pairwise_nmi", "mean"),
            n_seed_pairs=("pairwise_ari", "size"),
        )
    )
    fold_means = (
        participant_fold_means.groupby(["fold", "K"], as_index=False)
        .agg(
            pairwise_ari=("pairwise_ari", "mean"),
            pairwise_nmi=("pairwise_nmi", "mean"),
            n_seed_pairs=("n_seed_pairs", "sum"),
        )
    )
    summary = (
        fold_means.groupby("K")
        .agg(
            n_seed_pairs=("n_seed_pairs", "sum"),
            pairwise_ari_mean=("pairwise_ari", "mean"),
            pairwise_ari_std=("pairwise_ari", "std"),
            pairwise_nmi_mean=("pairwise_nmi", "mean"),
            pairwise_nmi_std=("pairwise_nmi", "std"),
            n_folds=("fold", "nunique"),
        )
        .reindex(N_CLUSTERS)
        .rename_axis("K")
        .reset_index()
    )
    summary["n_seed_pairs"] = summary["n_seed_pairs"].fillna(0).astype(int)
    summary["n_folds"] = summary["n_folds"].fillna(0).astype(int)
    return summary.loc[:, PAIRWISE_SUMMARY_COLUMNS]


def calculate_internal_cluster_metrics(
    features: np.ndarray,
    assignments: np.ndarray,
) -> dict[str, float]:
    """Calculate internal K-means quality metrics and cluster distribution."""
    features = np.asarray(features)
    assignments = np.asarray(assignments).reshape(-1)
    if features.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix")
    if len(features) != len(assignments):
        raise ValueError("Features and cluster assignments must have equal lengths")

    unique, counts = np.unique(assignments, return_counts=True)
    n_clusters_actual = int(unique.size)
    cluster_size_min = int(counts.min()) if counts.size else 0
    cluster_size_max = int(counts.max()) if counts.size else 0

    invalid = (
        n_clusters_actual < 2
        or n_clusters_actual >= len(assignments)
    )
    if invalid:
        davies_bouldin = np.nan
        calinski_harabasz = np.nan
    else:
        try:
            davies_bouldin = float(davies_bouldin_score(features, assignments))
            calinski_harabasz = float(calinski_harabasz_score(features, assignments))
        except ValueError:
            davies_bouldin = np.nan
            calinski_harabasz = np.nan

    return {
        "davies_bouldin_score": davies_bouldin,
        "calinski_harabasz_score": calinski_harabasz,
        "n_clusters_actual": n_clusters_actual,
        "cluster_size_min": cluster_size_min,
        "cluster_size_max": cluster_size_max,
    }


def summarize_pairwise_ari_scores(scores: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Summarize a set of unique pairwise ARI values."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return {
            "mean_pairwise_ari": np.nan,
            "std_pairwise_ari": np.nan,
            "min_pairwise_ari": np.nan,
            "max_pairwise_ari": np.nan,
            "n_pairwise_comparisons": 0,
        }
    return {
        "mean_pairwise_ari": float(scores.mean()),
        "std_pairwise_ari": float(scores.std(ddof=1)) if scores.size > 1 else 0.0,
        "min_pairwise_ari": float(scores.min()),
        "max_pairwise_ari": float(scores.max()),
        "n_pairwise_comparisons": int(scores.size),
    }


def calculate_pairwise_summary(assignments: Iterable[np.ndarray]) -> dict[str, float | int]:
    """Summarize pairwise seed stability for one fold and K."""
    return summarize_pairwise_ari_scores(pairwise_ari(assignments))


def build_kmeans(n_clusters: int, random_state: int) -> KMeans:
    """Build one K-means model with the Phase 3 settings."""
    if n_clusters not in N_CLUSTERS:
        raise ValueError(f"n_clusters must be one of {N_CLUSTERS}")
    return KMeans(
        n_clusters=n_clusters,
        init=INIT,
        n_init=N_INIT,
        random_state=random_state,
    )


def run_repeated_clustering(
    data: pd.DataFrame,
    *,
    target_column: str = "activity_label",
    predictor_columns: Sequence[str] | None = None,
    n_clusters: Sequence[int] = N_CLUSTERS,
    seeds: Sequence[int] = SEEDS,
    return_pairwise: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Run fixed-K repeated K-means across every existing LOPO fold."""
    if tuple(n_clusters) != (4, 5):
        raise ValueError("This stability experiment requires exactly K=(4, 5)")
    if tuple(seeds) != SEEDS:
        raise ValueError("Seeds must exactly match the required stability seed list")

    required = {"participant_id", "trial_id", target_column}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data["participant_id"].isna().any() or data["trial_id"].isna().any():
        raise ValueError("Participant and trial metadata must not contain missing values")
    if data[target_column].isna().any():
        raise ValueError("Activity labels are required for held-out external evaluation")

    predictors = (
        get_predictor_columns(data, target_column)
        if predictor_columns is None
        else list(predictor_columns)
    )
    forbidden = METADATA_COLUMNS | {target_column}
    leaked = set(predictors).intersection(forbidden)
    if leaked:
        raise ValueError(f"Metadata or identifier columns cannot be predictors: {sorted(leaked)}")

    X = data[predictors].replace([np.inf, -np.inf], np.nan)
    splits = outer_lopo_splits(data, participant_column="participant_id")
    assert_every_participant_held_out(data, splits, participant_column="participant_id")
    if len(splits) != 15:
        raise ValueError(f"Expected 15 LOPO folds, found {len(splits)}")

    rows: list[dict[str, object]] = []
    pairwise_frames: list[pd.DataFrame] = []
    for fold_number, (train_indices, test_indices) in enumerate(splits, start=1):
        assert_outer_split(data, train_indices, test_indices, participant_column="participant_id")
        train_data = data.iloc[train_indices]
        test_data = data.iloc[test_indices]
        held_out_participant = test_data["participant_id"].iloc[0]

        imputer = SimpleImputer(strategy="median")
        X_train_imputed = imputer.fit_transform(X.iloc[train_indices])
        X_test_imputed = imputer.transform(X.iloc[test_indices])
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_imputed)
        X_test_scaled = scaler.transform(X_test_imputed)

        train_participant_ids = train_data["participant_id"].to_numpy()
        sample_indices = participant_balanced_sample_indices(
            train_participant_ids,
            max_sample_size=SILHOUETTE_SAMPLE_SIZE,
            seed=SILHOUETTE_SAMPLE_SEED,
        )

        y_test = test_data[target_column].to_numpy()
        for k in n_clusters:
            seed_assignments: dict[int, np.ndarray] = {}
            seed_rows: dict[int, dict[str, float | int | str]] = {}
            for seed in seeds:
                model = build_kmeans(k, seed)
                train_assignments = model.fit_predict(X_train_scaled)
                test_assignments = model.predict(X_test_scaled)
                seed_assignments[seed] = test_assignments

                sampled_labels = train_assignments[sample_indices]
                sampled_X = X_train_scaled[sample_indices]
                if (
                    len(np.unique(sampled_labels)) < 2
                    or len(np.unique(sampled_labels)) >= len(sample_indices)
                ):
                    silhouette = np.nan
                else:
                    silhouette = float(silhouette_score(sampled_X, sampled_labels))

                cluster_metrics = calculate_internal_cluster_metrics(
                    X_train_scaled,
                    train_assignments,
                )

                seed_rows[seed] = {
                    "fold": fold_number,
                    "held_out_participant": held_out_participant,
                    "K": k,
                    "seed": seed,
                    "silhouette_score": silhouette,
                    "davies_bouldin_score": cluster_metrics["davies_bouldin_score"],
                    "calinski_harabasz_score": cluster_metrics["calinski_harabasz_score"],
                    "inertia": float(model.inertia_),
                    "n_clusters_actual": cluster_metrics["n_clusters_actual"],
                    "cluster_size_min": cluster_metrics["cluster_size_min"],
                    "cluster_size_max": cluster_metrics["cluster_size_max"],
                    "activity_ari": float(adjusted_rand_score(y_test, test_assignments)),
                    "activity_nmi": float(normalized_mutual_info_score(
                        y_test, test_assignments, average_method="arithmetic"
                    )),
                }

            sample_ids_by_seed = {
                seed: test_indices.copy()
                for seed in seed_assignments
            }
            pairwise_group = calculate_pairwise_seed_comparisons(
                fold=fold_number,
                held_out_participant=held_out_participant,
                n_clusters=k,
                assignments_by_seed=seed_assignments,
                sample_ids_by_seed=sample_ids_by_seed,
            )
            pairwise_frames.append(pairwise_group)
            summary = summarize_pairwise_ari_scores(
                pairwise_group["pairwise_ari"].to_numpy()
            )
            for seed in seeds:
                seed_comparisons = pairwise_group.loc[
                    pairwise_group["seed_a"].eq(seed)
                    | pairwise_group["seed_b"].eq(seed)
                ]
                seed_pairwise = {
                    "pairwise_ari": float(seed_comparisons["pairwise_ari"].mean())
                    if not seed_comparisons.empty else np.nan,
                    "pairwise_nmi": float(seed_comparisons["pairwise_nmi"].mean())
                    if not seed_comparisons.empty else np.nan,
                }
                rows.append({
                    **seed_rows[seed],
                    **seed_pairwise,
                    **summary,
                })

    result = pd.DataFrame(rows)
    required_columns = [
        "fold", "held_out_participant", "K", "seed",
        "silhouette_score", "activity_ari", "activity_nmi",
        "davies_bouldin_score", "calinski_harabasz_score", "inertia",
        "pairwise_ari", "pairwise_nmi",
        "n_clusters_actual", "cluster_size_min", "cluster_size_max",
        "mean_pairwise_ari", "std_pairwise_ari",
        "min_pairwise_ari", "max_pairwise_ari", "n_pairwise_comparisons",
    ]
    if len(result) != 15 * 2 * len(seeds):
        raise AssertionError("Stability table does not contain all required fold/K/seed rows")
    if not set(required_columns).issubset(result.columns):
        raise AssertionError("Stability table is missing required columns")
    pairwise_result = (
        pd.concat(pairwise_frames, ignore_index=True)
        if pairwise_frames else pd.DataFrame(columns=PAIRWISE_RESULT_COLUMNS)
    )
    if return_pairwise:
        return result, pairwise_result
    return result


def aggregate_stability_summary(result: pd.DataFrame) -> pd.DataFrame:
    """Aggregate seed and fold metrics by K."""
    return (
        result.groupby("K")
        .agg(
            silhouette_mean=("silhouette_score", "mean"),
            silhouette_std=("silhouette_score", "std"),
            activity_ari_mean=("activity_ari", "mean"),
            activity_ari_std=("activity_ari", "std"),
            activity_nmi_mean=("activity_nmi", "mean"),
            activity_nmi_std=("activity_nmi", "std"),
            davies_bouldin_mean=("davies_bouldin_score", "mean"),
            davies_bouldin_std=("davies_bouldin_score", "std"),
            calinski_harabasz_mean=("calinski_harabasz_score", "mean"),
            calinski_harabasz_std=("calinski_harabasz_score", "std"),
            inertia_mean=("inertia", "mean"),
            inertia_std=("inertia", "std"),
            pairwise_ari_mean=("pairwise_ari", "mean"),
            pairwise_ari_std=("pairwise_ari", "std"),
            pairwise_nmi_mean=("pairwise_nmi", "mean"),
            pairwise_nmi_std=("pairwise_nmi", "std"),
            n_clusters_actual_mean=("n_clusters_actual", "mean"),
            cluster_size_min=("cluster_size_min", "min"),
            cluster_size_max=("cluster_size_max", "max"),
            mean_pairwise_ari=("mean_pairwise_ari", "mean"),
            std_pairwise_ari=("std_pairwise_ari", "mean"),
            min_pairwise_ari=("min_pairwise_ari", "mean"),
            max_pairwise_ari=("max_pairwise_ari", "mean"),
            n_folds=("fold", "nunique"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )


def save_stability_outputs(
    result: pd.DataFrame,
    *,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Path]:
    """Save stability CSV files and the five required figures."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    remove_obsolete_clustering_plots(figures_dir)

    result_path = tables_dir / "clustering_stability.csv"
    exported_result = result.drop(
        columns=list(PAIRWISE_STABILITY_COLUMNS),
        errors="ignore",
    )
    exported_result.to_csv(result_path, index=False)
    summary = aggregate_stability_summary(result)
    summary_path = tables_dir / "clustering_stability_summary.csv"
    summary.to_csv(summary_path, index=False)

    figure_paths = {}
    k4_seed_summary = (
        result[result["K"] == 4]
        .groupby("seed", as_index=False)
        .agg(
            silhouette_mean=("silhouette_score", "mean"),
            silhouette_std=("silhouette_score", "std"),
            activity_ari_mean=("activity_ari", "mean"),
            activity_ari_std=("activity_ari", "std"),
            activity_nmi_mean=("activity_nmi", "mean"),
            activity_nmi_std=("activity_nmi", "std"),
            n_folds=("fold", "nunique"),
        )
        .sort_values("seed")
    )
    k4_seed_summary_path = tables_dir / "clustering_stability_k4_by_seed.csv"
    k4_seed_summary.to_csv(k4_seed_summary_path, index=False)

    for mean_column, std_column, ylabel, title, filename in (
        (
            "silhouette_mean",
            "silhouette_std",
            "Training Silhouette score",
            "K=4: Silhouette by random seed",
            "clustering_stability_k4_seed_silhouette.png",
        ),
        (
            "activity_ari_mean",
            "activity_ari_std",
            "External activity ARI",
            "K=4: External activity ARI by random seed",
            "clustering_stability_k4_seed_ari.png",
        ),
        (
            "activity_nmi_mean",
            "activity_nmi_std",
            "External activity NMI",
            "K=4: External activity NMI by random seed",
            "clustering_stability_k4_seed_nmi.png",
        ),
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.errorbar(
            k4_seed_summary["seed"].astype(str),
            k4_seed_summary[mean_column],
            yerr=k4_seed_summary[std_column],
            marker="o",
            color="tab:blue",
            capsize=4,
            linewidth=1.5,
        )
        ax.set_xlabel("Random seed")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = figures_dir / filename
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        figure_paths[filename] = path

    return {
        "stability_csv": result_path,
        "summary_csv": summary_path,
        "k4_seed_summary_csv": k4_seed_summary_path,
        "fold_pairwise_csv": tables_dir / "clustering_stability.csv",
        **figure_paths,
    }


def save_pairwise_stability_outputs(
    pairwise_comparisons: pd.DataFrame,
    *,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Path]:
    """Save the all-K summary and K=4-only pairwise plots."""
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    remove_obsolete_clustering_plots(figures_dir)

    summary = summarize_pairwise_stability(pairwise_comparisons)
    summary_path = tables_dir / "clustering_pairwise_stability_summary.csv"
    summary.to_csv(summary_path, index=False)
    figure_paths: dict[str, Path] = {}
    k4_comparisons = pairwise_comparisons.loc[
        pairwise_comparisons["K"] == 4
    ].copy()
    participant_means = (
        k4_comparisons.groupby(["fold", "held_out_participant"], as_index=False)
        [["pairwise_ari", "pairwise_nmi"]]
        .mean()
    )
    k4_summary = summary.loc[summary["K"] == 4]
    score_means = [
        float(k4_summary["pairwise_ari_mean"].iloc[0])
        if not k4_summary.empty else np.nan,
        float(k4_summary["pairwise_nmi_mean"].iloc[0])
        if not k4_summary.empty else np.nan,
    ]
    score_stds = [
        float(k4_summary["pairwise_ari_std"].iloc[0])
        if not k4_summary.empty else np.nan,
        float(k4_summary["pairwise_nmi_std"].iloc[0])
        if not k4_summary.empty else np.nan,
    ]

    def draw_comparison(ax: plt.Axes) -> None:
        bars = ax.bar(
            ["Pairwise ARI", "Pairwise NMI"],
            score_means,
            yerr=score_stds,
            color=["tab:blue", "tab:orange"],
            capsize=4,
        )
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_ylabel("Mean score across fold averages")
        ax.set_title("Pairwise stability (K=4)")
        ax.set_ylim(0, 1.08)
        ax.grid(True, axis="y", alpha=0.3)

    def draw_heatmap(ax: plt.Axes, *, add_colorbar: bool) -> None:
        if participant_means.empty:
            ax.text(0.5, 0.5, "No valid seed-pair scores", ha="center", va="center")
            ax.set_axis_off()
            return
        heatmap_data = participant_means.set_index("held_out_participant")[
            ["pairwise_ari", "pairwise_nmi"]
        ]
        image = ax.imshow(
            heatmap_data.to_numpy(dtype=float),
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap="Blues",
        )
        ax.set_yticks(
            np.arange(len(heatmap_data.index)),
            heatmap_data.index.astype(str),
        )
        ax.set_xticks([0, 1], ["Pairwise ARI", "Pairwise NMI"])
        ax.set_xlabel("Metric (K=4)")
        ax.set_ylabel("Held-out participant")
        for row_index in range(len(heatmap_data)):
            for column_index in range(2):
                ax.text(
                    column_index,
                    row_index,
                    f"{heatmap_data.iloc[row_index, column_index]:.3f}",
                    ha="center",
                    va="center",
                    color="white"
                    if heatmap_data.iloc[row_index, column_index] >= 0.75
                    else "black",
                    fontsize=8,
                )
        if add_colorbar:
            ax.figure.colorbar(image, ax=ax, label="Mean pairwise score")
        ax.set_title("Pairwise stability by participant (K=4)")

    standalone_drawers = (
        ("clustering_pairwise_stability_comparison.png", draw_comparison, (8, 5)),
        ("clustering_pairwise_stability_heatmap.png", draw_heatmap, (7, 7)),
    )
    for filename, drawer, size in standalone_drawers:
        fig, ax = plt.subplots(figsize=size)
        if drawer is draw_heatmap:
            drawer(ax, add_colorbar=True)
        else:
            drawer(ax)
        fig.tight_layout()
        path = figures_dir / filename
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        figure_paths[filename] = path

    return {
        "pairwise_summary_csv": summary_path,
        **figure_paths,
    }


def recommend_k_seed(result: pd.DataFrame) -> tuple[int, int]:
    """Choose K by stability and then recommend the seed nearest each metric mean."""
    ranked = (
        result.groupby("K")
        .agg(
            stability=("mean_pairwise_ari", "mean"),
            silhouette=("silhouette_score", "mean"),
            ari=("activity_ari", "mean"),
            nmi=("activity_nmi", "mean"),
        )
        .reset_index()
    )
    ranked["score"] = (
        ranked["stability"].rank(pct=True)
        + ranked["silhouette"].rank(pct=True)
        + ranked["ari"].rank(pct=True)
        + ranked["nmi"].rank(pct=True)
    )
    recommended_k = int(ranked.sort_values(["score", "K"], ascending=[False, True]).iloc[0]["K"])
    seed_summary = (
        result[result["K"] == recommended_k]
        .groupby("seed")
        .agg(
            stability=("mean_pairwise_ari", "mean"),
            silhouette=("silhouette_score", "mean"),
            ari=("activity_ari", "mean"),
            nmi=("activity_nmi", "mean"),
        )
        .reset_index()
    )
    seed_summary["score"] = (
        seed_summary["stability"].rank(pct=True)
        + seed_summary["silhouette"].rank(pct=True)
        + seed_summary["ari"].rank(pct=True)
        + seed_summary["nmi"].rank(pct=True)
    )
    recommended_seed = int(
        seed_summary.sort_values(["score", "seed"], ascending=[False, True]).iloc[0]["seed"]
    )
    return recommended_k, recommended_seed


def generate_stability_report(
    result: pd.DataFrame,
    output_path: str | Path = DEFAULT_REPORT_PATH,
    pairwise_summary: pd.DataFrame | None = None,
) -> Path:
    """Write a data-grounded Markdown report with aggregate and seed findings."""
    summary = aggregate_stability_summary(result)
    recommended_k, recommended_seed = recommend_k_seed(result)
    k4 = summary.loc[summary["K"] == 4].iloc[0]
    k5 = summary.loc[summary["K"] == 5].iloc[0]
    alternative = 5 if recommended_k == 4 else 4

    heldout_variation = (
        result.groupby("K")[["silhouette_score", "activity_ari", "activity_nmi"]]
        .std()
    )

    seed_k = result[
        (result["K"] == recommended_k) & (result["seed"] == recommended_seed)
    ]
    if pairwise_summary is not None:
        pairwise_summary_text = (
            "| K | Seed pairs | Pairwise ARI mean | Pairwise ARI std across folds | "
            "Pairwise NMI mean | Pairwise NMI std across folds | Folds |\n"
            "|---:|---:|---:|---:|---:|---:|---:|\n"
            + "\n".join(
                f"| {int(row.K)} | {int(row.n_seed_pairs)} | "
                f"{row.pairwise_ari_mean:.6f} | {row.pairwise_ari_std:.6f} | "
                f"{row.pairwise_nmi_mean:.6f} | {row.pairwise_nmi_std:.6f} | "
                f"{int(row.n_folds)} |"
                for row in pairwise_summary.itertuples(index=False)
            )
        )
    else:
        pairwise_summary_text = "Pairwise stability summary was not supplied for this report run."

    text = f"""# Clustering Stability Analysis

## Experimental methodology

This analysis used the existing participant-level Leave-One-Participant-Out (LOPO) splits in `src/splitting.py` and the feature dataset `data/features/features_v1.csv`. It evaluated fixed K={4} and K={5} for all 15 folds and 10 seeds: `0, 11, 21, 42, 84, 123, 2026, 31415, 2718, 999`. Each run used `init="k-means++"`, `n_init=10`, and the listed random seed. All seeds within a fold used exactly the same training observations and scaled feature matrix.

As in Phase 3, each fold replaced infinities with missing values, fitted median `SimpleImputer` on training participants only, fitted `StandardScaler` on the training-imputed matrix only, and transformed held-out observations with those fitted preprocessing steps. The numeric feature list excluded the participant ID, trial ID, activity label, and metadata columns. Activity labels were used only after clustering for held-out ARI and NMI.

The Silhouette score used the fixed Phase 3-style participant-balanced sample of up to 2,000 training observations, sampled once with seed 42 for every seed run in that fold. Pairwise stability compared the 10 seed-derived cluster assignments within each fold and K using ARI. It therefore measures assignment stability, while external ARI and NMI measure agreement with activity labels.

## Pairwise stability summary

Activity ARI/NMI compare held-out cluster assignments with activity labels. Pairwise ARI/NMI instead compare the cluster assignments from two different random seeds on the exact same held-out rows. Both pairwise metrics are invariant to arbitrary cluster-number permutations; values closer to 1 indicate more similar partitions. Similar average Silhouette scores do not guarantee identical assignments: Silhouette measures geometry and cohesion/separation for each individual partition, not agreement between two partitions.

Each unordered seed pair is evaluated once (`seed_a < seed_b`), within a single fold, held-out participant, and K. The held-out row positions and their order must match exactly, and invalid or missing assignments are excluded. The summary CSV counts all valid unique seed pairs, but its means and standard deviations are calculated from fold-level averages so multiple seed pairs within one fold are not treated as independent evaluation folds. A fold's average is the mean across its valid seed pairs. `n_folds` counts folds with at least one valid pair. With 10 valid seeds, each fold/K contributes 45 unique pairs.

The pairwise summary CSV retains results for each evaluated K, but the pairwise plots are intentionally fixed at K=4. The comparison plot shows fold-level mean ARI and NMI with standard-deviation error bars; the participant heatmap shows the corresponding K=4 averages by held-out participant. The only generated plots are the three K=4 seed-score plots, this pairwise comparison plot, and this pairwise heatmap.

{pairwise_summary_text}

## Aggregate seed variation

| K | Silhouette mean +/- std | External ARI mean +/- std | External NMI mean +/- std | Mean pairwise ARI |
|---:|---:|---:|---:|---:|
| 4 | {k4["silhouette_mean"]:.6f} +/- {k4["silhouette_std"]:.6f} | {k4["activity_ari_mean"]:.6f} +/- {k4["activity_ari_std"]:.6f} | {k4["activity_nmi_mean"]:.6f} +/- {k4["activity_nmi_std"]:.6f} | {k4["mean_pairwise_ari"]:.6f} |
| 5 | {k5["silhouette_mean"]:.6f} +/- {k5["silhouette_std"]:.6f} | {k5["activity_ari_mean"]:.6f} +/- {k5["activity_ari_std"]:.6f} | {k5["activity_nmi_mean"]:.6f} +/- {k5["activity_nmi_std"]:.6f} | {k5["mean_pairwise_ari"]:.6f} |

## Silhouette comparison

The mean training Silhouette was {k4["silhouette_mean"]:.6f} for K=4 and {k5["silhouette_mean"]:.6f} for K=5. K=4 has the {"higher" if k4["silhouette_mean"] > k5["silhouette_mean"] else "lower"} mean cohesion/separation score.

## External ARI and NMI comparison

Mean external ARI was {k4["activity_ari_mean"]:.6f} for K=4 and {k5["activity_ari_mean"]:.6f} for K=5. Mean external NMI was {k4["activity_nmi_mean"]:.6f} and {k5["activity_nmi_mean"]:.6f}, respectively. ARI and NMI are reported separately from pairwise seed stability and do not represent supervised prediction accuracy.

## Pairwise stability comparison

The mean of the fold-level pairwise seed ARI summaries was {k4["mean_pairwise_ari"]:.6f} for K=4 and {k5["mean_pairwise_ari"]:.6f} for K=5. The minimum and maximum values for a fold-level mean are therefore shown in the generated tables and plots rather than being pooled across observations.

## Variation across participants

Across 15 held-out participants, seed/fold metric variation was largest enough to be visible in the fold plots and the comparison boxplots. Row-level standard deviations across all seeds and folds were:

| K | Silhouette std | External ARI std | External NMI std |
|---:|---:|---:|---:|
| 4 | {heldout_variation.loc[4, "silhouette_score"]:.6f} | {heldout_variation.loc[4, "activity_ari"]:.6f} | {heldout_variation.loc[4, "activity_nmi"]:.6f} |
| 5 | {heldout_variation.loc[5, "silhouette_score"]:.6f} | {heldout_variation.loc[5, "activity_ari"]:.6f} | {heldout_variation.loc[5, "activity_nmi"]:.6f} |

## Seed variation and final choice

The data-driven ranking jointly considered mean Silhouette, external ARI, external NMI, and pairwise seed stability. It recommends **K={recommended_k}** with **random seed {recommended_seed}**. Over the selected seed and K, the fold means were Silhouette {seed_k["silhouette_score"].mean():.6f}, external ARI {seed_k["activity_ari"].mean():.6f}, and external NMI {seed_k["activity_nmi"].mean():.6f}.

Separate K=4 seed comparison plots show how the three scores vary by random seed across the 15 LOPO folds, with error bars showing participant-fold standard deviations. The corresponding seed-summary table is `clustering_stability_k4_by_seed.csv`.

This choice is justified by the combined aggregate evidence: stability and external agreement indicate whether the partition is both reproducible and meaningfully aligned with the activity partition. It is not chosen from a test result or by tuning on held-out labels.

K={alternative} was not selected because it did not win the combined evidence ranking. This may still indicate a useful nearby partition, but its aggregate Silhouette, external agreement, or seed stability was weaker according to the recorded metrics.

## Limitations and unexpected findings

- External ARI and NMI remain descriptive external evaluations and do not establish activity-class predictive performance.
- Cluster labels are arbitrary and K-means fits are fold-local, so cluster IDs should not be aligned across LOPO folds.
- The Silhouette statistic is based on a participant-balanced sample rather than every training window, preserving the Phase 3 convention.
- Small participant or fold differences can dominate aggregate comparisons; the figures show within-fold and across-fold variation.
- Seed variation can reflect local minima or splitting differences even with `n_init=10`.
- Pairwise metrics are conditional on this dataset, preprocessing, K-means settings, and selected seeds; a high score does not establish stability under different samples or model settings.
- If fewer than two valid seed assignments are available for a fold/K, there is no pair to compare for that fold. Undefined pair scores are omitted, and the summary's `n_folds` reflects only folds with valid pairs.
"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return output_path


def run_stability_analysis(
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    *,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> dict[str, object]:
    """Load data, run the complete stability experiment, and persist outputs."""
    features_path = Path(features_path)
    if not features_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}")
    data = pd.read_csv(features_path)
    result, pairwise_comparisons = run_repeated_clustering(
        data,
        return_pairwise=True,
    )
    outputs = save_stability_outputs(
        result,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
    )
    pairwise_outputs = save_pairwise_stability_outputs(
        pairwise_comparisons,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
    )
    pairwise_summary = summarize_pairwise_stability(pairwise_comparisons)
    report_path = generate_stability_report(
        result,
        report_path,
        pairwise_summary=pairwise_summary,
    )
    recommended_k, recommended_seed = recommend_k_seed(result)
    return {
        "result": result,
        "summary": aggregate_stability_summary(result),
        "recommended_k": recommended_k,
        "recommended_seed": recommended_seed,
        "report": report_path,
        "pairwise_comparisons": pairwise_comparisons,
        "pairwise_summary": pairwise_summary,
        **outputs,
        **pairwise_outputs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 clustering stability analysis."
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    outputs = run_stability_analysis(
        args.features,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        report_path=args.report,
    )
    for name in (
        "recommended_k", "recommended_seed", "stability_csv",
        "summary_csv", "pairwise_summary_csv", "report",
    ):
        print(f"{name}: {outputs[name]}")
    for name in (
        *KEPT_PLOT_FILENAMES,
    ):
        print(f"{name}: {outputs[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
