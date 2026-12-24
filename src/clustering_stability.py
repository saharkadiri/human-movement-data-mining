"""Reproducible clustering stability analysis on features_v2 (P4-05)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    pairwise_distances,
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


DEFAULT_SEED = 42
K_VALUES = list(range(4, 13))
N_INIT = 10
SILHOUETTE_SAMPLE_SIZE = 2000
SEED_STABILITY_SEEDS = (0, 11, 21, 42, 84, 123, 999, 2026, 2718, 31415)
N_RESAMPLING_DRAWS = 30
RESAMPLE_PARTICIPANTS = 12
MIN_RESAMPLING_ARI_P05 = 0.60
DEFAULT_FEATURES_PATH = Path("data") / "features" / "features_v2.csv"
DEFAULT_TABLES_DIR = Path("results") / "clustering"
DEFAULT_FIGURES_DIR = Path("results") / "clustering"


@dataclass(frozen=True)
class PreparedFold:
    """Cached LOPO training matrices and balanced Silhouette sample for one fold."""

    fold: int
    held_out_participant: str
    X_train_scaled: np.ndarray
    sample_indices: np.ndarray
    sample_distances: np.ndarray | None


@dataclass(frozen=True)
class PreparedResample:
    """Cached participant-subsample draw with training-fitted scaling on all windows."""

    draw_index: int
    sampled_participants: tuple[str, ...]
    X_draw_scaled: np.ndarray
    X_all_scaled: np.ndarray


def participant_balanced_sample_indices(
    participant_ids: Sequence[str] | np.ndarray,
    max_sample_size: int,
    seed: int,
) -> np.ndarray:
    """Match scripts/run_clustering_lopo.py participant-balanced Silhouette sampling."""
    participant_ids = np.asarray(participant_ids)
    if participant_ids.ndim != 1 or participant_ids.size == 0:
        raise ValueError(
            "Participant-balanced sampling requires non-empty 1D participant IDs"
        )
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
    target_size = min(int(max_sample_size), len(participant_ids))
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


def prepare_clustering_inputs(
    data: pd.DataFrame,
    activity_column: str = "activity_label",
) -> tuple[pd.DataFrame, list[str]]:
    """Validate metadata/predictors and prepare numeric features matching 06_clustering."""
    required_metadata = {"participant_id", "trial_id", activity_column}
    missing_metadata = required_metadata.difference(data.columns)
    if missing_metadata:
        raise ValueError(
            f"Missing required metadata columns: {sorted(missing_metadata)}"
        )
    if data["participant_id"].isna().any() or data["trial_id"].isna().any():
        raise ValueError("Participant and trial metadata must not contain missing values")
    if data[activity_column].isna().any():
        raise ValueError("Activity labels must not contain missing values")

    predictor_columns = get_predictor_columns(data, target_column=activity_column)
    non_numeric_predictors = [
        column
        for column in predictor_columns
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric_predictors:
        raise TypeError(f"Predictor columns must be numerical: {non_numeric_predictors}")

    forbidden_predictors = METADATA_COLUMNS | {activity_column}
    if set(predictor_columns).intersection(forbidden_predictors):
        raise AssertionError("Predictor columns overlap forbidden metadata columns")

    X = data[predictor_columns].replace([np.inf, -np.inf], np.nan)
    return X, predictor_columns


def fit_preprocess(X_train: pd.DataFrame | np.ndarray) -> tuple[SimpleImputer, StandardScaler, np.ndarray]:
    """Fit median imputer and StandardScaler on training rows only."""
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    return imputer, scaler, X_train_scaled


def fit_kmeans(
    X_scaled: np.ndarray,
    n_clusters: int,
    *,
    n_init: int = N_INIT,
    seed: int = DEFAULT_SEED,
) -> KMeans:
    """Fit KMeans with the exact settings of scripts/run_clustering_lopo.py."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        random_state=seed,
    )
    model.fit(X_scaled)
    return model


def generate_participant_resamples(
    participant_ids: Sequence[str] | np.ndarray,
    *,
    n_draws: int = N_RESAMPLING_DRAWS,
    subsample_size: int = RESAMPLE_PARTICIPANTS,
    seed: int = DEFAULT_SEED,
) -> list[tuple[str, ...]]:
    """Sample participant subsets without replacement using a seeded RNG."""
    unique_participants = sorted(pd.unique(np.asarray(participant_ids, dtype=str)))
    if subsample_size < 1 or subsample_size >= len(unique_participants):
        raise ValueError(
            f"subsample_size ({subsample_size}) must be in [1, {len(unique_participants) - 1}]"
        )
    if n_draws < 1:
        raise ValueError("n_draws must be a positive integer")

    rng = np.random.default_rng(seed)
    draws: list[tuple[str, ...]] = []
    for _ in range(n_draws):
        chosen = rng.choice(unique_participants, size=subsample_size, replace=False)
        draws.append(tuple(sorted(str(participant) for participant in chosen)))
    return draws


def prepare_lopo_folds(
    data: pd.DataFrame,
    X: pd.DataFrame,
    *,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[PreparedFold]:
    """Precompute outer LOPO preprocessed training matrices and Silhouette samples."""
    outer_splits = outer_lopo_splits(data, participant_column="participant_id")
    assert_every_participant_held_out(
        data, outer_splits, participant_column="participant_id"
    )
    folds: list[PreparedFold] = []
    for fold_number, (train_indices, test_indices) in enumerate(outer_splits, start=1):
        assert_outer_split(
            data, train_indices, test_indices, participant_column="participant_id"
        )
        train_data = data.iloc[train_indices]
        held_out_participant = str(data.iloc[test_indices]["participant_id"].iloc[0])
        _, _, X_train_scaled = fit_preprocess(X.iloc[train_indices])

        train_participant_ids = train_data["participant_id"].to_numpy()
        sample_indices = participant_balanced_sample_indices(
            train_participant_ids,
            max_sample_size=silhouette_sample_size,
            seed=seed,
        )
        sample_distances = (
            pairwise_distances(X_train_scaled[sample_indices], metric="euclidean")
            if len(sample_indices) >= 2
            else None
        )
        folds.append(
            PreparedFold(
                fold=fold_number,
                held_out_participant=held_out_participant,
                X_train_scaled=X_train_scaled,
                sample_indices=sample_indices,
                sample_distances=sample_distances,
            )
        )
    return folds


def prepare_resampling_draws(
    data: pd.DataFrame,
    X: pd.DataFrame,
    *,
    n_draws: int = N_RESAMPLING_DRAWS,
    subsample_participants: int = RESAMPLE_PARTICIPANTS,
    seed: int = DEFAULT_SEED,
) -> list[PreparedResample]:
    """Fit preprocessing on each participant-resampled draw and transform all windows."""
    participant_series = data["participant_id"].astype(str)
    draws = generate_participant_resamples(
        participant_series.to_numpy(),
        n_draws=n_draws,
        subsample_size=subsample_participants,
        seed=seed,
    )
    prepared: list[PreparedResample] = []
    for draw_index, sampled_participants in enumerate(draws):
        draw_mask = participant_series.isin(sampled_participants).to_numpy()
        imputer, scaler, X_draw_scaled = fit_preprocess(X.iloc[draw_mask])
        X_all_scaled = scaler.transform(imputer.transform(X))
        prepared.append(
            PreparedResample(
                draw_index=draw_index,
                sampled_participants=sampled_participants,
                X_draw_scaled=X_draw_scaled,
                X_all_scaled=X_all_scaled,
            )
        )
    return prepared


def fold_silhouette_for_k(
    fold: PreparedFold,
    k: int,
    *,
    n_init: int = N_INIT,
    seed: int = DEFAULT_SEED,
) -> float:
    """Compute one outer fold's training Silhouette score exactly as 06_clustering."""
    if k >= len(fold.X_train_scaled):
        return float("nan")
    model = fit_kmeans(fold.X_train_scaled, k, n_init=n_init, seed=seed)
    train_cluster_ids = model.labels_
    sample_cluster_ids = train_cluster_ids[fold.sample_indices]
    sample_size = len(fold.sample_indices)
    sample_cluster_count = np.unique(sample_cluster_ids).size
    if (
        fold.sample_distances is None
        or sample_size < 2
        or sample_cluster_count < 2
        or sample_cluster_count >= sample_size
    ):
        return float("nan")
    score = silhouette_score(
        fold.sample_distances,
        sample_cluster_ids,
        metric="precomputed",
    )
    return float(score) if np.isfinite(score) else float("nan")


def _sample_std(values: Sequence[float]) -> float:
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if finite.size == 0:
        return float("nan")
    if finite.size == 1:
        return 0.0
    return float(np.std(finite, ddof=1))


def evaluate_k_stability(
    *,
    k_values: Sequence[int],
    X_full_scaled: np.ndarray,
    activity_labels: np.ndarray,
    folds: Sequence[PreparedFold],
    resamples: Sequence[PreparedResample],
    seeds: Sequence[int] = SEED_STABILITY_SEEDS,
    n_init: int = N_INIT,
    reference_seed: int = DEFAULT_SEED,
    setup_seconds_per_k: float = 0.0,
) -> pd.DataFrame:
    """Evaluate Silhouette, seed ARI, resampling ARI, and external activity metrics per k."""
    comparison_seeds = [int(s) for s in seeds if int(s) != reference_seed]
    if not comparison_seeds:
        raise ValueError("Seed stability requires at least one seed different from reference_seed")

    rows: list[dict[str, float | int]] = []
    for k in k_values:
        k_start = time.perf_counter()

        # 1. Per-fold training Silhouette (exact 06_clustering.ipynb procedure)
        fold_silhouettes = [
            fold_silhouette_for_k(fold, k, n_init=n_init, seed=reference_seed)
            for fold in folds
        ]
        valid_silhouettes = [s for s in fold_silhouettes if np.isfinite(s)]

        # 2. Full-data reference clustering (seed=42) + descriptive activity ARI/NMI
        full_model = fit_kmeans(X_full_scaled, k, n_init=n_init, seed=reference_seed)
        full_labels = full_model.labels_
        activity_ari = float(adjusted_rand_score(activity_labels, full_labels))
        activity_nmi = float(
            normalized_mutual_info_score(
                activity_labels,
                full_labels,
                average_method="arithmetic",
            )
        )

        # 3. Seed stability: ARI between each seed run and the seed-42 run
        seed_aris = []
        for s in comparison_seeds:
            seed_model = fit_kmeans(X_full_scaled, k, n_init=n_init, seed=s)
            seed_aris.append(
                float(adjusted_rand_score(full_labels, seed_model.labels_))
            )

        # 4. Participant-resampling stability: fit on subsample, assign ALL windows, ARI vs full
        resampling_aris = []
        for draw in resamples:
            draw_model = fit_kmeans(
                draw.X_draw_scaled,
                k,
                n_init=n_init,
                seed=reference_seed,
            )
            draw_all_labels = draw_model.predict(draw.X_all_scaled)
            resampling_aris.append(
                float(adjusted_rand_score(full_labels, draw_all_labels))
            )

        runtime_seconds = (time.perf_counter() - k_start) + setup_seconds_per_k
        rows.append({
            "k": int(k),
            "silhouette_mean": (
                float(np.mean(valid_silhouettes)) if valid_silhouettes else float("nan")
            ),
            "silhouette_std": _sample_std(valid_silhouettes),
            "seed_ari_mean": float(np.mean(seed_aris)),
            "seed_ari_std": _sample_std(seed_aris),
            "resampling_ari_mean": float(np.mean(resampling_aris)),
            "resampling_ari_std": _sample_std(resampling_aris),
            "resampling_ari_p05": float(np.percentile(resampling_aris, 5)),
            "resampling_ari_p95": float(np.percentile(resampling_aris, 95)),
            "resampling_ari_median": float(np.median(resampling_aris)),
            "activity_ari": activity_ari,
            "activity_nmi": activity_nmi,
            "n_draws": len(resamples),
            "runtime_seconds": float(runtime_seconds),
        })

    return pd.DataFrame(rows)


def choose_stable_k(
    stability_table: pd.DataFrame,
    *,
    min_resampling_ari_p05: float = MIN_RESAMPLING_ARI_P05,
) -> pd.DataFrame:
    """Choose k by pre-stated rule: max silhouette among resampling-ARI p05 >= 0.60, else max median ARI."""
    if stability_table.empty:
        raise ValueError("Cannot select k from an empty stability table")

    finite_p05 = stability_table["resampling_ari_p05"].notna() & np.isfinite(
        stability_table["resampling_ari_p05"]
    )
    eligible = stability_table[
        finite_p05 & (stability_table["resampling_ari_p05"] >= min_resampling_ari_p05)
    ].copy()

    if not eligible.empty:
        valid_sil = eligible[np.isfinite(eligible["silhouette_mean"])].copy()
        pool = valid_sil if not valid_sil.empty else eligible
        chosen = pool.sort_values(
            ["silhouette_mean", "k"],
            ascending=[False, True],
            na_position="last",
        ).iloc[0]
        eligible_k = ",".join(str(int(k)) for k in sorted(eligible["k"].tolist()))
        selection_rule = "largest_silhouette_with_resampling_ari_p05_ge_0.60"
        fallback_used = False
        note = (
            f"Selected k={int(chosen['k'])} with largest silhouette_mean "
            f"({chosen['silhouette_mean']:.4f}) among k with resampling_ari_p05 >= "
            f"{min_resampling_ari_p05:.2f} (eligible k: {eligible_k})."
        )
    else:
        chosen = stability_table.sort_values(
            ["resampling_ari_median", "silhouette_mean", "k"],
            ascending=[False, False, True],
            na_position="last",
        ).iloc[0]
        eligible_k = ""
        selection_rule = "fallback_highest_resampling_ari_median"
        fallback_used = True
        note = (
            f"No k reached resampling_ari_p05 >= {min_resampling_ari_p05:.2f}; "
            f"fell back to k={int(chosen['k'])} with highest resampling_ari_median "
            f"({chosen['resampling_ari_median']:.4f})."
        )

    return pd.DataFrame([{
        "chosen_k": int(chosen["k"]),
        "silhouette_mean": float(chosen["silhouette_mean"]),
        "silhouette_std": float(chosen["silhouette_std"]),
        "seed_ari_mean": float(chosen["seed_ari_mean"]),
        "seed_ari_std": float(chosen["seed_ari_std"]),
        "resampling_ari_mean": float(chosen["resampling_ari_mean"]),
        "resampling_ari_median": float(chosen["resampling_ari_median"]),
        "resampling_ari_p05": float(chosen["resampling_ari_p05"]),
        "resampling_ari_p95": float(chosen["resampling_ari_p95"]),
        "activity_ari": float(chosen["activity_ari"]),
        "activity_nmi": float(chosen["activity_nmi"]),
        "threshold_resampling_ari_p05": float(min_resampling_ari_p05),
        "eligible_k_values": eligible_k,
        "selection_rule": selection_rule,
        "fallback_used": fallback_used,
        "note": note,
    }])


def plot_clustering_stability(
    stability_table: pd.DataFrame,
    choice_table: pd.DataFrame,
    output_path: Path,
    *,
    min_resampling_ari_p05: float = MIN_RESAMPLING_ARI_P05,
) -> None:
    """Plot Silhouette (mean +/- SD) and resampling ARI (mean, 5th-95th band) vs k."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("default")

    k_vals = stability_table["k"].to_numpy()
    chosen_k = int(choice_table["chosen_k"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)

    # Panel 1: Silhouette vs k
    ax_sil = axes[0]
    ax_sil.errorbar(
        k_vals,
        stability_table["silhouette_mean"],
        yerr=stability_table["silhouette_std"],
        marker="o",
        capsize=4,
        color="#4c78a8",
        label="Training-fold Silhouette (mean ± SD)",
    )
    ax_sil.axvline(
        chosen_k,
        color="#e45756",
        linestyle="--",
        linewidth=1.4,
        label=f"Chosen k = {chosen_k}",
    )
    ax_sil.set_xticks(k_vals)
    ax_sil.set_xlabel("Number of clusters (k)")
    ax_sil.set_ylabel("Silhouette score")
    ax_sil.set_title("Silhouette score across LOPO training folds")
    ax_sil.grid(True, alpha=0.3)
    ax_sil.legend(loc="best", fontsize=8.5)

    # Panel 2: Resampling ARI vs k
    ax_ari = axes[1]
    ax_ari.fill_between(
        k_vals,
        stability_table["resampling_ari_p05"],
        stability_table["resampling_ari_p95"],
        color="#54a24b",
        alpha=0.22,
        label="Resampling ARI (5th–95th pct)",
    )
    ax_ari.plot(
        k_vals,
        stability_table["resampling_ari_mean"],
        marker="o",
        color="#54a24b",
        label="Resampling ARI (mean)",
    )
    ax_ari.plot(
        k_vals,
        stability_table["resampling_ari_median"],
        marker="s",
        linestyle=":",
        color="#2f6f2a",
        label="Resampling ARI (median)",
    )
    ax_ari.axhline(
        min_resampling_ari_p05,
        color="#7f7f7f",
        linestyle="-.",
        linewidth=1.2,
        label=f"p05 threshold = {min_resampling_ari_p05:.2f}",
    )
    ax_ari.axvline(
        chosen_k,
        color="#e45756",
        linestyle="--",
        linewidth=1.4,
        label=f"Chosen k = {chosen_k}",
    )
    ax_ari.set_xticks(k_vals)
    ax_ari.set_ylim(0.0, 1.05)
    ax_ari.set_xlabel("Number of clusters (k)")
    ax_ari.set_ylabel("Adjusted Rand Index (ARI)")
    ax_ari.set_title(
        f"Participant-resampling stability ({int(stability_table['n_draws'].iloc[0])} draws)"
    )
    ax_ari.grid(True, alpha=0.3)
    ax_ari.legend(loc="best", fontsize=8.5)

    fig.suptitle("K-means clustering stability and Silhouette vs k", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_clustering_stability(
    *,
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    k_values: Sequence[int] = K_VALUES,
    n_draws: int = N_RESAMPLING_DRAWS,
    subsample_participants: int = RESAMPLE_PARTICIPANTS,
    seeds: Sequence[int] = SEED_STABILITY_SEEDS,
    n_init: int = N_INIT,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full clustering stability analysis and write CSV and PNG artifacts."""
    total_start = time.perf_counter()
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(features_path)
    X, predictor_columns = prepare_clustering_inputs(data)
    activity_labels = data["activity_label"].to_numpy()

    setup_start = time.perf_counter()
    _, _, X_full_scaled = fit_preprocess(X)
    folds = prepare_lopo_folds(
        data,
        X,
        silhouette_sample_size=silhouette_sample_size,
        seed=seed,
    )
    resamples = prepare_resampling_draws(
        data,
        X,
        n_draws=n_draws,
        subsample_participants=subsample_participants,
        seed=seed,
    )
    setup_elapsed = time.perf_counter() - setup_start

    stability_table = evaluate_k_stability(
        k_values=k_values,
        X_full_scaled=X_full_scaled,
        activity_labels=activity_labels,
        folds=folds,
        resamples=resamples,
        seeds=seeds,
        n_init=n_init,
        reference_seed=seed,
        setup_seconds_per_k=setup_elapsed / max(len(k_values), 1),
    )
    choice_table = choose_stable_k(stability_table)

    stability_table.to_csv(tables_path / "clustering_stability.csv", index=False)
    choice_table.to_csv(tables_path / "clustering_stability_choice.csv", index=False)
    plot_clustering_stability(
        stability_table,
        choice_table,
        figures_path / "clustering_stability_vs_k.png",
    )

    total_elapsed = time.perf_counter() - total_start
    print(
        f"Clustering stability completed: {len(data):,} windows, "
        f"{data['participant_id'].nunique()} participants, "
        f"{len(predictor_columns)} features, k={min(k_values)}..{max(k_values)}, "
        f"{n_draws} draws ({subsample_participants} participants/draw), "
        f"{total_elapsed:.1f} seconds"
    )
    print(stability_table.to_string(index=False))
    print(f"Chosen k: {int(choice_table['chosen_k'].iloc[0])} — {choice_table['note'].iloc[0]}")
    return stability_table, choice_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate K-means clustering Silhouette and stability across k."
    )
    parser.add_argument(
        "--features",
        default=str(DEFAULT_FEATURES_PATH),
        help="Path to features CSV (default: data/features/features_v2.csv).",
    )
    parser.add_argument(
        "--tables-dir",
        default=str(DEFAULT_TABLES_DIR),
        help="Directory for output CSV tables.",
    )
    parser.add_argument(
        "--figures-dir",
        default=str(DEFAULT_FIGURES_DIR),
        help="Directory for output PNG figures.",
    )
    parser.add_argument(
        "--n-draws",
        type=int,
        default=N_RESAMPLING_DRAWS,
        help="Number of participant-resampling draws (default: 30).",
    )
    parser.add_argument(
        "--subsample-participants",
        type=int,
        default=RESAMPLE_PARTICIPANTS,
        help="Participants sampled without replacement per draw (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_clustering_stability(
        features_path=args.features,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        n_draws=args.n_draws,
        subsample_participants=args.subsample_participants,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
