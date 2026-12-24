"""Run participant-level LOPO K-means and compare clusters with activities.

This is the code that produced the tables read by ``notebooks/06_clustering.ipynb``.
K is selected in each fold from the training participants only.

    python scripts/run_clustering_lopo.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.leakage_checks import METADATA_COLUMNS, get_predictor_columns
from src.leakage_checks import assert_every_participant_held_out, assert_outer_split
from src.splitting import outer_lopo_splits

DEFAULT_OUTPUT_DIR = ROOT / "results" / "clustering"
SEED = 42
K_VALUES = list(range(4, 13))
N_INIT = 10
SILHOUETTE_SAMPLE_SIZE = 2000


def participant_balanced_sample_indices(participant_ids, max_sample_size, seed):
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


def display(table: pd.DataFrame) -> None:
    print(table.to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LOPO K-means clustering")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    output_dir = parser.parse_args(argv).output_dir

    data_path = ROOT / "data" / "features" / "features_v2.csv"
    data = pd.read_csv(data_path)
    activity_column = "activity_label"
    required_metadata = {"participant_id", "trial_id", activity_column}
    missing_metadata = required_metadata.difference(data.columns)
    if missing_metadata:
        raise ValueError(f"Missing required metadata columns: {sorted(missing_metadata)}")
    if data["participant_id"].isna().any() or data["trial_id"].isna().any():
        raise ValueError("Participant and trial metadata must not contain missing values")
    predictor_columns = get_predictor_columns(data, target_column=activity_column)
    non_numeric_predictors = [
        column for column in predictor_columns
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric_predictors:
        raise TypeError(f"Predictor columns must be numerical: {non_numeric_predictors}")
    forbidden_predictors = METADATA_COLUMNS | {activity_column}
    assert not set(predictor_columns).intersection(forbidden_predictors)
    assert set(predictor_columns).isdisjoint({"participant_id", "trial_id", "activity_label"})

    metadata = data[["participant_id", "trial_id"]].copy()
    X = data[predictor_columns].replace([np.inf, -np.inf], np.nan)
    missing_counts = X.isna().sum()
    missing_summary = missing_counts[missing_counts > 0].rename("missing_values").to_frame()

    print(f"Loaded: {data_path}")
    print(f"Rows: {len(data):,}; participants: {metadata['participant_id'].nunique()}; numeric movement features: {len(predictor_columns)}")
    print(f"Activity metadata column reserved for external evaluation: {activity_column}")
    print(f"Missing or non-finite feature values: {int(missing_counts.sum())}")
    display(missing_summary if not missing_summary.empty else pd.DataFrame(columns=["missing_values"]))

    outer_splits = outer_lopo_splits(data, participant_column="participant_id")
    assert_every_participant_held_out(data, outer_splits, participant_column="participant_id")

    silhouette_rows = []
    fold_selection_rows = []
    heldout_cluster_rows = []
    sampling_summary_rows = []

    for fold_number, (train_indices, test_indices) in enumerate(outer_splits, start=1):
        assert_outer_split(data, train_indices, test_indices, participant_column="participant_id")
        train_data = data.iloc[train_indices]
        test_data = data.iloc[test_indices]
        train_participants = set(train_data["participant_id"].unique())
        test_participants = set(test_data["participant_id"].unique())
        assert train_participants.isdisjoint(test_participants)
        assert len(test_participants) == 1
        held_out_participant = next(iter(test_participants))

        X_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]
        imputer = SimpleImputer(strategy="median")
        X_train_imputed = imputer.fit_transform(X_train)
        X_test_imputed = imputer.transform(X_test)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_imputed)
        X_test_scaled = scaler.transform(X_test_imputed)

        train_participant_ids = train_data["participant_id"].to_numpy()
        sample_indices = participant_balanced_sample_indices(
            train_participant_ids,
            max_sample_size=SILHOUETTE_SAMPLE_SIZE,
            seed=SEED,
        )
        sample_size = len(sample_indices)
        sampled_participants = train_participant_ids[sample_indices]
        sample_counts = pd.Series(sampled_participants).value_counts()
        assert sample_size == min(SILHOUETTE_SAMPLE_SIZE, len(X_train_scaled))
        assert set(sample_counts.index).issubset(train_participants)
        if sample_size >= len(train_participants):
            assert set(sample_counts.index) == train_participants
        sampling_summary_rows.append({
            "fold": fold_number,
            "held_out_participant": held_out_participant,
            "sample_size": sample_size,
            "training_participants": len(train_participants),
            "min_rows_per_sampled_participant": int(sample_counts.min()),
            "max_rows_per_sampled_participant": int(sample_counts.max()),
        })

        sample_distances = (
            pairwise_distances(X_train_scaled[sample_indices], metric="euclidean")
            if sample_size >= 2 else None
        )
        candidate_models = {}
        fold_silhouette_rows = []

        for k in K_VALUES:
            if k >= len(X_train_scaled):
                score = np.nan
                status = "invalid: K must be less than the training row count"
            else:
                kmeans = KMeans(
                    n_clusters=k,
                    init="k-means++",
                    n_init=N_INIT,
                    random_state=SEED,
                )
                train_cluster_ids = kmeans.fit_predict(X_train_scaled)
                sample_cluster_ids = train_cluster_ids[sample_indices]
                sample_cluster_count = np.unique(sample_cluster_ids).size
                if (
                    sample_size < 2
                    or sample_cluster_count < 2
                    or sample_cluster_count >= sample_size
                ):
                    score = np.nan
                    status = "invalid: sampled labels do not support Silhouette"
                else:
                    try:
                        score = silhouette_score(
                            sample_distances,
                            sample_cluster_ids,
                            metric="precomputed",
                        )
                    except ValueError as exc:
                        score = np.nan
                        status = f"invalid: {exc}"
                    else:
                        if np.isfinite(score):
                            status = "ok"
                            candidate_models[k] = kmeans
                        else:
                            score = np.nan
                            status = "invalid: Silhouette score is not finite"

            fold_row = {
                "fold": fold_number,
                "held_out_participant": held_out_participant,
                "n_clusters": k,
                "silhouette_score": score,
                "status": status,
            }
            silhouette_rows.append(fold_row)
            fold_silhouette_rows.append(fold_row)

        assert [row["n_clusters"] for row in fold_silhouette_rows] == K_VALUES
        valid_fold_scores = pd.DataFrame(fold_silhouette_rows).dropna(
            subset=["silhouette_score"]
        )
        if valid_fold_scores.empty:
            raise ValueError(
                f"No valid training Silhouette score for held-out participant {held_out_participant}"
            )
        best_row = valid_fold_scores.sort_values(
            ["silhouette_score", "n_clusters"],
            ascending=[False, True],
        ).iloc[0]
        selected_k = int(best_row["n_clusters"])
        selected_training_silhouette = float(best_row["silhouette_score"])
        selected_model = candidate_models[selected_k]
        fold_selection_rows.append({
            "fold": fold_number,
            "held_out_participant": held_out_participant,
            "selected_k": selected_k,
            "selected_training_silhouette": selected_training_silhouette,
            "training_participants": len(train_participants),
            "silhouette_sample_size": sample_size,
        })

        test_cluster_ids = selected_model.predict(X_test_scaled)
        heldout_cluster_rows.extend({
            "fold": fold_number,
            "held_out_participant": held_out_participant,
            "row_position": int(row_position),
            "n_clusters": selected_k,
            "selected_training_silhouette": selected_training_silhouette,
            "cluster_id": int(cluster_id),
        } for row_position, cluster_id in zip(test_indices, test_cluster_ids))

    silhouette_by_fold = pd.DataFrame(silhouette_rows)
    selected_k_by_fold = pd.DataFrame(fold_selection_rows)
    heldout_assignments = pd.DataFrame(heldout_cluster_rows)
    sampling_summary = pd.DataFrame(sampling_summary_rows)
    assert len(selected_k_by_fold) == len(outer_splits)
    assert len(silhouette_by_fold) == len(outer_splits) * len(K_VALUES)
    assert set(selected_k_by_fold["held_out_participant"]) == set(metadata["participant_id"])

    silhouette_results = (
        silhouette_by_fold.groupby("n_clusters")["silhouette_score"]
        .agg(mean_silhouette="mean", std_silhouette="std", valid_folds="count")
        .reindex(K_VALUES)
        .rename_axis("n_clusters")
        .reset_index()
    )
    assert silhouette_results["n_clusters"].tolist() == K_VALUES

    output_dir.mkdir(parents=True, exist_ok=True)
    silhouette_results.to_csv(output_dir / "silhouette_vs_k.csv", index=False)
    silhouette_by_fold.to_csv(output_dir / "clustering_silhouette_by_fold.csv", index=False)
    selected_k_by_fold.to_csv(output_dir / "clustering_selected_k_by_fold.csv", index=False)

    display(silhouette_results)
    display(sampling_summary)
    display(selected_k_by_fold)

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        silhouette_results["n_clusters"],
        silhouette_results["mean_silhouette"],
        yerr=silhouette_results["std_silhouette"],
        marker="o",
        capsize=4,
    )
    plt.xticks(K_VALUES)
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Mean training-fold Silhouette score")
    plt.title("Participant-level LOPO K-means: Silhouette versus K")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "silhouette_vs_k.png", dpi=160, bbox_inches="tight")
    plt.close()

    promising_k = silhouette_results.dropna(subset=["mean_silhouette"]).sort_values(
        "mean_silhouette", ascending=False
    ).head(3)
    if promising_k.empty:
        raise ValueError("No valid Silhouette scores were produced for K=4 through K=12")
    print("Globally averaged top K values are descriptive only; evaluation selects K independently per fold.")
    display(promising_k)

    if data[activity_column].isna().any():
        raise ValueError("Activity labels are required for held-out external evaluation")

    selected_predictions = heldout_assignments.copy()
    assert selected_predictions["row_position"].is_unique
    assert set(selected_predictions["row_position"]) == set(range(len(data)))
    selected_predictions[activity_column] = data[activity_column].to_numpy()[
        selected_predictions["row_position"].to_numpy()
    ]

    fold_metric_rows = []
    for (fold_number, participant), fold_predictions in selected_predictions.groupby(
        ["fold", "held_out_participant"], sort=True
    ):
        fold_k_values = fold_predictions["n_clusters"].unique()
        fold_silhouette_values = fold_predictions["selected_training_silhouette"].unique()
        assert len(fold_k_values) == len(fold_silhouette_values) == 1
        fold_metric_rows.append({
            "fold": int(fold_number),
            "held_out_participant": participant,
            "n_clusters": int(fold_k_values[0]),
            "selected_training_silhouette": float(fold_silhouette_values[0]),
            "adjusted_rand_index": adjusted_rand_score(
                fold_predictions[activity_column], fold_predictions["cluster_id"]
            ),
            "normalized_mutual_information": normalized_mutual_info_score(
                fold_predictions[activity_column],
                fold_predictions["cluster_id"],
                average_method="arithmetic",
            ),
        })

    fold_metrics = pd.DataFrame(fold_metric_rows)
    assert fold_metrics["held_out_participant"].nunique() == len(outer_splits)
    metric_summary = fold_metrics[[
        "adjusted_rand_index", "normalized_mutual_information"
    ]].agg(["mean", "std"]).T.rename_axis("metric").reset_index()
    metric_summary["n_folds"] = len(fold_metrics)
    display(fold_metrics)
    display(metric_summary)
    fold_metrics.to_csv(output_dir / "clustering_metrics_by_participant.csv", index=False)
    metric_summary.to_csv(output_dir / "clustering_metrics_summary.csv", index=False)

    contingency_table = (
        selected_predictions.groupby(
            ["held_out_participant", "cluster_id", activity_column],
            observed=True,
        )
        .size()
        .rename("window_count")
        .reset_index()
        .sort_values(["held_out_participant", "cluster_id", activity_column])
    )
    contingency_table.to_csv(output_dir / "clustering_vs_activity.csv", index=False)
    display(contingency_table)

    contingency_crosstab = pd.crosstab(
        index=[
            selected_predictions["held_out_participant"],
            selected_predictions["cluster_id"],
        ],
        columns=selected_predictions[activity_column],
    )
    contingency_crosstab.index.names = ["held_out_participant", "cluster_id"]
    contingency_crosstab.columns.name = activity_column
    contingency_crosstab = contingency_crosstab.reset_index()
    contingency_crosstab.to_csv(
        output_dir / "clustering_vs_activity_crosstab.csv",
        index=False,
    )
    print("Held-out contingency tables by participant (cluster IDs are fold-local):")
    activity_columns = sorted(selected_predictions[activity_column].unique())
    for (fold_number, participant), participant_predictions in selected_predictions.groupby(
        ["fold", "held_out_participant"], sort=True
    ):
        fold_k = int(participant_predictions["n_clusters"].iloc[0])
        participant_table = pd.crosstab(
            participant_predictions["cluster_id"],
            participant_predictions[activity_column],
        ).reindex(index=range(fold_k), columns=activity_columns, fill_value=0)
        participant_table.index.name = "cluster_id"
        print(f"Fold {fold_number}: held-out participant {participant}")
        display(participant_table)

    display(contingency_crosstab)

    cluster_membership = (
        contingency_table.groupby(["held_out_participant", "cluster_id"])
        .agg(
            activity_count=(activity_column, "nunique"),
            activities_in_cluster=(activity_column, lambda values: ", ".join(sorted(values))),
            windows=("window_count", "sum"),
        )
        .reset_index()
    )
    mixed_activity_clusters = cluster_membership.loc[
        cluster_membership["activity_count"] > 1
    ]
    print("Held-out clusters containing windows from multiple real activities:")
    if mixed_activity_clusters.empty:
        print("No mixed-activity clusters were observed in the held-out folds.")
    else:
        display(mixed_activity_clusters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
