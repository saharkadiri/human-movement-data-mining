"""Leakage-safe Isolation Forest novelty detection for Phase 5 (P5-02/P5-03).

The experiment treats each activity as unknown in turn and evaluates on each
held-out participant. Preprocessing, PCA, forests, and thresholds are all fitted
using training-side known-activity rows only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from scripts.dataset_fingerprint import fingerprint_dataframe
from src.leakage_checks import (
    assert_outer_split,
    get_predictor_columns,
    validate_predictor_columns,
)
from src.pca_pipeline import build_pca_transformer
from src.splitting import inner_group_kfold_splits, outer_lopo_splits


DEFAULT_FEATURES_PATH = Path("data/features/features_v2.csv")
DEFAULT_RESULTS_DIR = Path("results/novelty")
ACTIVITIES = (
    "ball_toss", "cutting", "jump", "lift_weight", "normal_walk", "squats", "stairs",
)
IF_PARAMS = {
    "n_estimators": 200,
    "max_samples": 256,
    "max_features": 1.0,
    "random_state": 42,
}
TARGET_FPR = 0.05
Representation = Literal["full", "pca"]


@dataclass(frozen=True)
class Detector:
    """A protocol detector with fitted-model and score operations."""

    name: str
    fit: Callable[[pd.DataFrame], Any]
    score: Callable[[Any, pd.DataFrame], np.ndarray]
    n_components: Callable[[Any], int | None] | None = None
    preprocessing_description: str = ""
    pca_k: float | int | None = None


@dataclass
class _IsolationForestModel:
    transformer: Any
    forest: IsolationForest


def isolation_forest_detector(representation: Representation) -> Detector:
    """Build the Isolation Forest detector for a representation."""

    def fit(values: pd.DataFrame) -> _IsolationForestModel:
        transformer = make_preprocessor(representation)
        transformed = transformer.fit_transform(values)
        forest = make_isolation_forest()
        forest.fit(transformed)
        return _IsolationForestModel(transformer, forest)

    def score(model: _IsolationForestModel, values: pd.DataFrame) -> np.ndarray:
        transformed = model.transformer.transform(values)
        return anomaly_scores(model.forest, transformed)

    def n_components(model: _IsolationForestModel) -> int | None:
        if representation == "pca":
            return int(model.transformer.named_steps["pca"].n_components_)
        return None

    return Detector(
        "isolation_forest",
        fit,
        score,
        n_components,
        "median_imputation" if representation == "full"
        else "median_imputation+standard_scaler+pca_95pct",
    )


@dataclass
class _PCAReconstructionModel:
    pipeline: Pipeline


def pca_reconstruction_error_detector(k: float) -> Detector:
    """Build PCA reconstruction-error detector for fixed k or variance fraction."""
    if not (isinstance(k, (int, float)) and (k == 0.95 or (isinstance(k, int) and k > 0))):
        raise ValueError("k must be a positive integer or 0.95")

    def fit(values: pd.DataFrame) -> _PCAReconstructionModel:
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(
                n_components=k,
                svd_solver="full",
                random_state=42,
            )),
        ])
        pipeline.fit(values)
        return _PCAReconstructionModel(pipeline)

    def score(model: _PCAReconstructionModel, values: pd.DataFrame) -> np.ndarray:
        scaled = model.pipeline.named_steps["scaler"].transform(
            model.pipeline.named_steps["imputer"].transform(values)
        )
        pca = model.pipeline.named_steps["pca"]
        reconstructed = pca.inverse_transform(pca.transform(scaled))
        return np.mean((scaled - reconstructed) ** 2, axis=1)

    def n_components(model: _PCAReconstructionModel) -> int:
        return int(model.pipeline.named_steps["pca"].n_components_)

    return Detector(
        "pca_reconstruction_error",
        fit,
        score,
        n_components,
        "median_imputation+standard_scaler+pca",
        pca_k=k,
    )


def make_isolation_forest() -> IsolationForest:
    """Return the fixed protocol estimator; contamination remains sklearn default."""
    return IsolationForest(**IF_PARAMS)


def make_preprocessor(representation: Representation) -> Pipeline:
    """Create a fresh fold-local transformer for a representation."""
    if representation == "full":
        return Pipeline([("imputer", SimpleImputer(strategy="median"))])
    if representation == "pca":
        return build_pca_transformer(0.95)
    raise ValueError(f"Unknown representation: {representation}")


def anomaly_scores(detector: IsolationForest, values: np.ndarray) -> np.ndarray:
    """Return scores oriented so larger values are more anomalous."""
    return -np.asarray(detector.score_samples(values), dtype=float)


def participant_balanced_threshold(
    scores: np.ndarray | pd.Series,
    participants: np.ndarray | pd.Series,
    target_fpr: float = TARGET_FPR,
) -> tuple[float, float, float]:
    """Compute the protocol's weighted quantile and two calibration FPRs.

    Each participant contributes unit total weight. The threshold is the
    smallest observed score with cumulative weight at/under it at least
    ``1 - target_fpr`` of total weight. Scores equal to the threshold are
    classified as known (only strict greater-than scores are flagged).
    """
    values = np.asarray(scores, dtype=float)
    groups = np.asarray(participants)
    if values.ndim != 1 or groups.ndim != 1 or len(values) != len(groups):
        raise ValueError("scores and participants must be one-dimensional and aligned")
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be non-empty and finite")
    if pd.isna(groups).any():
        raise ValueError("participant IDs must not be missing")
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be between zero and one")

    _, inverse, counts = np.unique(groups.astype(str), return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    cutoff = (1.0 - target_fpr) * float(weights.sum())
    threshold_index = int(np.searchsorted(cumulative, cutoff, side="left"))
    threshold = float(sorted_values[min(threshold_index, len(sorted_values) - 1)])

    flagged = values > threshold
    weighted_fpr = float(weights[flagged].sum() / weights.sum())
    per_participant_fpr = [float(flagged[inverse == index].mean()) for index in range(len(counts))]
    return threshold, weighted_fpr, float(np.mean(per_participant_fpr))


def _fit_and_score(
    train: pd.DataFrame,
    score: pd.DataFrame,
    predictors: list[str],
    representation: Representation,
    detector: Detector | None = None,
) -> tuple[np.ndarray, int | None]:
    """Fit a fresh detector and score separate rows."""
    active_detector = detector or isolation_forest_detector(representation)
    model = active_detector.fit(train.loc[:, predictors])
    scores = active_detector.score(model, score.loc[:, predictors])
    n_components = active_detector.n_components(model) if active_detector.n_components else None
    return scores, n_components


def evaluate_novelty_case(
    data: pd.DataFrame,
    held_out_participant: Any,
    unknown_activity: str,
    representation: Representation,
    predictors: list[str] | None = None,
    detector: Detector | None = None,
) -> dict[str, Any]:
    """Evaluate one participant/activity case with grouped cross-fit calibration."""
    if "participant_id" not in data or "activity_label" not in data:
        raise ValueError("data must include participant_id and activity_label")
    if predictors is None:
        predictors = get_predictor_columns(data)
    else:
        predictors = validate_predictor_columns(data, predictors)

    frame = data.reset_index(drop=True).copy()
    outer_train = frame[frame.participant_id != held_out_participant].copy()
    test = frame[frame.participant_id == held_out_participant].copy()
    if outer_train.empty or test.empty:
        raise ValueError(f"Invalid held-out participant: {held_out_participant}")
    train_known = outer_train[outer_train.activity_label != unknown_activity].copy()
    if train_known.empty:
        raise ValueError(f"No known training rows for unknown activity {unknown_activity}")

    calibration_scores: list[np.ndarray] = []
    calibration_participants: list[np.ndarray] = []
    calibration_positions: list[np.ndarray] = []
    inner_components: list[int | None] = []
    inner_fit_details: list[dict[str, Any]] = []
    for fit_indices, validation_indices in inner_group_kfold_splits(
        train_known, n_splits=5, participant_column="participant_id",
    ):
        inner_train = train_known.iloc[fit_indices]
        inner_validation = train_known.iloc[validation_indices]
        if set(inner_train.participant_id) & set(inner_validation.participant_id):
            raise AssertionError("Inner fit and validation participant overlap")
        scores, n_components = _fit_and_score(
            inner_train, inner_validation, predictors, representation, detector,
        )
        calibration_scores.append(scores)
        calibration_participants.append(inner_validation.participant_id.to_numpy())
        calibration_positions.append(inner_validation.index.to_numpy())
        inner_components.append(n_components)
        inner_fit_details.append({
            "fit_participants": sorted(inner_train.participant_id.astype(str).unique()),
            "validation_participants": sorted(
                inner_validation.participant_id.astype(str).unique()
            ),
            "pca_n_components": n_components,
        })
    pooled_scores = np.concatenate(calibration_scores)
    pooled_participants = np.concatenate(calibration_participants)
    pooled_positions = np.concatenate(calibration_positions)
    expected_positions = set(train_known.index.tolist())
    if len(pooled_positions) != len(expected_positions) or set(pooled_positions) != expected_positions:
        raise AssertionError("Every known training row must receive exactly one OOF score")
    if held_out_participant in set(pooled_participants):
        raise AssertionError("Held-out participant entered calibration")

    threshold, calibration_weighted_fpr, calibration_mean_participant_fpr = (
        participant_balanced_threshold(pooled_scores, pooled_participants)
    )
    final_scores, final_components = _fit_and_score(
        train_known, test, predictors, representation, detector,
    )
    is_unknown = test.activity_label.eq(unknown_activity).to_numpy()
    flagged_unknown = final_scores > threshold
    known_support = int((~is_unknown).sum())
    unknown_support = int(is_unknown.sum())
    auroc = (
        float(roc_auc_score(is_unknown.astype(int), final_scores))
        if known_support > 0 and unknown_support > 0 else float("nan")
    )
    sensitivity = float(flagged_unknown[is_unknown].mean()) if unknown_support else float("nan")
    test_fpr = float(flagged_unknown[~is_unknown].mean()) if known_support else float("nan")
    active_detector = detector or isolation_forest_detector(representation)
    is_pca_error = active_detector.name == "pca_reconstruction_error"
    row = {
        "detector": active_detector.name,
        "representation": representation,
        "held_out_participant": held_out_participant,
        "unknown_activity": unknown_activity,
        "dataset": str(DEFAULT_FEATURES_PATH),
        **(
            IF_PARAMS if not is_pca_error else {
                "n_estimators": np.nan,
                "max_samples": np.nan,
                "max_features": np.nan,
                "random_state": 42,
            }
        ),
        "contamination": "not_applicable" if is_pca_error else "default",
        "preprocessing": active_detector.preprocessing_description,
        "pca_final_n_components": final_components,
        "pca_inner_n_components": json.dumps(inner_components),
        "pca_inner_fits": json.dumps(inner_fit_details, sort_keys=True),
        "calibration_method": "5_fold_GroupKFold_participant_balanced_weighted_95th_percentile",
        "calibration_n_participants": int(pd.Series(pooled_participants).nunique()),
        "calibration_n_rows": len(pooled_scores),
        "threshold": threshold,
        "score_orientation": (
            "mean squared reconstruction error (higher=more_anomalous)"
            if is_pca_error else "-score_samples (higher=more_anomalous)"
        ),
        "calibration_weighted_fpr": calibration_weighted_fpr,
        "calibration_mean_participant_fpr": calibration_mean_participant_fpr,
        "auroc": auroc,
        "sensitivity_at_threshold": sensitivity,
        "test_fpr_at_threshold": test_fpr,
        "n_known_test": known_support,
        "n_unknown_test": unknown_support,
        "n_test": len(test),
    }
    if is_pca_error:
        row["pca_k"] = active_detector.pca_k
    return row


def run_isolation_forest(
    data: pd.DataFrame,
    representation: Representation,
    *,
    activities: tuple[str, ...] = ACTIVITIES,
) -> pd.DataFrame:
    """Run every held-out-participant × unknown-activity case."""
    predictors = get_predictor_columns(data)
    splits = outer_lopo_splits(data)
    rows: list[dict[str, Any]] = []
    participants = data.participant_id.drop_duplicates().tolist()
    for train_indices, test_indices in splits:
        assert_outer_split(data, train_indices, test_indices)
        held_out = data.iloc[test_indices].participant_id.iloc[0]
        for activity in activities:
            rows.append(evaluate_novelty_case(
                data, held_out, activity, representation, predictors,
            ))
    result = pd.DataFrame(rows)
    expected = len(participants) * len(activities)
    if len(result) != expected or result.duplicated(
        ["held_out_participant", "unknown_activity"]
    ).any():
        raise AssertionError("Novelty evaluation case coverage is incomplete or duplicated")
    return result


def summarize_novelty(
    results: pd.DataFrame,
    *,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Summarize novelty metrics and participant-bootstrap percentile intervals."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    metrics = (
        "auroc", "sensitivity_at_threshold", "test_fpr_at_threshold",
        "calibration_weighted_fpr", "calibration_mean_participant_fpr",
    )
    grouped = results.groupby(["representation", "unknown_activity"], dropna=False)
    summaries = grouped[list(metrics)].agg(["mean", "std", "median"]).reset_index()
    summaries.columns = [
        "_".join(str(part) for part in column if part != "").rstrip("_")
        if isinstance(column, tuple) else str(column)
        for column in summaries.columns
    ]
    counts = grouped.size().rename("n_cases").reset_index()
    summaries = summaries.merge(counts, on=["representation", "unknown_activity"], how="left")

    rng = np.random.default_rng(random_state)
    intervals: list[dict[str, Any]] = []
    for (representation, activity), group in grouped:
        interval_row: dict[str, Any] = {
            "representation": representation,
            "unknown_activity": activity,
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_seed": random_state,
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            interval_row[f"{metric}_n"] = len(values)
            if len(values) == 0:
                low = high = float("nan")
            else:
                sample_indices = rng.integers(
                    0, len(values), size=(n_bootstrap, len(values)),
                )
                bootstrap_means = values[sample_indices].mean(axis=1)
                low, high = np.percentile(bootstrap_means, [2.5, 97.5])
            interval_row[f"{metric}_ci95_low"] = float(low)
            interval_row[f"{metric}_ci95_high"] = float(high)
        intervals.append(interval_row)
    return summaries.merge(
        pd.DataFrame(intervals),
        on=["representation", "unknown_activity"],
        how="left",
    )


def summarize_isolation_forest(
    results: pd.DataFrame,
    *,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Backward-compatible alias for the general novelty summary."""
    return summarize_novelty(
        results,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )


def summarize_all_activities(
    results: pd.DataFrame,
    *,
    n_bootstrap: int = 2_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Summarize settings after averaging each participant across activities."""
    metrics = (
        "auroc", "sensitivity_at_threshold", "test_fpr_at_threshold",
        "calibration_weighted_fpr", "calibration_mean_participant_fpr",
    )
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(random_state)
    for (detector, representation), setting_rows in results.groupby(
        ["detector", "representation"], dropna=False
    ):
        participant_means = (
            setting_rows.groupby("held_out_participant")[list(metrics)].mean()
        )
        row: dict[str, Any] = {
            "detector": detector,
            "representation": representation,
            "unknown_activity": "all_activities",
            "n_cases": len(participant_means),
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_seed": random_state,
        }
        if "pca_k" in setting_rows:
            row["pca_k"] = setting_rows["pca_k"].dropna().iloc[0]
        for metric in metrics:
            values = participant_means[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_median"] = float(np.median(values)) if len(values) else float("nan")
            row[f"{metric}_n"] = len(values)
            if len(values):
                sample_indices = rng.integers(
                    0, len(values), size=(n_bootstrap, len(values)),
                )
                bootstrap_means = values[sample_indices].mean(axis=1)
                low, high = np.percentile(bootstrap_means, [2.5, 97.5])
            else:
                low = high = float("nan")
            row[f"{metric}_ci95_low"] = float(low)
            row[f"{metric}_ci95_high"] = float(high)
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiments(
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    representations: tuple[Representation, ...] = ("full", "pca"),
) -> dict[str, Path]:
    """Load features, run requested representations, and save protocol tables."""
    features_path = Path(features_path)
    if not features_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}")
    data = pd.read_csv(features_path)
    predictors = get_predictor_columns(data)
    dataset_content_fingerprint = fingerprint_dataframe(data).sha256
    digest = hashlib.sha256()
    with features_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    dataset_sha256 = digest.hexdigest()
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, Path] = {}
    all_results = []
    for representation in representations:
        table = run_isolation_forest(data, representation)
        table["dataset"] = str(features_path)
        table["dataset_sha256"] = dataset_sha256
        table["dataset_content_fingerprint"] = dataset_content_fingerprint
        table["dataset_rows"] = len(data)
        table["n_predictors"] = len(predictors)
        table["predictor_columns"] = json.dumps(predictors)
        path = results_dir / f"novelty_if_{representation}.csv"
        table.to_csv(path, index=False)
        output_paths[representation] = path
        all_results.append(table)
    if set(representations) == {"full", "pca"}:
        summary_path = results_dir / "novelty_summary_if.csv"
        summary = summarize_isolation_forest(pd.concat(all_results, ignore_index=True))
        summary["dataset"] = str(features_path)
        summary["dataset_sha256"] = dataset_sha256
        summary["dataset_content_fingerprint"] = dataset_content_fingerprint
        summary["dataset_rows"] = len(data)
        summary["n_predictors"] = len(predictors)
        summary.to_csv(summary_path, index=False)
        output_paths["summary"] = summary_path
    return output_paths


def run_pca_reconstruction_error(
    data: pd.DataFrame,
    k_values: tuple[float, ...] = (5, 10, 20, 0.95),
) -> pd.DataFrame:
    """Run PCA reconstruction-error protocol cases for each k setting."""
    predictors = get_predictor_columns(data)
    rows: list[dict[str, Any]] = []
    for k in k_values:
        detector = pca_reconstruction_error_detector(k)
        representation = "pca_kvar95" if k == 0.95 else f"pca_k{k:g}"
        for train_indices, test_indices in outer_lopo_splits(data):
            assert_outer_split(data, train_indices, test_indices)
            held_out = data.iloc[test_indices].participant_id.iloc[0]
            for activity in ACTIVITIES:
                rows.append(evaluate_novelty_case(
                    data,
                    held_out,
                    activity,
                    representation,  # type: ignore[arg-type]
                    predictors,
                    detector,
                ))
    result = pd.DataFrame(rows)
    if len(result) != len(k_values) * 15 * len(ACTIVITIES):
        raise AssertionError("PCA reconstruction-error case coverage is incomplete")
    if result.duplicated(["pca_k", "held_out_participant", "unknown_activity"]).any():
        raise AssertionError("PCA reconstruction-error cases are duplicated")
    return result


def _dataset_metadata(data: pd.DataFrame, features_path: Path) -> dict[str, Any]:
    fingerprint = fingerprint_dataframe(data).sha256
    digest = hashlib.sha256()
    with features_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    predictors = get_predictor_columns(data)
    return {
        "dataset": str(features_path),
        "dataset_sha256": digest.hexdigest(),
        "dataset_content_fingerprint": fingerprint,
        "dataset_rows": len(data),
        "n_predictors": len(predictors),
        "predictor_columns": json.dumps(predictors),
    }


def write_pca_error_summary(
    features_path: Path = DEFAULT_FEATURES_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Write the PCA reconstruction-error activity and all-activity summaries."""
    table_path = results_dir / "novelty_pca_error.csv"
    if not table_path.is_file():
        raise FileNotFoundError(f"PCA novelty table not found: {table_path}")
    results = pd.read_csv(table_path)
    activity_summary = summarize_novelty(results)
    activity_summary["pca_k"] = activity_summary["representation"].map({
        "pca_k5": 5,
        "pca_k10": 10,
        "pca_k20": 20,
        "pca_kvar95": 0.95,
    })
    activity_summary["detector"] = "pca_reconstruction_error"
    all_summary = summarize_all_activities(results)
    all_summary["pca_k"] = all_summary["representation"].map({
        "pca_k5": 5,
        "pca_k10": 10,
        "pca_k20": 20,
        "pca_kvar95": 0.95,
    })
    all_summary["detector"] = "pca_reconstruction_error"
    summary = pd.concat([activity_summary, all_summary], ignore_index=True)
    if not features_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {features_path}")
    data = pd.read_csv(features_path)
    metadata = _dataset_metadata(data, features_path)
    summary = summary.assign(**metadata)
    output = results_dir / "novelty_summary_pca.csv"
    summary.to_csv(output, index=False)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run novelty-detection experiments")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--representation", choices=("all", "full", "pca"), default="all")
    parser.add_argument(
        "--detector",
        choices=("isolation_forest", "pca_error"),
        default="isolation_forest",
    )
    parser.add_argument("--summarize", choices=("pca_error",))
    args = parser.parse_args(argv)
    if args.summarize == "pca_error":
        path = write_pca_error_summary(args.features, args.results_dir)
        print(f"pca_error summary: {path}")
        return 0
    if args.detector == "pca_error":
        if not args.features.is_file():
            raise FileNotFoundError(f"Feature dataset not found: {args.features}")
        data = pd.read_csv(args.features)
        table = run_pca_reconstruction_error(data)
        table = table.assign(**_dataset_metadata(data, args.features))
        args.results_dir.mkdir(parents=True, exist_ok=True)
        path = args.results_dir / "novelty_pca_error.csv"
        table.to_csv(path, index=False)
        print(f"pca_error: {path}")
        return 0
    representations: tuple[Representation, ...] = (
        ("full", "pca") if args.representation == "all" else (args.representation,)
    )  # type: ignore[assignment]
    paths = run_experiments(args.features, args.results_dir, representations)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
