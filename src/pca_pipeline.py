"""Leakage-safe PCA analysis and Logistic Regression evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classifiers import (
    LR_C_GRID,
    RF_PARAM_GRID,
    make_logistic_regression,
    make_random_forest,
)
from src.leakage_checks import (
    assert_every_participant_held_out,
    assert_outer_split,
    assert_participant_trials_stay_together,
    get_predictor_columns,
    validate_predictor_columns,
)
from src.model_selection import nested_lopo_evaluate
from src.splitting import outer_lopo_splits


PCA_COMPONENT_GRID = (5, 10, 20)
LOGISTIC_REGRESSION_C_GRID = LR_C_GRID  # shared with models.py
DEFAULT_FEATURES_PATH = Path("data") / "features" / "features_v2.csv"
DEFAULT_VARIANCE_FIGURE = Path("results") / "figures" / "fig_pca_variance.png"
DEFAULT_RESULTS_DIR = Path("results") / "tables"


def _validate_component_count(n_components: int | float | None) -> None:
    if n_components is None:
        return
    if isinstance(n_components, (bool, np.bool_)):
        raise ValueError("n_components must be a positive integer or None")
    if isinstance(n_components, (int, np.integer)):
        if n_components < 1:
            raise ValueError("n_components must be a positive integer or None")
        return
    if isinstance(n_components, (float, np.floating)):
        if not 0 < n_components < 1:
            raise ValueError("n_components must be a positive integer or None")
        return
    raise ValueError("n_components must be a positive integer or None")


def pca_predictor_columns(
    data: pd.DataFrame,
    target_column: str = "activity_label",
    predictor_columns: Sequence[str] | None = None,
) -> list[str]:
    """Return numeric predictors after excluding targets and record metadata."""
    if predictor_columns is None:
        return get_predictor_columns(data, target_column)
    return validate_predictor_columns(data, predictor_columns, target_column)


def build_pca_transformer(n_components: int | float | None) -> Pipeline:
    """Build training-fitted median imputation, scaling, and PCA steps."""
    _validate_component_count(n_components)
    pca = (
        PCA(n_components=n_components, svd_solver="full")
        if isinstance(n_components, (float, np.floating))
        else PCA(n_components=n_components)
    )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", pca),
    ])


def build_pca_pipeline(
    n_components: int | float,
    classifier: str = "lr",
) -> Pipeline:
    """Build imputer -> scaler -> PCA -> the identical full-feature LR."""
    _validate_component_count(n_components)
    pipeline = build_pca_transformer(n_components)
    if classifier == "lr":
        pipeline.steps.append(("classifier", make_logistic_regression()))
    elif classifier == "rf":
        pipeline.steps.append(("classifier", make_random_forest()))
    else:
        raise ValueError("classifier must be 'lr' or 'rf'")
    return pipeline


def _validate_pca_dimension(
    n_components: int,
    n_features: int,
) -> None:
    if n_components > n_features:
        raise ValueError(
            f"n_components={n_components} exceeds the {n_features} predictor features"
        )


def evaluate_pca_lopo(
    data: pd.DataFrame,
    n_components: int | float,
    *,
    classifier: str = "lr",
    n_jobs: int = 1,
    target_column: str = "activity_label",
    predictor_columns: Sequence[str] | None = None,
    inner_splits: int = 5,
    scoring: str = "f1_macro",
) -> pd.DataFrame:
    """Evaluate one fixed PCA dimension with the existing nested LOPO harness."""
    _validate_component_count(n_components)
    predictors = pca_predictor_columns(
        data,
        target_column=target_column,
        predictor_columns=predictor_columns,
    )
    if isinstance(n_components, (int, np.integer)):
        _validate_pca_dimension(n_components, len(predictors))
    estimator = build_pca_pipeline(n_components, classifier=classifier)

    started = perf_counter()
    if classifier == "lr":
        model_name = f"logistic_regression_pca_{n_components}"
        parameter_grid: Mapping[str, Sequence[Any]] | list[dict[str, Sequence[Any]]] = {
            "model__classifier__C": LOGISTIC_REGRESSION_C_GRID,
        }
    elif classifier == "rf":
        tag = (
            f"k{n_components}"
            if isinstance(n_components, (int, np.integer))
            else "v95"
        )
        model_name = f"random_forest_pca_{tag}"
        parameter_grid = [
            {f"model__classifier__{key}": values for key, values in grid.items()}
            for grid in RF_PARAM_GRID
        ]
    else:
        raise ValueError("classifier must be 'lr' or 'rf'")
    results = nested_lopo_evaluate(
        data,
        {
            model_name: (estimator, parameter_grid),
        },
        target_column=target_column,
        predictor_columns=predictors,
        inner_splits=inner_splits,
        scoring=scoring,
        scale=False,
        impute=False,
        n_jobs=n_jobs,
        return_estimator=True,
    )
    if "estimator" in results:
        fitted_components = [
            int(fitted.named_steps["model"].named_steps["pca"].n_components_)
            for fitted in results["estimator"]
        ]
        results = results.drop(columns=["estimator"])
    else:
        fitted_components = [n_components] * len(results)
    results["pca_n_components_fitted"] = fitted_components
    results["pca_n_components"] = n_components
    results["evaluation_runtime_seconds"] = perf_counter() - started
    return results


def lopo_explained_variance(
    data: pd.DataFrame,
    *,
    target_column: str = "activity_label",
    predictor_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fit full PCA per outer-training fold and return fold-level variance data."""
    predictors = pca_predictor_columns(
        data,
        target_column=target_column,
        predictor_columns=predictor_columns,
    )
    splits = outer_lopo_splits(data)
    assert_every_participant_held_out(data, splits)
    rows: list[dict[str, Any]] = []

    for train_indices, test_indices in splits:
        assert_outer_split(data, train_indices, test_indices)
        assert_participant_trials_stay_together(
            data,
            train_indices,
            test_indices,
        )
        training = data.iloc[train_indices]
        held_out_participant = data.iloc[test_indices][
            "participant_id"
        ].iloc[0]
        transformer = build_pca_transformer(n_components=None)
        transformer.fit(training.loc[:, predictors])
        variance = transformer.named_steps["pca"].explained_variance_ratio_
        cumulative = np.cumsum(variance)
        components_to_95 = int(np.searchsorted(cumulative, 0.95) + 1)

        rows.extend({
            "held_out_participant": held_out_participant,
            "component": component_index + 1,
            "explained_variance_ratio": float(component_variance),
            "cumulative_explained_variance": float(cumulative[component_index]),
            "components_to_95_percent": components_to_95,
        } for component_index, component_variance in enumerate(variance))

    return pd.DataFrame(rows)


def save_explained_variance_figure(
    variance_data: pd.DataFrame,
    output_path: str | Path = DEFAULT_VARIANCE_FIGURE,
) -> Path:
    """Plot mean per-component and cumulative variance across LOPO training folds."""
    required = {
        "held_out_participant",
        "component",
        "explained_variance_ratio",
        "cumulative_explained_variance",
        "components_to_95_percent",
    }
    missing = required - set(variance_data.columns)
    if missing:
        raise ValueError(f"Variance data is missing columns: {sorted(missing)}")
    if variance_data.empty:
        raise ValueError("Variance data is empty")

    grouped = variance_data.groupby("component")
    components = grouped.size().index.to_numpy()
    individual = grouped["explained_variance_ratio"]
    cumulative = grouped["cumulative_explained_variance"]
    individual_mean = individual.mean().to_numpy()
    individual_low = individual.quantile(0.1).to_numpy()
    individual_high = individual.quantile(0.9).to_numpy()
    cumulative_mean = cumulative.mean().to_numpy()
    cumulative_low = cumulative.quantile(0.1).to_numpy()
    cumulative_high = cumulative.quantile(0.9).to_numpy()
    components_to_95 = (
        variance_data[["held_out_participant", "components_to_95_percent"]]
        .drop_duplicates()["components_to_95_percent"]
    )
    median_components_to_95 = int(components_to_95.median())
    mean_curve_components_to_95 = int(
        np.searchsorted(cumulative_mean, 0.95) + 1
    )

    figure, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(components, individual_mean, color="tab:blue")
    axes[0].fill_between(
        components, individual_low, individual_high,
        color="tab:blue", alpha=0.2, label="10th-90th percentile across folds",
    )
    axes[0].set_ylabel("Individual explained variance ratio")
    axes[0].set_title("PCA explained variance, fitted on outer-training participants")
    axes[0].legend()

    axes[1].plot(
        components,
        cumulative_mean,
        color="tab:orange",
        label="Mean cumulative explained variance",
    )
    axes[1].fill_between(
        components, cumulative_low, cumulative_high,
        color="tab:orange", alpha=0.2,
        label="10th-90th percentile across folds",
    )
    axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1)
    axes[1].axvline(
        mean_curve_components_to_95,
        color="tab:red",
        linestyle=":",
        label=f"Mean curve reaches 95% at {mean_curve_components_to_95}",
    )
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Cumulative explained variance ratio")
    axes[1].set_xlim(left=1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    figure.suptitle(
        f"Median components to 95% per training fold: {median_components_to_95}"
    )
    figure.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _build_prediction_table(
    data: pd.DataFrame,
    results: pd.DataFrame,
    n_components: int | float,
    *,
    target_column: str = "activity_label",
    classifier: str = "lr",
) -> pd.DataFrame:
    """Join outer-test predictions to their original feature-row metadata."""
    required_columns = {
        "participant_id",
        "window_id",
        "trial_id",
        target_column,
    }
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Feature data is missing prediction metadata: {sorted(missing_columns)}"
        )
    if data["window_id"].isna().any() or not data["window_id"].is_unique:
        raise ValueError("Feature data must have unique, non-missing window_id values")
    if results.empty:
        raise ValueError("PCA evaluation results are empty")

    folds: list[pd.DataFrame] = []
    for result in results.to_dict("records"):
        indices = np.asarray(result["outer_test_indices"], dtype=int)
        y_true = np.asarray(result["y_true"])
        y_pred = np.asarray(result["predictions"])
        if indices.ndim != 1 or len(indices) != len(y_true) or len(indices) != len(y_pred):
            raise ValueError(
                "Outer-test indices, true labels, and predictions must have equal lengths"
            )
        outer_test = data.iloc[indices]
        held_out_participant = result["held_out_participant"]
        if not outer_test["participant_id"].eq(held_out_participant).all():
            raise ValueError(
                "Outer-test indices do not match the held-out participant"
            )
        if not np.array_equal(outer_test[target_column].to_numpy(), y_true):
            raise ValueError(
                "Saved true labels do not match the original outer-test rows"
            )
        if pd.isna(y_true).any() or pd.isna(y_pred).any():
            raise ValueError("Outer-test true labels and predictions must not be missing")
        if result["pca_n_components"] != n_components:
            raise ValueError("Evaluation result has an unexpected PCA dimension")

        fold = {
            "held_out_participant": np.repeat(held_out_participant, len(indices)),
            "participant_id": outer_test["participant_id"].to_numpy(),
            "window_id": outer_test["window_id"].to_numpy(),
            "trial_id": outer_test["trial_id"].to_numpy(),
            "activity_label_true": y_true,
            "activity_label_pred": y_pred,
            "pca_n_components": np.repeat(n_components, len(indices)),
        }
        if classifier == "lr":
            best_c = result["best_params"].get("model__classifier__C")
            if best_c not in LOGISTIC_REGRESSION_C_GRID:
                raise ValueError(f"Unexpected selected Logistic Regression C: {best_c!r}")
            fold["best_C"] = np.repeat(best_c, len(indices))
        else:
            best_params = result["best_params"]
            matched = any(
                all(best_params.get(f"model__classifier__{key}") == values[0] for key, values in grid.items())
                for grid in RF_PARAM_GRID
            )
            if not matched:
                raise ValueError("Unexpected selected Random Forest configuration")
            fold["best_params"] = np.repeat(
                json.dumps(best_params, sort_keys=True), len(indices)
            )
        if classifier == "rf" or isinstance(n_components, (float, np.floating)):
            fold["pca_n_components_fitted"] = np.repeat(
                result["pca_n_components_fitted"], len(indices)
            )
        folds.append(pd.DataFrame(fold))

    prediction_table = pd.concat(folds, ignore_index=True)
    if (
        len(prediction_table) != len(data)
        or prediction_table["window_id"].duplicated().any()
        or set(prediction_table["window_id"]) != set(data["window_id"])
    ):
        raise ValueError(
            "Outer-test prediction rows must cover every feature window exactly once"
        )
    return prediction_table


def run_pca_analysis(
    features_path: str | Path = DEFAULT_FEATURES_PATH,
    *,
    variance_figure: str | Path = DEFAULT_VARIANCE_FIGURE,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    component_grid: Sequence[int] = PCA_COMPONENT_GRID,
    inner_splits: int = 5,
) -> dict[str, Any]:
    """Generate the training-only variance plot and fixed-k nested LOPO tables."""
    features_path = Path(features_path)
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {features_path}. "
            "Provide authorized local access to features_v2.csv "
            "(the default features_v2.csv dataset)."
        )
    data = pd.read_csv(features_path)
    predictors = pca_predictor_columns(data)
    if not component_grid:
        raise ValueError("component_grid must contain at least one dimension")
    for n_components in component_grid:
        _validate_component_count(n_components)
        _validate_pca_dimension(n_components, len(predictors))

    variance_data = lopo_explained_variance(
        data,
        predictor_columns=predictors,
    )
    variance_path = save_explained_variance_figure(
        variance_data,
        variance_figure,
    )
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    variance_table_path = results_dir / "pca_explained_variance_lopo.csv"
    variance_data.to_csv(variance_table_path, index=False)

    result_paths = {}
    prediction_paths = {}
    for n_components in component_grid:
        results = evaluate_pca_lopo(
            data,
            n_components,
            predictor_columns=predictors,
            inner_splits=inner_splits,
        )
        prediction_table = _build_prediction_table(
            data,
            results,
            n_components,
        )
        prediction_path = results_dir / f"predictions_lr_pca_k{n_components}.csv"
        prediction_table.to_csv(prediction_path, index=False)
        prediction_paths[n_components] = prediction_path

        table = results.drop(
            columns=["outer_test_indices", "predictions", "y_true"]
        ).copy()
        table["best_params"] = table["best_params"].map(
            lambda parameters: json.dumps(parameters, sort_keys=True)
        )
        result_path = results_dir / f"clf_lr_pca_k{n_components}.csv"
        table.to_csv(result_path, index=False)
        result_paths[n_components] = result_path

    return {
        "variance_figure": variance_path,
        "variance_table": variance_table_path,
        "classifier_tables": result_paths,
        "prediction_tables": prediction_paths,
        "n_rows": len(data),
        "n_predictors": len(predictors),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run leakage-safe PCA variance and nested LOPO analyses."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES_PATH,
        help=(
            "Authorized local features_v2.csv path "
            "(default: data/features/features_v2.csv)"
        ),
    )
    parser.add_argument(
        "--variance-figure",
        type=Path,
        default=DEFAULT_VARIANCE_FIGURE,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
    )
    parser.add_argument(
        "--inner-splits",
        type=int,
        default=5,
    )
    args = parser.parse_args(argv)
    outputs = run_pca_analysis(
        args.features,
        variance_figure=args.variance_figure,
        results_dir=args.results_dir,
        inner_splits=args.inner_splits,
    )
    for name, value in outputs.items():
        print(f"{name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
