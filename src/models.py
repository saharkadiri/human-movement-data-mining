"""Classifier definitions and commands for Phase 3 nested-LOPO experiments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from src.classifiers import (
    LR_C_GRID,
    RANDOM_STATE,
    make_logistic_regression,
)

from src.evaluation import (
    DEFAULT_FEATURE_PATH,
    evaluate_classifier,
    load_feature_data,
    save_evaluation_results,
)


INNER_SPLITS = 5
INNER_SCORING = "f1_macro"
SEARCH_JOBS = 5


@dataclass(frozen=True)
class ModelSpec:
    """Estimator and small hyperparameter grid used for one model family."""

    estimator: BaseEstimator
    param_grid: dict[str, list[Any]] | list[dict[str, list[Any]]]
    scale: bool


def get_model_spec(model_name: str) -> ModelSpec:
    """Return a reproducible classifier configuration."""
    if model_name == "dummy":
        return ModelSpec(
            estimator=DummyClassifier(random_state=RANDOM_STATE),
            param_grid={"strategy": ["most_frequent"]},
            scale=False,
        )
    if model_name == "lr":
        return ModelSpec(
            estimator=make_logistic_regression(),
            param_grid={"C": LR_C_GRID},
            scale=True,
        )
    if model_name == "rf":
        return ModelSpec(
            estimator=RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            param_grid=[
                {
                    "n_estimators": [50],
                    "max_depth": [10],
                    "min_samples_leaf": [1],
                },
                {
                    "n_estimators": [100],
                    "max_depth": [10],
                    "min_samples_leaf": [5],
                },
                {
                    "n_estimators": [50],
                    "max_depth": [20],
                    "min_samples_leaf": [5],
                },
                {
                    "n_estimators": [100],
                    "max_depth": [20],
                    "min_samples_leaf": [1],
                },
            ],
            scale=False,
        )
    raise ValueError(f"Unknown model name: {model_name!r}")


def run_experiment(
    model_name: str,
    *,
    feature_path: str = str(DEFAULT_FEATURE_PATH),
    output_dir: str = "results/tables",
):
    """Run one complete nested-LOPO model and persist its result tables."""
    spec = get_model_spec(model_name)
    data = load_feature_data(feature_path)
    results = evaluate_classifier(
        data,
        spec.estimator,
        spec.param_grid,
        model_name=model_name,
        inner_splits=INNER_SPLITS,
        scoring=INNER_SCORING,
        scale=spec.scale,
        impute=True,
        search_jobs=SEARCH_JOBS,
    )
    outputs = save_evaluation_results(results, output_dir)
    return results, outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run nested LOPO classification on the default "
            "data/features/features_v2.csv."
        )
    )
    parser.add_argument(
        "--model",
        choices=("dummy", "lr", "rf", "all"),
        required=True,
        help="Classifier to evaluate; 'all' runs LR followed by RF.",
    )
    parser.add_argument(
        "--features",
        default=str(DEFAULT_FEATURE_PATH),
        help=(
            "Feature CSV path (default: data/features/features_v2.csv; "
            "pass data/features/features_v" "1.csv to reproduce the all-windows run)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/tables",
        help="Directory for predictions and evaluation tables.",
    )
    args = parser.parse_args()

    model_names = ("lr", "rf") if args.model == "all" else (args.model,)
    for model_name in model_names:
        results, outputs = run_experiment(
            model_name,
            feature_path=args.features,
            output_dir=args.output_dir,
        )
        print(f"{model_name}: {len(results.participant_metrics)} outer folds")
        print(results.pooled_metrics.to_string(index=False))
        for output_path in outputs.values():
            print(output_path)


if __name__ == "__main__":
    main()
