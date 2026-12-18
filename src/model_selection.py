"""Configurable nested LOPO model selection and outer-fold evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
)

from src.leakage_checks import (
    assert_every_participant_held_out,
    assert_inner_split,
    assert_outer_split,
    assert_participant_trials_stay_together,
    assert_trial_no_overlap,
    get_predictor_columns,
    validate_predictor_columns,
)
from src.splitting import inner_group_kfold_splits, outer_lopo_splits


def _selection_scorer(scoring: str | Any, target_classes: np.ndarray) -> Any:
    """Resolve the configured inner-selection metric, preserving global class order."""
    if callable(scoring):
        return scoring
    if str(scoring).lower().replace("-", "_") in {"macro_f1", "f1_macro"}:
        return make_scorer(
            f1_score,
            labels=target_classes,
            average="macro",
            pos_label=None,
            zero_division=0,
        )
    return scoring


def build_pipeline(
    estimator: BaseEstimator,
    *,
    scale: bool = True,
    impute: bool = True,
) -> Pipeline:
    """Build a leakage-safe pipeline with imputation fitted inside each training fold."""
    steps: list[tuple[str, Any]] = []
    if impute:
        steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def nested_lopo_evaluate(
    data: pd.DataFrame,
    model_configs: Mapping[str, tuple[BaseEstimator, Mapping[str, Sequence[Any]] | list[dict[str, Sequence[Any]]]]],
    *,
    target_column: str = "activity_label",
    predictor_columns: Sequence[str] | None = None,
    inner_splits: int = 5,
    scoring: str | Any = "f1_macro",
    scale: bool = True,
    impute: bool = True,
    n_jobs: int = 1,
    return_estimator: bool = False,
) -> pd.DataFrame:
    """Run nested LOPO: tune in inner GroupKFold splits, refit, and evaluate once per participant."""
    if not model_configs:
        raise ValueError("At least one model configuration is required")
    if target_column not in data.columns:
        raise ValueError(f"Missing target column: {target_column}")
    if data[target_column].isna().any():
        raise ValueError(f"Target column {target_column} contains missing values")
    if data[target_column].nunique() < 2:
        raise ValueError("Target column must contain at least two distinct classes")
    if predictor_columns is None:
        predictor_columns = get_predictor_columns(data, target_column)
    else:
        predictor_columns = validate_predictor_columns(
            data,
            predictor_columns,
            target_column,
        )
    target_classes = np.unique(data[target_column])

    outer_splits = outer_lopo_splits(data)
    assert_every_participant_held_out(data, outer_splits)
    results: list[dict[str, Any]] = []

    for train_indices, test_indices in outer_splits:
        assert_outer_split(data, train_indices, test_indices)
        assert_participant_trials_stay_together(
            data,
            train_indices,
            test_indices,
        )
        outer_training = data.iloc[train_indices].reset_index(drop=True)
        outer_test = data.iloc[test_indices].reset_index(drop=True)
        test_participants = set(outer_test["participant_id"].dropna().unique())

        inner_splits_indices = inner_group_kfold_splits(
            outer_training,
            n_splits=inner_splits,
        )
        for inner_train_indices, inner_validation_indices in inner_splits_indices:
            assert_inner_split(
                outer_training,
                inner_train_indices,
                inner_validation_indices,
                test_participants,
            )
            assert_participant_trials_stay_together(
                outer_training,
                inner_train_indices,
                inner_validation_indices,
            )
            assert_trial_no_overlap(
                outer_training.iloc[inner_train_indices],
                outer_training.iloc[inner_validation_indices],
            )

        X_outer_train = outer_training.loc[:, list(predictor_columns)]
        y_outer_train = outer_training[target_column]
        X_outer_test = outer_test.loc[:, list(predictor_columns)]
        y_outer_test = outer_test[target_column]

        fold_best: dict[str, Any] | None = None
        for model_name, (estimator, param_grid) in model_configs.items():
            pipeline = build_pipeline(estimator, scale=scale, impute=impute)
            if isinstance(param_grid, Mapping):
                prefixed_grid = {
                    (
                        key if str(key).startswith("model__") or "__" in str(key)
                        else f"model__{key}"
                    ): values
                    for key, values in param_grid.items()
                }
            else:
                prefixed_grid = [
                    {
                        (
                            key if str(key).startswith("model__") or "__" in str(key)
                            else f"model__{key}"
                        ): values
                        for key, values in grid.items()
                    }
                    for grid in param_grid
                ]
            search = GridSearchCV(
                pipeline,
                prefixed_grid,
                cv=inner_splits_indices,
                scoring=_selection_scorer(scoring, target_classes),
                refit=True,
                error_score="raise",
                n_jobs=n_jobs,
                pre_dispatch="n_jobs",
            )
            search.fit(
                X_outer_train,
                y_outer_train,
            )
            candidate = {
                "model_name": model_name,
                "best_score": float(search.best_score_),
                "best_params": search.best_params_,
                "estimator": search.best_estimator_,
            }
            if fold_best is None or candidate["best_score"] > fold_best["best_score"]:
                fold_best = candidate

        if fold_best is None:
            raise RuntimeError("No model configuration was successfully selected")

        predictions = fold_best["estimator"].predict(X_outer_test)
        fold_result = {
            "held_out_participant": next(iter(test_participants)),
            "model_name": fold_best["model_name"],
            "inner_mean_score": fold_best["best_score"],
            "outer_n_train": len(outer_training),
            "outer_n_test": len(outer_test),
            "best_params": fold_best["best_params"],
            "outer_test_indices": test_indices,
            "predictions": predictions,
            "y_true": y_outer_test.to_numpy(),
            "outer_accuracy": accuracy_score(y_outer_test, predictions),
            "outer_balanced_accuracy": balanced_accuracy_score(
                y_outer_test,
                predictions,
            ),
            "outer_macro_f1": f1_score(
                y_outer_test,
                predictions,
                labels=target_classes,
                average="macro",
                zero_division=0,
            ),
        }
        if return_estimator:
            fold_result["estimator"] = fold_best["estimator"]
        results.append(fold_result)

    return pd.DataFrame(results)
