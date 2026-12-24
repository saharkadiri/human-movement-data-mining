"""Leakage-safe nested participant-independent classification evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import GridSearchCV

from src.leakage_checks import (
    METADATA_COLUMNS,
    assert_every_participant_held_out,
    assert_inner_split,
    assert_outer_split,
    assert_participant_trials_stay_together,
    assert_trial_no_overlap,
    get_predictor_columns,
    validate_predictor_columns,
)
from src.model_selection import build_pipeline
from src.splitting import inner_group_kfold_splits, outer_lopo_splits


DEFAULT_FEATURE_PATH = Path("data") / "features" / "features_v2.csv"
def _selection_scorer(scoring: str | Any, target_classes: list[Any]) -> Any:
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


REQUIRED_RECORD_COLUMNS = (
    "window_id",
    "participant_id",
    "trial_id",
    "activity_label",
)


@dataclass(frozen=True)
class EvaluationResults:
    """Participant-level metrics, held-out predictions, and pooled metrics."""

    model_name: str
    participant_metrics: pd.DataFrame
    predictions: pd.DataFrame
    pooled_metrics: pd.DataFrame


def load_feature_data(path: str | Path = DEFAULT_FEATURE_PATH) -> pd.DataFrame:
    """Load the existing frozen feature CSV without regenerating or modifying it."""
    feature_path = Path(path).expanduser()
    if not feature_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {feature_path}")
    try:
        return pd.read_csv(feature_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Could not read feature dataset {feature_path}: {exc}"
        ) from exc


def _validate_classification_data(
    data: pd.DataFrame,
    target_column: str,
    predictor_columns: list[str] | tuple[str, ...] | None,
) -> tuple[list[str], list[Any]]:
    if data.empty:
        raise ValueError("Classification dataset is empty")
    if not data.columns.is_unique:
        raise ValueError("Classification dataset contains duplicate column names")
    missing = [column for column in REQUIRED_RECORD_COLUMNS if column not in data]
    if missing:
        raise ValueError(f"Classification dataset is missing required columns: {missing}")
    if target_column != "activity_label":
        if target_column not in data:
            raise ValueError(f"Missing target column: {target_column}")
        raise ValueError(
            "The feature dataset target must be 'activity_label'; "
            f"received {target_column!r}"
        )
    for column in ("window_id", "participant_id", "trial_id", target_column):
        if data[column].isna().any():
            raise ValueError(f"Required column {column!r} contains missing values")
    if data["window_id"].duplicated().any():
        raise ValueError("window_id must uniquely identify each feature row")
    if data[target_column].nunique() < 2:
        raise ValueError("Target column must contain at least two activity classes")

    excluded = METADATA_COLUMNS | {target_column}
    unexpected_non_numeric = [
        column
        for column in data.columns
        if column not in excluded
        and not pd.api.types.is_numeric_dtype(data[column].dtype)
    ]
    if unexpected_non_numeric:
        raise ValueError(
            "Unrecognized non-numeric columns must be documented as metadata or "
            f"converted explicitly before evaluation: {unexpected_non_numeric}"
        )
    if predictor_columns is None:
        predictors = get_predictor_columns(data, target_column)
    else:
        predictors = validate_predictor_columns(
            data,
            predictor_columns,
            target_column,
        )
    values = data.loc[:, predictors].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("Predictor columns contain infinite values")
    if data.loc[:, predictors].isna().all(axis=0).any():
        empty_columns = data.loc[:, predictors].columns[
            data.loc[:, predictors].isna().all(axis=0)
        ].tolist()
        raise ValueError(
            f"Predictor columns contain no observed values: {empty_columns}"
        )

    classes = sorted(data[target_column].unique().tolist())
    return predictors, classes


def _calculate_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    classes: list[Any],
) -> dict[str, float]:
    """Calculate macro-F1 and all-class balanced accuracy consistently."""
    return {
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            recall_score(
                y_true,
                y_pred,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
    }


def evaluate_classifier(
    data: pd.DataFrame,
    estimator: BaseEstimator,
    param_grid: dict[str, list[Any]] | list[dict[str, list[Any]]],
    *,
    model_name: str,
    target_column: str = "activity_label",
    predictor_columns: list[str] | tuple[str, ...] | None = None,
    inner_splits: int = 5,
    scoring: str | Any = "f1_macro",
    scale: bool = False,
    impute: bool = True,
    search_jobs: int = 1,
) -> EvaluationResults:
    """Run nested LOPO and tune one classifier using only outer-training groups."""
    if not model_name.strip():
        raise ValueError("model_name must not be empty")
    if not param_grid:
        raise ValueError("param_grid must contain at least one parameter")
    predictors, classes = _validate_classification_data(
        data,
        target_column,
        predictor_columns,
    )

    outer_splits = outer_lopo_splits(data)
    assert_every_participant_held_out(data, outer_splits)
    participant_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    for train_indices, test_indices in outer_splits:
        assert_outer_split(data, train_indices, test_indices)
        assert_participant_trials_stay_together(
            data,
            train_indices,
            test_indices,
        )
        outer_training = data.iloc[train_indices].reset_index(drop=True)
        outer_test = data.iloc[test_indices].reset_index(drop=True)
        held_out_participants = set(outer_test["participant_id"].unique())
        if len(held_out_participants) != 1:
            raise AssertionError("Each outer test fold must contain one participant")
        held_out_participant = next(iter(held_out_participants))

        inner_cv = inner_group_kfold_splits(
            outer_training,
            n_splits=inner_splits,
        )
        inner_validation_participants: set[Any] = set()
        for inner_train_indices, inner_validation_indices in inner_cv:
            assert_inner_split(
                outer_training,
                inner_train_indices,
                inner_validation_indices,
                held_out_participants,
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
            inner_validation_participants.update(
                outer_training.iloc[inner_validation_indices]["participant_id"].unique()
            )
        if held_out_participant in inner_validation_participants:
            raise AssertionError(
                "Outer test participant appeared in inner validation"
            )

        pipeline = build_pipeline(estimator, scale=scale, impute=impute)
        grids = param_grid if isinstance(param_grid, list) else [param_grid]
        search_grid = [
            {
                key if key.startswith("model__") else f"model__{key}": values
                for key, values in grid.items()
            }
            for grid in grids
        ]
        search = GridSearchCV(
            pipeline,
            search_grid,
            cv=inner_cv,
            scoring=_selection_scorer(scoring, classes),
            refit=True,
            error_score="raise",
            n_jobs=search_jobs,
            pre_dispatch="n_jobs",
        )
        start = perf_counter()
        search.fit(
            outer_training.loc[:, predictors],
            outer_training[target_column],
        )
        predictions = search.best_estimator_.predict(
            outer_test.loc[:, predictors]
        )
        runtime_seconds = perf_counter() - start

        prediction_frame = outer_test.loc[
            :, ["window_id", "participant_id", "trial_id", target_column]
        ].copy()
        prediction_frame = prediction_frame.rename(
            columns={target_column: "activity_label_true"}
        )
        prediction_frame["activity_label_pred"] = predictions
        prediction_frame["held_out_participant"] = held_out_participant
        prediction_frames.append(prediction_frame)

        fold_metrics = _calculate_metrics(
            outer_test[target_column],
            predictions,
            classes,
        )
        selected_parameters = {
            key.replace("model__", "", 1).replace("estimator__", "", 1): value
            for key, value in search.best_params_.items()
        }
        participant_rows.append({
            "model_name": model_name,
            "held_out_participant": held_out_participant,
            "n_training_participants": outer_training["participant_id"].nunique(),
            "n_test_windows": len(outer_test),
            "inner_splits": inner_splits,
            "inner_selection_scoring": scoring,
            "inner_best_score": float(search.best_score_),
            **selected_parameters,
            "best_params": json.dumps(search.best_params_, sort_keys=True),
            "runtime_seconds": float(runtime_seconds),
            "macro_f1": fold_metrics["macro_f1"],
            "balanced_accuracy": fold_metrics["balanced_accuracy"],
            "training_participants": json.dumps(
                sorted(outer_training["participant_id"].unique().tolist())
            ),
            "inner_validation_participants": json.dumps(
                sorted(inner_validation_participants)
            ),
        })

    participant_metrics = pd.DataFrame(participant_rows)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True)
    expected_participants = set(data["participant_id"].unique())
    held_out = participant_metrics["held_out_participant"]
    if set(held_out) != expected_participants or not held_out.is_unique:
        raise AssertionError(
            "Outer results must hold out each participant exactly once"
        )
    if len(predictions_frame) != len(data):
        raise AssertionError(
            "Outer predictions do not contain every source window exactly once"
        )
    if predictions_frame["window_id"].duplicated().any():
        raise AssertionError("Outer predictions contain duplicate window IDs")
    if set(predictions_frame["window_id"]) != set(data["window_id"]):
        raise AssertionError("Outer predictions do not match source window IDs")

    pooled = _calculate_metrics(
        predictions_frame["activity_label_true"],
        predictions_frame["activity_label_pred"].to_numpy(),
        classes,
    )
    pooled_metrics = pd.DataFrame([{
        "model_name": model_name,
        "n_windows": len(predictions_frame),
        "n_participants": len(expected_participants),
        "class_order": json.dumps(classes),
        **pooled,
    }])
    return EvaluationResults(
        model_name=model_name,
        participant_metrics=participant_metrics,
        predictions=predictions_frame,
        pooled_metrics=pooled_metrics,
    )


def save_evaluation_results(
    results: EvaluationResults,
    output_dir: str | Path = Path("results") / "classification",
) -> dict[str, Path]:
    """Write reproducible fold metrics, pooled metrics, and row-level predictions."""
    directory = Path(output_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"clf_{results.model_name}_full"
    outputs = {
        "participant_metrics": directory / f"{prefix}_participant_metrics.csv",
        "pooled_metrics": directory / f"{prefix}_pooled_metrics.csv",
        "predictions": directory / f"{prefix}_predictions.csv",
    }
    results.participant_metrics.to_csv(
        outputs["participant_metrics"],
        index=False,
    )
    results.pooled_metrics.to_csv(outputs["pooled_metrics"], index=False)
    results.predictions.to_csv(outputs["predictions"], index=False)
    return outputs


def regenerate_classification_outputs(
    feature_path: str | Path = DEFAULT_FEATURE_PATH,
    *,
    tables_dir: str | Path = Path("results") / "classification",
    figures_dir: str | Path = Path("results") / "classification",
    model_names: tuple[str, ...] = ("lr", "rf"),
) -> dict[str, pd.DataFrame]:
    """Rebuild participant/pooled metrics and confusion figures from saved predictions."""
    data = load_feature_data(feature_path)
    _, classes = _validate_classification_data(data, "activity_label", None)
    participants = set(data["participant_id"].unique())
    expected_window_ids = set(data["window_id"])
    tables_path = Path(tables_dir).expanduser()
    figures_path = Path(figures_dir).expanduser()
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, pd.DataFrame] = {}
    pooled_rows: list[dict[str, Any]] = []
    for model_name in model_names:
        prefix = f"clf_{model_name}_full"
        prediction_path = tables_path / f"{prefix}_predictions.csv"
        if not prediction_path.is_file():
            raise FileNotFoundError(
                f"Saved prediction file not found: {prediction_path}"
            )
        predictions = pd.read_csv(prediction_path)
        required = {
            "window_id",
            "participant_id",
            "trial_id",
            "activity_label_true",
            "activity_label_pred",
            "held_out_participant",
        }
        missing = sorted(required - set(predictions.columns))
        if missing:
            raise ValueError(
                f"Prediction file {prediction_path} is missing columns: {missing}"
            )
        if predictions["window_id"].duplicated().any():
            raise ValueError(f"Duplicate window IDs in {prediction_path}")
        if len(predictions) != len(data) or set(predictions["window_id"]) != expected_window_ids:
            raise ValueError(
                f"{prediction_path} does not contain every feature window exactly once"
            )
        source_rows = data.set_index("window_id").loc[predictions["window_id"]]
        for source_column, prediction_column in (
            ("participant_id", "participant_id"),
            ("trial_id", "trial_id"),
            ("activity_label", "activity_label_true"),
        ):
            expected_values = source_rows[source_column].reset_index(drop=True)
            actual_values = predictions[prediction_column].reset_index(drop=True)
            if not np.array_equal(
                expected_values.to_numpy(),
                actual_values.to_numpy(),
            ):
                raise ValueError(
                    f"{prediction_path} has mismatched {prediction_column} values "
                    "for its window IDs"
                )
        if set(predictions["participant_id"]) != participants:
            raise ValueError(
                f"{prediction_path} participant IDs do not match the feature dataset"
            )
        if not predictions["participant_id"].equals(
            predictions["held_out_participant"]
        ):
            raise ValueError(
                f"{prediction_path} assigns predictions to the wrong held-out participant"
            )
        fold_counts = predictions.groupby("held_out_participant")["window_id"].count()
        if set(fold_counts.index) != participants or not fold_counts.index.is_unique:
            raise ValueError(
                f"{prediction_path} must contain one outer fold per participant"
            )
        if set(predictions["activity_label_true"]) - set(classes):
            raise ValueError(f"Unexpected true activity labels in {prediction_path}")
        if set(predictions["activity_label_pred"]) - set(classes):
            raise ValueError(f"Unexpected predicted activity labels in {prediction_path}")

        participant_rows = []
        for participant, fold in predictions.groupby(
            "held_out_participant",
            sort=True,
        ):
            metrics = _calculate_metrics(
                fold["activity_label_true"],
                fold["activity_label_pred"].to_numpy(),
                classes,
            )
            participant_rows.append({
                "model_name": model_name,
                "held_out_participant": participant,
                "n_test_windows": len(fold),
                **metrics,
            })
        participant_table = pd.DataFrame(participant_rows)
        participant_table.to_csv(
            tables_path / f"{prefix}_participant_summary.csv",
            index=False,
        )
        pooled = _calculate_metrics(
            predictions["activity_label_true"],
            predictions["activity_label_pred"].to_numpy(),
            classes,
        )
        pooled_row = {
            "model_name": model_name,
            "n_windows": len(predictions),
            "n_participants": len(participants),
            "class_order": json.dumps(classes),
            **pooled,
        }
        pd.DataFrame([pooled_row]).to_csv(
            tables_path / f"{prefix}_pooled_summary.csv",
            index=False,
        )
        pooled_rows.append(pooled_row)

        matrix = confusion_matrix(
            predictions["activity_label_true"],
            predictions["activity_label_pred"],
            labels=classes,
        )
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(10, 8))
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=classes,
        )
        display.plot(
            ax=axis,
            cmap="Blues",
            xticks_rotation=45,
            colorbar=False,
        )
        axis.set_title(
            f"{model_name.upper()} - pooled outer-LOPO confusion matrix\n"
            f"Class order: {', '.join(map(str, classes))}"
        )
        figure.tight_layout()
        figure.savefig(
            figures_path / f"fig_clf_confusion_{model_name}_full.png",
            dpi=160,
        )
        plt.close(figure)
        summaries[model_name] = participant_table

    comparison = pd.DataFrame(pooled_rows)
    comparison.to_csv(tables_path / "clf_full_pooled_comparison.csv", index=False)
    summaries["pooled_comparison"] = comparison
    return summaries
