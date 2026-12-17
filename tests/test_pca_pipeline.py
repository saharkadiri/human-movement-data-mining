import json

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.leakage_checks import METADATA_COLUMNS
import src.pca_pipeline as pca_pipeline_module
from src.pca_pipeline import (
    build_pca_pipeline,
    LOGISTIC_REGRESSION_C_GRID,
    evaluate_pca_lopo,
    lopo_explained_variance,
    pca_predictor_columns,
    run_pca_analysis,
)
from src.models import get_model_spec
from src.splitting import outer_lopo_splits


def _synthetic_data(n_participants=6):
    rows = []
    for participant_index in range(n_participants):
        for window_index in range(12):
            rows.append({
                "window_id": f"P{participant_index}_W{window_index}",
                "participant_id": f"P{participant_index}",
                "trial_id": f"T{participant_index}_{window_index // 4}",
                "activity_label": "walk" if window_index % 2 else "jump",
                "start_sample": window_index * 200,
                "end_sample": window_index * 200 + 400,
                "feature_a": float(participant_index + window_index),
                "feature_b": float((participant_index + 1) * (window_index + 1)),
                "feature_c": float((participant_index - window_index) ** 2),
            })
    data = pd.DataFrame(rows)
    data.loc[0, "feature_a"] = np.nan
    return data


def test_pca_pipeline_has_expected_order_and_training_fitted_preprocessing():
    pipeline = build_pca_pipeline(n_components=2)

    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == [
        "imputer", "scaler", "pca", "classifier"
    ]
    assert isinstance(pipeline.named_steps["imputer"], SimpleImputer)
    assert pipeline.named_steps["imputer"].strategy == "median"
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    assert isinstance(pipeline.named_steps["pca"], PCA)
    assert pipeline.named_steps["pca"].n_components == 2
    assert isinstance(pipeline.named_steps["classifier"], LogisticRegression)

    training = pd.DataFrame({
        "feature_a": [0.0, np.nan, 2.0, 4.0, 6.0, 8.0],
        "feature_b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "feature_c": [2.0, 0.0, 1.0, 3.0, 5.0, 4.0],
    })
    labels = ["walk", "jump", "walk", "jump", "walk", "jump"]
    pipeline.fit(training, labels)
    imputer_statistics = pipeline.named_steps["imputer"].statistics_.copy()
    scaler_mean = pipeline.named_steps["scaler"].mean_.copy()
    pca_components = pipeline.named_steps["pca"].components_.copy()

    test_data = pd.DataFrame({
        "feature_a": [10000.0, 20000.0],
        "feature_b": [-10000.0, -20000.0],
        "feature_c": [50000.0, 60000.0],
    })
    transformed = pipeline[:-1].transform(test_data)

    assert transformed.shape == (2, 2)
    np.testing.assert_array_equal(
        pipeline.named_steps["imputer"].statistics_, imputer_statistics
    )
    np.testing.assert_array_equal(
        pipeline.named_steps["scaler"].mean_, scaler_mean
    )
    np.testing.assert_array_equal(
        pipeline.named_steps["pca"].components_, pca_components
    )


def test_pca_predictor_selection_excludes_metadata_and_labels():
    data = _synthetic_data()

    predictors = pca_predictor_columns(data)

    assert predictors == ["feature_a", "feature_b", "feature_c"]
    assert set(predictors).isdisjoint(METADATA_COLUMNS)
    assert "activity_label" not in predictors


def test_pca_and_full_feature_runs_use_identical_logistic_regression():
    full = get_model_spec("lr")
    pca = build_pca_pipeline(2).named_steps["classifier"]

    assert type(pca) is type(full.estimator)
    assert pca.get_params() == full.estimator.get_params()
    assert full.param_grid == {"C": LOGISTIC_REGRESSION_C_GRID}


@pytest.mark.parametrize("n_components", [0, -1, 1.5, True])
def test_pca_pipeline_rejects_invalid_component_count(n_components):
    with pytest.raises(ValueError, match="positive integer"):
        build_pca_pipeline(n_components)


def test_pca_lopo_rejects_dimension_larger_than_predictor_count():
    with pytest.raises(ValueError, match="exceeds the 3 predictor features"):
        evaluate_pca_lopo(_synthetic_data(), n_components=4, inner_splits=2)


def test_pca_lopo_passes_logistic_regularization_grid_to_nested_evaluator(
    monkeypatch,
):
    captured = {}

    def fake_nested_lopo_evaluate(data, model_configs, **kwargs):
        captured["model_configs"] = model_configs
        captured["kwargs"] = kwargs
        return pd.DataFrame({
            "held_out_participant": ["P0"],
            "best_params": [{"model__classifier__C": 1.0}],
        })

    monkeypatch.setattr(
        pca_pipeline_module,
        "nested_lopo_evaluate",
        fake_nested_lopo_evaluate,
    )
    results = evaluate_pca_lopo(
        _synthetic_data(),
        n_components=2,
        inner_splits=2,
    )

    model_name, (estimator, parameter_grid) = next(
        iter(captured["model_configs"].items())
    )
    assert model_name == "logistic_regression_pca_2"
    assert parameter_grid == {
        "model__classifier__C": [0.1, 1.0, 10.0]
    }
    assert [name for name, _ in estimator.steps] == [
        "imputer", "scaler", "pca", "classifier"
    ]
    assert captured["kwargs"]["scale"] is False
    assert captured["kwargs"]["impute"] is False
    assert results.loc[0, "best_params"] == {"model__classifier__C": 1.0}


def test_pca_lopo_uses_participant_splits_and_evaluates_every_fold():
    data = _synthetic_data()

    results = evaluate_pca_lopo(data, n_components=2, inner_splits=2)

    assert len(results) == data["participant_id"].nunique()
    assert set(results["held_out_participant"]) == set(data["participant_id"])
    assert results["held_out_participant"].is_unique
    assert (results["outer_n_train"] + results["outer_n_test"] == len(data)).all()
    assert (results["pca_n_components"] == 2).all()
    assert results["evaluation_runtime_seconds"].gt(0).all()
    assert results["best_params"].map(
        lambda params: params.get("model__classifier__C") in [0.1, 1.0, 10.0]
    ).all()


def test_explained_variance_is_computed_for_each_lopo_training_partition():
    data = _synthetic_data()

    variance = lopo_explained_variance(data)

    assert set(variance["held_out_participant"]) == set(data["participant_id"])
    assert variance.groupby("held_out_participant")["component"].min().eq(1).all()
    assert variance.groupby("held_out_participant")["component"].max().eq(3).all()
    assert variance.groupby("held_out_participant")[
        "cumulative_explained_variance"
    ].last().between(0.999999, 1.000001).all()
    assert variance.groupby("held_out_participant")[
        "components_to_95_percent"
    ].nunique().eq(1).all()


def test_pca_analysis_exports_predictions_and_reproduces_outer_metrics(
    tmp_path,
    monkeypatch,
):
    data = _synthetic_data(n_participants=15)
    values = np.arange(len(data), dtype=float)
    for feature_index in range(22):
        data[f"extra_feature_{feature_index}"] = np.sin(
            values * (feature_index + 1) / 17
        )
    features_path = tmp_path / "features.csv"
    data.to_csv(features_path, index=False)

    selected_c = {5: 0.1, 10: 1.0, 20: 10.0}

    def fake_evaluate_pca_lopo(data, n_components, **kwargs):
        rows = []
        for train_indices, test_indices in outer_lopo_splits(data):
            outer_test = data.iloc[test_indices]
            y_true = outer_test["activity_label"].to_numpy()
            y_pred = y_true.copy()
            y_pred[0] = "jump" if y_pred[0] == "walk" else "walk"
            rows.append({
                "held_out_participant": outer_test["participant_id"].iloc[0],
                "model_name": f"logistic_regression_pca_{n_components}",
                "inner_mean_score": 0.75,
                "outer_n_train": len(train_indices),
                "outer_n_test": len(test_indices),
                "best_params": {
                    "model__classifier__C": selected_c[n_components]
                },
                "predictions": y_pred,
                "y_true": y_true,
                "outer_accuracy": accuracy_score(y_true, y_pred),
                "outer_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "outer_macro_f1": f1_score(
                    y_true,
                    y_pred,
                    labels=np.unique(data["activity_label"]),
                    average="macro",
                    zero_division=0,
                ),
                "pca_n_components": n_components,
                "evaluation_runtime_seconds": 1.0,
                "outer_test_indices": test_indices,
            })
        return pd.DataFrame(rows)

    monkeypatch.setattr(
        pca_pipeline_module,
        "evaluate_pca_lopo",
        fake_evaluate_pca_lopo,
    )
    monkeypatch.setattr(
        pca_pipeline_module,
        "save_explained_variance_figure",
        lambda variance_data, output_path: output_path,
    )
    results_dir = tmp_path / "results"
    run_pca_analysis(
        features_path,
        variance_figure=tmp_path / "variance.png",
        results_dir=results_dir,
    )

    expected_prediction_columns = [
        "held_out_participant",
        "participant_id",
        "window_id",
        "trial_id",
        "activity_label_true",
        "activity_label_pred",
        "pca_n_components",
        "best_C",
    ]
    expected_summary_columns = [
        "held_out_participant",
        "model_name",
        "inner_mean_score",
        "outer_n_train",
        "outer_n_test",
        "best_params",
        "outer_accuracy",
        "outer_balanced_accuracy",
        "outer_macro_f1",
        "pca_n_components",
        "evaluation_runtime_seconds",
    ]
    expected_counts = data.groupby("participant_id").size().sort_index()

    for n_components in (5, 10, 20):
        predictions = pd.read_csv(
            results_dir / f"predictions_lr_pca_k{n_components}.csv"
        )
        summary = pd.read_csv(
            results_dir / f"clf_lr_pca_k{n_components}.csv"
        ).set_index("held_out_participant")

        assert predictions.columns.tolist() == expected_prediction_columns
        assert summary.reset_index().columns.tolist() == expected_summary_columns
        assert len(predictions) == len(data)
        assert predictions["window_id"].is_unique
        assert set(predictions["window_id"]) == set(data["window_id"])
        assert predictions["held_out_participant"].nunique() == 15
        assert predictions["participant_id"].equals(
            predictions["held_out_participant"]
        )
        assert predictions["activity_label_true"].notna().all()
        assert predictions["activity_label_pred"].notna().all()
        assert predictions["pca_n_components"].eq(n_components).all()
        assert predictions.groupby("held_out_participant").size().sort_index().equals(
            expected_counts
        )
        assert predictions.groupby("held_out_participant")["best_C"].nunique().eq(1).all()

        source_labels = data.set_index("window_id")["activity_label"]
        assert predictions["activity_label_true"].tolist() == (
            predictions["window_id"].map(source_labels).tolist()
        )
        source_trials = data.set_index("window_id")["trial_id"]
        assert predictions["trial_id"].tolist() == (
            predictions["window_id"].map(source_trials).tolist()
        )

        for participant, fold_predictions in predictions.groupby(
            "held_out_participant"
        ):
            summary_row = summary.loc[participant]
            assert fold_predictions["participant_id"].eq(participant).all()
            expected_c = json.loads(summary_row["best_params"])[
                "model__classifier__C"
            ]
            assert fold_predictions["best_C"].eq(expected_c).all()
            y_true = fold_predictions["activity_label_true"]
            y_pred = fold_predictions["activity_label_pred"]
            assert accuracy_score(y_true, y_pred) == pytest.approx(
                summary_row["outer_accuracy"], abs=1e-12
            )
            assert balanced_accuracy_score(y_true, y_pred) == pytest.approx(
                summary_row["outer_balanced_accuracy"], abs=1e-12
            )
            assert f1_score(
                y_true,
                y_pred,
                labels=np.unique(data["activity_label"]),
                average="macro",
                zero_division=0,
            ) == pytest.approx(summary_row["outer_macro_f1"], abs=1e-12)
