import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import src.pca_pipeline as pca_pipeline_module
import src.pca_sweep as pca_sweep_module
from src.classifiers import RF_PARAM_GRID, make_random_forest
from src.model_selection import build_pipeline, nested_lopo_evaluate
from src.models import get_model_spec
from src.pca_pipeline import (
    _build_prediction_table,
    _validate_component_count,
    build_pca_pipeline,
)
from src.pca_sweep import build_sweep_tables, run_sweep
from src.splitting import outer_lopo_splits


def _nested_data():
    rows = []
    for participant in range(6):
        for window in range(8):
            rows.append({
                "participant_id": f"P{participant}",
                "trial_id": f"P{participant}_T{window // 4}",
                "window_id": f"P{participant}_W{window}",
                "feature": float(participant + window),
                "activity_label": "walk" if window % 2 else "jump",
            })
    return pd.DataFrame(rows)


def test_shared_random_forest_definition_matches_models():
    spec = get_model_spec("rf")
    estimator = make_random_forest()
    assert isinstance(spec.estimator, RandomForestClassifier)
    assert spec.estimator.get_params() == estimator.get_params()
    assert spec.param_grid == RF_PARAM_GRID


def test_nested_lopo_accepts_list_grid_and_return_estimator():
    data = _nested_data()
    results = nested_lopo_evaluate(
        data,
        {"rf": (make_random_forest(), RF_PARAM_GRID)},
        predictor_columns=["feature"],
        inner_splits=2,
        n_jobs=1,
        return_estimator=True,
    )
    assert len(results) == 6
    assert "estimator" in results
    default = nested_lopo_evaluate(
        data,
        {"rf": (make_random_forest(), RF_PARAM_GRID)},
        predictor_columns=["feature"],
        inner_splits=2,
        n_jobs=1,
    )
    assert "estimator" not in default


@pytest.mark.parametrize("value", [3, 0.95])
def test_component_count_accepts_int_and_variance_fraction(value):
    _validate_component_count(value)


@pytest.mark.parametrize("value", [0, -1, 1.0, 1.5, True, 2.5])
def test_component_count_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        _validate_component_count(value)


def test_pca_builders_support_both_classifiers():
    lr = build_pca_pipeline(2, classifier="lr")
    rf = build_pca_pipeline(2, classifier="rf")
    assert lr.named_steps["classifier"].get_params() == get_model_spec("lr").estimator.get_params()
    assert rf.named_steps["classifier"].get_params() == make_random_forest().get_params()
    assert build_pca_pipeline(0.95, classifier="lr").named_steps["pca"].n_components == 0.95


def _write_sweep_inputs(results_dir):
    participants = [f"P{i}" for i in range(15)]
    windows = [f"W{i}" for i in range(12114)]
    for model in ("lr", "rf"):
        full = pd.DataFrame({
            "held_out_participant": participants,
            "macro_f1": [0.8] * 15,
            "balanced_accuracy": [0.8] * 15,
            "inner_best_score": [0.8] * 15,
            "best_params": [json.dumps({"C": 1.0})] * 15,
        })
        full.to_csv(results_dir / f"clf_{model}_full_participant_metrics.csv", index=False)
        predictions = pd.DataFrame({
            "held_out_participant": [participants[i % 15] for i in range(12114)],
            "window_id": windows,
            "activity_label_true": ["walk"] * 12114,
            "activity_label_pred": ["walk"] * 12114,
        })
        predictions.to_csv(results_dir / f"clf_{model}_full_predictions.csv", index=False)

    configurations = [
        ("lr", "k5"), ("lr", "k10"), ("lr", "k20"), ("lr", "v95"),
        ("rf", "k5"), ("rf", "k10"), ("rf", "k20"), ("rf", "v95"),
    ]
    for model, tag in configurations:
        pd.DataFrame({
            "held_out_participant": participants,
            "inner_mean_score": [0.8] * 15,
            "outer_macro_f1": [0.8] * 15,
            "outer_balanced_accuracy": [0.8] * 15,
            "outer_accuracy": [0.8] * 15,
            "pca_n_components_fitted": [20] * 15,
            "best_params": [json.dumps({"C": 1.0})] * 15,
        }).to_csv(results_dir / f"clf_{model}_pca_{tag}.csv", index=False)
        pd.DataFrame({
            "held_out_participant": [participants[i % 15] for i in range(12114)],
            "window_id": windows,
            "activity_label_true": ["walk"] * 12114,
            "activity_label_pred": ["walk"] * 12114,
        }).to_csv(results_dir / f"predictions_{model}_pca_{tag}.csv", index=False)


def test_sweep_table_builder_requires_150_rows(tmp_path):
    _write_sweep_inputs(tmp_path)
    sweep, summary, per_class = build_sweep_tables(tmp_path)
    assert len(sweep) == 150
    assert len(summary) == 10
    assert not per_class.empty
    (tmp_path / "clf_lr_pca_k5.csv").unlink()
    with pytest.raises(FileNotFoundError):
        build_sweep_tables(tmp_path)


def test_variance_pca_components_ignore_held_out_feature_noise(monkeypatch):
    rows = []
    for participant in range(6):
        for window in range(8):
            rows.append({
                "participant_id": f"P{participant}",
                "trial_id": f"P{participant}_T{window // 4}",
                "window_id": f"P{participant}_W{window}",
                "feature_a": float(participant + window),
                "feature_b": float(participant * 3 + window),
                "feature_c": float(participant - window),
                "activity_label": "walk" if window % 2 else "jump",
            })
    data = pd.DataFrame(rows)

    def fake_nested_lopo_evaluate(data, model_configs, **kwargs):
        _, (estimator, _) = next(iter(model_configs.items()))
        fitted = []
        for train_indices, test_indices in outer_lopo_splits(data):
            training = data.iloc[train_indices]
            pipeline = build_pipeline(
                estimator, scale=False, impute=False
            )
            pipeline.fit(
                training[["feature_a", "feature_b", "feature_c"]],
                training["activity_label"],
            )
            fitted.append(pipeline)
        return pd.DataFrame({
            "held_out_participant": [f"P{i}" for i in range(6)],
            "estimator": fitted,
        })

    monkeypatch.setattr(
        pca_pipeline_module,
        "nested_lopo_evaluate",
        fake_nested_lopo_evaluate,
    )
    normal = pca_pipeline_module.evaluate_pca_lopo(
        data,
        0.95,
        classifier="lr",
        predictor_columns=["feature_a", "feature_b", "feature_c"],
    )
    noisy = data.copy()
    held_out = noisy["participant_id"] == "P0"
    noisy.loc[held_out, ["feature_a", "feature_b", "feature_c"]] = np.random.default_rng(
        42
    ).normal(size=(held_out.sum(), 3))
    noisy_result = pca_pipeline_module.evaluate_pca_lopo(
        noisy,
        0.95,
        classifier="lr",
        predictor_columns=["feature_a", "feature_b", "feature_c"],
    )
    assert normal["pca_n_components_fitted"].tolist() == noisy_result[
        "pca_n_components_fitted"
    ].tolist()


def test_build_prediction_table_rejects_invalid_rf_configuration():
    data = pd.DataFrame({
        "participant_id": ["P0"] * 4,
        "window_id": [f"W{i}" for i in range(4)],
        "trial_id": ["T0"] * 4,
        "activity_label": ["walk", "walk", "jump", "jump"],
    })
    results = pd.DataFrame({
        "held_out_participant": ["P0"],
        "outer_test_indices": [np.array([0, 1, 2, 3])],
        "y_true": [data["activity_label"].to_numpy()],
        "predictions": [data["activity_label"].to_numpy()],
        "best_params": [{
            "model__classifier__n_estimators": 999,
            "model__classifier__max_depth": 999,
            "model__classifier__min_samples_leaf": 999,
        }],
        "pca_n_components": [5],
        "pca_n_components_fitted": [5],
    })
    with pytest.raises(ValueError, match="Random Forest configuration"):
        _build_prediction_table(
            data,
            results,
            5,
            classifier="rf",
        )


def test_pca_sweep_skip_and_force(tmp_path, monkeypatch):
    features = tmp_path / "features.csv"
    pd.DataFrame({
        "participant_id": ["P0"] * 4,
        "trial_id": ["T0"] * 4,
        "window_id": [f"W{i}" for i in range(4)],
        "activity_label": ["walk", "walk", "jump", "jump"],
        "feature": [1.0, 2.0, 3.0, 4.0],
    }).to_csv(features, index=False)
    results_dir = tmp_path / "tables"
    results_dir.mkdir()
    (results_dir / "clf_lr_pca_k5.csv").write_text("existing", encoding="utf-8")
    (results_dir / "predictions_lr_pca_k5.csv").write_text("existing", encoding="utf-8")

    calls = []

    def fake_evaluate(data, n_components, **kwargs):
        calls.append((kwargs["classifier"], n_components))
        return pd.DataFrame()

    monkeypatch.setattr(pca_sweep_module, "evaluate_pca_lopo", fake_evaluate)
    monkeypatch.setattr(pca_sweep_module, "_save_run_results", lambda *args, **kwargs: None)
    monkeypatch.setattr(pca_sweep_module, "build_sweep_tables", lambda *args, **kwargs: None)

    run_sweep(features, results_dir, n_jobs=5)
    assert ("lr", 5) not in calls
    normal_call_count = len(calls)

    calls.clear()
    run_sweep(features, results_dir, n_jobs=5, force=True)
    assert ("lr", 5) in calls
    assert len(calls) == normal_call_count + 1
