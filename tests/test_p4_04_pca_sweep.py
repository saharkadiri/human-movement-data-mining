import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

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


def test_variance_pca_components_ignore_held_out_feature_noise():
    rng = np.random.default_rng(20261218)
    feature_columns = [f"feature_{index}" for index in range(6)]
    rows = []
    for participant_index in range(6):
        participant = f"P{participant_index}"
        participant_offset = np.array(
            [
                participant_index * 0.5 * weight
                for weight in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
            ]
        )
        for trial_index in range(2):
            for window_index in range(12):
                global_window = trial_index * 12 + window_index
                features = (
                    participant_offset
                    + rng.normal(0.0, 1.0, size=6)
                )
                rows.append({
                    "participant_id": participant,
                    "trial_id": f"{participant}_T{trial_index}",
                    "window_id": f"{participant}_T{trial_index}_W{window_index}",
                    "activity_label": "walk" if global_window % 2 == 0 else "jump",
                    **{
                        column: float(features[index])
                        for index, column in enumerate(feature_columns)
                    },
                })
    data = pd.DataFrame(rows)

    def run(data_to_fit):
        return nested_lopo_evaluate(
            data_to_fit,
            {
                "logistic_regression": (
                    build_pca_pipeline(0.95, classifier="lr"),
                    {"model__classifier__C": [1.0]},
                )
            },
            target_column="activity_label",
            predictor_columns=feature_columns,
            inner_splits=2,
            scale=False,
            impute=False,
            return_estimator=True,
        )

    baseline = run(data)
    p0_noise = data.copy()
    noise_rng = np.random.default_rng(314159)
    p0_mask = p0_noise["participant_id"] == "P0"
    p0_noise.loc[p0_mask, feature_columns] = noise_rng.normal(
        loc=0.0,
        scale=20.0,
        size=(int(p0_mask.sum()), len(feature_columns)),
    )
    p0_noisy = run(p0_noise)

    p1_change = data.copy()
    p1_rng = np.random.default_rng(271828)
    p1_mask = p1_change["participant_id"] == "P1"
    p1_change.loc[p1_mask, feature_columns] = p1_rng.normal(
        loc=50.0,
        scale=10.0,
        size=(int(p1_mask.sum()), len(feature_columns)),
    )
    p1_changed = run(p1_change)

    def p0_fold(results):
        return results.loc[
            results["held_out_participant"] == "P0", "estimator"
        ].iloc[0].named_steps["model"]

    baseline_p0 = p0_fold(baseline)
    p0_noisy_p0 = p0_fold(p0_noisy)
    p1_changed_p0 = p0_fold(p1_changed)

    np.testing.assert_allclose(
        baseline_p0.named_steps["imputer"].statistics_,
        p0_noisy_p0.named_steps["imputer"].statistics_,
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        baseline_p0.named_steps["scaler"].mean_,
        p0_noisy_p0.named_steps["scaler"].mean_,
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        baseline_p0.named_steps["scaler"].scale_,
        p0_noisy_p0.named_steps["scaler"].scale_,
        atol=1e-12,
        rtol=0,
    )
    assert (
        baseline_p0.named_steps["pca"].n_components_
        == p0_noisy_p0.named_steps["pca"].n_components_
    )
    assert 1 < baseline_p0.named_steps["pca"].n_components_ < len(feature_columns)
    np.testing.assert_allclose(
        baseline_p0.named_steps["pca"].components_,
        p0_noisy_p0.named_steps["pca"].components_,
        atol=1e-12,
        rtol=0,
    )
    assert not np.allclose(
        baseline_p0.named_steps["scaler"].mean_,
        p1_changed_p0.named_steps["scaler"].mean_,
        atol=1e-12,
        rtol=0,
    )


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
