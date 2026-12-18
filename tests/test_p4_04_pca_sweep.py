import json

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.classifiers import RF_PARAM_GRID, make_random_forest
from src.model_selection import nested_lopo_evaluate
from src.models import get_model_spec
from src.pca_pipeline import _validate_component_count, build_pca_pipeline
from src.pca_sweep import build_sweep_tables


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
