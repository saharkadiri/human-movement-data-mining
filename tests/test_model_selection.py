import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import src.model_selection as model_selection_module

from src.model_selection import build_pipeline, nested_lopo_evaluate


def test_pipeline_can_disable_imputation_and_scaling():
    pipeline = build_pipeline(LogisticRegression(), scale=False, impute=False)
    assert [name for name, _ in pipeline.steps] == ["model"]


def test_nested_evaluation_rejects_missing_and_single_class_targets():
    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2", "P2"],
        "trial_id": ["T1", "T2", "T1", "T2"],
        "feature": [1.0, 2.0, 3.0, 4.0],
        "activity_label": ["walk", None, "jump", "jump"],
    })
    with pytest.raises(ValueError, match="missing values"):
        nested_lopo_evaluate(
            data,
            {"logistic": (LogisticRegression(), {})},
            inner_splits=2,
        )

    data["activity_label"] = "walk"
    with pytest.raises(ValueError, match="at least two"):
        nested_lopo_evaluate(
            data,
            {"logistic": (LogisticRegression(), {})},
            inner_splits=2,
        )


def test_explicit_metadata_predictors_are_rejected():
    data = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2", "P2"],
        "trial_id": ["T1", "T2", "T1", "T2"],
        "feature": [1.0, 2.0, 3.0, 4.0],
        "activity_label": ["walk", "jump", "walk", "jump"],
    })
    with pytest.raises(ValueError, match="Metadata or identifier"):
        nested_lopo_evaluate(
            data,
            {"logistic": (LogisticRegression(), {})},
            predictor_columns=["participant_id"],
            inner_splits=2,
        )


def test_nested_evaluation_keeps_inner_and_outer_metrics_separate():
    rows = []
    for participant_index, participant in enumerate(["P1", "P2", "P3", "P4", "P5", "P6"]):
        for trial_index, trial in enumerate(["T1", "T2"]):
            for window in range(4):
                label = "walk" if (participant_index + trial_index + window) % 2 == 0 else "jump"
                rows.append({
                    "participant_id": participant,
                    "trial_id": trial,
                    "feature": float(participant_index + trial_index + window),
                    "activity_label": label,
                })
    data = pd.DataFrame(rows)

    results = nested_lopo_evaluate(
        data,
        {"logistic": (LogisticRegression(max_iter=200), {})},
        predictor_columns=["feature"],
        inner_splits=2,
    )

    assert len(results) == 6
    assert set(results.columns) >= {
        "held_out_participant",
        "inner_mean_score",
        "outer_accuracy",
        "outer_balanced_accuracy",
        "outer_macro_f1",
        "outer_test_indices",
        "predictions",
        "y_true",
    }
    for result in results.itertuples(index=False):
        outer_test = data.iloc[result.outer_test_indices]
        assert outer_test["participant_id"].nunique() == 1
        assert outer_test["participant_id"].iloc[0] == result.held_out_participant
        assert result.y_true.tolist() == outer_test["activity_label"].tolist()


def test_nested_evaluation_passes_impute_option_to_pipeline(monkeypatch):
    rows = []
    for participant_index, participant in enumerate(["P1", "P2", "P3", "P4"]):
        for window in range(3):
            rows.append({
                "participant_id": participant,
                "trial_id": f"T{participant_index}",
                "feature": float(window),
                "activity_label": "walk" if window < 2 else "jump",
            })
    data = pd.DataFrame(rows)
    original = model_selection_module.build_pipeline
    impute_values = []

    def recording_pipeline(estimator, *, scale=True, impute=True):
        impute_values.append(impute)
        return original(estimator, scale=scale, impute=impute)

    monkeypatch.setattr(model_selection_module, "build_pipeline", recording_pipeline)
    nested_lopo_evaluate(
        data,
        {"logistic": (LogisticRegression(max_iter=200), {})},
        predictor_columns=["feature"],
        inner_splits=2,
        impute=False,
    )
    assert impute_values
    assert set(impute_values) == {False}


def test_nested_evaluation_uses_global_target_classes_for_macro_f1(monkeypatch):
    rows = []
    for participant_index, participant in enumerate(["P1", "P2", "P3", "P4"]):
        for window in range(3):
            rows.append({
                "participant_id": participant,
                "trial_id": f"T{participant_index}",
                "feature": float(window),
                "activity_label": "jump" if window % 2 == 0 else "walk",
            })
    data = pd.DataFrame(rows)
    captured = {}
    original = model_selection_module.f1_score

    def recording_f1(y_true, y_pred, **kwargs):
        captured["labels"] = kwargs["labels"]
        captured["average"] = kwargs["average"]
        return original(y_true, y_pred, **kwargs)

    monkeypatch.setattr(model_selection_module, "f1_score", recording_f1)
    results = nested_lopo_evaluate(
        data,
        {"logistic": (LogisticRegression(max_iter=200), {})},
        predictor_columns=["feature"],
        inner_splits=2,
    )
    assert set(captured["labels"]) == {"jump", "walk"}
    assert captured["average"] == "macro"
    assert "outer_macro_f1" in results.columns
