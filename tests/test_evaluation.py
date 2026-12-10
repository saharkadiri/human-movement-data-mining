import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.evaluation import (
    evaluate_classifier,
    regenerate_classification_outputs,
    save_evaluation_results,
)


def synthetic_classification_data():
    rows = []
    for participant_index in range(6):
        participant = f"P{participant_index + 1}"
        for activity_index, activity in enumerate(("walk", "jump")):
            for window in range(3):
                rows.append({
                    "window_id": f"{participant}_{activity}_{window}",
                    "participant_id": participant,
                    "trial_id": f"{participant}_{activity}",
                    "activity_label": activity,
                    "left_active": window % 2,
                    "feature_a": float(activity_index + window),
                    "feature_b": float(participant_index + window),
                })
    data = pd.DataFrame(rows)
    data.loc[0, "feature_a"] = np.nan
    return data


def test_dummy_evaluation_holds_out_each_participant_once_and_saves_all_rows():
    data = synthetic_classification_data()
    result = evaluate_classifier(
        data,
        DummyClassifier(random_state=42),
        [{"strategy": ["most_frequent"]}],
        model_name="dummy",
        inner_splits=2,
        scoring="f1_macro",
        impute=True,
    )

    assert len(result.participant_metrics) == 6
    assert result.participant_metrics["held_out_participant"].is_unique
    assert set(result.participant_metrics["held_out_participant"]) == set(
        data["participant_id"]
    )
    assert len(result.predictions) == len(data)
    assert result.predictions["window_id"].is_unique
    assert set(result.predictions["window_id"]) == set(data["window_id"])
    assert result.pooled_metrics.loc[0, "n_windows"] == len(data)

    for fold in result.participant_metrics.itertuples():
        training = set(json.loads(fold.training_participants))
        inner_validation = set(json.loads(fold.inner_validation_participants))
        assert fold.held_out_participant not in training
        assert fold.held_out_participant not in inner_validation
        assert training | {fold.held_out_participant} == set(data["participant_id"])


def test_evaluation_excludes_identifiers_and_rejects_bad_inputs():
    data = synthetic_classification_data()
    with pytest.raises(ValueError, match="Metadata or identifier"):
        evaluate_classifier(
            data,
            DummyClassifier(),
            {"strategy": ["most_frequent"]},
            model_name="dummy",
            predictor_columns=["participant_id"],
            inner_splits=2,
        )

    with pytest.raises(ValueError, match="missing values"):
        broken = data.copy()
        broken.loc[0, "trial_id"] = None
        evaluate_classifier(
            broken,
            DummyClassifier(),
            {"strategy": ["most_frequent"]},
            model_name="dummy",
            inner_splits=2,
        )


def test_evaluation_reports_insufficient_inner_participant_groups():
    data = synthetic_classification_data()
    with pytest.raises(ValueError, match="exceeds"):
        evaluate_classifier(
            data,
            DummyClassifier(),
            {"strategy": ["most_frequent"]},
            model_name="dummy",
            inner_splits=6,
        )


def test_saved_predictions_regenerate_metrics_and_confusion_figure(tmp_path):
    data = synthetic_classification_data()
    result = evaluate_classifier(
        data,
        DummyClassifier(random_state=42),
        {"strategy": ["most_frequent"]},
        model_name="dummy",
        inner_splits=2,
    )
    feature_path = tmp_path / "features.csv"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    data.to_csv(feature_path, index=False)
    save_evaluation_results(result, tables_dir)

    summaries = regenerate_classification_outputs(
        feature_path=feature_path,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        model_names=("dummy",),
    )

    assert len(summaries["dummy"]) == data["participant_id"].nunique()
    assert len(summaries["pooled_comparison"]) == 1
    assert (tables_dir / "clf_dummy_full_pooled_metrics.csv").is_file()
    assert (tables_dir / "clf_dummy_full_participant_summary.csv").is_file()
    assert "runtime_seconds" in pd.read_csv(
        tables_dir / "clf_dummy_full_participant_metrics.csv"
    )
    assert (figures_dir / "fig_clf_confusion_dummy_full.png").is_file()
