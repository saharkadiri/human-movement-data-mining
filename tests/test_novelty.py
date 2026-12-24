import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.novelty as novelty
from scripts.dataset_fingerprint import fingerprint_dataframe


def _small_data(n_participants=6, activities=("a", "b")):
    rows = []
    for participant in range(n_participants):
        for activity_i, activity in enumerate(activities):
            for window in range(2):
                rows.append({
                    "participant_id": f"P{participant}",
                    "trial_id": f"T{participant}-{activity}",
                    "activity_label": activity,
                    "window_id": f"W{participant}-{activity}-{window}",
                    "f1": float(participant + activity_i + window),
                    "f2": float(participant * 2 - activity_i + window),
                })
    return pd.DataFrame(rows)


def test_threshold_is_weighted_by_participant_and_strict_at_ties():
    # P1 has nine of ten scores at zero; P2 has one score at one.
    scores = np.array([0.0] * 9 + [1.0])
    participants = np.array(["P1"] * 9 + ["P2"])
    threshold, weighted_fpr, mean_fpr = novelty.participant_balanced_threshold(
        scores, participants, target_fpr=0.5,
    )
    assert threshold == 0.0
    assert weighted_fpr == pytest.approx(0.5)
    assert mean_fpr == pytest.approx(0.5)
    assert not (np.array([threshold]) > threshold).item()


def test_threshold_uses_smallest_observed_score_reaching_weighted_quantile():
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    groups = np.array(["A", "A", "B", "B"])
    threshold, weighted_fpr, _ = novelty.participant_balanced_threshold(
        scores, groups, target_fpr=0.25,
    )
    assert threshold == 3.0
    assert weighted_fpr == pytest.approx(0.25)


def test_threshold_is_at_or_below_five_percent_with_unequal_counts_and_ties():
    scores = np.array([0.0] * 19 + [1.0])
    participants = np.array([f"P{i}" for i in range(19)] + ["P19"])
    threshold, weighted_fpr, mean_fpr = novelty.participant_balanced_threshold(
        scores, participants,
    )
    assert threshold == 0.0
    assert weighted_fpr == pytest.approx(0.05)
    assert mean_fpr == pytest.approx(0.05)


def test_threshold_for_identical_scores_flags_no_calibration_rows():
    scores = np.full(20, 2.5)
    participants = np.array(["P1"] * 15 + ["P2"] * 5)
    threshold, weighted_fpr, mean_fpr = novelty.participant_balanced_threshold(
        scores, participants,
    )
    assert threshold == 2.5
    assert weighted_fpr == 0.0
    assert mean_fpr == 0.0


def test_threshold_uses_observed_value_when_percentile_lies_between_scores():
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    participants = np.array(["A", "A", "B", "B"])
    threshold, weighted_fpr, _ = novelty.participant_balanced_threshold(
        scores, participants, target_fpr=0.1,
    )
    assert threshold == 3.0
    assert threshold in scores
    assert weighted_fpr == 0.0


def test_isolation_forest_has_protocol_parameters_and_default_contamination():
    estimator = novelty.make_isolation_forest()
    assert estimator.get_params()["n_estimators"] == 200
    assert estimator.get_params()["max_samples"] == 256
    assert estimator.get_params()["max_features"] == 1.0
    assert estimator.get_params()["random_state"] == 42
    assert estimator.get_params()["contamination"] == "auto"


def test_anomaly_scores_reverse_score_samples():
    class Detector:
        def score_samples(self, values):
            return -np.asarray(values)[:, 0]

    values = np.array([[1.0], [8.0]])
    scores = novelty.anomaly_scores(Detector(), values)
    assert scores[1] > scores[0]
    assert np.array_equal(scores, np.array([1.0, 8.0]))


@pytest.mark.parametrize("representation", ["full", "pca"])
def test_case_keeps_unknown_activity_out_of_all_fits_and_test_participant_out(
    monkeypatch, representation,
):
    data = _small_data()
    fitted_indices = []
    transformers = []

    class Passthrough:
        named_steps = {"pca": type("PCA", (), {"n_components_": 2})()}

        def __init__(self):
            self.fit_indices = None
            self.score_indices = None
            transformers.append(self)

        def fit_transform(self, values):
            self.fit_indices = values.index.to_numpy()
            fitted_indices.append(self.fit_indices)
            return values.to_numpy()

        def transform(self, values):
            self.score_indices = values.index.to_numpy()
            return values.to_numpy()

    class FakeForest:
        def fit(self, values):
            self.values = np.asarray(values)
            return self

        def score_samples(self, values):
            return -np.asarray(values)[:, 0]

    monkeypatch.setattr(novelty, "make_preprocessor", lambda rep: Passthrough())
    monkeypatch.setattr(novelty, "make_isolation_forest", FakeForest)
    result = novelty.evaluate_novelty_case(
        data, "P0", "b", representation,
    )
    assert len(fitted_indices) == 6
    fit_data = [data.iloc[index] for index in fitted_indices]
    for fitted_rows in fit_data:
        assert "P0" not in set(fitted_rows.participant_id)
        assert set(fitted_rows.activity_label) == {"a"}
    for transformer in transformers[:5]:
        fit_participants = set(data.iloc[transformer.fit_indices].participant_id)
        validation_participants = set(data.iloc[transformer.score_indices].participant_id)
        assert fit_participants.isdisjoint(validation_participants)
    final_transformer = transformers[-1]
    assert "P0" not in set(data.iloc[final_transformer.fit_indices].participant_id)
    assert set(data.iloc[final_transformer.score_indices].participant_id) == {"P0"}
    assert result["n_known_test"] == 2
    assert result["n_unknown_test"] == 2
    assert result["representation"] == representation


def test_all_known_calibration_rows_are_scored_once_and_inner_groups_are_separate(
    monkeypatch,
):
    data = _small_data()
    score_seen = []

    class Passthrough:
        def fit_transform(self, values):
            return values.to_numpy()

        def transform(self, values):
            score_seen.extend(values.index.tolist())
            return values.to_numpy()

    class FakeForest:
        def fit(self, values):
            return self

        def score_samples(self, values):
            return -np.asarray(values)[:, 0]

    monkeypatch.setattr(novelty, "make_preprocessor", lambda rep: Passthrough())
    monkeypatch.setattr(novelty, "make_isolation_forest", FakeForest)
    result = novelty.evaluate_novelty_case(data, "P0", "b", "full")
    expected_n = len(data[(data.participant_id != "P0") & (data.activity_label == "a")])
    # The first five transform calls are calibration; the final transform scores test.
    assert len(score_seen) == expected_n + int((data.participant_id == "P0").sum())
    assert result["calibration_n_rows"] == expected_n


def test_pca_fit_count_is_recorded_for_each_inner_fold_and_final(monkeypatch):
    data = _small_data()
    fit_number = {"n": 0}

    class Transformer:
        named_steps = {"pca": type("PCA", (), {"n_components_": 3})()}

        def fit_transform(self, values):
            fit_number["n"] += 1
            return values.to_numpy()

        def transform(self, values):
            return values.to_numpy()

    class FakeForest:
        def fit(self, values):
            return self

        def score_samples(self, values):
            return -np.asarray(values)[:, 0]

    monkeypatch.setattr(novelty, "make_preprocessor", lambda rep: Transformer())
    monkeypatch.setattr(novelty, "make_isolation_forest", FakeForest)
    row = novelty.evaluate_novelty_case(data, "P0", "b", "pca")
    assert fit_number["n"] == 6
    assert row["pca_final_n_components"] == 3
    assert row["pca_inner_n_components"] == "[3, 3, 3, 3, 3]"


def test_auroc_is_nan_when_test_class_is_absent(monkeypatch):
    data = _small_data(activities=("a",))

    class Passthrough:
        def fit_transform(self, values):
            return values.to_numpy()

        def transform(self, values):
            return values.to_numpy()

    class FakeForest:
        def fit(self, values):
            return self

        def score_samples(self, values):
            return -np.asarray(values)[:, 0]

    monkeypatch.setattr(novelty, "make_preprocessor", lambda rep: Passthrough())
    monkeypatch.setattr(novelty, "make_isolation_forest", FakeForest)
    result = novelty.evaluate_novelty_case(data, "P0", "b", "full")
    assert np.isnan(result["auroc"])
    assert result["n_unknown_test"] == 0
    assert result["n_known_test"] == 2


def test_runner_retains_every_requested_case_and_summary_groups(monkeypatch):
    data = _small_data(n_participants=6, activities=("a", "b"))
    calls = []

    def fake_case(data, participant, activity, representation, predictors):
        calls.append((participant, activity, representation))
        return {
            "representation": representation,
            "held_out_participant": participant,
            "unknown_activity": activity,
            "auroc": 0.5,
            "sensitivity_at_threshold": 0.1,
            "test_fpr_at_threshold": 0.05,
            "calibration_weighted_fpr": 0.05,
            "calibration_mean_participant_fpr": 0.05,
        }

    monkeypatch.setattr(novelty, "evaluate_novelty_case", fake_case)
    results = novelty.run_isolation_forest(data, "full", activities=("a", "b"))
    assert len(results) == 12
    assert not results.duplicated(["held_out_participant", "unknown_activity"]).any()
    summary = novelty.summarize_isolation_forest(results)
    assert set(summary.unknown_activity) == {"a", "b"}
    assert summary.n_cases.eq(6).all()
    assert summary.bootstrap_resamples.eq(2_000).all()
    assert summary.bootstrap_seed.eq(42).all()
    assert summary.auroc_ci95_low.le(summary.auroc_ci95_high).all()
    assert summary.auroc_n.eq(6).all()
    repeated_summary = novelty.summarize_isolation_forest(results)
    pd.testing.assert_frame_equal(summary, repeated_summary)


def test_runner_covers_all_105_protocol_cases_with_15_by_7_data(monkeypatch):
    data = _small_data(n_participants=15, activities=novelty.ACTIVITIES)

    def fake_case(data, participant, activity, representation, predictors):
        return {
            "representation": representation,
            "held_out_participant": participant,
            "unknown_activity": activity,
            "auroc": 0.5,
            "sensitivity_at_threshold": 0.1,
            "test_fpr_at_threshold": 0.05,
            "calibration_weighted_fpr": 0.05,
            "calibration_mean_participant_fpr": 0.05,
        }

    monkeypatch.setattr(novelty, "evaluate_novelty_case", fake_case)
    result = novelty.run_isolation_forest(data, "pca")
    assert len(result) == 105
    assert result.held_out_participant.nunique() == 15
    assert result.unknown_activity.nunique() == 7


def test_experiment_outputs_include_dataset_fingerprint_and_predictor_schema(
    tmp_path, monkeypatch,
):
    data = _small_data()
    feature_path = tmp_path / "features.csv"
    data.to_csv(feature_path, index=False)

    def fake_run(data, representation):
        return pd.DataFrame([{
            "representation": representation,
            "held_out_participant": "P0",
            "unknown_activity": "a",
            "auroc": 0.5,
            "sensitivity_at_threshold": 0.1,
            "test_fpr_at_threshold": 0.05,
            "calibration_weighted_fpr": 0.05,
            "calibration_mean_participant_fpr": 0.05,
        }])

    monkeypatch.setattr(novelty, "run_isolation_forest", fake_run)
    paths = novelty.run_experiments(feature_path, tmp_path / "tables")
    for name in ("full", "pca"):
        table = pd.read_csv(paths[name])
        assert table.dataset_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
        assert table.dataset_content_fingerprint.eq(
            fingerprint_dataframe(data).sha256,
        ).all()
        assert table.dataset_rows.eq(len(data)).all()
        assert table.n_predictors.eq(2).all()
        assert table.predictor_columns.map(lambda value: json.loads(value) == ["f1", "f2"]).all()
    summary = pd.read_csv(paths["summary"])
    assert summary.dataset_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    assert summary.dataset_content_fingerprint.eq(
        fingerprint_dataframe(data).sha256,
    ).all()


@pytest.mark.parametrize(
    ("representation", "participant", "activity"),
    [
        ("full", "BT01", "jump"),
        ("full", "BT06", "squats"),
        ("pca", "BT01", "jump"),
        ("pca", "BT06", "squats"),
    ],
)
def test_refactored_if_matches_saved_real_cases(
    representation, participant, activity,
):
    features_path = novelty.DEFAULT_FEATURES_PATH
    if not features_path.is_file():
        pytest.skip("features_v2.csv not available")
    data = pd.read_csv(features_path)
    row = novelty.evaluate_novelty_case(
        data, participant, activity, representation,
    )
    saved = pd.read_csv(f"results/novelty/novelty_if_{representation}.csv")
    expected = saved[
        (saved.held_out_participant == participant)
        & (saved.unknown_activity == activity)
    ].iloc[0]
    for column in (
        "threshold",
        "auroc",
        "sensitivity_at_threshold",
        "test_fpr_at_threshold",
        "calibration_weighted_fpr",
    ):
        assert row[column] == pytest.approx(expected[column], abs=1e-12)


def test_pca_reconstruction_error_orientation_and_exact_reconstruction():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(100, 5))
    train[:, 3:] = train[:, :2]
    train_df = pd.DataFrame(train, columns=[f"x{i}" for i in range(5)])
    detector = novelty.pca_reconstruction_error_detector(5)
    model = detector.fit(train_df)
    training_scores = detector.score(model, train_df)
    far = train_df.iloc[[0]].copy()
    far.iloc[0] = [10.0, 10.0, 10.0, 10.0, 10.0]
    assert detector.score(model, far)[0] > training_scores.max()


def test_pca_full_component_reconstruction_is_nearly_zero():
    rng = np.random.default_rng(7)
    values = rng.normal(size=(80, 6))
    frame = pd.DataFrame(values, columns=[f"x{i}" for i in range(6)])
    detector = novelty.pca_reconstruction_error_detector(6)
    model = detector.fit(frame)
    assert detector.n_components(model) == 6
    assert np.max(detector.score(model, frame)) < 1e-10


def test_pca_variance_fit_records_components():
    rng = np.random.default_rng(11)
    low_rank = rng.normal(size=(100, 3))
    values = np.column_stack([low_rank, low_rank[:, :2], low_rank[:, 1:]])
    frame = pd.DataFrame(values)
    detector = novelty.pca_reconstruction_error_detector(0.95)
    model = detector.fit(frame)
    assert detector.n_components(model) < frame.shape[1]


def test_pca_output_row_columns_equal_if_columns_plus_pca_k():
    data = _small_data(n_participants=6, activities=("a", "b"))
    predictors = ["f1", "f2"]
    if_row = novelty.evaluate_novelty_case(
        data, "P0", "b", "full", predictors,
    )
    pca_row = novelty.evaluate_novelty_case(
        data,
        "P0",
        "b",
        "pca_k2",
        predictors,
        novelty.pca_reconstruction_error_detector(2),
    )
    assert set(pca_row) == set(if_row) | {"pca_k"}


def test_pca_integer_k_and_invalid_k():
    rng = np.random.default_rng(123)
    frame = pd.DataFrame(rng.normal(size=(40, 12)))
    detector = novelty.pca_reconstruction_error_detector(10)
    model = detector.fit(frame)
    assert detector.n_components(model) == 10
    for invalid_k in (0, 0.5):
        with pytest.raises(ValueError):
            novelty.pca_reconstruction_error_detector(invalid_k)


def test_pca_detector_keeps_unknown_activity_and_held_out_participant_out_of_fits():
    data = _small_data(n_participants=6, activities=("a", "b"))
    fitted_indices = []

    def fit(values):
        fitted_indices.append(values.index.to_numpy())
        return object()

    def score(model, values):
        return np.asarray(values.iloc[:, 0], dtype=float)

    detector = novelty.Detector(
        "pca_reconstruction_error",
        fit,
        score,
        lambda model: 2,
        "median_imputation+standard_scaler+pca",
        pca_k=2,
    )
    novelty.evaluate_novelty_case(
        data, "P0", "b", "pca_k2", ["f1", "f2"], detector,
    )
    for indices in fitted_indices:
        fitted = data.iloc[indices]
        assert "P0" not in set(fitted.participant_id)
        assert set(fitted.activity_label) == {"a"}


def test_summarize_novelty_small_table_known_means_and_counts():
    table = pd.DataFrame({
        "representation": ["x", "x", "x", "x"],
        "unknown_activity": ["a", "a", "b", "b"],
        "held_out_participant": ["P1", "P2", "P1", "P2"],
        "auroc": [0.2, 0.4, 0.6, 0.8],
        "sensitivity_at_threshold": [0.1, 0.3, 0.5, 0.7],
        "test_fpr_at_threshold": [0.05, 0.05, 0.05, 0.05],
        "calibration_weighted_fpr": [0.05, 0.05, 0.05, 0.05],
        "calibration_mean_participant_fpr": [0.05, 0.05, 0.05, 0.05],
    })
    summary = novelty.summarize_novelty(table)
    a = summary[summary.unknown_activity == "a"].iloc[0]
    b = summary[summary.unknown_activity == "b"].iloc[0]
    assert a.n_cases == 2
    assert a.auroc_mean == pytest.approx(0.3)
    assert b.n_cases == 2
    assert b.auroc_mean == pytest.approx(0.7)


def test_all_activities_averages_within_participant():
    table = pd.DataFrame({
        "detector": ["d"] * 4,
        "representation": ["x"] * 4,
        "held_out_participant": ["P1", "P1", "P2", "P2"],
        "unknown_activity": ["a", "b", "a", "b"],
        "auroc": [1.0, 0.0, 0.4, 0.6],
        "sensitivity_at_threshold": [1.0, 0.0, 0.4, 0.6],
        "test_fpr_at_threshold": [0.05] * 4,
        "calibration_weighted_fpr": [0.05] * 4,
        "calibration_mean_participant_fpr": [0.05] * 4,
    })
    summary = novelty.summarize_all_activities(table, n_bootstrap=20)
    row = summary.iloc[0]
    assert row.n_cases == 2
    assert row.auroc_mean == pytest.approx(0.5)


def test_all_activities_ci_bounds_and_seed_reproducibility():
    rng = np.random.default_rng(123)
    table = pd.DataFrame({
        "detector": ["d"] * 30,
        "representation": ["x"] * 30,
        "held_out_participant": [f"P{i // 2}" for i in range(30)],
        "unknown_activity": ["a", "b", "c"] * 10,
        "auroc": rng.uniform(0.2, 0.8, 30),
        "sensitivity_at_threshold": rng.uniform(0.0, 0.5, 30),
        "test_fpr_at_threshold": rng.uniform(0.03, 0.07, 30),
        "calibration_weighted_fpr": [0.05] * 30,
        "calibration_mean_participant_fpr": [0.05] * 30,
    })
    first = novelty.summarize_all_activities(table)
    second = novelty.summarize_all_activities(table)
    pd.testing.assert_frame_equal(first, second)
    row = first.iloc[0]
    assert row.auroc_ci95_low <= row.auroc_mean <= row.auroc_ci95_high


def test_refactored_isolation_forest_summary_matches_saved_csv():
    path = Path("results/novelty/novelty_summary_if.csv")
    if not path.is_file():
        pytest.skip("novelty_summary_if.csv not available")
    raw = pd.concat([
        pd.read_csv("results/novelty/novelty_if_full.csv"),
        pd.read_csv("results/novelty/novelty_if_pca.csv"),
    ], ignore_index=True)
    computed = novelty.summarize_novelty(raw)
    saved = pd.read_csv(path)
    metadata = {
        "dataset", "dataset_sha256", "dataset_content_fingerprint",
        "dataset_rows", "n_predictors",
    }
    saved_core = saved[[c for c in saved.columns if c not in metadata]]
    pd.testing.assert_frame_equal(computed.reset_index(drop=True), saved_core.reset_index(drop=True))


def test_generated_report_tables_match_pca_summary_rounded():
    from src.novelty_figures import PCA_REPRESENTATIONS, build_report_tables

    summary = pd.read_csv("results/novelty/novelty_summary_pca.csv")
    by_activity, all_activities = build_report_tables(summary)
    decimal_pattern = r"\b\d+\.\d{4}\b"

    for table_text, include_all in (
        (by_activity, False),
        (all_activities, True),
    ):
        actual = re.findall(decimal_pattern, table_text)
        expected = []
        if include_all:
            rows_with_keys = [
                (
                    summary[
                        summary.representation.eq(representation)
                        & summary.unknown_activity.eq("all_activities")
                    ].iloc[0],
                )
                for representation, _ in PCA_REPRESENTATIONS
            ]
        else:
            activities = [
                "ball_toss", "cutting", "jump", "lift_weight",
                "normal_walk", "squats", "stairs",
            ]
            rows_with_keys = [
                (
                    summary[
                        summary.representation.eq(representation)
                        & summary.unknown_activity.eq(activity)
                    ].iloc[0],
                )
                for activity in activities
                for representation, _ in PCA_REPRESENTATIONS
            ]
        for (row,) in rows_with_keys:
            for metric in ("auroc", "sensitivity_at_threshold"):
                for suffix in ("mean", "ci95_low", "ci95_high"):
                    column = f"{metric}_{suffix}"
                    expected.append(f"{float(row[column]):.4f}")
        assert actual == expected
