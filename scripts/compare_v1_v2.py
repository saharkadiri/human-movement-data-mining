"""Validate Phase 3 outputs and compare features_v1 with features_v2."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = (
    "ball_toss",
    "cutting",
    "jump",
    "lift_weight",
    "normal_walk",
    "squats",
    "stairs",
)
C_VALUES = {0.1, 1.0, 10.0}
WINDOW_COUNTS = {"v1": 14_504, "v2": 12_114}
RUN_DIRS = {
    "v1": {
        "full": ROOT / "results" / "sensitivity" / "v1_all_windows",
        "pca": ROOT / "results" / "sensitivity" / "v1_all_windows",
    },
    "v2": {
        "full": ROOT / "results" / "classification",
        "pca": ROOT / "results" / "pca",
    },
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required result table is missing: {path}")
    return pd.read_csv(path)


def _validate_participants(
    table: pd.DataFrame,
    expected_participants: set[str],
    path: Path,
) -> None:
    if "held_out_participant" not in table:
        raise ValueError(f"{path} has no held_out_participant column")
    participants = set(table["held_out_participant"].dropna().astype(str))
    if len(participants) != 15 or participants != expected_participants:
        raise ValueError(
            f"{path} must cover the same 15 held-out participants; "
            f"found {len(participants)}"
        )


def _validate_windows(table: pd.DataFrame, version: str, path: Path) -> None:
    expected = WINDOW_COUNTS[version]
    if len(table) != expected:
        raise ValueError(f"{path} has {len(table)} rows, expected {expected}")
    if "window_id" not in table or table["window_id"].duplicated().any():
        raise ValueError(f"{path} must contain unique window_id values")
    if "held_out_participant" in table:
        if table["held_out_participant"].nunique() != 15:
            raise ValueError(f"{path} does not cover 15 held-out participants")


def _validate_c_values(table: pd.DataFrame, path: Path) -> None:
    if "best_params" in table:
        for row_number, raw in table["best_params"].items():
            params = json.loads(raw) if isinstance(raw, str) else raw
            c_values = [
                float(value)
                for key, value in params.items()
                if key.rsplit("__", 1)[-1] == "C"
            ]
            if len(c_values) != 1 or c_values[0] not in C_VALUES:
                raise ValueError(
                    f"{path} row {row_number} has invalid LR C parameters: {params}"
                )
    if "C" in table:
        values = pd.to_numeric(table["C"], errors="coerce")
        if values.isna().any() or not values.isin(C_VALUES).all():
            raise ValueError(f"{path} contains C values outside {sorted(C_VALUES)}")
    if "best_C" in table:
        values = pd.to_numeric(table["best_C"], errors="coerce")
        if values.isna().any() or not values.isin(C_VALUES).all():
            raise ValueError(
                f"{path} contains best_C values outside {sorted(C_VALUES)}"
            )


def _validate_run(version: str) -> tuple[set[str], dict[str, pd.DataFrame]]:
    full_dir = RUN_DIRS[version]["full"]
    pca_dir = RUN_DIRS[version]["pca"]
    feature_path = ROOT / "data" / "features" / f"features_{version}.csv"
    features = _read_csv(feature_path)
    expected_windows = WINDOW_COUNTS[version]
    if len(features) != expected_windows:
        raise ValueError(
            f"{feature_path} has {len(features)} windows, expected {expected_windows}"
        )
    participants = set(features["participant_id"].astype(str))
    if len(participants) != 15:
        raise ValueError(f"{feature_path} must contain 15 participants")
    expected_ids = set(features["window_id"].astype(str))
    if len(expected_ids) != expected_windows:
        raise ValueError(f"{feature_path} has duplicate window IDs")

    tables: dict[str, pd.DataFrame] = {}
    for model in ("lr", "rf"):
        participant_path = full_dir / f"clf_{model}_full_participant_metrics.csv"
        participant_table = _read_csv(participant_path)
        _validate_participants(participant_table, participants, participant_path)
        if len(participant_table) != 15:
            raise ValueError(f"{participant_path} must have 15 participant rows")
        count_column = "n_test_windows"
        if count_column not in participant_table or int(
            participant_table[count_column].sum()
        ) != expected_windows:
            raise ValueError(f"{participant_path} does not cover all windows")
        tables[f"{model}_participants"] = participant_table

        pooled_path = full_dir / f"clf_{model}_full_pooled_metrics.csv"
        pooled_table = _read_csv(pooled_path)
        if (
            len(pooled_table) != 1
            or int(pooled_table.loc[0, "n_windows"]) != expected_windows
            or int(pooled_table.loc[0, "n_participants"]) != 15
        ):
            raise ValueError(f"{pooled_path} has invalid participant/window coverage")
        tables[f"{model}_pooled"] = pooled_table

        prediction_path = full_dir / f"clf_{model}_full_predictions.csv"
        predictions = _read_csv(prediction_path)
        _validate_windows(predictions, version, prediction_path)
        _validate_participants(predictions, participants, prediction_path)
        if set(predictions["window_id"].astype(str)) != expected_ids:
            raise ValueError(f"{prediction_path} does not match feature window IDs")
        tables[f"{model}_predictions"] = predictions

    for components in (5, 10, 20):
        model = f"lr_pca_k{components}"
        participant_path = pca_dir / f"clf_{model}.csv"
        participant_table = _read_csv(participant_path)
        _validate_participants(participant_table, participants, participant_path)
        if len(participant_table) != 15:
            raise ValueError(f"{participant_path} must have 15 participant rows")
        if int(participant_table["outer_n_test"].sum()) != expected_windows:
            raise ValueError(f"{participant_path} does not cover all windows")
        _validate_c_values(participant_table, participant_path)
        tables[f"{model}_participants"] = participant_table

        prediction_path = pca_dir / f"predictions_lr_pca_k{components}.csv"
        predictions = _read_csv(prediction_path)
        _validate_windows(predictions, version, prediction_path)
        _validate_participants(predictions, participants, prediction_path)
        if set(predictions["window_id"].astype(str)) != expected_ids:
            raise ValueError(f"{prediction_path} does not match feature window IDs")
        _validate_c_values(predictions, prediction_path)
        tables[f"{model}_predictions"] = predictions

    variance_path = pca_dir / "pca_explained_variance_lopo.csv"
    variance = _read_csv(variance_path)
    _validate_participants(variance, participants, variance_path)
    tables["pca_variance"] = variance

    lr_participant_path = full_dir / "clf_lr_full_participant_metrics.csv"
    _validate_c_values(tables["lr_participants"], lr_participant_path)
    return participants, tables


def _participant_stats(table: pd.DataFrame, metric_column: str) -> tuple[float, float]:
    values = pd.to_numeric(table[metric_column], errors="raise")
    return float(values.mean()), float(values.std(ddof=1))


def _pooled_pca_metrics(
    predictions: pd.DataFrame,
) -> tuple[float, float]:
    true = predictions["activity_label_true"]
    predicted = predictions["activity_label_pred"]
    macro_f1 = f1_score(
        true,
        predicted,
        labels=list(ACTIVITIES),
        average="macro",
        zero_division=0,
    )
    balanced_accuracy = balanced_accuracy_score(true, predicted)
    return float(macro_f1), float(balanced_accuracy)


def build_comparison() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate both runs and return the overall and pooled per-class comparisons."""
    run_tables = {}
    for version in ("v1", "v2"):
        _, run_tables[version] = _validate_run(version)

    rows = []
    model_names = ("lr", "rf", "lr_pca_k5", "lr_pca_k10", "lr_pca_k20")
    for model in model_names:
        participant_key = f"{model}_participants"
        participant_metric = "macro_f1" if model in ("lr", "rf") else "outer_macro_f1"
        mean_v1, sd_v1 = _participant_stats(
            run_tables["v1"][participant_key],
            participant_metric,
        )
        mean_v2, sd_v2 = _participant_stats(
            run_tables["v2"][participant_key],
            participant_metric,
        )

        if model in ("lr", "rf"):
            pooled_v1 = run_tables["v1"][f"{model}_pooled"].iloc[0]
            pooled_v2 = run_tables["v2"][f"{model}_pooled"].iloc[0]
            macro_pooled_v1 = float(pooled_v1["macro_f1"])
            macro_pooled_v2 = float(pooled_v2["macro_f1"])
            balanced_v1 = float(pooled_v1["balanced_accuracy"])
            balanced_v2 = float(pooled_v2["balanced_accuracy"])
        else:
            predictions_v1 = run_tables["v1"][f"{model}_predictions"]
            predictions_v2 = run_tables["v2"][f"{model}_predictions"]
            macro_pooled_v1, balanced_v1 = _pooled_pca_metrics(predictions_v1)
            macro_pooled_v2, balanced_v2 = _pooled_pca_metrics(predictions_v2)

        rows.append({
            "model": model,
            "n_windows_v1": WINDOW_COUNTS["v1"],
            "n_windows_v2": WINDOW_COUNTS["v2"],
            "macro_f1_participant_mean_v1": mean_v1,
            "macro_f1_participant_sd_v1": sd_v1,
            "macro_f1_participant_mean_v2": mean_v2,
            "macro_f1_participant_sd_v2": sd_v2,
            "macro_f1_pooled_v1": macro_pooled_v1,
            "macro_f1_pooled_v2": macro_pooled_v2,
            "balanced_accuracy_pooled_v1": balanced_v1,
            "balanced_accuracy_pooled_v2": balanced_v2,
            "delta_macro_f1_participant_mean": mean_v2 - mean_v1,
        })

    class_rows = []
    for model in ("lr", "rf"):
        predictions = {
            version: run_tables[version][f"{model}_predictions"]
            for version in ("v1", "v2")
        }
        scores = {
            version: f1_score(
                table["activity_label_true"],
                table["activity_label_pred"],
                labels=list(ACTIVITIES),
                average=None,
                zero_division=0,
            )
            for version, table in predictions.items()
        }
        for index, activity in enumerate(ACTIVITIES):
            f1_v1 = float(scores["v1"][index])
            f1_v2 = float(scores["v2"][index])
            class_rows.append({
                "model": model,
                "activity_label": activity,
                "f1_v1": f1_v1,
                "f1_v2": f1_v2,
                "delta_f1_v2_minus_v1": f1_v2 - f1_v1,
            })

    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def main() -> None:
    comparison, per_class = build_comparison()
    tables_dir = ROOT / "results" / "sensitivity"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = tables_dir / "sensitivity_v1_vs_v2.csv"
    per_class_path = tables_dir / "per_class_f1_v1_vs_v2.csv"
    comparison.to_csv(comparison_path, index=False)
    per_class.to_csv(per_class_path, index=False)
    print(comparison.to_string(index=False))
    print(f"Wrote {comparison_path}")
    print(per_class.to_string(index=False))
    print(f"Wrote {per_class_path}")


if __name__ == "__main__":
    main()
