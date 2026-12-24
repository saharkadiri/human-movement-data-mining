"""Run the P4-04 PCA representation sweep for Logistic Regression and Random Forest."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.pca_pipeline import (
    DEFAULT_FEATURES_PATH,
    DEFAULT_RESULTS_DIR,
    _build_prediction_table,
    evaluate_pca_lopo,
    pca_predictor_columns,
)


# Full-feature results are read from the classification folder.
DEFAULT_FULL_RESULTS_DIR = Path("results") / "classification"

ACTIVITIES = [
    "ball_toss", "cutting", "jump", "lift_weight",
    "normal_walk", "squats", "stairs",
]
CONFIGURATIONS = [
    ("lr", "k5", 5),
    ("lr", "k10", 10),
    ("lr", "k20", 20),
    ("lr", "v95", 0.95),
    ("rf", "k5", 5),
    ("rf", "k10", 10),
    ("rf", "k20", 20),
    ("rf", "v95", 0.95),
]


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _save_run_results(
    data: pd.DataFrame,
    results: pd.DataFrame,
    classifier: str,
    n_components: int | float,
    tag: str,
    results_dir: Path,
) -> None:
    predictions = _build_prediction_table(
        data, results, n_components, classifier=classifier,
    )
    model = "lr" if classifier == "lr" else "rf"
    predictions.to_csv(
        results_dir / f"predictions_{model}_pca_{tag}.csv", index=False,
    )
    table = results.drop(
        columns=["outer_test_indices", "predictions", "y_true"],
        errors="ignore",
    ).copy()
    table["best_params"] = table["best_params"].map(
        lambda parameters: json.dumps(parameters, sort_keys=True)
    )
    table.to_csv(results_dir / f"clf_{model}_pca_{tag}.csv", index=False)


def run_sweep(
    features_path: Path = DEFAULT_FEATURES_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    n_jobs: int = 5,
    force: bool = False,
    table_only: bool = False,
    log_path: Path | None = None,
    full_results_dir: Path | None = None,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    runtime_by_config: dict[tuple[str, str], float | None] = {}
    if not table_only:
        data = pd.read_csv(features_path)
        predictors = pca_predictor_columns(data)
        for classifier, tag, n_components in CONFIGURATIONS:
            model = "lr" if classifier == "lr" else "rf"
            clf_path = results_dir / f"clf_{model}_pca_{tag}.csv"
            pred_path = results_dir / f"predictions_{model}_pca_{tag}.csv"
            if clf_path.is_file() and pred_path.is_file() and not force:
                print(f"Skipping {classifier} {tag}: existing results found")
                runtime_by_config[(classifier, tag)] = None
                continue

            print(f"Start {_timestamp()} {classifier} {tag}")
            started = perf_counter()
            results = evaluate_pca_lopo(
                data,
                n_components,
                classifier=classifier,
                n_jobs=n_jobs,
                predictor_columns=predictors,
            )
            runtime = perf_counter() - started
            runtime_by_config[(classifier, tag)] = runtime
            _save_run_results(
                data, results, classifier, n_components, tag, results_dir,
            )
            print(
                f"End {_timestamp()} {classifier} {tag} "
                f"runtime_seconds={runtime:.3f}"
            )

    build_sweep_tables(results_dir, runtime_by_config, full_results_dir)
    return {"runtime_by_config": runtime_by_config}


def _read_required(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required result table: {path}")
    return pd.read_csv(path)


def build_sweep_tables(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    runtime_by_config: dict[tuple[str, str], float | None] | None = None,
    full_results_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results_dir = Path(results_dir)
    if full_results_dir is None:
        # A custom results folder is self-contained; the default layout is split.
        full_results_dir = (
            DEFAULT_FULL_RESULTS_DIR
            if results_dir == DEFAULT_RESULTS_DIR
            else results_dir
        )
    full_results_dir = Path(full_results_dir)
    runtime_by_config = dict(runtime_by_config or {})
    if not runtime_by_config:
        log_path = results_dir.parent / "logs" / "run_v2_pca_sweep.txt"
        if log_path.is_file():
            log_text = log_path.read_text(encoding="utf-8")
            for classifier, tag, runtime in re.findall(
                r"End .* (\w+) ([^\s]+) runtime_seconds=(\d+(?:\.\d+)?)",
                log_text,
            ):
                runtime_by_config[(classifier, tag)] = float(runtime)
    for tag in ("k5", "k10", "k20"):
        reused = results_dir / f"clf_lr_pca_{tag}.csv"
        if reused.is_file():
            reused_table = pd.read_csv(reused)
            if "evaluation_runtime_seconds" in reused_table:
                runtime_values = pd.to_numeric(
                    reused_table["evaluation_runtime_seconds"], errors="coerce"
                ).dropna()
                if not runtime_values.empty:
                    runtime_by_config[("lr", tag)] = float(runtime_values.iloc[0])
    rows: list[dict[str, Any]] = []
    predictions: dict[tuple[str, str], pd.DataFrame] = {}

    for model in ("lr", "rf"):
        full = _read_required(
            full_results_dir / f"clf_{model}_full_participant_metrics.csv"
        )
        full_predictions = _read_required(
            full_results_dir / f"clf_{model}_full_predictions.csv"
        )
        for _, row in full.iterrows():
            fold_predictions = full_predictions[
                full_predictions.held_out_participant == row["held_out_participant"]
            ]
            rows.append({
                "model": model,
                "representation": "full",
                "held_out_participant": row["held_out_participant"],
                "n_components": 378,
                "outer_macro_f1": row["macro_f1"],
                "outer_balanced_accuracy": row["balanced_accuracy"],
                "outer_accuracy": accuracy_score(
                    fold_predictions["activity_label_true"],
                    fold_predictions["activity_label_pred"],
                ),
                "inner_mean_score": row.get("inner_best_score", float("nan")),
                "best_params": row["best_params"],
                "runtime_seconds": "",
                "runtime_note": "not recorded per model",
            })
        predictions[(model, "full")] = full_predictions

    representations = {
        ("lr", "k5"): "pca_k5", ("lr", "k10"): "pca_k10",
        ("lr", "k20"): "pca_k20", ("lr", "v95"): "pca_v95",
        ("rf", "k5"): "pca_k5", ("rf", "k10"): "pca_k10",
        ("rf", "k20"): "pca_k20", ("rf", "v95"): "pca_v95",
    }
    for classifier, tag, n_components in CONFIGURATIONS:
        model = "lr" if classifier == "lr" else "rf"
        table = _read_required(results_dir / f"clf_{model}_pca_{tag}.csv")
        pred = _read_required(results_dir / f"predictions_{model}_pca_{tag}.csv")
        if table["held_out_participant"].nunique() != 15:
            raise ValueError(
                f"Missing held-out participant in clf_{model}_pca_{tag}.csv"
            )
        for _, row in table.iterrows():
            fitted = row.get(
                "pca_n_components_fitted",
                n_components,
            )
            runtime = runtime_by_config.get((classifier, tag), "")
            if classifier == "lr" and tag in ("k5", "k10", "k20"):
                runtime = row.get("evaluation_runtime_seconds", runtime)
            runtime_note = (
                "n_jobs=1"
                if classifier == "lr" and tag in ("k5", "k10", "k20")
                else "n_jobs=5"
            )
            rows.append({
                "model": model,
                "representation": representations[(classifier, tag)],
                "held_out_participant": row["held_out_participant"],
                "n_components": fitted,
                "outer_macro_f1": row["outer_macro_f1"],
                "outer_balanced_accuracy": row["outer_balanced_accuracy"],
                "outer_accuracy": row["outer_accuracy"],
                "inner_mean_score": row["inner_mean_score"],
                "best_params": row["best_params"],
                "runtime_seconds": runtime,
                "runtime_note": runtime_note,
            })
        predictions[(model, tag)] = pred

    sweep = pd.DataFrame(rows)
    if len(sweep) != 150:
        raise ValueError(f"Sweep table has {len(sweep)} rows; expected 150")
    if sweep["held_out_participant"].isna().any():
        raise ValueError("Sweep table contains a missing held-out participant")
    if sweep["outer_macro_f1"].isna().any():
        raise ValueError("Sweep table contains missing outer_macro_f1 values")
    sweep.to_csv(results_dir / "clf_pca_sweep.csv", index=False)

    summary_rows = []
    per_class_rows = []
    mean_full = {
        model: sweep[
            (sweep.model == model) & (sweep.representation == "full")
        ].outer_macro_f1.mean()
        for model in ("lr", "rf")
    }
    for model in ("lr", "rf"):
        for tag in ("full", "pca_k5", "pca_k10", "pca_k20", "pca_v95"):
            subset = sweep[(sweep.model == model) & (sweep.representation == tag)]
            if len(subset) != 15:
                raise ValueError(f"Missing configuration {model} {tag}")
            pred_key = (
                (model, "full") if tag == "full"
                else (model, {"pca_k5": "k5", "pca_k10": "k10",
                             "pca_k20": "k20", "pca_v95": "v95"}[tag])
            )
            pred = predictions[pred_key]
            macro = f1_score(
                pred["activity_label_true"], pred["activity_label_pred"],
                labels=ACTIVITIES, average="macro", zero_division=0,
            )
            balanced = balanced_accuracy_score(
                pred["activity_label_true"], pred["activity_label_pred"],
            )
            mean = float(subset.outer_macro_f1.mean())
            runtime_values = [
                float(value) for value in subset.runtime_seconds
                if value not in ("", None) and pd.notna(value)
            ]
            summary_rows.append({
                "model": model,
                "representation": tag,
                "mean_macro_f1": mean,
                "sd_macro_f1": float(subset.outer_macro_f1.std(ddof=1)),
                "pooled_macro_f1": float(macro),
                "pooled_balanced_accuracy": float(balanced),
                "n_components_median": float(subset.n_components.median()),
                "n_components_min": float(subset.n_components.min()),
                "n_components_max": float(subset.n_components.max()),
                "delta_vs_full": mean - mean_full[model],
                "total_runtime": max(runtime_values, default=0.0),
            })
            for activity, score in zip(
                ACTIVITIES,
                f1_score(
                    pred["activity_label_true"], pred["activity_label_pred"],
                    labels=ACTIVITIES, average=None, zero_division=0,
                ),
            ):
                per_class_rows.append({
                    "model": model,
                    "representation": tag,
                    "activity_label": activity,
                    "f1": float(score),
                })

    summary = pd.DataFrame(summary_rows)
    per_class = pd.DataFrame(per_class_rows)
    summary.to_csv(results_dir / "clf_pca_sweep_summary.csv", index=False)
    per_class.to_csv(results_dir / "clf_pca_sweep_per_class.csv", index=False)
    return sweep, summary, per_class


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P4-04 PCA sweep")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--full-results-dir", type=Path, default=None,
        help="Folder with the full-feature clf_* tables",
    )
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args(argv)
    run_sweep(
        args.features,
        args.results_dir,
        args.n_jobs,
        args.force,
        args.table_only,
        full_results_dir=args.full_results_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
