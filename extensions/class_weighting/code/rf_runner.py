from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.classifiers import RF_PARAM_GRID, make_random_forest
from src.evaluation import evaluate_classifier, load_feature_data


def run_rf_lopo() -> object:
    data = load_feature_data(ROOT / "data" / "features" / "features_v2.csv")
    return evaluate_classifier(
        data,
        clone(make_random_forest()).set_params(class_weight="balanced"),
        RF_PARAM_GRID,
        model_name="rf",
        inner_splits=5,
        scoring="f1_macro",
        scale=False,
        impute=True,
        search_jobs=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse-only", action="store_true")
    args = parser.parse_args()
    if args.parse_only:
        print("RF runner parsed successfully; no fit performed.")
        return
    result = run_rf_lopo()
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(out / "rf_weighted_predictions.csv", index=False)
    result.participant_metrics.to_csv(out / "rf_weighted_participant_metrics.csv", index=False)


if __name__ == "__main__":
    main()
