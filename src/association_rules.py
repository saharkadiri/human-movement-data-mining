"""Activity-consequent association rules with participant-grouped LOPO evaluation."""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy.stats import kruskal, spearmanr
from sklearn.model_selection import GroupKFold

from src.leakage_checks import get_predictor_columns
from src.splitting import outer_lopo_splits


LEVELS = ["low", "medium", "high"]
QUANTILES = [1 / 3, 2 / 3]
ACTIVITIES = [
    "stairs",
    "squats",
    "ball_toss",
    "cutting",
    "jump",
    "normal_walk",
    "lift_weight",
]


def discretize_with_training_quantiles(
    training_features: pd.DataFrame,
    evaluation_features: pd.DataFrame,
    feature_columns: Iterable[str],
    quantiles: Iterable[float],
    levels: Iterable[str],
    fold_number: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, ...]]]:
    feature_columns = list(feature_columns)
    quantiles = list(quantiles)
    levels = list(levels)
    if training_features.empty or evaluation_features.empty:
        raise ValueError("Training and evaluation features must be non-empty")
    if not feature_columns or len(levels) != len(quantiles) + 1:
        raise ValueError("Each quantile interval must map to exactly one category")
    missing = set(feature_columns).difference(training_features.columns)
    missing.update(set(feature_columns).difference(evaluation_features.columns))
    if missing:
        raise ValueError(f"Missing features for discretization: {sorted(missing)}")

    training_binned = pd.DataFrame(index=np.arange(len(training_features)))
    evaluation_binned = pd.DataFrame(index=np.arange(len(evaluation_features)))
    boundaries: dict[str, tuple[float, ...]] = {}
    for feature in feature_columns:
        training_values = training_features[feature].to_numpy(dtype=np.float64)
        evaluation_values = evaluation_features[feature].to_numpy(dtype=np.float64)
        if not np.isfinite(training_values).all() or not np.isfinite(evaluation_values).all():
            raise ValueError(f"Feature {feature} contains missing or non-finite values")
        cuts = np.quantile(training_values, quantiles)
        if len(cuts) != len(levels) - 1 or not np.all(np.diff(cuts) > 0):
            raise ValueError(
                f"Training quantiles do not define {len(levels)} bins for "
                f"{feature} in fold {fold_number}"
            )
        boundaries[feature] = tuple(float(cut) for cut in cuts)
        training_binned[feature] = np.asarray(levels)[
            np.digitize(training_values, cuts, right=True)
        ]
        evaluation_binned[feature] = np.asarray(levels)[
            np.digitize(evaluation_values, cuts, right=True)
        ]
    return training_binned, evaluation_binned, boundaries


def create_transaction_matrix(
    binned_features: pd.DataFrame,
    feature_columns: Iterable[str],
    levels: Iterable[str],
    activity_labels: Iterable[str] | None = None,
) -> pd.DataFrame:
    feature_columns = list(feature_columns)
    levels = list(levels)
    if not feature_columns or not levels:
        raise ValueError("At least one feature and one category are required")
    missing = set(feature_columns).difference(binned_features.columns)
    if missing:
        raise ValueError(f"Missing binned features: {sorted(missing)}")
    if binned_features.empty:
        raise ValueError("Cannot create transactions from an empty feature table")
    transactions = pd.DataFrame(
        {
            f"{feature}={level}": binned_features[feature].eq(level).to_numpy()
            for feature in feature_columns
            for level in levels
        },
        index=binned_features.index,
        dtype=bool,
    )
    if not transactions.sum(axis=1).eq(len(feature_columns)).all():
        raise ValueError("Each transaction must contain exactly one level per feature")
    if activity_labels is not None:
        activity_labels = list(activity_labels)
        if len(activity_labels) != len(binned_features):
            raise ValueError("Activity labels must align with binned feature rows")
        for activity in sorted(set(activity_labels)):
            transactions[f"activity={activity}"] = np.asarray(activity_labels) == activity
    return transactions


def mine_training_rules(
    training_transactions: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    max_len: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frequent_itemsets = fpgrowth(
        training_transactions,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    if rules.empty:
        return frequent_itemsets, pd.DataFrame()
    return frequent_itemsets, rules


def calculate_rule_metrics(
    transactions: pd.DataFrame,
    antecedent_items: Iterable[str],
    consequent_items: Iterable[str],
) -> dict[str, float | bool]:
    antecedent_items = set(antecedent_items)
    consequent_items = set(consequent_items)
    if not antecedent_items or not consequent_items:
        raise ValueError("Rule antecedent and consequent must both contain items")
    if antecedent_items & consequent_items:
        raise ValueError("Rule antecedent and consequent must not overlap")
    missing = (antecedent_items | consequent_items).difference(transactions.columns)
    if missing:
        raise ValueError(f"Rule items are missing from transactions: {sorted(missing)}")
    if transactions.empty:
        raise ValueError("Cannot evaluate a rule on an empty transaction table")

    antecedent_mask = transactions[list(antecedent_items)].all(axis=1)
    consequent_mask = transactions[list(consequent_items)].all(axis=1)
    joint_mask = antecedent_mask & consequent_mask
    n = len(transactions)
    support = float(joint_mask.sum() / n)
    antecedent_count = int(antecedent_mask.sum())
    consequent_count = int(consequent_mask.sum())
    valid = antecedent_count > 0 and consequent_count > 0
    confidence = (
        float(joint_mask.sum() / antecedent_count) if antecedent_count > 0 else np.nan
    )
    if consequent_count == 0:
        lift = np.nan
    else:
        consequent_share = consequent_count / n
        lift = float(confidence / consequent_share) if valid else np.nan
    return {
        "test_support": support,
        "test_confidence": confidence,
        "test_lift": lift,
        "valid_heldout_evaluation": bool(valid),
    }


def parse_feature(feature: str) -> dict[str, str]:
    parts = feature.split("_")
    location = next((x for x in ("thigh", "shank", "foot") if feature.startswith(x + "_")), "other")
    side = "left" if "_l_" in feature else "right" if "_r_" in feature else "other"
    sensor_type = "gyroscope" if "_gyro_" in feature else "accelerometer" if "_accel_" in feature else "other"
    if "_dominant_frequency" in feature:
        family = "dominant_frequency"
    elif "_spectral_energy" in feature:
        family = "spectral_energy"
    elif "_spectral_entropy" in feature:
        family = "spectral_entropy"
    elif "_corr_" in feature:
        family = "correlation"
    else:
        family = next(
            (suffix for suffix in ("magnitude_mean", "mean", "std", "min", "max", "range", "rms")
             if feature.endswith("_" + suffix)),
            "other",
        )
        if family == "magnitude_mean":
            family = "mean"
    return {
        "location": location,
        "side": side,
        "sensor_type": sensor_type,
        "family": family,
    }


def build_candidate_pool(data: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    predictors = get_predictor_columns(data)
    candidates: list[str] = []
    for feature in predictors:
        parsed = parse_feature(feature)
        if "magnitude" in feature and parsed["family"] in {"mean", "std", "range", "rms"}:
            candidates.append(feature)
        elif "_x_" in feature and parsed["family"] in {
            "dominant_frequency",
            "spectral_energy",
            "spectral_entropy",
        }:
            candidates.append(feature)
        elif feature.endswith("_rms") or feature.endswith("_range") or feature.endswith("_std"):
            if parsed["family"] in {"rms", "range", "std"} and (
                "_accel_" in feature or "_gyro_" in feature
            ):
                candidates.append(feature)
    candidates = sorted(set(candidates))
    balanced: list[str] = []
    for family in ("rms", "range", "std", "dominant_frequency", "spectral_energy", "spectral_entropy", "mean"):
        for location in ("thigh", "shank", "foot"):
            for side in ("left", "right"):
                for sensor in ("accelerometer", "gyroscope"):
                    matches = [
                        feature for feature in candidates
                        if parse_feature(feature)["family"] == family
                        and parse_feature(feature)["location"] == location
                        and parse_feature(feature)["side"] == side
                        and parse_feature(feature)["sensor_type"] == sensor
                    ]
                    for feature in matches[:1]:
                        if feature not in balanced:
                            balanced.append(feature)
                            if len(balanced) >= 50:
                                break
                    if len(balanced) >= 50:
                        break
                if len(balanced) >= 50:
                    break
            if len(balanced) >= 50:
                break
        if len(balanced) >= 50:
            break
    for feature in candidates:
        if len(balanced) >= 50:
            break
        if feature not in balanced:
            balanced.append(feature)
    candidates = balanced

    near_constant = []
    retained = []
    for feature in candidates:
        values = pd.to_numeric(data[feature], errors="coerce")
        if values.nunique(dropna=True) <= 1:
            near_constant.append(feature)
            continue
        if values.std(ddof=0) == 0 or not np.isfinite(values.to_numpy(dtype=float)).any():
            near_constant.append(feature)
            continue
        retained.append(feature)

    if len(retained) < 40:
        raise ValueError(f"Candidate pool has only {len(retained)} usable features")
    retained = retained[:50]

    rows = []
    for feature in retained:
        parsed = parse_feature(feature)
        rows.append({
            "feature": feature,
            **parsed,
            "definition": feature_family_definition(parsed["family"]),
            "reason_included": "Diverse location/sensor/family coverage; magnitude or X-axis preferred",
        })
    for feature in near_constant:
        parsed = parse_feature(feature)
        rows.append({
            "feature": feature,
            **parsed,
            "definition": feature_family_definition(parsed["family"]),
            "reason_included": "Near-constant on full dataset and excluded",
        })
    return retained, pd.DataFrame(rows).sort_values("feature").reset_index(drop=True)


def feature_family_definition(family: str) -> str:
    definitions = {
        "mean": "Arithmetic mean of signal samples.",
        "std": "Population standard deviation of signal samples.",
        "range": "Maximum minus minimum sample.",
        "rms": "Square root of mean squared sample value.",
        "dominant_frequency": "Frequency bin with the largest non-DC magnitude.",
        "spectral_energy": "One-sided Parseval spectral energy.",
        "spectral_entropy": "Shannon spectral entropy of the one-sided power distribution.",
        "correlation": "Pearson correlation between acceleration axes.",
    }
    return definitions.get(family, "Sensor-derived movement feature.")


def epsilon_squared(values: pd.Series, labels: pd.Series) -> float:
    groups = [values.loc[labels == label].dropna().to_numpy() for label in sorted(labels.unique())]
    if len(groups) < 2 or any(len(group) == 0 for group in groups):
        return 0.0
    if np.nanstd(values.to_numpy(dtype=float)) == 0:
        return 0.0
    try:
        statistic = float(kruskal(*groups).statistic)
    except ValueError:
        return 0.0
    n = sum(len(group) for group in groups)
    k = len(groups)
    if n <= k:
        return 0.0
    return max(0.0, (statistic - k + 1) / (n - k))


def greedy_select_features(
    training: pd.DataFrame,
    candidate_features: list[str],
    labels: pd.Series,
    n_features: int,
) -> tuple[pd.DataFrame, list[str]]:
    ranking_rows = []
    for feature in candidate_features:
        effect = epsilon_squared(training[feature], labels)
        ranking_rows.append({"feature": feature, "effect_size": effect})
    ranking = pd.DataFrame(ranking_rows).sort_values(
        ["effect_size", "feature"], ascending=[False, True]
    ).reset_index(drop=True)

    relax_family = False
    relax_location = False
    selected: list[str] = []

    def scan(allow_family_relax: bool, allow_location_relax: bool) -> list[str]:
        chosen: list[str] = []
        location_counts: dict[str, int] = {}
        family_counts: dict[str, int] = {}
        for _, row in ranking.iterrows():
            feature = row["feature"]
            parsed = parse_feature(feature)
            rho_ok = True
            for selected_feature in chosen:
                rho = spearmanr(
                    training[feature].to_numpy(dtype=float),
                    training[selected_feature].to_numpy(dtype=float),
                ).correlation
                if np.isfinite(rho) and abs(float(rho)) > 0.7:
                    rho_ok = False
                    break
            if not rho_ok:
                continue
            if (
                not allow_location_relax
                and location_counts.get(parsed["location"], 0) >= np.ceil(n_features / 2)
            ):
                continue
            if (
                not allow_family_relax
                and family_counts.get(parsed["family"], 0) >= 2
            ):
                continue
            chosen.append(feature)
            location_counts[parsed["location"]] = location_counts.get(parsed["location"], 0) + 1
            family_counts[parsed["family"]] = family_counts.get(parsed["family"], 0) + 1
            if len(chosen) >= n_features:
                break
        return chosen

    selected = scan(False, False)
    if len(selected) < n_features:
        relax_family = True
        selected = scan(True, False)
    if len(selected) < n_features:
        relax_location = True
        selected = scan(True, True)

    sensor_types = {parse_feature(feature)["sensor_type"] for feature in selected}
    if len(selected) >= n_features and not {"accelerometer", "gyroscope"}.issubset(sensor_types):
        missing = "accelerometer" if "accelerometer" not in sensor_types else "gyroscope"
        for _, row in ranking.iterrows():
            feature = row["feature"]
            if parse_feature(feature)["sensor_type"] != missing:
                continue
            if feature in selected:
                continue
            replace_index = next(
                (
                    i for i, current in enumerate(selected)
                    if parse_feature(current)["sensor_type"] not in {"accelerometer", "gyroscope"}
                ),
                None,
            )
            if replace_index is not None:
                selected[replace_index] = feature
                break

    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking["selected"] = ranking["feature"].isin(selected)
    max_rho = []
    skip_reasons = []
    for feature in ranking["feature"]:
        rhos = []
        reason = ""
        parsed = parse_feature(feature)
        for selected_feature in selected:
            rho = spearmanr(
                training[feature].to_numpy(dtype=float),
                training[selected_feature].to_numpy(dtype=float),
            ).correlation
            rhos.append(0.0 if not np.isfinite(rho) else abs(float(rho)))
        max_value = max(rhos, default=0.0)
        max_rho.append(max_value)
        if feature not in selected:
            if max_value > 0.7:
                reason = "rho>0.7"
        skip_reasons.append(reason)
    ranking["max_rho"] = max_rho
    ranking["skip_reason"] = skip_reasons
    ranking["relaxed_family_limit"] = relax_family
    ranking["relaxed_location_limit"] = relax_location
    return ranking, selected


def greedy_select_features_relaxed(
    ranking: pd.DataFrame,
    training: pd.DataFrame,
    n_features: int,
    family_limited: bool,
    location_limited: bool,
) -> list[str]:
    selected: list[str] = []
    location_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    sensor_types: set[str] = set()
    for _, row in ranking.iterrows():
        feature = row["feature"]
        parsed = parse_feature(feature)
        if any(
            abs(float(spearmanr(
                training[feature].to_numpy(dtype=float),
                training[selected_feature].to_numpy(dtype=float),
            ).correlation or 0.0)) > 0.7
            for selected_feature in selected
        ):
            continue
        if location_limited and location_counts.get(parsed["location"], 0) >= np.ceil(n_features / 2):
            continue
        if family_limited and family_counts.get(parsed["family"], 0) >= 2:
            continue
        selected.append(feature)
        location_counts[parsed["location"]] = location_counts.get(parsed["location"], 0) + 1
        family_counts[parsed["family"]] = family_counts.get(parsed["family"], 0) + 1
        sensor_types.add(parsed["sensor_type"])
        if len(selected) >= n_features:
            break
    if len(selected) < n_features:
        return selected
    if not {"accelerometer", "gyroscope"}.issubset(sensor_types):
        # Re-run from effect-size order and include the most relevant missing sensor type.
        missing = "accelerometer" if "accelerometer" not in sensor_types else "gyroscope"
        for _, row in ranking.iterrows():
            feature = row["feature"]
            if parse_feature(feature)["sensor_type"] == missing and feature not in selected:
                replace = next((x for x in selected if parse_feature(x)["sensor_type"] not in {"accelerometer", "gyroscope"}), None)
                if replace:
                    selected.remove(replace)
                selected.append(feature)
                break
    return selected


def filter_activity_rules(
    rules: pd.DataFrame,
    class_coverage: float,
    confidence: float,
    lift: float,
    activity_shares: dict[str, float],
) -> pd.DataFrame:
    if rules.empty:
        return pd.DataFrame()
    filtered = []
    for _, rule in rules.iterrows():
        antecedent_items = set(rule["antecedents"])
        consequent_items = set(rule["consequents"])
        if len(consequent_items) != 1:
            continue
        consequent = next(iter(consequent_items))
        if not consequent.startswith("activity="):
            continue
        if any(item.startswith("activity=") for item in antecedent_items):
            continue
        activity = consequent.split("=", 1)[1]
        share = activity_shares.get(activity, 0.0)
        coverage = float(rule["support"] / share) if share > 0 else np.nan
        if coverage >= class_coverage and rule["confidence"] >= confidence and rule["lift"] >= lift:
            filtered.append({
                "antecedents": antecedent_items,
                "consequents": consequent_items,
                "support": float(rule["support"]),
                "confidence": float(rule["confidence"]),
                "lift": float(rule["lift"]),
                "class_coverage": coverage,
            })
    return pd.DataFrame(filtered)


def rule_text(rule: dict | pd.Series) -> tuple[str, str, str]:
    antecedent = set(rule["antecedents"])
    consequent = set(rule["consequents"])
    antecedent_text = " AND ".join(sorted(antecedent))
    consequent_text = next(iter(consequent))
    return antecedent_text, consequent_text, f"IF {antecedent_text} THEN {consequent_text}"


def evaluate_activity_metrics(
    transactions: pd.DataFrame,
    rules: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    activities = sorted(
        column.split("=", 1)[1]
        for column in transactions.columns
        if column.startswith("activity=")
    )
    rows = []
    for activity in activities:
        activity_item = f"activity={activity}"
        activity_mask = transactions[activity_item]
        matched_masks = []
        for _, rule in rules.iterrows():
            antecedent_items = set(rule["antecedents"])
            antecedent_mask = transactions[list(antecedent_items)].all(axis=1)
            consequent = set(rule["consequents"])
            if consequent == {activity_item}:
                matched_masks.append(antecedent_mask)
        matched = (
            pd.concat(matched_masks, axis=1).any(axis=1)
            if matched_masks
            else pd.Series(False, index=transactions.index)
        )
        activity_windows = int(activity_mask.sum())
        matched_activity_windows = int((matched & activity_mask).sum())
        coverage = matched_activity_windows / activity_windows if activity_windows else np.nan
        precision = matched_activity_windows / int(matched.sum()) if int(matched.sum()) else np.nan
        rows.append({
            "activity": activity,
            "number_of_rules": sum(
                set(rule["consequents"]) == {activity_item} for _, rule in rules.iterrows()
            ),
            "coverage": coverage,
            "precision": precision,
        })
    return pd.DataFrame(rows), pd.DataFrame()


def mine_activity_rules(
    training_binned: pd.DataFrame,
    training_labels: Iterable[str],
    selected_features: list[str],
    class_coverage: float,
    confidence: float,
    lift: float,
    min_support: float = 0.005,
) -> pd.DataFrame:
    training_labels = list(training_labels)
    activity_shares = {
        activity: sum(label == activity for label in training_labels) / len(training_labels)
        for activity in sorted(set(training_labels))
    }
    transactions = create_transaction_matrix(
        training_binned,
        selected_features,
        LEVELS,
        training_labels,
    )
    _, mined = mine_training_rules(
        transactions,
        min_support=min_support,
        min_confidence=confidence,
        max_len=3,
    )
    return filter_activity_rules(
        mined,
        class_coverage=class_coverage,
        confidence=confidence,
        lift=lift,
        activity_shares=activity_shares,
    )


def inner_validation_result(
    outer_training: pd.DataFrame,
    candidate_features: list[str],
    n_features: int,
    thresholds: tuple[float, float, float],
) -> tuple[float, float, dict[str, bool]]:
    groups = outer_training["participant_id"].to_numpy()
    splits = list(GroupKFold(n_splits=3).split(outer_training, groups=groups))
    rules_per_activity = {activity: [] for activity in ACTIVITIES}
    coverage_by_activity = {}
    precision_by_activity = {}
    split_activity_rows = []
    for inner_train_indices, inner_val_indices in splits:
        inner_train = outer_training.iloc[inner_train_indices]
        inner_val = outer_training.iloc[inner_val_indices]
        _, selected = greedy_select_features(
            inner_train[candidate_features],
            candidate_features,
            inner_train["activity_label"],
            n_features,
        )
        train_binned, val_binned, _ = discretize_with_training_quantiles(
            inner_train[selected],
            inner_val[selected],
            selected,
            QUANTILES,
            LEVELS,
            fold_number=0,
        )
        rules = mine_activity_rules(
            train_binned,
            inner_train["activity_label"].tolist(),
            selected,
            thresholds[0],
            thresholds[1],
            thresholds[2],
        )
        val_transactions = create_transaction_matrix(
            val_binned,
            selected,
            LEVELS,
            inner_val["activity_label"].tolist(),
        )
        metrics, _ = evaluate_activity_metrics(val_transactions, rules)
        split_activity_rows.append(metrics.set_index("activity"))
        for _, row in metrics.iterrows():
            rules_per_activity.setdefault(row["activity"], []).append(
                int(row["number_of_rules"])
            )
    for activity in ACTIVITIES:
        activity_rows = [
            table.loc[activity] for table in split_activity_rows
            if activity in table.index
        ]
        coverage_by_activity[activity] = float(
            np.nanmean([row["coverage"] for row in activity_rows])
            if activity_rows
            else np.nan
        )
        precision_by_activity[activity] = float(
            np.nanmean([row["precision"] for row in activity_rows])
            if activity_rows
            else np.nan
        )

    mean_coverage = float(np.nanmean(list(coverage_by_activity.values())))
    mean_precision = float(np.nanmean(list(precision_by_activity.values())))
    every_activity_every_split = all(
        len(rules_per_activity.get(activity, [])) >= 3
        and all(count > 0 for count in rules_per_activity[activity])
        for activity in ACTIVITIES
    )
    return mean_coverage, mean_precision, {
        "every_activity_every_split": every_activity_every_split,
    }


def choose_inner_option(
    outer_training: pd.DataFrame,
    candidate_features: list[str],
    n_selection: bool = True,
) -> tuple[int, tuple[float, float, float], pd.DataFrame]:
    option_rows = []
    if n_selection:
        n_options = [4, 6, 8]
        threshold_options = [(0.10, 0.70, 2.0)]
    else:
        n_options = [0]
        threshold_options = list(
            itertools.product(
                [0.05, 0.10, 0.20],
                [0.60, 0.70, 0.80],
                [1.5, 2.0, 3.0],
            )
        )

    for n_features in n_options:
        for thresholds in threshold_options:
            mean_coverage, mean_precision, checks = inner_validation_result(
                outer_training,
                candidate_features,
                n_features,
                thresholds,
            )
            option_rows.append({
                "N": n_features,
                "class_coverage": thresholds[0],
                "confidence": thresholds[1],
                "lift": thresholds[2],
                "mean_val_coverage": mean_coverage,
                "mean_val_precision": mean_precision,
                "every_activity_every_split": checks["every_activity_every_split"],
            })
    options = pd.DataFrame(option_rows)
    if n_selection:
        feasible = options[
            (options["mean_val_precision"] >= 0.80)
            & options["every_activity_every_split"]
        ].copy()
        if not feasible.empty:
            top_coverage = feasible["mean_val_coverage"].max()
            feasible = feasible[
                top_coverage - feasible["mean_val_coverage"] <= 0.01
            ].sort_values("N")
            chosen = feasible.iloc[0]
            return int(chosen["N"]), (
                float(chosen["class_coverage"]),
                float(chosen["confidence"]),
                float(chosen["lift"]),
            ), options
        chosen = options.sort_values(
            ["mean_val_precision", "mean_val_coverage"],
            ascending=[False, False],
        ).iloc[0]
        return int(chosen["N"]), (
            float(chosen["class_coverage"]),
            float(chosen["confidence"]),
            float(chosen["lift"]),
        ), options

    feasible = options[
        (options["mean_val_precision"] >= 0.80)
        & options["every_activity_every_split"]
    ].copy()
    if not feasible.empty:
        top_coverage = feasible["mean_val_coverage"].max()
        feasible = feasible[
            top_coverage - feasible["mean_val_coverage"] <= 0.01
        ].copy()
        feasible["strictness"] = (
            feasible["confidence"] * 100
            + feasible["lift"] * 10
            + feasible["class_coverage"] * 100
        )
        chosen = feasible.sort_values(
            ["strictness", "confidence", "lift", "class_coverage"],
            ascending=[False, False, False, False],
        ).iloc[0]
    else:
        chosen = options.sort_values(
            ["mean_val_precision", "mean_val_coverage"],
            ascending=[False, False],
        ).iloc[0]
    return int(chosen["N"]), (
        float(chosen["class_coverage"]),
        float(chosen["confidence"]),
        float(chosen["lift"]),
    ), options


def heldout_rule_metrics(
    heldout_transactions: pd.DataFrame,
    training_transactions: pd.DataFrame,
    rule: pd.Series,
) -> dict[str, float | bool]:
    antecedent_items = set(rule["antecedents"])
    consequent_items = set(rule["consequents"])
    heldout = calculate_rule_metrics(
        heldout_transactions,
        antecedent_items,
        consequent_items,
    )
    consequent_mask = heldout_transactions[list(consequent_items)].all(axis=1)
    antecedent_mask = heldout_transactions[list(antecedent_items)].all(axis=1)
    joint_mask = consequent_mask & antecedent_mask
    if heldout_transactions.empty:
        class_coverage = np.nan
    else:
        activity = next(iter(consequent_items)).split("=", 1)[1]
        activity_share = float(
            heldout_transactions[f"activity={activity}"].mean()
        )
        class_coverage = (
            float(joint_mask.mean() / activity_share)
            if activity_share > 0
            else np.nan
        )
    return {
        "heldout_support": heldout["test_support"],
        "heldout_confidence": heldout["test_confidence"],
        "heldout_lift": heldout["test_lift"],
        "heldout_precision": (
            float(
                (heldout_transactions[list(antecedent_items)].all(axis=1)
                 & heldout_transactions[list(consequent_items)].all(axis=1)).sum()
                / heldout_transactions[list(antecedent_items)].all(axis=1).sum()
            )
            if heldout_transactions[list(antecedent_items)].all(axis=1).sum() > 0
            else np.nan
        ),
        "class_coverage": class_coverage,
        "valid_heldout": heldout["valid_heldout_evaluation"],
    }


def write_selection_plots(
    n_options: pd.DataFrame,
    threshold_options: pd.DataFrame,
    coverage: pd.DataFrame,
    feature_frequency: pd.DataFrame,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("default")

    freq = feature_frequency.sort_values("selection_percent", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(freq["feature"], freq["selection_percent"], color="#4c78a8")
    ax.invert_yaxis()
    ax.set_xlabel("Selection frequency (%)")
    ax.set_title("Feature selection frequency across LOPO folds")
    fig.tight_layout()
    fig.savefig(figures_dir / "arm_feature_selection_frequency.png", dpi=160)
    plt.close(fig)

    for metric, filename, title in [
        ("mean_val_coverage", "arm_coverage_vs_n.png", "Inner-validation coverage vs N"),
        ("mean_val_precision", "arm_precision_vs_n.png", "Inner-validation precision vs N"),
    ]:
        n_plot = n_options.groupby("N", as_index=False)[metric].mean()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(n_plot["N"], n_plot[metric], marker="o", color="#4c78a8")
        ax.set_xlabel("N selected features")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=160)
        plt.close(fig)

    if not threshold_options.empty:
        heat = threshold_options.groupby(
            ["confidence", "lift"], as_index=False
        )["mean_val_coverage"].mean()
        pivot = heat.pivot(index="confidence", columns="lift", values="mean_val_coverage")
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)), [str(x) for x in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), [str(x) for x in pivot.index])
        ax.set_xlabel("Lift")
        ax.set_ylabel("Confidence")
        ax.set_title("Threshold grid: mean validation coverage")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(figures_dir / "arm_threshold_heatmap.png", dpi=160)
        plt.close(fig)

    mean_activity = coverage[coverage["fold"] == "mean"]
    if not mean_activity.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(mean_activity))
        ax.bar(x - 0.2, mean_activity["heldout_coverage"], width=0.4, label="Coverage")
        ax.bar(x + 0.2, mean_activity["heldout_precision"], width=0.4, label="Precision")
        ax.set_xticks(x, mean_activity["activity"], rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean per-fold value")
        ax.set_title("Held-out activity coverage and precision")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "arm_activity_coverage.png", dpi=160)
        plt.close(fig)


def run_analysis(
    features: str,
    tables_dir: str,
    figures_dir: str,
    seed: int,
) -> None:
    del seed
    start = time.perf_counter()
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(features)
    candidate_features, candidate_table = build_candidate_pool(data)
    candidate_table.to_csv(tables_dir / "arm_candidate_features.csv", index=False)

    activity_shares = {
        activity: float((data["activity_label"] == activity).mean())
        for activity in sorted(data["activity_label"].dropna().unique())
    }
    outer_splits = outer_lopo_splits(data)

    ranking_rows = []
    outer_fold_rows = []
    activity_rows = []
    selection_n_rows = []
    selection_threshold_rows = []
    rules_train_rows = []

    for fold_number, (train_indices, heldout_indices) in enumerate(outer_splits, start=1):
        outer_train = data.iloc[train_indices].copy()
        heldout = data.iloc[heldout_indices].copy()
        heldout_participant = str(heldout["participant_id"].iloc[0])

        chosen_n, fixed_thresholds, n_options = choose_inner_option(
            outer_train,
            candidate_features,
            n_selection=True,
        )
        fixed_threshold_rows = n_options.copy()
        fixed_threshold_rows["fold"] = fold_number
        fixed_threshold_rows["chosen"] = (
            fixed_threshold_rows["N"].eq(chosen_n)
        )
        selection_n_rows.append(fixed_threshold_rows)

        chosen_n, chosen_thresholds, threshold_options = choose_inner_option_with_fixed_n(
            outer_train,
            candidate_features,
            chosen_n,
        )
        threshold_options["fold"] = fold_number
        threshold_options["chosen"] = (
            threshold_options["class_coverage"].eq(chosen_thresholds[0])
            & threshold_options["confidence"].eq(chosen_thresholds[1])
            & threshold_options["lift"].eq(chosen_thresholds[2])
        )
        selection_threshold_rows.append(threshold_options)

        ranking, selected = greedy_select_features(
            outer_train[candidate_features],
            candidate_features,
            outer_train["activity_label"],
            chosen_n,
        )
        ranking.insert(0, "fold", fold_number)
        ranking.insert(1, "held_out_participant", heldout_participant)
        ranking_rows.append(ranking)

        train_binned, heldout_binned, boundaries = discretize_with_training_quantiles(
            outer_train[selected],
            heldout[selected],
            selected,
            QUANTILES,
            LEVELS,
            fold_number,
        )
        train_labels = outer_train["activity_label"].tolist()
        heldout_labels = heldout["activity_label"].tolist()
        rules = mine_activity_rules(
            train_binned,
            train_labels,
            selected,
            chosen_thresholds[0],
            chosen_thresholds[1],
            chosen_thresholds[2],
        )

        heldout_transactions = create_transaction_matrix(
            heldout_binned,
            selected,
            LEVELS,
            heldout_labels,
        )
        for _, rule in rules.iterrows():
            antecedent, consequent, rule_text_value = rule_text(rule)
            heldout_metrics = heldout_rule_metrics(
                heldout_transactions,
                pd.DataFrame(),
                rule,
            )
            training_support = float(rule["support"])
            training_confidence = float(rule["confidence"])
            training_lift = float(rule["lift"])
            outer_fold_rows.append({
                "fold": fold_number,
                "held_out_participant": heldout_participant,
                "rule": rule_text_value,
                "antecedent": antecedent,
                "consequent": consequent,
                "training_support": training_support,
                "training_confidence": training_confidence,
                "training_lift": training_lift,
                "class_coverage": float(rule["class_coverage"]),
                **heldout_metrics,
            })
            rules_train_rows.append({
                "Rule": rule_text_value,
                "Antecedent": antecedent,
                "Consequent": consequent,
                "Support": training_support,
                "Confidence": training_confidence,
                "Lift": training_lift,
            })

        metrics, _ = evaluate_activity_metrics(heldout_transactions, rules)
        for _, row in metrics.iterrows():
            activity_rows.append({
                "fold": fold_number,
                "held_out_participant": heldout_participant,
                "activity": row["activity"],
                "number_of_rules": int(row["number_of_rules"]),
                "heldout_coverage": row["coverage"],
                "heldout_precision": row["precision"],
            })

    ranking_by_fold = pd.concat(ranking_rows, ignore_index=True)
    ranking_by_fold.to_csv(
        tables_dir / "arm_feature_ranking_by_fold.csv",
        index=False,
    )
    frequency = (
        ranking_by_fold.groupby("feature", as_index=False)["selected"]
        .agg(selected_count="sum", fold_count="count")
    )
    frequency["selection_percent"] = (
        100 * frequency["selected_count"] / frequency["fold_count"]
    )
    frequency.to_csv(
        tables_dir / "arm_feature_selection_frequency.csv",
        index=False,
    )

    n_selection = pd.concat(selection_n_rows, ignore_index=True)
    n_selection.to_csv(tables_dir / "arm_n_selection.csv", index=False)
    threshold_selection = pd.concat(selection_threshold_rows, ignore_index=True)
    threshold_selection.to_csv(tables_dir / "arm_threshold_selection.csv", index=False)

    rules_by_fold = pd.DataFrame(outer_fold_rows)
    rules_by_fold.to_csv(tables_dir / "arm_rules_by_fold.csv", index=False)
    if rules_train_rows:
        rules_train = pd.DataFrame(rules_train_rows).groupby(
            ["Rule", "Antecedent", "Consequent"], as_index=False
        ).agg({"Support": "mean", "Confidence": "mean", "Lift": "mean"})
        rules_train = rules_train.rename(columns={
            "Rule": "Rule",
            "Antecedent": "Antecedent",
            "Consequent": "Consequent",
            "Support": "Support",
            "Confidence": "Confidence",
            "Lift": "Lift",
        })
    else:
        rules_train = pd.DataFrame(columns=["Rule", "Antecedent", "Consequent", "Support", "Confidence", "Lift"])
    rules_train.to_csv(tables_dir / "rules_train.csv", index=False)

    if not rules_by_fold.empty:
        stability = rules_by_fold.groupby(
            ["rule", "antecedent", "consequent"], as_index=False
        ).agg(
            folds_present=("fold", "nunique"),
            mean_training_support=("training_support", "mean"),
            mean_training_confidence=("training_confidence", "mean"),
            mean_training_lift=("training_lift", "mean"),
            mean_heldout_support=("heldout_support", lambda s: s.dropna().mean()),
            mean_heldout_confidence=("heldout_confidence", lambda s: s.dropna().mean()),
            mean_heldout_lift=("heldout_lift", lambda s: s.dropna().mean()),
            mean_heldout_class_coverage=("class_coverage", lambda s: s.dropna().mean()),
            mean_heldout_precision=("heldout_precision", lambda s: s.dropna().mean()),
        )
        stability["recurrence_percent"] = 100 * stability["folds_present"] / len(outer_splits)
    else:
        stability = pd.DataFrame()
    stability.to_csv(tables_dir / "arm_rule_stability.csv", index=False)

    activity_table = pd.DataFrame(activity_rows)
    mean_activity = activity_table.groupby("activity", as_index=False).agg(
        number_of_rules=("number_of_rules", "mean"),
        heldout_coverage=("heldout_coverage", "mean"),
        heldout_precision=("heldout_precision", "mean"),
    )
    mean_activity.insert(0, "fold", "mean")
    mean_activity.insert(1, "held_out_participant", "mean")
    activity_output = pd.concat([
        activity_table,
        mean_activity,
    ], ignore_index=True)
    activity_output.to_csv(tables_dir / "arm_activity_coverage.csv", index=False)

    top_rows = []
    if not stability.empty and not rules_by_fold.empty:
        recurrent = stability[stability["folds_present"] >= 10]
        for activity in ACTIVITIES:
            activity_stability = recurrent[
                recurrent["consequent"].str.match(r"^activity=")
                & recurrent["consequent"].str.endswith(activity)
            ]
            activity_stability = activity_stability.sort_values(
                ["mean_heldout_precision", "mean_heldout_class_coverage"],
                ascending=[False, False],
            ).head(3)
            top_rows.append(activity_stability)
    top_rules = (
        pd.concat(top_rows, ignore_index=True)
        if top_rows
        else pd.DataFrame()
    )
    top_rules.to_csv(tables_dir / "arm_top_rules.csv", index=False)

    write_selection_plots(
        n_selection,
        threshold_selection,
        activity_output,
        frequency,
        figures_dir,
    )

    elapsed = time.perf_counter() - start
    print(
        f"Association rules completed: {len(outer_splits)} LOPO folds, "
        f"{len(candidate_features)} candidates, {elapsed:.1f} seconds"
    )


def choose_inner_option_with_fixed_n(
    outer_training: pd.DataFrame,
    candidate_features: list[str],
    n_features: int,
) -> tuple[int, tuple[float, float, float], pd.DataFrame]:
    threshold_options = list(
        itertools.product(
            [0.05, 0.10, 0.20],
            [0.60, 0.70, 0.80],
            [1.5, 2.0, 3.0],
        )
    )
    rows = []
    for thresholds in threshold_options:
        mean_coverage, mean_precision, checks = inner_validation_result(
            outer_training,
            candidate_features,
            n_features,
            thresholds,
        )
        rows.append({
            "N": n_features,
            "class_coverage": thresholds[0],
            "confidence": thresholds[1],
            "lift": thresholds[2],
            "mean_val_coverage": mean_coverage,
            "mean_val_precision": mean_precision,
            "every_activity_every_split": checks["every_activity_every_split"],
        })
    options = pd.DataFrame(rows)
    feasible = options[
        (options["mean_val_precision"] >= 0.80)
        & options["every_activity_every_split"]
    ].copy()
    if feasible.empty:
        chosen = options.sort_values(
            ["mean_val_precision", "mean_val_coverage"],
            ascending=[False, False],
        ).iloc[0]
    else:
        top_coverage = feasible["mean_val_coverage"].max()
        feasible = feasible[
            top_coverage - feasible["mean_val_coverage"] <= 0.01
        ].copy()
        feasible["strictness"] = (
            feasible["confidence"]
            + feasible["lift"] / 10
            + feasible["class_coverage"]
        )
        chosen = feasible.sort_values(
            ["strictness", "confidence", "lift", "class_coverage"],
            ascending=[False, False, False, False],
        ).iloc[0]
    return n_features, (
        float(chosen["class_coverage"]),
        float(chosen["confidence"]),
        float(chosen["lift"]),
    ), options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run activity-consequent association rules")
    parser.add_argument(
        "--features",
        default="data/features/features_v2.csv",
    )
    parser.add_argument(
        "--tables-dir",
        default="results/tables",
    )
    parser.add_argument(
        "--figures-dir",
        default="results/figures",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_analysis(
        args.features,
        args.tables_dir,
        args.figures_dir,
        args.seed,
    )
