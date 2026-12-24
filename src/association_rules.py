"""Activity-consequent association rules with participant-grouped LOPO evaluation."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.leakage_checks import get_predictor_columns
from src.splitting import outer_lopo_splits


LEVELS = ["very_low", "low", "medium", "high", "very_high"]
QUANTILES = [0.2, 0.4, 0.6, 0.8]
MIN_SET_LIFT = 2.0
MAX_RULES_PER_ACTIVITY = 3
OBJECTIVE_TIE_TOLERANCE = 0.05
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
        training_bins = np.digitize(training_values, cuts, right=True)
        if np.unique(training_bins).size != len(levels):
            raise ValueError(
                f"Training quantiles do not populate {len(levels)} bins for "
                f"{feature} in fold {fold_number}"
            )
        boundaries[feature] = tuple(float(cut) for cut in cuts)
        training_binned[feature] = np.asarray(levels)[training_bins]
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
        for activity in sorted(set(ACTIVITIES).union(activity_labels)):
            transactions[f"activity={activity}"] = np.asarray(activity_labels) == activity
    return transactions


def mine_training_rules(
    training_transactions: pd.DataFrame,
    min_support: float,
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
        min_threshold=0.0,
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

    rows = []
    for feature in candidates:
        parsed = parse_feature(feature)
        rows.append({
            "feature": feature,
            **parsed,
            "definition": feature_family_definition(parsed["family"]),
            "reason_included": "Diverse location/sensor/family coverage; magnitude or X-axis preferred",
        })
    return candidates, pd.DataFrame(rows).sort_values("feature").reset_index(drop=True)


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
    missing_columns = set(candidate_features).difference(training.columns)
    if missing_columns:
        raise ValueError(f"Training data is missing candidate features: {sorted(missing_columns)}")
    if labels.index.equals(training.index) is False:
        labels = labels.reset_index(drop=True)
        training = training.reset_index(drop=True)
    if len(labels) != len(training):
        raise ValueError("Training labels must align with training feature rows")

    labels_array = labels.to_numpy()
    eligible_features: list[str] = []
    excluded_features: dict[str, str] = {}
    numeric_features: dict[str, np.ndarray] = {}
    for feature in candidate_features:
        values = pd.to_numeric(training[feature], errors="coerce").to_numpy(dtype=float)
        numeric_features[feature] = values
        finite_values = values[np.isfinite(values)]
        if not np.isfinite(values).all():
            excluded_features[feature] = "non_finite_on_training"
            continue
        if len(finite_values) < 2 or np.unique(finite_values).size <= 1:
            excluded_features[feature] = "near_constant_on_training"
            continue
        cuts = np.quantile(finite_values, QUANTILES)
        if len(cuts) != len(LEVELS) - 1 or not np.all(np.diff(cuts) > 0):
            excluded_features[feature] = "training_quantiles_not_strictly_increasing"
            continue
        training_bins = np.digitize(finite_values, cuts, right=True)
        if np.unique(training_bins).size != len(LEVELS):
            excluded_features[feature] = "training_quantiles_do_not_populate_all_bins"
            continue
        eligible_features.append(feature)
    if not eligible_features:
        raise ValueError("No candidate features remain eligible based on training data")

    labels_series = pd.Series(labels_array)
    global_effect_sizes = {
        feature: epsilon_squared(
            pd.Series(numeric_features[feature]),
            labels_series,
        )
        for feature in eligible_features
    }
    ranking = pd.DataFrame([
        {
            "feature": feature,
            "effect_size": global_effect_sizes[feature],
        }
        for feature in eligible_features
    ]).sort_values(
        ["effect_size", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    ranked_features = ranking["feature"].tolist()
    activity_counts = {
        activity: int(np.count_nonzero(labels_array == activity))
        for activity in ACTIVITIES
    }
    activity_order = sorted(
        ACTIVITIES,
        key=lambda activity: (activity_counts[activity], activity),
    )
    activity_effect_sizes: dict[str, dict[str, float]] = {}
    activity_rankings: dict[str, list[str]] = {}
    for activity in ACTIVITIES:
        binary_labels = labels_array == activity
        scores: dict[str, float] = {}
        for feature in eligible_features:
            if not binary_labels.any() or binary_labels.all():
                score = 0.0
            else:
                auc = float(roc_auc_score(binary_labels, numeric_features[feature]))
                score = abs(2.0 * auc - 1.0)
            scores[feature] = score
        activity_effect_sizes[activity] = scores
        activity_rankings[activity] = sorted(
            eligible_features,
            key=lambda feature: (
                -scores[feature],
                -global_effect_sizes[feature],
                feature,
            ),
        )

    if len(eligible_features) == 1:
        corr_matrix = np.ones((1, 1), dtype=float)
    elif len(eligible_features) == 2:
        rho = float(
            spearmanr(
                numeric_features[eligible_features[0]],
                numeric_features[eligible_features[1]],
            ).statistic
        )
        abs_rho = abs(rho) if np.isfinite(rho) else 0.0
        corr_matrix = np.array([[1.0, abs_rho], [abs_rho, 1.0]], dtype=float)
    else:
        feature_matrix = np.column_stack([
            numeric_features[feature] for feature in eligible_features
        ])
        corr_matrix = np.abs(
            np.asarray(spearmanr(feature_matrix).statistic, dtype=float)
        )
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        np.fill_diagonal(corr_matrix, 1.0)
    feature_positions = {
        feature: index for index, feature in enumerate(eligible_features)
    }

    def correlation(first: str, second: str) -> float:
        return float(
            corr_matrix[feature_positions[first], feature_positions[second]]
        )

    parsed_features = {feature: parse_feature(feature) for feature in eligible_features}

    def constraints_allow(
        feature: str,
        chosen: list[str],
        family_limited: bool,
        location_limited: bool,
    ) -> bool:
        if any(correlation(feature, selected) > 0.7 for selected in chosen):
            return False
        parsed = parsed_features[feature]
        if location_limited:
            same_location = sum(
                parsed_features[selected]["location"] == parsed["location"]
                for selected in chosen
            )
            if same_location >= np.ceil(n_features / 2):
                return False
        if family_limited:
            same_family = sum(
                parsed_features[selected]["family"] == parsed["family"]
                for selected in chosen
            )
            if same_family >= 2:
                return False
        return True

    def clique_cover_upper_bound(pool: list[str]) -> int:
        if len(pool) <= 1:
            return len(pool)
        degrees = {
            feat: sum(
                1 for other in pool if other != feat and correlation(feat, other) > 0.7
            )
            for feat in pool
        }
        groups: list[list[str]] = []
        for feat in sorted(pool, key=lambda item: (-degrees[item], item)):
            for group in groups:
                if all(correlation(feat, member) > 0.7 for member in group):
                    group.append(feat)
                    break
            else:
                groups.append([feat])
        return len(groups)

    def can_still_complete_from_pool(
        remaining: list[str],
        chosen: list[str],
        target_count: int,
        family_limited: bool,
        location_limited: bool,
        require_sensor_diversity: bool,
    ) -> bool:
        slots = target_count - len(chosen)
        if slots == 0:
            if not require_sensor_diversity:
                return True
            sensors = {parsed_features[feature]["sensor_type"] for feature in chosen}
            return {"accelerometer", "gyroscope"}.issubset(sensors)
        if len(remaining) < slots:
            return False
        selected_sensors = {
            parsed_features[feature]["sensor_type"] for feature in chosen
        }
        missing_sensors = {"accelerometer", "gyroscope"} - selected_sensors
        if require_sensor_diversity and len(missing_sensors) > slots:
            return False
        compatible = [
            feature for feature in remaining
            if constraints_allow(
                feature,
                chosen,
                family_limited,
                location_limited,
            )
        ]
        if len(compatible) < slots:
            return False
        if require_sensor_diversity and any(
            not any(
                parsed_features[feature]["sensor_type"] == missing_sensor
                for feature in compatible
            )
            for missing_sensor in missing_sensors
        ):
            return False

        if location_limited:
            location_limit = int(np.ceil(n_features / 2))
            chosen_loc_counts: dict[str, int] = {}
            for feature in chosen:
                loc = parsed_features[feature]["location"]
                chosen_loc_counts[loc] = chosen_loc_counts.get(loc, 0) + 1
            by_location: dict[str, list[str]] = {}
            for feature in compatible:
                by_location.setdefault(parsed_features[feature]["location"], []).append(
                    feature
                )
            if (
                sum(
                    min(len(feats), max(0, location_limit - chosen_loc_counts.get(loc, 0)))
                    for loc, feats in by_location.items()
                )
                < slots
            ):
                return False

        if family_limited:
            chosen_fam_counts: dict[str, int] = {}
            for feature in chosen:
                fam = parsed_features[feature]["family"]
                chosen_fam_counts[fam] = chosen_fam_counts.get(fam, 0) + 1
            by_family: dict[str, list[str]] = {}
            for feature in compatible:
                by_family.setdefault(parsed_features[feature]["family"], []).append(
                    feature
                )
            if (
                sum(
                    min(len(feats), max(0, 2 - chosen_fam_counts.get(fam, 0)))
                    for fam, feats in by_family.items()
                )
                < slots
            ):
                return False
            capped_sum = 0
            uncapped_pool: list[str] = []
            for fam, feats in by_family.items():
                cap = max(0, 2 - chosen_fam_counts.get(fam, 0))
                if len(feats) > cap and clique_cover_upper_bound(feats) > cap:
                    capped_sum += cap
                else:
                    uncapped_pool.extend(feats)
            if clique_cover_upper_bound(uncapped_pool) + capped_sum < slots:
                return False

        return clique_cover_upper_bound(compatible) >= slots

    def complete_selection(
        order: list[str],
        target_count: int,
        family_limited: bool,
        location_limited: bool,
        require_sensor_diversity: bool,
        initial_selection: list[str] | None = None,
    ) -> list[str] | None:
        if target_count < 1:
            return []
        if require_sensor_diversity and target_count < 2:
            return None

        def search(start: int, chosen: list[str]) -> list[str] | None:
            if len(chosen) == target_count:
                if not require_sensor_diversity:
                    return chosen
                sensors = {
                    parsed_features[feature]["sensor_type"] for feature in chosen
                }
                return chosen if {"accelerometer", "gyroscope"}.issubset(sensors) else None
            if not can_still_complete_from_pool(
                order[start:],
                chosen,
                target_count,
                family_limited,
                location_limited,
                require_sensor_diversity,
            ):
                return None

            slots = target_count - len(chosen)
            for position in range(start, len(order) - slots + 1):
                feature = order[position]
                if not constraints_allow(
                    feature,
                    chosen,
                    family_limited,
                    location_limited,
                ):
                    continue
                result = search(position + 1, [*chosen, feature])
                if result is not None:
                    return result
            return None

        chosen = list(initial_selection or [])
        if len(chosen) > target_count:
            return None
        return search(0, chosen)

    relaxation_levels = [(True, True), (False, True), (False, False)]

    activity_priority_order = []
    for rank_index in range(len(eligible_features)):
        for activity in activity_order:
            activity_candidates = activity_rankings[activity]
            if rank_index < len(activity_candidates):
                candidate = activity_candidates[rank_index]
                if candidate not in activity_priority_order:
                    activity_priority_order.append(candidate)
    activity_priority_order.extend(
        feature for feature in ranked_features
        if feature not in activity_priority_order
    )

    def find_activity_selection(
        target_count: int,
        family_limited: bool,
        location_limited: bool,
        require_sensor_diversity: bool,
    ) -> tuple[list[str] | None, dict[str, list[str]]]:
        assignments: dict[str, list[str]] = {}
        failed_states: set[tuple[int, frozenset[str]]] = set()

        def assign_activity(
            activity_index: int,
            chosen: list[str],
            chosen_for: dict[str, list[str]],
        ) -> tuple[list[str] | None, dict[str, list[str]]]:
            state = (activity_index, frozenset(chosen))
            if state in failed_states:
                return None, {}
            if not can_still_complete_from_pool(
                ranked_features,
                chosen,
                target_count,
                family_limited,
                location_limited,
                require_sensor_diversity,
            ):
                failed_states.add(state)
                return None, {}
            if activity_index == min(target_count, len(activity_order)):
                selected = complete_selection(
                    ranked_features,
                    target_count,
                    family_limited,
                    location_limited,
                    require_sensor_diversity,
                    chosen,
                )
                if selected is None:
                    failed_states.add(state)
                    return None, {}
                return selected, chosen_for

            activity = activity_order[activity_index]
            for feature in activity_rankings[activity]:
                if feature in chosen:
                    next_chosen_for = {
                        item: activities.copy()
                        for item, activities in chosen_for.items()
                    }
                    next_chosen_for.setdefault(feature, []).append(activity)
                    selected, selected_for = assign_activity(
                        activity_index + 1,
                        chosen,
                        next_chosen_for,
                    )
                    if selected is not None:
                        return selected, selected_for
                    continue
                if len(chosen) >= target_count or not constraints_allow(
                    feature,
                    chosen,
                    family_limited,
                    location_limited,
                ):
                    continue
                next_chosen = [*chosen, feature]
                if require_sensor_diversity:
                    sensors = {
                        parsed_features[item]["sensor_type"] for item in next_chosen
                    }
                    missing_sensors = {"accelerometer", "gyroscope"} - sensors
                    if len(missing_sensors) > target_count - len(next_chosen):
                        continue
                next_chosen_for = {
                    item: activities.copy()
                    for item, activities in chosen_for.items()
                }
                next_chosen_for.setdefault(feature, []).append(activity)
                selected, selected_for = assign_activity(
                    activity_index + 1,
                    next_chosen,
                    next_chosen_for,
                )
                if selected is not None:
                    return selected, selected_for
            failed_states.add(state)
            return None, {}

        return assign_activity(0, [], assignments)

    def find_at_count(
        target_count: int,
        require_sensor_diversity: bool,
    ) -> tuple[list[str] | None, bool, bool, dict[str, list[str]]]:
        for family_limited, location_limited in relaxation_levels:
            if (
                complete_selection(
                    ranked_features,
                    target_count,
                    family_limited,
                    location_limited,
                    require_sensor_diversity,
                )
                is None
            ):
                continue
            selected, chosen_for = find_activity_selection(
                target_count,
                family_limited,
                location_limited,
                require_sensor_diversity,
            )
            if selected is not None:
                return (
                    selected,
                    family_limited,
                    location_limited,
                    chosen_for,
                )
            selected = complete_selection(
                activity_priority_order,
                target_count,
                family_limited,
                location_limited,
                require_sensor_diversity,
            )
            if selected is not None:
                return (
                    selected,
                    family_limited,
                    location_limited,
                    {feature: ["global_fallback"] for feature in selected},
                )
        return None, False, False, {}

    selected, selected_family_limited, selected_location_limited, selected_for = find_at_count(
        n_features,
        require_sensor_diversity=True,
    )
    sensor_diversity_possible = selected is not None
    if selected is None:
        selected, selected_family_limited, selected_location_limited, selected_for = find_at_count(
            n_features,
            require_sensor_diversity=False,
        )

    if selected is None:
        for target_count in range(n_features - 1, 0, -1):
            selected, selected_family_limited, selected_location_limited, selected_for = find_at_count(
                target_count,
                require_sensor_diversity=True,
            )
            if selected is not None:
                break

    if selected is None:
        for target_count in range(n_features - 1, 0, -1):
            selected, selected_family_limited, selected_location_limited, selected_for = find_at_count(
                target_count,
                require_sensor_diversity=False,
            )
            if selected is not None:
                break
    if selected is None:
        raise ValueError("No non-constant feature can be selected under rho <= 0.7")

    sensor_diversity_met = (
        {"accelerometer", "gyroscope"}.issubset(
            {parsed_features[feature]["sensor_type"] for feature in selected}
        )
    )
    requested_feature_count_met = len(selected) == n_features

    selected_features = set(selected)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking["one_vs_rest_effect_sizes"] = [
        json.dumps({
            activity: activity_effect_sizes[activity][feature]
            for activity in ACTIVITIES
        }, sort_keys=True)
        for feature in ranking["feature"]
    ]
    ranking["activity_effect_size"] = [
        max(activity_effect_sizes[activity][feature] for activity in ACTIVITIES)
        for feature in ranking["feature"]
    ]
    ranking["chosen_for_activity"] = [
        ";".join(selected_for.get(feature, []))
        if feature in selected_features
        else ""
        for feature in ranking["feature"]
    ]
    ranking["selection_stage"] = [
        (
            "per_activity"
            if selected_for.get(feature)
            and selected_for[feature] != ["global_fallback"]
            else "global_fill"
        )
        if feature in selected_features
        else ""
        for feature in ranking["feature"]
    ]
    ranking["selected"] = ranking["feature"].isin(selected_features)
    ranking["max_rho"] = [
        max(
            (correlation(feature, item) for item in selected if item != feature),
            default=0.0,
        )
        for feature in ranking["feature"]
    ]
    selected_location_counts: dict[str, int] = {}
    selected_family_counts: dict[str, int] = {}
    for feature in selected:
        parsed = parsed_features[feature]
        selected_location_counts[parsed["location"]] = (
            selected_location_counts.get(parsed["location"], 0) + 1
        )
        selected_family_counts[parsed["family"]] = (
            selected_family_counts.get(parsed["family"], 0) + 1
        )
    location_limit = int(np.ceil(n_features / 2))
    family_relaxed = not selected_family_limited
    location_relaxed = not selected_location_limited

    def skip_reason(feature: str, max_rho: float) -> str:
        if feature in selected_features:
            return ""
        if feature in excluded_features:
            return excluded_features[feature]
        if max_rho > 0.7:
            return "rho>0.7"
        parsed = parse_feature(feature)
        if (
            not location_relaxed
            and selected_location_counts.get(parsed["location"], 0) >= location_limit
        ):
            return "location_limit"
        if (
            not family_relaxed
            and selected_family_counts.get(parsed["family"], 0) >= 2
        ):
            return "family_limit"
        if not sensor_diversity_met and parsed["sensor_type"] in {
            "accelerometer",
            "gyroscope",
        }:
            return "sensor_type_unavailable"
        return "not_selected_N"

    ranking["skip_reason"] = [
        skip_reason(feature, max_rho)
        for feature, max_rho in zip(ranking["feature"], ranking["max_rho"])
    ]
    excluded_ranking = pd.DataFrame({
        "feature": list(excluded_features),
        "effect_size": np.nan,
        "rank": np.nan,
        "selected": False,
        "max_rho": np.nan,
        "skip_reason": list(excluded_features.values()),
    })
    ranking = pd.concat([ranking, excluded_ranking], ignore_index=True)
    ranking["requested_feature_count"] = n_features
    ranking["selected_feature_count"] = len(selected)
    ranking["requested_feature_count_met"] = requested_feature_count_met
    ranking["sensor_type_diversity_possible"] = sensor_diversity_possible
    ranking["relaxed_family_limit"] = family_relaxed
    ranking["relaxed_location_limit"] = location_relaxed
    ranking["sensor_type_diversity_met"] = sensor_diversity_met
    if requested_feature_count_met and sensor_diversity_met:
        selection_status = "complete"
    elif requested_feature_count_met:
        selection_status = "sensor_diversity_unavailable"
    elif sensor_diversity_met:
        selection_status = "requested_feature_count_unavailable"
    else:
        selection_status = "feature_count_and_sensor_diversity_unavailable"
    ranking["selection_status"] = selection_status
    return ranking, selected


def filter_activity_rules(
    rules: pd.DataFrame,
    class_coverage: float,
    lift: float,
    activity_shares: dict[str, float],
) -> pd.DataFrame:
    if rules.empty:
        return pd.DataFrame()
    filtered = []
    for ant, cons, supp, conf, rule_lift in zip(
        rules["antecedents"],
        rules["consequents"],
        rules["support"],
        rules["confidence"],
        rules["lift"],
    ):
        if len(cons) != 1 or rule_lift < lift:
            continue
        consequent = next(iter(cons))
        if not consequent.startswith("activity="):
            continue
        if any(item.startswith("activity=") for item in ant):
            continue
        activity = consequent.split("=", 1)[1]
        share = activity_shares.get(activity, 0.0)
        coverage = float(supp / share) if share > 0 else np.nan
        if coverage >= class_coverage:
            filtered.append({
                "antecedents": set(ant),
                "consequents": set(cons),
                "support": float(supp),
                "confidence": float(conf),
                "lift": float(rule_lift),
                "class_coverage": coverage,
            })
    return pd.DataFrame(filtered)


def rule_text(rule: dict | pd.Series) -> tuple[str, str, str]:
    antecedent = set(rule["antecedents"])
    consequent = set(rule["consequents"])
    antecedent_text = " AND ".join(sorted(antecedent))
    consequent_text = next(iter(consequent))
    return antecedent_text, consequent_text, f"IF {antecedent_text} THEN {consequent_text}"


def select_activity_rule_set(
    rules: pd.DataFrame,
    max_rules_per_activity: int = MAX_RULES_PER_ACTIVITY,
) -> pd.DataFrame:
    """Select up to max_rules_per_activity non-overlapping-item rules per activity by training lift."""
    if rules.empty or max_rules_per_activity < 1:
        return rules.iloc[0:0].copy()

    working = rules.copy()
    if "lift" not in working.columns:
        working["lift"] = 0.0
    if "class_coverage" not in working.columns:
        working["class_coverage"] = 0.0
    working["_consequent"] = working["consequents"].apply(
        lambda items: next(iter(items)) if len(items) == 1 else ""
    )
    working["_ant_key"] = working["antecedents"].apply(
        lambda items: " AND ".join(sorted(items))
    )

    known_consequents = [f"activity={activity}" for activity in ACTIVITIES]
    extra_consequents = sorted(
        set(working["_consequent"]).difference(known_consequents) - {""}
    )
    selected_indices: list[object] = []
    for consequent_item in [*known_consequents, *extra_consequents]:
        activity_rules = working[working["_consequent"].eq(consequent_item)].sort_values(
            ["lift", "class_coverage", "_ant_key"],
            ascending=[False, False, True],
            na_position="last",
        )
        used_items: set[str] = set()
        chosen_count = 0
        for row_index, rule in activity_rules.iterrows():
            antecedent_items = set(rule["antecedents"])
            if antecedent_items & used_items:
                continue
            selected_indices.append(row_index)
            used_items.update(antecedent_items)
            chosen_count += 1
            if chosen_count >= max_rules_per_activity:
                break

    return rules.loc[selected_indices].copy()


def evaluate_activity_metrics(
    transactions: pd.DataFrame,
    rules: pd.DataFrame,
    activity_names: Iterable[str] | None = None,
    max_rules_per_activity: int = MAX_RULES_PER_ACTIVITY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    activities = (
        sorted(set(activity_names))
        if activity_names is not None
        else sorted(
            column.split("=", 1)[1]
            for column in transactions.columns
            if column.startswith("activity=")
        )
    )
    rule_sets = select_activity_rule_set(
        rules,
        max_rules_per_activity=max_rules_per_activity,
    )
    total_windows = len(transactions)
    rows = []
    for activity in activities:
        activity_item = f"activity={activity}"
        activity_mask = (
            transactions[activity_item]
            if activity_item in transactions
            else pd.Series(False, index=transactions.index)
        )
        matched_masks = []
        activity_rule_count = 0
        for _, rule in rule_sets.iterrows():
            consequent = set(rule["consequents"])
            if consequent != {activity_item}:
                continue
            activity_rule_count += 1
            antecedent_items = set(rule["antecedents"])
            antecedent_mask = transactions[list(antecedent_items)].all(axis=1)
            matched_masks.append(antecedent_mask)
        matched = (
            pd.concat(matched_masks, axis=1).any(axis=1)
            if matched_masks
            else pd.Series(False, index=transactions.index)
        )
        activity_windows = int(activity_mask.sum())
        predicted_windows = int(matched.sum())
        matched_activity_windows = int((matched & activity_mask).sum())
        coverage = (
            matched_activity_windows / activity_windows
            if activity_windows
            else np.nan
        )
        precision = (
            matched_activity_windows / predicted_windows
            if predicted_windows
            else np.nan
        )
        activity_share = (
            activity_windows / total_windows
            if total_windows > 0
            else 0.0
        )
        set_lift = (
            float(precision / activity_share)
            if activity_share > 0 and np.isfinite(precision)
            else np.nan
        )
        rows.append({
            "activity": activity,
            "number_of_rules": activity_rule_count,
            "activity_present": activity_windows > 0,
            "activity_windows": activity_windows,
            "predicted_windows": predicted_windows,
            "coverage": coverage,
            "precision": precision,
            "set_lift": set_lift,
        })
    return pd.DataFrame(rows), pd.DataFrame()


def mine_activity_rules(
    training_binned: pd.DataFrame,
    training_labels: Iterable[str],
    selected_features: list[str],
    class_coverage: float,
    lift: float,
    min_support: float = 0.002,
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
        max_len=3,
    )
    return filter_activity_rules(
        mined,
        class_coverage=class_coverage,
        lift=lift,
        activity_shares=activity_shares,
    )


def _prepare_inner_splits(
    outer_training: pd.DataFrame,
    candidate_features: list[str],
    n_features: int,
    min_support: float = 0.002,
) -> list[dict[str, object]]:
    groups = outer_training["participant_id"].to_numpy()
    splits = list(GroupKFold(n_splits=3).split(outer_training, groups=groups))
    prepared: list[dict[str, object]] = []
    for inner_train_indices, inner_val_indices in splits:
        inner_train = outer_training.iloc[inner_train_indices]
        inner_val = outer_training.iloc[inner_val_indices]
        training_counts = inner_train["activity_label"].value_counts()
        counts_dict = {
            activity: int(training_counts.get(activity, 0))
            for activity in ACTIVITIES
        }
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
        train_labels = inner_train["activity_label"].tolist()
        activity_shares = {
            activity: sum(label == activity for label in train_labels) / len(train_labels)
            for activity in sorted(set(train_labels))
        }
        train_transactions = create_transaction_matrix(
            train_binned,
            selected,
            LEVELS,
            train_labels,
        )
        _, mined = mine_training_rules(
            train_transactions,
            min_support=min_support,
            max_len=3,
        )
        val_transactions = create_transaction_matrix(
            val_binned,
            selected,
            LEVELS,
            inner_val["activity_label"].tolist(),
        )
        prepared.append({
            "training_counts": counts_dict,
            "activity_shares": activity_shares,
            "mined": mined,
            "val_transactions": val_transactions,
        })
    return prepared


def _score_prepared_inner_splits(
    prepared_splits: list[dict[str, object]],
    thresholds: tuple[float, float],
) -> tuple[float, float, dict[str, object]]:
    rules_per_activity = {activity: [] for activity in ACTIVITIES}
    set_lifts_per_activity = {activity: [] for activity in ACTIVITIES}
    training_activity_counts = {activity: [] for activity in ACTIVITIES}
    split_activity_rows = []
    for split in prepared_splits:
        training_counts = split["training_counts"]
        for activity in ACTIVITIES:
            training_activity_counts[activity].append(training_counts[activity])
        rules = filter_activity_rules(
            split["mined"],
            class_coverage=thresholds[0],
            lift=thresholds[1],
            activity_shares=split["activity_shares"],
        )
        metrics, _ = evaluate_activity_metrics(
            split["val_transactions"],
            rules,
            activity_names=ACTIVITIES,
        )
        indexed_metrics = metrics.set_index("activity")
        for activity in ACTIVITIES:
            rules_per_activity[activity].append(
                int(indexed_metrics.loc[activity, "number_of_rules"])
            )
            set_lifts_per_activity[activity].append(
                float(indexed_metrics.loc[activity, "set_lift"])
            )
        split_activity_rows.append(indexed_metrics)

    (
        mean_set_lift,
        mean_coverage,
        mean_precision,
        activities_precision_ge_060,
        activity_validation_metrics,
    ) = aggregate_inner_validation_metrics(split_activity_rows)
    every_activity_two_splits, activity_rule_diagnostics = activity_rules_feasible(
        rules_per_activity,
        training_activity_counts,
        expected_splits=len(prepared_splits),
        set_lifts_per_activity=set_lifts_per_activity,
    )
    activity_feasibility = (
        activity_rule_diagnostics.groupby("activity")["activity_rule_feasible"]
        .first()
    )
    failed_activities = activity_feasibility.index[
        ~activity_feasibility
    ].tolist()
    return mean_coverage, mean_precision, {
        "mean_val_set_lift": mean_set_lift,
        "activities_precision_ge_060": activities_precision_ge_060,
        "every_activity_two_splits": every_activity_two_splits,
        "activities_covered": int(activity_feasibility.sum()),
        "failed_activities": failed_activities,
        "precision_defined": bool(np.isfinite(mean_precision)),
        "activity_rule_diagnostics": activity_rule_diagnostics,
        "activity_validation_metrics": activity_validation_metrics,
    }


def inner_validation_result(
    outer_training: pd.DataFrame,
    candidate_features: list[str],
    n_features: int,
    thresholds: tuple[float, float],
) -> tuple[float, float, dict[str, object]]:
    prepared_splits = _prepare_inner_splits(
        outer_training,
        candidate_features,
        n_features,
    )
    return _score_prepared_inner_splits(prepared_splits, thresholds)


_DEFAULT_INNER_VALIDATION_RESULT = inner_validation_result


def mean_defined(values: Iterable[float]) -> float:
    finite_values = [
        float(value) for value in values
        if value is not None and np.isfinite(value)
    ]
    return float(np.mean(finite_values)) if finite_values else np.nan


def aggregate_inner_validation_metrics(
    split_activity_rows: list[pd.DataFrame],
) -> tuple[float, float, float, int, pd.DataFrame]:
    set_lift_by_activity = []
    coverage_by_activity = []
    precision_by_activity = []
    activities_precision_ge_060 = 0
    activity_summaries = []
    for activity in ACTIVITIES:
        all_rows = [
            table.loc[activity]
            for table in split_activity_rows
            if activity in table.index
        ]
        activity_rows = [
            row for row in all_rows if bool(row["activity_present"])
        ]

        coverages = [
            float(row["coverage"])
            for row in activity_rows
            if np.isfinite(row["coverage"])
        ]
        if coverages:
            mean_coverage = float(np.mean(coverages))
            coverage_by_activity.append(mean_coverage)
        else:
            mean_coverage = np.nan

        # Undefined precision/set_lift stay NaN and are excluded from means.
        defined_precisions = [
            float(row["precision"])
            for row in activity_rows
            if np.isfinite(row["precision"])
        ]
        defined_set_lifts = [
            float(row["set_lift"])
            for row in activity_rows
            if "set_lift" in row and np.isfinite(row["set_lift"])
        ]
        if defined_set_lifts:
            mean_set_lift = float(np.mean(defined_set_lifts))
            set_lift_by_activity.append(mean_set_lift)
        else:
            mean_set_lift = np.nan

        if activity_rows:
            if defined_precisions:
                mean_precision = float(np.mean(defined_precisions))
                precision_by_activity.append(mean_precision)
                if mean_precision >= 0.60:
                    activities_precision_ge_060 += 1
                status = "evaluable"
            else:
                mean_precision = np.nan
                status = "precision_undefined_in_all_present_splits"
        else:
            mean_precision = np.nan
            status = "non_evaluable_absent_from_all_validation_splits"

        activity_summaries.append({
            "activity": activity,
            "validation_splits_total": len(split_activity_rows),
            "validation_splits_present": len(activity_rows),
            "coverage_splits_evaluable": len(coverages),
            "precision_splits_evaluable": len(defined_precisions),
            "set_lift_splits_evaluable": len(defined_set_lifts),
            "mean_coverage": mean_coverage,
            "mean_precision": mean_precision,
            "mean_set_lift": mean_set_lift,
            "status": status,
        })

    return (
        mean_defined(set_lift_by_activity),
        mean_defined(coverage_by_activity),
        mean_defined(precision_by_activity),
        activities_precision_ge_060,
        pd.DataFrame(activity_summaries),
    )


def activity_rules_feasible(
    rules_per_activity: dict[str, list[int]],
    training_activity_counts: dict[str, list[int]],
    expected_splits: int,
    minimum_rule_splits: int = 2,
    set_lifts_per_activity: dict[str, list[float]] | None = None,
    min_set_lift: float = MIN_SET_LIFT,
) -> tuple[bool, pd.DataFrame]:
    rows = []
    for split_index in range(expected_splits):
        for activity in ACTIVITIES:
            activity_counts = training_activity_counts.get(activity, [])
            rule_counts = rules_per_activity.get(activity, [])
            set_lifts = (
                set_lifts_per_activity.get(activity, [])
                if set_lifts_per_activity is not None
                else None
            )
            training_count = (
                int(activity_counts[split_index])
                if split_index < len(activity_counts)
                else 0
            )
            rule_count = (
                int(rule_counts[split_index])
                if split_index < len(rule_counts)
                else 0
            )
            set_lift = (
                float(set_lifts[split_index])
                if set_lifts is not None and split_index < len(set_lifts)
                else np.nan
            )
            if training_count == 0:
                status = "activity_absent_from_inner_training"
                split_feasible = False
            elif rule_count == 0:
                status = "no_qualifying_rule_generated"
                split_feasible = False
            elif set_lifts is not None:
                if not np.isfinite(set_lift):
                    status = "set_lift_undefined"
                    split_feasible = False
                elif set_lift < min_set_lift:
                    status = f"set_lift_below_{min_set_lift:.2f}"
                    split_feasible = False
                else:
                    status = "feasible"
                    split_feasible = True
            else:
                status = "feasible"
                split_feasible = True
            rows.append({
                "inner_split": split_index + 1,
                "activity": activity,
                "training_windows": training_count,
                "qualifying_rule_count": rule_count,
                "validation_set_lift": set_lift,
                "split_feasible": split_feasible,
                "status": status,
            })
    diagnostics = pd.DataFrame(rows)
    diagnostics["qualifying_rule_splits"] = diagnostics.groupby(
        "activity"
    )["split_feasible"].transform(lambda flags: int(flags.sum()))
    diagnostics["minimum_required_rule_splits"] = minimum_rule_splits
    diagnostics["activity_rule_feasible"] = (
        diagnostics["qualifying_rule_splits"] >= minimum_rule_splits
    )
    return bool(
        diagnostics.groupby("activity")["activity_rule_feasible"].first().all()
    ), diagnostics


def add_option_feasibility(
    options: pd.DataFrame,
) -> pd.DataFrame:
    options = options.copy()
    has_objective = np.isfinite(options["mean_val_set_lift"])
    options["feasible"] = (
        options["every_activity_two_splits"] & has_objective
    )
    options["fallback_reason"] = np.select(
        [
            options["feasible"],
            ~options["every_activity_two_splits"],
            ~has_objective,
        ],
        [
            "feasible",
            "activity_set_lift_below_2_or_missing",
            "undefined_set_lift",
        ],
        default="feasible",
    )
    return options


def select_top_rules(stability: pd.DataFrame) -> pd.DataFrame:
    stability = stability.copy()
    if "consequent" not in stability.columns:
        stability = pd.DataFrame(columns=[
            "rule",
            "antecedent",
            "consequent",
            "folds_present",
            "recurrence_percent",
            "mean_training_lift",
            "mean_training_class_coverage",
            "mean_heldout_precision",
            "mean_heldout_class_coverage",
        ])
    if "mean_training_lift" not in stability.columns:
        stability["mean_training_lift"] = np.nan
    if "mean_training_class_coverage" not in stability.columns:
        stability["mean_training_class_coverage"] = np.nan
    if "stable" not in stability.columns:
        stability["stable"] = stability.get("folds_present", pd.Series(dtype=int)).ge(10)
    if "fallback_reason" not in stability.columns:
        stability["fallback_reason"] = ""
    top_rows = []
    for activity in ACTIVITIES:
        activity_rules = stability[
            stability["consequent"].eq(f"activity={activity}")
        ]
        stable_candidates = activity_rules[
            activity_rules["folds_present"] >= 10
        ].sort_values(
            ["mean_training_lift", "mean_training_class_coverage", "rule"],
            ascending=[False, False, True],
            na_position="last",
        ).copy()
        if not stable_candidates.empty:
            used_items: set[str] = set()
            chosen_indices = []
            for row_index, row in stable_candidates.iterrows():
                items = {
                    item.strip()
                    for item in str(row["antecedent"]).split(" AND ")
                    if item.strip()
                }
                if items & used_items:
                    continue
                chosen_indices.append(row_index)
                used_items.update(items)
                if len(chosen_indices) >= MAX_RULES_PER_ACTIVITY:
                    break
            stable_rules = stable_candidates.loc[chosen_indices].copy()
            stable_rules["stable"] = True
            stable_rules["fallback_reason"] = ""
            top_rows.append(stable_rules)
            continue
        if not activity_rules.empty:
            fallback = activity_rules.sort_values(
                [
                    "folds_present",
                    "mean_training_lift",
                    "mean_training_class_coverage",
                    "rule",
                ],
                ascending=[False, False, False, True],
                na_position="last",
            ).head(1).copy()
            fallback["stable"] = False
            fallback["fallback_reason"] = "no_rule_met_10_of_15_folds"
            top_rows.append(fallback)
            continue

        placeholder = {column: np.nan for column in stability.columns}
        placeholder.update({
            "rule": "",
            "antecedent": "",
            "consequent": f"activity={activity}",
            "folds_present": 0,
            "recurrence_percent": 0.0,
            "stable": False,
            "fallback_reason": "no_rule_generated",
        })
        top_rows.append(pd.DataFrame([placeholder]))
    return pd.concat(top_rows, ignore_index=True)


def build_item_stability(
    rules_by_fold: pd.DataFrame,
    total_folds: int,
) -> pd.DataFrame:
    columns = [
        "activity",
        "item",
        "folds_present",
        "total_folds",
        "recurrence_percent",
    ]
    if rules_by_fold.empty:
        return pd.DataFrame(columns=columns)
    item_rows = set()
    for row in rules_by_fold.itertuples(index=False):
        activity = row.consequent.split("=", 1)[1]
        for item in row.antecedent.split(" AND "):
            item_rows.add((activity, item, int(row.fold)))
    item_table = pd.DataFrame(
        sorted(item_rows),
        columns=["activity", "item", "fold"],
    ).groupby(
        ["activity", "item"],
        as_index=False,
    ).agg(folds_present=("fold", "nunique"))
    item_table["total_folds"] = total_folds
    item_table["recurrence_percent"] = (
        100 * item_table["folds_present"] / total_folds
    )
    return item_table[columns].sort_values(
        ["activity", "folds_present", "item"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def _build_option_row(
    n_features: int,
    thresholds: tuple[float, float],
    mean_coverage: float,
    mean_precision: float,
    checks: dict[str, object],
) -> dict[str, object]:
    return {
        "N": n_features,
        "class_coverage": thresholds[0],
        "lift": thresholds[1],
        "mean_val_set_lift": checks["mean_val_set_lift"],
        "mean_val_coverage": mean_coverage,
        "mean_val_precision": mean_precision,
        "activities_precision_ge_060": checks["activities_precision_ge_060"],
        "every_activity_two_splits": checks["every_activity_two_splits"],
        "activities_covered": checks["activities_covered"],
        "failed_activities": json.dumps(checks["failed_activities"]),
        "activity_rule_diagnostics": checks[
            "activity_rule_diagnostics"
        ].to_json(orient="records"),
        "activity_validation_metrics": checks[
            "activity_validation_metrics"
        ].to_json(orient="records"),
    }


def _select_from_options(
    options: pd.DataFrame,
    n_selection: bool,
) -> pd.Series:
    feasible = options[options["feasible"]].copy()
    if not feasible.empty:
        top_objective = feasible["mean_val_set_lift"].max()
        candidates = feasible[
            top_objective - feasible["mean_val_set_lift"] <= OBJECTIVE_TIE_TOLERANCE
        ].copy()
        if n_selection:
            sort_columns = [c for c in ("N", "lift", "class_coverage") if c in candidates.columns]
            ascending = [c == "N" for c in sort_columns]
        else:
            sort_columns = ["lift", "class_coverage"]
            ascending = [False, False]
        return candidates.sort_values(
            sort_columns,
            ascending=ascending,
            na_position="last",
        ).iloc[0]
    return choose_fallback_option(options, n_selection=n_selection)


def choose_inner_option(
    outer_training: pd.DataFrame,
    candidate_features: list[str],
    n_selection: bool = True,
    split_cache: dict[int, list[dict[str, object]]] | None = None,
) -> tuple[int, tuple[float, float], pd.DataFrame]:
    option_rows = []
    if n_selection:
        n_options = [7, 9, 11]
        threshold_options = [(0.10, 2.5)]
    else:
        n_options = [0]
        threshold_options = list(
            itertools.product(
                [0.05, 0.10, 0.20],
                [2.0, 2.5, 3.0],
            )
        )

    use_cache = inner_validation_result is _DEFAULT_INNER_VALIDATION_RESULT
    cache = split_cache if split_cache is not None else {}
    for n_features in n_options:
        if use_cache and n_features not in cache:
            cache[n_features] = _prepare_inner_splits(
                outer_training,
                candidate_features,
                n_features,
            )
        for thresholds in threshold_options:
            if use_cache:
                mean_coverage, mean_precision, checks = _score_prepared_inner_splits(
                    cache[n_features],
                    thresholds,
                )
            else:
                mean_coverage, mean_precision, checks = inner_validation_result(
                    outer_training,
                    candidate_features,
                    n_features,
                    thresholds,
                )
            option_rows.append(
                _build_option_row(
                    n_features,
                    thresholds,
                    mean_coverage,
                    mean_precision,
                    checks,
                )
            )
    options = add_option_feasibility(pd.DataFrame(option_rows))
    chosen = _select_from_options(options, n_selection=n_selection)
    return int(chosen["N"]), (
        float(chosen["class_coverage"]),
        float(chosen["lift"]),
    ), options


def choose_fallback_option(
    options: pd.DataFrame,
    n_selection: bool,
) -> pd.Series:
    if options.empty:
        raise ValueError("Cannot choose a fallback from an empty option table")

    best_activity_count = options["activities_covered"].max()
    candidates = options.loc[
        options["activities_covered"].eq(best_activity_count)
    ].copy()
    finite_objective = candidates[np.isfinite(candidates["mean_val_set_lift"])]
    if not finite_objective.empty:
        best_objective = finite_objective["mean_val_set_lift"].max()
        candidates = candidates[
            np.isfinite(candidates["mean_val_set_lift"])
            & (best_objective - candidates["mean_val_set_lift"] <= OBJECTIVE_TIE_TOLERANCE)
        ]

    if n_selection:
        sort_columns = [c for c in ("N", "lift", "class_coverage") if c in candidates.columns]
        ascending = [c == "N" for c in sort_columns]
    else:
        sort_columns = ["lift", "class_coverage"]
        ascending = [False, False]
    return candidates.sort_values(
        sort_columns,
        ascending=ascending,
        na_position="last",
    ).iloc[0]


def heldout_rule_metrics(
    heldout_transactions: pd.DataFrame,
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
        heldout_class_coverage = np.nan
    else:
        activity = next(iter(consequent_items)).split("=", 1)[1]
        activity_share = float(
            heldout_transactions[f"activity={activity}"].mean()
        )
        heldout_class_coverage = (
            float(joint_mask.mean() / activity_share)
            if activity_share > 0
            else np.nan
        )
    return {
        "heldout_support": heldout["test_support"],
        "heldout_confidence": heldout["test_confidence"],
        "heldout_lift": heldout["test_lift"],
        "heldout_precision": heldout["test_confidence"],
        "heldout_class_coverage": heldout_class_coverage,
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
        heat_col = (
            "mean_val_set_lift"
            if "mean_val_set_lift" in threshold_options.columns
            else "mean_val_coverage"
        )
        heat = threshold_options.groupby(
            ["class_coverage", "lift"], as_index=False
        )[heat_col].mean()
        pivot = heat.pivot(
            index="class_coverage",
            columns="lift",
            values=heat_col,
        )
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pivot.columns)), [str(x) for x in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), [str(x) for x in pivot.index])
        ax.set_xlabel("Lift")
        ax.set_ylabel("Class coverage")
        ax.set_title(f"Threshold grid: {heat_col.replace('_', ' ')}")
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

        split_cache: dict[int, list[dict[str, object]]] = {}
        chosen_n, fixed_thresholds, n_options = choose_inner_option(
            outer_train,
            candidate_features,
            n_selection=True,
            split_cache=split_cache,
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
            split_cache=split_cache,
        )
        threshold_options["fold"] = fold_number
        threshold_options["chosen"] = (
            threshold_options["class_coverage"].eq(chosen_thresholds[0])
            & threshold_options["lift"].eq(chosen_thresholds[1])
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
                "training_class_coverage": float(rule["class_coverage"]),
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
                "heldout_set_lift": row["set_lift"],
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
    build_item_stability(rules_by_fold, len(outer_splits)).to_csv(
    tables_dir / "arm_item_stability.csv",
    index=False,
    )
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
            mean_training_class_coverage=("training_class_coverage", "mean"),
            mean_heldout_support=("heldout_support", lambda s: s.dropna().mean()),
            mean_heldout_confidence=("heldout_confidence", lambda s: s.dropna().mean()),
            mean_heldout_lift=("heldout_lift", lambda s: s.dropna().mean()),
            mean_heldout_class_coverage=("heldout_class_coverage", lambda s: s.dropna().mean()),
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
        heldout_set_lift=("heldout_set_lift", "mean"),
    )
    mean_activity.insert(0, "fold", "mean")
    mean_activity.insert(1, "held_out_participant", "mean")
    activity_output = pd.concat([
        activity_table,
        mean_activity,
    ], ignore_index=True)
    activity_output.to_csv(tables_dir / "arm_activity_coverage.csv", index=False)

    top_rules = select_top_rules(stability)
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
    split_cache: dict[int, list[dict[str, object]]] | None = None,
) -> tuple[int, tuple[float, float], pd.DataFrame]:
    threshold_options = list(
        itertools.product(
            [0.05, 0.10, 0.20],
            [2.0, 2.5, 3.0],
        )
    )
    use_cache = inner_validation_result is _DEFAULT_INNER_VALIDATION_RESULT
    cache = split_cache if split_cache is not None else {}
    if use_cache and n_features not in cache:
        cache[n_features] = _prepare_inner_splits(
            outer_training,
            candidate_features,
            n_features,
        )
    rows = []
    for thresholds in threshold_options:
        if use_cache:
            mean_coverage, mean_precision, checks = _score_prepared_inner_splits(
                cache[n_features],
                thresholds,
            )
        else:
            mean_coverage, mean_precision, checks = inner_validation_result(
                outer_training,
                candidate_features,
                n_features,
                thresholds,
            )
        rows.append(
            _build_option_row(
                n_features,
                thresholds,
                mean_coverage,
                mean_precision,
                checks,
            )
        )
    options = add_option_feasibility(pd.DataFrame(rows))
    chosen = _select_from_options(options, n_selection=False)
    return n_features, (
        float(chosen["class_coverage"]),
        float(chosen["lift"]),
    ), options


def diagnose_training_antecedents(
    training_features: pd.DataFrame,
    training_labels: Iterable[str],
    candidate_features: list[str],
    quantiles: Iterable[float],
    levels: Iterable[str],
    fold_number: int,
    held_out_participant: str = "",
) -> list[dict[str, object]]:
    labels = np.asarray(list(training_labels))
    if len(labels) != len(training_features):
        raise ValueError("Training labels must align with training feature rows")
    if training_features.empty:
        raise ValueError("Cannot diagnose antecedents on empty training data")

    feature_items: list[tuple[str, list[tuple[str, int]]]] = []
    quantiles = list(quantiles)
    levels = list(levels)
    for feature in candidate_features:
        if feature not in training_features:
            raise ValueError(f"Training data is missing candidate feature: {feature}")
        values = pd.to_numeric(
            training_features[feature], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            continue
        cuts = np.quantile(values, quantiles)
        if len(cuts) != len(levels) - 1 or not np.all(np.diff(cuts) > 0):
            continue
        bin_indices = np.digitize(values, cuts, right=True)
        if np.unique(bin_indices).size != len(levels):
            continue
        items = []
        for bin_index, level in enumerate(levels):
            packed_mask = np.packbits(
                bin_indices == bin_index,
                bitorder="little",
            ).tobytes()
            items.append((
                f"{feature}={level}",
                int.from_bytes(packed_mask, byteorder="little"),
            ))
        feature_items.append((feature, items))

    activity_masks = {}
    activity_counts = {}
    for activity in ACTIVITIES:
        mask = np.packbits(labels == activity, bitorder="little").tobytes()
        activity_masks[activity] = int.from_bytes(mask, byteorder="little")
        activity_counts[activity] = int(np.count_nonzero(labels == activity))

    best = {
        activity: {
            "best_lift": -np.inf,
            "best_lift_antecedent": "",
            "best_lift_confidence": np.nan,
            "best_lift_class_coverage": np.nan,
            "best_confidence_at_coverage_0.05": -np.inf,
            "best_confidence_antecedent": "",
            "best_confidence_lift": np.nan,
            "best_confidence_class_coverage": np.nan,
            "any_lift_3_and_coverage_0.05": False,
        }
        for activity in ACTIVITIES
    }

    def evaluate_antecedent(antecedent: str, mask: int) -> None:
        antecedent_count = mask.bit_count()
        if antecedent_count == 0:
            return
        for activity in ACTIVITIES:
            activity_count = activity_counts[activity]
            if activity_count == 0:
                continue
            joint_count = (mask & activity_masks[activity]).bit_count()
            coverage = joint_count / activity_count
            if coverage < 0.05:
                continue
            confidence = joint_count / antecedent_count
            lift = confidence / (activity_count / len(labels))
            result = best[activity]
            if (
                lift > result["best_lift"]
                or (
                    lift == result["best_lift"]
                    and antecedent < result["best_lift_antecedent"]
                )
            ):
                result.update({
                    "best_lift": lift,
                    "best_lift_antecedent": antecedent,
                    "best_lift_confidence": confidence,
                    "best_lift_class_coverage": coverage,
                })
            if (
                confidence > result["best_confidence_at_coverage_0.05"]
                or (
                    confidence == result["best_confidence_at_coverage_0.05"]
                    and antecedent < result["best_confidence_antecedent"]
                )
            ):
                result.update({
                    "best_confidence_at_coverage_0.05": confidence,
                    "best_confidence_antecedent": antecedent,
                    "best_confidence_lift": lift,
                    "best_confidence_class_coverage": coverage,
                })
            if lift >= 3.0:
                result["any_lift_3_and_coverage_0.05"] = True

    for feature_index, (feature, items) in enumerate(feature_items):
        for item, item_mask in items:
            evaluate_antecedent(item, item_mask)
        for other_feature, other_items in feature_items[feature_index + 1:]:
            if other_feature == feature:
                continue
            for item, item_mask in items:
                for other_item, other_mask in other_items:
                    antecedent = " AND ".join(sorted((item, other_item)))
                    evaluate_antecedent(antecedent, item_mask & other_mask)

    rows = []
    for activity in ACTIVITIES:
        result = best[activity]
        best_lift = (
            float(result["best_lift"])
            if np.isfinite(result["best_lift"])
            else np.nan
        )
        best_confidence = (
            float(result["best_confidence_at_coverage_0.05"])
            if np.isfinite(result["best_confidence_at_coverage_0.05"])
            else np.nan
        )
        rows.append({
            "fold": fold_number,
            "held_out_participant": held_out_participant,
            "activity": activity,
            "binning": "quintiles" if len(levels) == 5 else "tertiles",
            "binned_feature_count": len(feature_items),
            "best_lift_antecedent": result["best_lift_antecedent"] or np.nan,
            "best_lift": best_lift,
            "best_lift_confidence": result["best_lift_confidence"],
            "best_lift_class_coverage": result["best_lift_class_coverage"],
            "best_confidence_antecedent": (
                result["best_confidence_antecedent"] or np.nan
            ),
            "best_confidence_at_coverage_0.05": best_confidence,
            "best_confidence_lift": result["best_confidence_lift"],
            "best_confidence_class_coverage": (
                result["best_confidence_class_coverage"]
            ),
            "any_lift_3_and_coverage_0.05": result[
                "any_lift_3_and_coverage_0.05"
            ],
        })
    return rows


def summarize_rule_diagnostic(
    diagnostic: pd.DataFrame,
    required_folds: int = 12,
) -> tuple[pd.DataFrame, str, dict[str, int]]:
    del required_folds
    summary = diagnostic.groupby(
        ["activity", "binning"],
        as_index=False,
    ).agg(
        median_best_lift=("best_lift", "median"),
        median_best_confidence_at_coverage_005=(
            "best_confidence_at_coverage_0.05",
            "median",
        ),
        folds_reaching_lift_3_and_coverage_005=(
            "any_lift_3_and_coverage_0.05",
            "sum",
        ),
        fold_count=("fold", "nunique"),
    )
    pivoted = summary.pivot(
        index="activity",
        columns="binning",
        values="median_best_confidence_at_coverage_005",
    )
    quintile_vals = pivoted.get("quintiles", pd.Series(dtype=float))
    tertile_vals = pivoted.get("tertiles", pd.Series(dtype=float))
    both_valid = quintile_vals.notna() & tertile_vals.notna()
    activity_counts = {
        "tertiles": int((tertile_vals[both_valid] > quintile_vals[both_valid]).sum()),
        "quintiles": int((quintile_vals[both_valid] > tertile_vals[both_valid]).sum()),
    }
    chosen_binning = (
        "quintiles"
        if activity_counts["quintiles"] > activity_counts["tertiles"]
        else "tertiles"
    )
    return summary, chosen_binning, activity_counts


def run_diagnostic(
    features: str,
    tables_dir: str,
) -> tuple[pd.DataFrame, str, dict[str, int]]:
    data = pd.read_csv(features)
    candidate_features, _ = build_candidate_pool(data)
    outer_splits = outer_lopo_splits(data)
    diagnostic_rows = []
    schemes = (
        ("tertiles", [1 / 3, 2 / 3], ["low", "medium", "high"]),
        (
            "quintiles",
            [0.2, 0.4, 0.6, 0.8],
            ["very_low", "low", "medium", "high", "very_high"],
        ),
    )
    for fold_number, (train_indices, heldout_indices) in enumerate(
        outer_splits,
        start=1,
    ):
        training = data.iloc[train_indices]
        held_out_participant = str(
            data.iloc[heldout_indices]["participant_id"].iloc[0]
        )
        for _, quantiles, levels in schemes:
            diagnostic_rows.extend(
                diagnose_training_antecedents(
                    training[candidate_features],
                    training["activity_label"],
                    candidate_features,
                    quantiles,
                    levels,
                    fold_number,
                    held_out_participant,
                )
            )

    diagnostic = pd.DataFrame(diagnostic_rows)
    summary, chosen_binning, activity_counts = summarize_rule_diagnostic(diagnostic)
    tables_path = Path(tables_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    diagnostic.to_csv(
        tables_path / "arm_diagnostic_best_rules.csv",
        index=False,
    )
    summary.to_csv(
        tables_path / "arm_diagnostic_summary.csv",
        index=False,
    )
    print(summary.to_string(index=False))
    print(
        f"Binning decision: {chosen_binning}; activities with higher median best "
        f"confidence at class_coverage >= 0.05: tertiles={activity_counts['tertiles']}, "
        f"quintiles={activity_counts['quintiles']}"
    )
    return summary, chosen_binning, activity_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run activity-consequent association rules")
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Compare training-only tertile and quintile antecedent diagnostics",
    )
    parser.add_argument(
        "--features",
        default="data/features/features_v2.csv",
    )
    parser.add_argument(
        "--tables-dir",
        default="results/association_rules",
    )
    parser.add_argument(
        "--figures-dir",
        default="results/association_rules",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.diagnose:
        run_diagnostic(args.features, args.tables_dir)
    else:
        run_analysis(
            args.features,
            args.tables_dir,
            args.figures_dir,
            args.seed,
        )
