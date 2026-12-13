"""Training-only threshold experiments and plots for association rules."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


THRESHOLD_METRICS = {
    "support": "mean_training_support",
    "confidence": "mean_training_confidence",
    "lift": "mean_training_lift",
}

THRESHOLD_PLOT_FILENAMES = {
    "support": "association_rules_support_threshold_selection.png",
    "confidence": "association_rules_confidence_threshold_selection.png",
    "lift": "association_rules_lift_threshold_selection.png",
}

EXPERIMENT_COLUMNS = (
    "fold",
    "threshold_name",
    "threshold",
    "selected_threshold",
    "n_rules",
    "mean_training_support",
    "mean_training_confidence",
    "mean_training_lift",
)


def build_threshold_experiment_table(
    candidate_rules: pd.DataFrame,
    *,
    fold: int,
    support_thresholds: Sequence[float],
    confidence_thresholds: Sequence[float],
    lift_thresholds: Sequence[float],
    min_support: float,
    min_confidence: float,
    min_lift: float,
) -> pd.DataFrame:
    """Measure rule count and training metrics across threshold grids for one fold."""
    metric_columns = {"support", "confidence", "lift"}
    if not candidate_rules.empty and not metric_columns.issubset(candidate_rules.columns):
        raise ValueError(
            f"Candidate rules must contain {sorted(metric_columns)}"
        )
    threshold_grids = {
        "support": (support_thresholds, min_support),
        "confidence": (confidence_thresholds, min_confidence),
        "lift": (lift_thresholds, min_lift),
    }
    for name, (thresholds, selected) in threshold_grids.items():
        values = np.asarray(thresholds, dtype=float)
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} thresholds must be a non-empty one-dimensional sequence")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} thresholds must be finite")
        if selected not in values:
            raise ValueError(f"Selected minimum {name} must appear in its threshold grid")
        if name in {"support", "confidence"} and ((values < 0).any() or (values > 1).any()):
            raise ValueError(f"{name} thresholds must be between 0 and 1")
        if name == "lift" and (values < 0).any():
            raise ValueError("lift thresholds must be non-negative")

    finite_rules = candidate_rules.copy()
    if finite_rules.empty:
        finite_rules = pd.DataFrame(columns=["support", "confidence", "lift"])
    else:
        for column in metric_columns:
            finite_rules[column] = pd.to_numeric(finite_rules[column], errors="coerce")
        finite_rules = finite_rules.loc[
            np.isfinite(finite_rules["support"])
            & np.isfinite(finite_rules["confidence"])
            & np.isfinite(finite_rules["lift"])
        ]

    rows = []
    for threshold_name, (thresholds, selected_threshold) in threshold_grids.items():
        for threshold in thresholds:
            effective_minima = {
                "support": min_support,
                "confidence": min_confidence,
                "lift": min_lift,
            }
            effective_minima[threshold_name] = float(threshold)
            retained = finite_rules.loc[
                (finite_rules["support"] >= effective_minima["support"])
                & (finite_rules["confidence"] >= effective_minima["confidence"])
                & (finite_rules["lift"] >= effective_minima["lift"])
            ]
            rows.append({
                "fold": fold,
                "threshold_name": threshold_name,
                "threshold": float(threshold),
                "selected_threshold": float(selected_threshold),
                "n_rules": int(len(retained)),
                "mean_training_support": (
                    float(retained["support"].mean()) if not retained.empty else np.nan
                ),
                "mean_training_confidence": (
                    float(retained["confidence"].mean()) if not retained.empty else np.nan
                ),
                "mean_training_lift": (
                    float(retained["lift"].mean()) if not retained.empty else np.nan
                ),
            })
    return pd.DataFrame(rows, columns=EXPERIMENT_COLUMNS)


def _aggregate_threshold_experiments(
    experiments: pd.DataFrame,
    threshold_name: str,
) -> pd.DataFrame:
    rows = experiments.loc[experiments["threshold_name"] == threshold_name]
    if rows.empty:
        return pd.DataFrame(columns=[
            "threshold",
            "selected_threshold",
            "mean_rule_count",
            "std_rule_count",
            "mean_metric",
            "std_metric",
        ])
    metric_column = THRESHOLD_METRICS[threshold_name]
    return (
        rows.groupby(["threshold", "selected_threshold"], as_index=False)
        .agg(
            mean_rule_count=("n_rules", "mean"),
            std_rule_count=("n_rules", "std"),
            mean_metric=(metric_column, "mean"),
            std_metric=(metric_column, "std"),
        )
        .sort_values("threshold")
    )


def save_threshold_selection_plots(
    experiments: pd.DataFrame,
    output_dir: str | Path = Path("results") / "figures",
) -> dict[str, Path]:
    """Save exactly one training-only selection plot for each rule threshold."""
    required = set(EXPERIMENT_COLUMNS)
    missing = required.difference(experiments.columns)
    if missing:
        raise ValueError(f"Threshold experiments are missing columns: {sorted(missing)}")
    if experiments.empty:
        raise ValueError("Threshold experiments are empty")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, Path] = {}
    labels = {
        "support": ("Minimum support", "Mean training support"),
        "confidence": ("Minimum confidence", "Mean training confidence"),
        "lift": ("Minimum lift", "Mean training lift"),
    }
    for threshold_name, filename in THRESHOLD_PLOT_FILENAMES.items():
        summary = _aggregate_threshold_experiments(experiments, threshold_name)
        if summary.empty:
            raise ValueError(f"No {threshold_name} threshold experiment rows were supplied")

        threshold_label, metric_label = labels[threshold_name]
        fig, metric_ax = plt.subplots(figsize=(8, 5))
        rule_ax = metric_ax.twinx()
        metric_ax.errorbar(
            summary["threshold"],
            summary["mean_metric"],
            yerr=summary["std_metric"].fillna(0),
            marker="o",
            capsize=4,
            color="tab:blue",
            label=metric_label,
        )
        rule_ax.plot(
            summary["threshold"],
            summary["mean_rule_count"],
            marker="s",
            linestyle="--",
            color="tab:orange",
            label="Mean retained rules",
        )
        selected_thresholds = summary["selected_threshold"].dropna().unique()
        if len(selected_thresholds) != 1:
            plt.close(fig)
            raise ValueError(
                f"{threshold_name} experiments must use one selected threshold"
            )
        metric_ax.axvline(
            selected_thresholds[0],
            color="black",
            linestyle=":",
            label=f"Selected = {selected_thresholds[0]:g}",
        )
        metric_ax.set_xlabel(threshold_label)
        metric_ax.set_ylabel(metric_label, color="tab:blue")
        rule_ax.set_ylabel("Mean retained rules", color="tab:orange")
        metric_ax.set_title(f"Training-only {threshold_name} threshold selection")
        metric_ax.grid(True, axis="y", alpha=0.3)
        handles, legend_labels = metric_ax.get_legend_handles_labels()
        rule_handles, rule_labels = rule_ax.get_legend_handles_labels()
        metric_ax.legend(handles + rule_handles, legend_labels + rule_labels)
        fig.tight_layout()
        output_path = output_dir / filename
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        output_paths[filename] = output_path
    return output_paths
