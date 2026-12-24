"""Report figures built from saved result tables only (no model is fitted here)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
REPORT_DIR = RESULTS / "figures" / "report"

ACTIVITIES = [
    "ball_toss", "cutting", "jump", "lift_weight", "normal_walk", "squats", "stairs",
]
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "report_blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
)


def _style(ax: plt.Axes, grid: str | None = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)


def _chance(ax: plt.Axes, axis: str = "y") -> None:
    line = ax.axhline if axis == "y" else ax.axvline
    line(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)


def save_figure(figure: Figure, name: str, directory: Path = REPORT_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path


def confusion_figure() -> Figure:
    """Row-normalised pooled LOPO confusion matrices, with window counts."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True, layout="constrained")
    for ax, model, title in zip(axes, ("lr", "rf"), ("Logistic Regression", "Random Forest")):
        table = pd.read_csv(RESULTS / "classification" / f"clf_{model}_full_predictions.csv")
        counts = pd.crosstab(
            table["activity_label_true"], table["activity_label_pred"]
        ).reindex(index=ACTIVITIES, columns=ACTIVITIES, fill_value=0).to_numpy()
        share = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for row, column in np.ndindex(counts.shape):
            if counts[row, column]:
                ax.text(
                    column, row, f"{counts[row, column]:,}", ha="center", va="center",
                    fontsize=9, color="white" if share[row, column] > 0.5 else INK,
                )
        _style(ax, grid=None)
        ax.set_xticks(range(7), ACTIVITIES, rotation=40, ha="right")
        ax.set_yticks(range(7), ACTIVITIES)
        ax.set_xlabel("Predicted activity")
        ax.set_title(title)
    axes[0].set_ylabel("True activity")
    figure.colorbar(image, ax=axes, label="Share of the true activity", shrink=0.8)
    figure.suptitle("Pooled confusion matrices on unseen participants (window counts)", color=INK)
    return figure


def pca_variance_figure() -> Figure:
    table = pd.read_csv(RESULTS / "pca" / "pca_explained_variance_lopo.csv")
    grouped = table.groupby("component")["cumulative_explained_variance"]
    mean, low, high = grouped.mean(), grouped.min(), grouped.max()
    n95 = int(table.drop_duplicates("held_out_participant")["components_to_95_percent"].median())
    figure, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.fill_between(mean.index, low, high, color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(mean.index, mean, color=BLUE, linewidth=2)
    ax.axhline(0.95, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.plot(n95, mean.loc[n95], "o", color=BLUE, markersize=9, markeredgecolor="white")
    ax.annotate(f"95% at {n95} components (median)", (n95, mean.loc[n95]),
                xytext=(12, -18), textcoords="offset points", color=INK)
    _style(ax)
    ax.set_xlim(0, 378)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA explained variance (mean and range over 15 training folds)")
    return figure


def pca_sweep_figure() -> Figure:
    table = pd.read_csv(RESULTS / "pca" / "clf_pca_sweep_summary.csv")
    order = ["pca_k5", "pca_k10", "pca_k20", "pca_v95", "full"]
    labels = ["k = 5", "k = 10", "k = 20", "95% variance", "All 378 features"]
    figure, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for shift, model, name, color in ((-0.08, "lr", "Logistic Regression", BLUE),
                                      (0.08, "rf", "Random Forest", ORANGE)):
        rows = table[table["model"].eq(model)].set_index("representation").loc[order]
        ax.errorbar(np.arange(5) + shift, rows["mean_macro_f1"], yerr=rows["sd_macro_f1"],
                    fmt="o", color=color, markersize=8, linewidth=1.5, capsize=3, label=name)
    _style(ax)
    ax.set_xticks(range(5), labels)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Macro-F1 per participant")
    ax.set_title("Classification with PCA (mean and SD over 15 participants)")
    ax.legend(frameon=False, loc="lower right")
    return figure


def clustering_figure() -> Figure:
    table = pd.read_csv(RESULTS / "clustering" / "clustering_stability.csv")
    choice = pd.read_csv(RESULTS / "clustering" / "clustering_stability_choice.csv").iloc[0]
    k = int(choice["chosen_k"])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    axes[0].errorbar(table["k"], table["silhouette_mean"], yerr=table["silhouette_std"],
                     color=BLUE, marker="o", markersize=7, linewidth=2, capsize=3)
    axes[0].set_ylabel("Silhouette (mean and SD)")
    axes[0].set_title("Cluster separation")
    axes[1].plot(table["k"], table["resampling_ari_p05"], color=BLUE, marker="o",
                 markersize=7, linewidth=2)
    limit = float(choice["threshold_resampling_ari_p05"])
    axes[1].axhline(limit, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    axes[1].text(12, limit + 0.015, f"required {limit:.2f}", ha="right", color=MUTED)
    axes[1].set_ylabel("ARI, 5th percentile")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Stability when participants are resampled")
    for ax, column in zip(axes, ("silhouette_mean", "resampling_ari_p05")):
        value = float(table.set_index("k").loc[k, column])
        ax.plot(k, value, "o", color=ORANGE, markersize=11, markeredgecolor="white",
                zorder=5, label=f"selected k = {k}")
        ax.legend(frameon=False, loc="upper right" if column == "silhouette_mean" else "lower left")
        ax.set_xlabel("Number of clusters k")
        ax.set_xticks(table["k"].astype(int))
        _style(ax)
    return figure


def top_rules_figure() -> Figure:
    table = pd.read_csv(RESULTS / "association_rules" / "rules_stability.csv")
    table = table.sort_values("mean_heldout_lift")
    labels = [
        f"{row.activity}\n" + row.antecedent.replace(" AND ", "\nAND ")
        for row in table.itertuples()
    ]
    figure, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    bars = ax.barh(labels, table["mean_heldout_lift"], height=0.4, color=BLUE)
    ax.bar_label(bars, fmt="%.1f", padding=4, color=INK)
    ax.axvline(1, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    _style(ax, grid="x")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_xlabel("Mean lift on unseen participants (dashed line: 1 = no association)")
    ax.set_title("Selected stable rule for each activity")
    return figure


def _paired_dots(ax, labels, first, second, names) -> None:
    y = np.arange(len(labels))
    ax.hlines(y, np.minimum(first, second), np.maximum(first, second), color=AXIS, linewidth=2)
    for values, name, color in ((first, names[0], BLUE), (second, names[1], ORANGE)):
        ax.plot(values, y, "o", color=color, markersize=9, markeredgecolor="white", label=name)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    _style(ax, grid="x")


def external_classification_figure() -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
    folder = RESULTS / "external_validation" / "classification"
    for ax, model, title in zip(axes, ("lr", "rf"), ("Logistic Regression", "Random Forest")):
        new, returning = (
            pd.read_csv(folder / f"activity_metrics_{model}_{group}.csv")
            .set_index("activity").loc[ACTIVITIES, "f1"].to_numpy()
            for group in ("new", "returning")
        )
        _paired_dots(ax, ACTIVITIES, new, returning,
                     ("New participants (7)", "Returning participants (3)"))
        ax.set_xlim(0.4, 1.02)
        ax.set_xlabel("Pooled F1")
        ax.set_title(title)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                  ncol=2, frameon=False)
    return figure


def external_novelty_figure(setting: str = "PCA error 95%") -> Figure:
    table = pd.read_csv(RESULTS / "external_validation" / "novelty" / "summary.csv")
    rows = table[table["setting"].eq(setting) & table["group"].eq("NEW")
                 & table["activity"].ne("all new activities")].sort_values("auroc_mean")
    figure, ax = plt.subplots(figsize=(8, 6.5), layout="constrained")
    errors = np.vstack([rows["auroc_mean"] - rows["auroc_ci95_low"],
                        rows["auroc_ci95_high"] - rows["auroc_mean"]])
    ax.errorbar(rows["auroc_mean"], rows["activity"], xerr=errors, fmt="o", color=BLUE,
                markersize=8, linewidth=1.5, capsize=3)
    _chance(ax, axis="x")
    _style(ax, grid="x")
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUROC, mean and 95% CI over 7 new participants (dashed: chance)")
    ax.set_title(f"Detection of the 19 new activities ({setting})")
    return figure


def similarity_figure(setting: str = "PCA error 95%") -> Figure:
    table = pd.read_csv(
        RESULTS / "external_validation" / "similarity_analysis" / "activity_similarity.csv"
    )
    figure, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    y = table[f"AUROC {setting}"]
    ax.plot(table["distance_ratio"], y, "o", color=BLUE, markersize=9, markeredgecolor="white")
    # Labels alternate sides where neighbours would collide.
    left = {"walk_backward", "curb_down", "sit_to_stand", "push", "poses", "side_shuffle",
            "lunges", "step_ups"}
    for row, value in zip(table.itertuples(), y):
        if row.activity in {"curb_up", "dynamic_walk"}:
            ax.annotate(row.activity, (row.distance_ratio, value), xytext=(0, -9),
                        textcoords="offset points", ha="center", va="top", fontsize=9, color=INK)
            continue
        side = row.activity in left
        ax.annotate(row.activity, (row.distance_ratio, value), xytext=(-8 if side else 8, 0),
                    textcoords="offset points", ha="right" if side else "left",
                    va="center", fontsize=9, color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    _chance(ax)
    _style(ax)
    ax.set_xlim(0.7, 1.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Distance to the nearest known activity (ratio, 1 = typical known window)")
    ax.set_ylabel(f"AUROC ({setting}, dashed: chance)")
    ax.set_title("New activities far from the known ones are easier to detect (post hoc)")
    return figure


def multiwindow_figure() -> Figure:
    table = pd.read_csv(PROJECT_ROOT / "extensions" / "multiwindow_novelty" / "results"
                        / "summary_metrics_m1_m5.csv")
    table = table[table["activity"].eq("all_activities")]
    settings = ["if_full", "if_pca95", "pca_error_95", "pca_error_k20"]
    labels = ["IF full", "IF PCA 95%", "PCA error 95%", "PCA error k=20"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("auroc", "sensitivity"),
                                 ("Mean AUROC", "Mean sensitivity")):
        pivot = table[table["metric"].eq(metric)].pivot(
            index="setting", columns="m", values="mean").loc[settings]
        _paired_dots(ax, labels, pivot[1].to_numpy(), pivot[5].to_numpy(),
                     ("1 window (m = 1)", "5 windows (m = 5)"))
        ax.set_xlabel(title)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                  ncol=2, frameon=False)
    return figure


def class_weight_figure() -> Figure:
    table = pd.read_csv(PROJECT_ROOT / "extensions" / "class_weighting" / "results"
                        / "pooled_activity_metrics.csv")
    pivot = table.pivot(index="activity", columns="weighting", values="f1").loc[ACTIVITIES]
    weighted = next(name for name in pivot.columns if name != "unweighted")
    figure, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    _paired_dots(ax, ACTIVITIES, pivot["unweighted"].to_numpy(), pivot[weighted].to_numpy(),
                 ("Unweighted", "Balanced class weights"))
    ax.set_xlabel("Pooled F1")
    ax.set_title("Random Forest, before and after class weighting")
    figure.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
                  ncol=2, frameon=False)
    return figure
