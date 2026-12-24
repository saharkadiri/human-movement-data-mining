from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re

from src.novelty import summarize_all_activities


TABLE_DIR = Path("results/novelty")
FIGURE_DIR = Path("results/novelty")


SETTING_ORDER = [
    "IF full",
    "IF PCA 95%",
    "PCA error k=5",
    "PCA error k=10",
    "PCA error k=20",
    "PCA error 95%",
]
COLORS = [
    "#9ECAE1",
    "#08519C",
    "#FDBE85",
    "#FD8D3C",
    "#E6550D",
    "#A63603",
]


def load_comparison() -> tuple[pd.DataFrame, pd.DataFrame]:
    if_table = pd.read_csv(TABLE_DIR / "novelty_summary_if.csv")
    pca_table = pd.read_csv(TABLE_DIR / "novelty_summary_pca.csv")

    if_raw = pd.concat(
        [
            pd.read_csv(TABLE_DIR / "novelty_if_full.csv"),
            pd.read_csv(TABLE_DIR / "novelty_if_pca.csv"),
        ],
        ignore_index=True,
    )
    if_all = summarize_all_activities(if_raw)

    frames: list[pd.DataFrame] = []
    for setting, (representation, unknown_activity) in {
        "IF full": ("full", None),
        "IF PCA 95%": ("pca", None),
    }.items():
        frame = if_table[
            if_table["representation"].eq(representation)
        ].copy()
        frame["setting"] = setting
        frames.append(frame)
        all_frame = if_all[if_all["representation"].eq(representation)].copy()
        all_frame["setting"] = setting
        frames.append(all_frame)

    pca_mapping = {
        "pca_k5": "PCA error k=5",
        "pca_k10": "PCA error k=10",
        "pca_k20": "PCA error k=20",
        "pca_kvar95": "PCA error 95%",
    }
    for representation, setting in pca_mapping.items():
        frames.append(pca_table[
            pca_table["representation"].eq(representation)
        ].assign(setting=setting))

    comparison = pd.concat(frames, ignore_index=True)
    return comparison, pca_table


def build_comparison_table(comparison: pd.DataFrame) -> pd.DataFrame:
    comparison["setting"] = pd.Categorical(
        comparison["setting"], categories=SETTING_ORDER, ordered=True
    )
    comparison = comparison.sort_values(
        ["setting", "unknown_activity"], na_position="first"
    )
    return comparison


PCA_REPRESENTATIONS = [
    ("pca_k5", "k=5"),
    ("pca_k10", "k=10"),
    ("pca_k20", "k=20"),
    ("pca_kvar95", "95%"),
]


def _interval(mean: object, low: object, high: object) -> str:
    return (
        f"{float(mean):.4f} [{float(low):.4f}, {float(high):.4f}]"
    )


def build_report_tables(summary: pd.DataFrame) -> tuple[str, str]:
    by_activity_parts = [
        "| Excluded activity | k=5 AUROC | k=5 sensitivity | k=10 AUROC | k=10 sensitivity | k=20 AUROC | k=20 sensitivity | 95% AUROC | 95% sensitivity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    activities = [
        "ball_toss", "cutting", "jump", "lift_weight",
        "normal_walk", "squats", "stairs",
    ]
    for activity in activities:
        values: list[str] = [f"`{activity}`"]
        for representation, _ in PCA_REPRESENTATIONS:
            row = summary[
                summary["representation"].eq(representation)
                & summary["unknown_activity"].eq(activity)
            ].iloc[0]
            values.append(_interval(
                row["auroc_mean"], row["auroc_ci95_low"],
                row["auroc_ci95_high"],
            ))
            values.append(_interval(
                row["sensitivity_at_threshold_mean"],
                row["sensitivity_at_threshold_ci95_low"],
                row["sensitivity_at_threshold_ci95_high"],
            ))
        by_activity_parts.append("| " + " | ".join(values) + " |")

    all_parts = [
        "| Setting | Mean AUROC [95% CI] | Mean sensitivity [95% CI] |",
        "|---|---:|---:|",
    ]
    all_labels = ["k=5", "k=10", "k=20", "95% variance"]
    for (representation, _), label in zip(PCA_REPRESENTATIONS, all_labels):
        row = summary[
            summary["representation"].eq(representation)
            & summary["unknown_activity"].eq("all_activities")
        ].iloc[0]
        all_parts.append(
            f"| {label} | "
            + _interval(row["auroc_mean"], row["auroc_ci95_low"], row["auroc_ci95_high"])
            + " | "
            + _interval(
                row["sensitivity_at_threshold_mean"],
                row["sensitivity_at_threshold_ci95_low"],
                row["sensitivity_at_threshold_ci95_high"],
            )
            + " |"
        )
    return "\n".join(by_activity_parts), "\n".join(all_parts)


def update_report_tables(report_path: Path, summary: pd.DataFrame) -> None:
    by_activity, all_activities = build_report_tables(summary)
    report = report_path.read_text(encoding="utf-8")
    report = re.sub(
        r"(<!-- table:by_activity -->\n).*?(<!-- /table:by_activity -->)",
        lambda match: match.group(1) + by_activity + "\n" + match.group(2),
        report,
        flags=re.DOTALL,
    )
    report = re.sub(
        r"(<!-- table:all_activities -->\n).*?(<!-- /table:all_activities -->)",
        lambda match: match.group(1) + all_activities + "\n" + match.group(2),
        report,
        flags=re.DOTALL,
    )
    report_path.write_text(report, encoding="utf-8", newline="\n")


def make_figure(comparison: pd.DataFrame) -> Path:
    full = comparison[
        comparison["setting"].eq("IF full")
        & comparison["unknown_activity"].ne("all_activities")
    ].copy()
    order = full.sort_values("auroc_mean", ascending=False)["unknown_activity"].tolist()
    categories = order + ["all activities"]

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, constrained_layout=True
    )
    x = np.arange(len(categories))
    width = 0.125
    offsets = (np.arange(len(SETTING_ORDER)) - (len(SETTING_ORDER) - 1) / 2) * width

    for panel_index, (ax, metric) in enumerate([
        (axes[0], "auroc"),
        (axes[1], "sensitivity_at_threshold"),
    ]):
        for setting_index, setting in enumerate(SETTING_ORDER):
            means = []
            lows = []
            highs = []
            setting_rows = comparison[comparison["setting"].eq(setting)]
            for category in categories:
                activity = "all_activities" if category == "all activities" else category
                row = setting_rows[
                    setting_rows["unknown_activity"].eq(activity)
                ]
                if row.empty:
                    means.append(np.nan)
                    lows.append(np.nan)
                    highs.append(np.nan)
                else:
                    means.append(float(row.iloc[0][f"{metric}_mean"]))
                    lows.append(float(row.iloc[0][f"{metric}_ci95_low"]))
                    highs.append(float(row.iloc[0][f"{metric}_ci95_high"]))
            means = np.asarray(means)
            yerr = np.vstack([
                np.maximum(means - np.asarray(lows), 0),
                np.maximum(np.asarray(highs) - means, 0),
            ])
            ax.bar(
                x + offsets[setting_index],
                means,
                width,
                yerr=yerr,
                capsize=2,
                color=COLORS[setting_index],
                edgecolor="white",
                linewidth=0.3,
                label=setting,
            )
            for category_index, mean in enumerate(means):
                if mean == 0:
                    ax.text(
                        x[category_index] + offsets[setting_index],
                        0.012,
                        "0",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.axvline(len(order) - 0.5, color="black", linewidth=1)
        if panel_index == 0:
            ax.axhline(0.5, linestyle="--", color="black", linewidth=1)
            ax.text(
                0.01, 0.505, "chance",
                transform=ax.get_xaxis_transform(),
                va="bottom",
                fontsize=9,
            )
            ax.set_ylabel("Mean AUROC")
        else:
            ax.set_ylabel("Mean sensitivity at 5% FPR")

    axes[0].set_title(
        "Novelty detection on held-out participants "
        "(15 participants x 7 unknown activities)"
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, rotation=35, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=6,
        frameon=False,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / "fig_novelty_comparison.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build novelty comparison outputs")
    parser.parse_args(argv)
    comparison, _ = load_comparison()
    comparison = build_comparison_table(comparison)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(TABLE_DIR / "novelty_comparison.csv", index=False)
    update_report_tables(
        Path("docs/results/novelty_pca_results.md"),
        pd.read_csv(TABLE_DIR / "novelty_summary_pca.csv"),
    )
    make_figure(comparison)
    print("novelty_comparison.csv")
    print("fig_novelty_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
