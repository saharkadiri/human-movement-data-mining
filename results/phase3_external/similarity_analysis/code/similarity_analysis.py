from __future__ import annotations

import sys
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.leakage_checks import get_predictor_columns


OUT = Path(__file__).resolve().parents[1]
FIGURES = OUT / "figures"
KNOWN_DATA = ROOT / "data" / "features" / "features_v2.csv"
PHASE3_DATA = ROOT / "results" / "phase3_external" / "features_phase3_active.csv"
REPORT = ROOT / "results" / "phase3_external" / "REPORT.md"
NEW_PARTICIPANTS = {f"BT{i}" for i in range(18, 25)}
KNOWN_ACTIVITIES = {
    "ball_toss",
    "cutting",
    "jump",
    "lift_weight",
    "normal_walk",
    "squats",
    "stairs",
}


def parse_novelty_summaries() -> pd.DataFrame:
    text = REPORT.read_text(encoding="utf-8")
    header = "| setting | group | activity | n_participants | auroc_mean"
    start = text.find(header)
    if start < 0:
        raise RuntimeError("Novelty summary table not found")
    lines = text[start:].splitlines()
    rows = []
    headers = None
    for line in lines:
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if headers is None:
            headers = cells
        elif set(cells) == {"---"} or all(set(c) <= {"-", " "} for c in cells):
            continue
        else:
            rows.append(cells)
    summary = pd.DataFrame(rows, columns=headers)
    summary = summary[
        (summary["group"] == "NEW")
        & (summary["activity"] != "all new activities")
    ].copy()
    summary["auroc_mean"] = summary["auroc_mean"].astype(float)
    summary["n_participants"] = summary["n_participants"].astype(int)
    return summary


def nearest_activity(neighbor_labels: np.ndarray) -> str:
    return Counter(neighbor_labels.tolist()).most_common(1)[0][0]


def distances_for(data: np.ndarray, reference: np.ndarray, k: int):
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(reference)
    distances, indices = nn.kneighbors(data)
    if k == 1:
        values = distances[:, 0]
    else:
        values = distances.mean(axis=1)
    return values, indices


def make_activity_rows(
    phase: pd.DataFrame,
    known_labels: np.ndarray,
    data_matrix: np.ndarray,
    reference_matrix: np.ndarray,
    k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    distances, indices = distances_for(data_matrix, reference_matrix, k)
    phase = phase.copy()
    phase["_distance"] = distances
    neighbor_count = k
    phase["_neighbors"] = [
        known_labels[row].tolist() for row in indices
    ]

    known_phase = phase[phase["activity_label"].isin(KNOWN_ACTIVITIES)]
    denominator = float(np.median(known_phase["_distance"].to_numpy()))

    activity_rows = []
    participant_rows = []
    for activity in sorted(phase["activity_label"].unique()):
        if activity in KNOWN_ACTIVITIES:
            continue
        act = phase[phase["activity_label"] == activity]
        labels = np.concatenate(act["_neighbors"].to_numpy())
        activity_rows.append(
            {
                "analysis": "post_hoc",
                "activity": activity,
                "n_windows": len(act),
                "median_nn_distance": float(np.median(act["_distance"])),
                "distance_ratio": float(np.median(act["_distance"]) / denominator),
                "nearest known activity": nearest_activity(labels),
            }
        )
        for participant, part in act.groupby("participant_id"):
            labels = np.concatenate(part["_neighbors"].to_numpy())
            participant_rows.append(
                {
                    "analysis": "post_hoc",
                    "activity": activity,
                    "participant_id": participant,
                    "n_windows": len(part),
                    "median_nn_distance": float(np.median(part["_distance"])),
                    "distance_ratio": float(np.median(part["_distance"]) / denominator),
                    "nearest known activity": nearest_activity(labels),
                }
            )
    return pd.DataFrame(activity_rows), pd.DataFrame(participant_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    known = pd.read_csv(KNOWN_DATA)
    phase = pd.read_csv(PHASE3_DATA)
    known = known[known["participant_id"].isin(
        sorted(known["participant_id"].unique())[:0]  # placeholder; no-op
    )] if False else known
    predictors = get_predictor_columns(known)
    if get_predictor_columns(phase) != predictors:
        raise AssertionError("Known and Phase 3 predictor columns differ")

    training_participants = {
        "BT01", "BT02", "BT03", "BT06", "BT07", "BT08", "BT09",
        "BT10", "BT11", "BT12", "BT13", "BT14", "BT15", "BT16", "BT17",
    }
    known = known[known["participant_id"].isin(training_participants)].copy()
    phase = phase[phase["participant_id"].isin(NEW_PARTICIPANTS)].copy()

    if set(known["participant_id"]) & set(phase["participant_id"]):
        raise AssertionError("Phase 3 and known participant sets overlap")

    summary = parse_novelty_summaries()
    summary_activities = set(summary["activity"])
    phase_activities = set(phase["activity_label"]) - KNOWN_ACTIVITIES
    if phase_activities != summary_activities:
        raise AssertionError(
            f"Activity mismatch: phase={sorted(phase_activities)}, "
            f"summary={sorted(summary_activities)}"
        )
    if len(summary_activities) != 19:
        raise AssertionError(f"Expected 19 summary activities, got {len(summary_activities)}")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    known_scaled = scaler.fit_transform(imputer.fit_transform(known[predictors]))
    phase_scaled = scaler.transform(imputer.transform(phase[predictors]))

    pca = PCA(n_components=0.95, svd_solver="full")
    known_pca = pca.fit_transform(known_scaled)
    phase_pca = pca.transform(phase_scaled)
    known_labels = known["activity_label"].to_numpy()

    activity_main, participant_main = make_activity_rows(
        phase, known_labels, phase_scaled, known_scaled, k=1
    )

    auroc_pivot = summary.pivot(index="activity", columns="setting", values="auroc_mean")
    for setting in auroc_pivot.columns:
        activity_main[f"AUROC {setting}"] = activity_main["activity"].map(
            auroc_pivot[setting]
        )
        participant_main[f"AUROC {setting}"] = participant_main["activity"].map(
            auroc_pivot[setting]
        )

    activity_main.to_csv(OUT / "activity_similarity.csv", index=False)
    participant_main.to_csv(OUT / "participant_similarity.csv", index=False)

    variant_frames = {
        ("scaled", 1): (activity_main, "scaled"),
    }
    _, participant_scaled5 = make_activity_rows(
        phase, known_labels, phase_scaled, known_scaled, k=5
    )
    activity_scaled5, _ = make_activity_rows(
        phase, known_labels, phase_scaled, known_scaled, k=5
    )
    activity_pca1, _ = make_activity_rows(
        phase, known_labels, phase_pca, known_pca, k=1
    )
    activity_pca5, _ = make_activity_rows(
        phase, known_labels, phase_pca, known_pca, k=5
    )

    variants = [
        ("scaled", 1, activity_main),
        ("scaled", 5, activity_scaled5),
        ("PCA95", 1, activity_pca1),
        ("PCA95", 5, activity_pca5),
    ]
    correlation_rows = []
    for space, k, frame in variants:
        merged = frame.assign(activity=frame["activity"]).merge(
            auroc_pivot.reset_index(), left_on="activity", right_on="activity"
        )
        for setting in auroc_pivot.columns:
            rho, p_value = spearmanr(
                merged["distance_ratio"].to_numpy(),
                merged[setting].to_numpy(),
            )
            correlation_rows.append(
                {
                    "analysis": "post_hoc",
                    "detector": setting,
                    "space": space,
                    "k": k,
                    "n": len(merged),
                    "rho": float(rho),
                    "p": float(p_value),
                }
            )
    pd.DataFrame(correlation_rows).to_csv(OUT / "correlations.csv", index=False)

    figure_frame = activity_main.merge(
        auroc_pivot["PCA error 95%"].rename("auroc").reset_index(),
        on="activity",
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(figure_frame["distance_ratio"], figure_frame["auroc"])
    for row in figure_frame.itertuples():
        ax.annotate(row.activity, (row.distance_ratio, row.auroc), fontsize=7)
    ax.set_xlabel("Distance ratio (main scaled k=1)")
    ax.set_ylabel("PCA error 95% AUROC")
    ax.set_title("Post-hoc similarity analysis: Phase 3 novelty")
    fig.tight_layout()
    fig.savefig(FIGURES / "similarity_vs_auroc.png", dpi=160)
    plt.close(fig)

    write_readme(activity_main, auroc_pivot)


def write_readme(activity: pd.DataFrame, auroc: pd.DataFrame) -> None:
    correlation = pd.read_csv(OUT / "correlations.csv")
    main = correlation[(correlation["space"] == "scaled") & (correlation["k"] == 1)]
    lines = [
        "# Post-hoc Phase 3 similarity analysis",
        "",
        "**POST-HOC:** This analysis was not preregistered and explains Phase 3 novelty results.",
        "",
        "## Method",
        "Median imputation and StandardScaler were fitted on 15 known training participants",
        "and applied to all data. For each new-activity Phase 3 window, k=1 nearest known",
        "reference-window Euclidean distance was computed in scaled space (the main variant).",
        "Activity distance ratios divide activity medians by the median known-activity",
        "Phase 3 distance; robustness repeats k=1/k=5 in scaled and PCA 95% spaces.",
        "",
        "## Main result (post-hoc)",
    ]
    for row in main.itertuples():
        lines.append(f"- {row.detector}: Spearman rho={row.rho:.4f}, p={row.p:.4g}.")

    table = activity.sort_values("distance_ratio")
    bottom = table.head(5)
    top = table.tail(5).sort_values("distance_ratio", ascending=False)
    lines += ["", "## 5 most similar and 5 least similar activities (main k=1 scaled)",
              "", "| group | activity | distance ratio | PCA error 95% AUROC | nearest known activity |"]
    lines.append("|---|---|---:|---:|---|")
    for label, frame in [("least similar", top), ("most similar", bottom)]:
        for _, row in frame.iterrows():
            auc = auroc.loc[row["activity"], "PCA error 95%"]
            lines.append(
                f"| {label} | {row['activity']} | {row['distance_ratio']:.4f} | "
                f"{auc:.4f} | {row['nearest known activity']} |"
            )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
