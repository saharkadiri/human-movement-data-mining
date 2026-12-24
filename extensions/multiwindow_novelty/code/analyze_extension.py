from pathlib import Path
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
TESTS = BASE / "tests"
TESTS.mkdir(parents=True, exist_ok=True)

SETTINGS = {"if_full", "if_pca95", "pca_error_k20", "pca_error_95"}


def main():
    metrics = pd.read_csv(RESULTS / "case_metrics_m1_m5.csv")
    metrics = metrics[
        metrics["setting"].isin(SETTINGS)
        & metrics["m"].isin([1, 5])
    ].copy()
    if metrics.empty:
        raise RuntimeError("No adopted m=1/m=5 metrics found")

    rows = []
    for setting in sorted(SETTINGS):
        for metric in ("auroc", "sensitivity", "false_alarm_rate"):
            pairs = metrics[
                (metrics["setting"] == setting)
                & metrics["m"].isin([1, 5])
            ].pivot(
                index=["case_id", "participant", "unknown_activity"],
                columns="m",
                values=metric,
            ).dropna()
            if not {1, 5}.issubset(pairs.columns):
                continue
            diffs = pairs[5] - pairs[1]
            rows.append({
                "family": "A",
                "setting": setting,
                "metric": metric,
                "n_pairs": len(diffs),
                "mean_m5_minus_m1": diffs.mean(),
            })

    pd.DataFrame(rows).to_csv(TESTS / "family_a_m5_vs_m1.csv", index=False)

    # Keep only adopted values in the staged aggregate tables.
    summary = pd.read_csv(RESULTS / "summary_metrics_m1_m5.csv")
    summary = summary[
        summary["setting"].isin(SETTINGS)
        & summary["m"].isin([1, 5])
    ]
    summary.to_csv(RESULTS / "summary_metrics_m1_m5_adopted.csv", index=False)


if __name__ == "__main__":
    main()
