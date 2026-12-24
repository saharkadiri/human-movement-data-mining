from pathlib import Path
import importlib.metadata as metadata
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parallel_extension as runner

from joblib import Parallel, delayed, parallel_config
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
LOG = BASE / "logs" / "step3_check.log"
CSV = BASE / "results" / "step3_comparison.csv"
OLD = BASE / "results" / "case_metrics_m1_m5.csv"
SETTINGS = ["if_full", "if_pca95", "pca_error_k20", "pca_error_95"]
CASES = [("BT01", "jump"), ("BT06", "squats")]
N_JOBS = 6


def log(message):
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
        handle.flush()


def version(name):
    return metadata.version(name)


def main():
    LOG.unlink(missing_ok=True)
    CSV.unlink(missing_ok=True)
    log("step3 check started")
    log("python executable: " + sys.executable)
    log("python version: " + sys.version.replace("\n", " "))
    log("numpy=" + version("numpy"))
    log("pandas=" + version("pandas"))
    log("scikit-learn=" + version("scikit-learn"))
    log("scipy=" + version("scipy"))
    log("joblib=" + version("joblib"))
    log("n_jobs=" + str(N_JOBS))

    old = pd.read_csv(OLD)
    rows = []
    for participant, activity in CASES:
        case = f"{participant}__{activity}"
        log(f"starting {case}")
        with parallel_config(backend="loky", n_jobs=N_JOBS, inner_max_num_threads=1):
            Parallel(n_jobs=N_JOBS)(
                [delayed(runner.process_case)(participant, activity, "step3")]
            )
        log(f"finished {case}")

        test_path = runner.case_paths(case, "step3")[0]
        new = pd.read_csv(test_path)
        for setting in SETTINGS:
            for m in (1, 5):
                subset = new[(new.setting == setting) & (new.m == m)]
                if subset.empty:
                    raise RuntimeError(f"No rerun rows for {case} {setting} m={m}")
                for metric, column in (
                    ("AUROC", "auroc"),
                    ("threshold", "threshold"),
                    ("sensitivity", "sensitivity"),
                ):
                    new_value = float(subset[column].iloc[0])
                    old_rows = old[
                        (old.case_id == case)
                        & (old.setting == setting)
                        & (old.m == m)
                        & (old.unknown_activity == activity)
                    ]
                    if old_rows.empty:
                        raise RuntimeError(
                            f"No saved row for {case} {setting} m={m} {metric}"
                        )
                    old_column = "auroc" if metric == "AUROC" else (
                        "threshold" if metric == "threshold" else "sensitivity"
                    )
                    old_value = float(old_rows[old_column].iloc[0])
                    delta = abs(new_value - old_value)
                    rows.append({
                        "case": case,
                        "setting": setting,
                        "m": m,
                        "metric": metric,
                        "new": new_value,
                        "old": old_value,
                        "abs_delta": delta,
                        "pass": delta <= 1e-9,
                    })

    comparison = pd.DataFrame(rows)
    comparison.to_csv(CSV, index=False)
    failures = comparison[~comparison["pass"].astype(bool)]
    log("comparison complete")
    log(f"rows={len(comparison)} failures={len(failures)}")
    if not failures.empty:
        log("FAILURES:")
        log(failures.to_csv(index=False))
        raise SystemExit(2)
    log("ALL VALUES PASSED")


if __name__ == "__main__":
    main()
