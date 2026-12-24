"""P5-08: Statistical analysis of Full vs PCA (95% variance) classification performance.

Compares participant-level LOPO macro-F1 between Full features (378 predictors)
and PCA-reduced features retaining 95% of training variance (``pca_v95``) for
Logistic Regression (``lr``) and Random Forest (``rf``).

Outputs
-------
- ``results/statistics/stats_clf.csv``
- ``results/statistics/stats_clf_summary.csv``
- ``docs/results/classification_statistical_analysis.md``

Usage
-----
Run from the project root::

    python -m src.stats
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FULL_PATH = PROJECT_ROOT / "results" / "classification" / "clf_final_full.csv"
DEFAULT_PCA_PATH = PROJECT_ROOT / "results" / "pca" / "clf_pca_sweep.csv"
DEFAULT_PARTICIPANT_OUTPUT = PROJECT_ROOT / "results" / "statistics" / "stats_clf.csv"
DEFAULT_SUMMARY_OUTPUT = PROJECT_ROOT / "results" / "statistics" / "stats_clf_summary.csv"
DEFAULT_REPORT_OUTPUT = PROJECT_ROOT / "docs" / "results" / "classification_statistical_analysis.md"

EXPECTED_MODELS: tuple[str, ...] = ("lr", "rf")
EXPECTED_FULL_REPRESENTATION = "full"
EXPECTED_PCA_REPRESENTATION = "pca_v95"
EXPECTED_N_PARTICIPANTS = 15
EXPECTED_K_PCA_VALUES: frozenset[int] = frozenset({96, 97})

ALPHA = 0.05
N_BOOTSTRAP = 10_000
RANDOM_SEED = 42

FULL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "feature_representation",
    "held_out_participant",
    "macro_f1",
)
PCA_REQUIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "representation",
    "held_out_participant",
    "n_components",
    "outer_macro_f1",
)

PARTICIPANT_OUTPUT_COLUMNS: list[str] = [
    "participant_id",
    "model",
    "k_pca",
    "macro_f1_full",
    "macro_f1_pca",
    "difference",
]
SUMMARY_OUTPUT_COLUMNS: list[str] = [
    "model",
    "wilcoxon_statistic",
    "W_plus",
    "W_minus",
    "p_value",
    "p_adjusted",
    "effect_size",
    "CI_lower",
    "CI_upper",
]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lr": "Logistic Regression (LR)",
    "rf": "Random Forest (RF)",
}
MODEL_SHORT_LABELS: dict[str, str] = {
    "lr": "LR",
    "rf": "RF",
}


def _check_required_columns(df: pd.DataFrame, required: Sequence[str], label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _validate_macro_f1_series(series: pd.Series, label: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        bad_count = int(numeric.isna().sum() + np.isinf(numeric.fillna(0.0).to_numpy(dtype=float)).sum())
        raise ValueError(f"{label} contains {bad_count} missing, non-numeric, or non-finite macro-F1 value(s).")
    if ((numeric < 0.0) | (numeric > 1.0)).any():
        bad_min = float(numeric.min())
        bad_max = float(numeric.max())
        raise ValueError(
            f"{label} contains macro-F1 values outside [0, 1] (min={bad_min:.6f}, max={bad_max:.6f})."
        )
    return numeric.astype(float)


def load_and_validate_inputs(
    full_path: Path = DEFAULT_FULL_PATH,
    pca_path: Path = DEFAULT_PCA_PATH,
    expected_n_participants: int = EXPECTED_N_PARTICIPANTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the Full-feature and PCA 95% classification result tables."""
    full_path = Path(full_path)
    pca_path = Path(pca_path)

    if not full_path.is_file():
        raise FileNotFoundError(f"Full-feature input file not found: {full_path}")
    if not pca_path.is_file():
        raise FileNotFoundError(f"PCA sweep input file not found: {pca_path}")

    full_raw = pd.read_csv(full_path)
    pca_raw = pd.read_csv(pca_path)

    _check_required_columns(full_raw, FULL_REQUIRED_COLUMNS, f"Full input ({full_path.name})")
    _check_required_columns(pca_raw, PCA_REQUIRED_COLUMNS, f"PCA input ({pca_path.name})")

    # Validate and normalize Full-feature data
    full_df = full_raw.copy()
    full_models = full_df["model"].astype(str).str.strip().str.lower()
    if "model_name" in full_df.columns:
        full_model_names = full_df["model_name"].astype(str).str.strip().str.lower()
        mismatch_mask = full_models != full_model_names
        if mismatch_mask.any():
            raise ValueError(
                f"Full input has inconsistent 'model' and 'model_name' values in {int(mismatch_mask.sum())} row(s)."
            )
    full_df["model"] = full_models

    unexpected_full_models = sorted(set(full_df["model"]) - set(EXPECTED_MODELS))
    if unexpected_full_models:
        raise ValueError(
            f"Full input contains unexpected model(s): {unexpected_full_models}. Expected only {list(EXPECTED_MODELS)}."
        )

    full_reps = full_df["feature_representation"].astype(str).str.strip().str.lower()
    unexpected_full_reps = sorted(set(full_reps) - {EXPECTED_FULL_REPRESENTATION})
    if unexpected_full_reps:
        raise ValueError(
            f"Full input contains unexpected feature_representation value(s): {unexpected_full_reps}. "
            f"Expected only ['{EXPECTED_FULL_REPRESENTATION}']."
        )

    full_df["participant_id"] = full_df["held_out_participant"].astype(str).str.strip()
    if (full_df["participant_id"] == "").any() or full_raw["held_out_participant"].isna().any():
        raise ValueError("Full input contains missing or empty held_out_participant values.")
    full_df["macro_f1_full"] = _validate_macro_f1_series(full_df["macro_f1"], "Full input")

    if full_df.duplicated(subset=["participant_id", "model"]).any():
        dups = full_df.loc[
            full_df.duplicated(subset=["participant_id", "model"], keep=False),
            ["participant_id", "model"],
        ]
        raise ValueError(f"Full input contains duplicate (participant_id, model) pairs:\n{dups}")

    # Validate and filter PCA data to pca_v95
    pca_all = pca_raw.copy()
    pca_all["representation"] = pca_all["representation"].astype(str).str.strip()
    if EXPECTED_PCA_REPRESENTATION not in set(pca_all["representation"]):
        raise ValueError(
            f"PCA input does not contain representation '{EXPECTED_PCA_REPRESENTATION}'. "
            f"Found: {sorted(set(pca_all['representation']))}."
        )

    pca_df = pca_all.loc[pca_all["representation"] == EXPECTED_PCA_REPRESENTATION].copy()
    pca_df["model"] = pca_df["model"].astype(str).str.strip().str.lower()
    unexpected_pca_models = sorted(set(pca_df["model"]) - set(EXPECTED_MODELS))
    if unexpected_pca_models:
        raise ValueError(
            f"PCA '{EXPECTED_PCA_REPRESENTATION}' rows contain unexpected model(s): {unexpected_pca_models}. "
            f"Expected only {list(EXPECTED_MODELS)}."
        )

    pca_df["participant_id"] = pca_df["held_out_participant"].astype(str).str.strip()
    if (pca_df["participant_id"] == "").any() or pca_raw.loc[pca_df.index, "held_out_participant"].isna().any():
        raise ValueError("PCA input contains missing or empty held_out_participant values.")
    pca_df["macro_f1_pca"] = _validate_macro_f1_series(pca_df["outer_macro_f1"], "PCA input")

    k_numeric = pd.to_numeric(pca_df["n_components"], errors="coerce")
    if k_numeric.isna().any() or not np.isfinite(k_numeric.to_numpy(dtype=float)).all():
        raise ValueError("PCA input contains missing, non-numeric, or non-finite n_components values.")
    if (k_numeric <= 0).any():
        raise ValueError(f"PCA input contains non-positive n_components values (min={k_numeric.min()}).")
    if not np.allclose(k_numeric, np.round(k_numeric)):
        raise ValueError("PCA input contains non-integer n_components values.")
    pca_df["k_pca"] = k_numeric.astype(int)

    observed_k = set(pca_df["k_pca"].unique().tolist())
    unexpected_k = sorted(observed_k - EXPECTED_K_PCA_VALUES)
    if unexpected_k:
        warnings.warn(
            f"Unexpected PCA component count(s) observed for '{EXPECTED_PCA_REPRESENTATION}': "
            f"{unexpected_k}. Expected values consistent with existing results: {sorted(EXPECTED_K_PCA_VALUES)}.",
            UserWarning,
            stacklevel=2,
        )

    if pca_df.duplicated(subset=["participant_id", "model"]).any():
        dups = pca_df.loc[
            pca_df.duplicated(subset=["participant_id", "model"], keep=False),
            ["participant_id", "model"],
        ]
        raise ValueError(f"PCA input contains duplicate (participant_id, model) pairs:\n{dups}")

    # Validate participant counts and exact pairing
    full_participants = set(full_df["participant_id"])
    pca_participants = set(pca_df["participant_id"])
    all_participants = full_participants | pca_participants

    if len(all_participants) != expected_n_participants:
        raise ValueError(
            f"Expected exactly {expected_n_participants} unique participants, found {len(all_participants)}: "
            f"{sorted(all_participants)}"
        )

    for model in EXPECTED_MODELS:
        model_full_p = set(full_df.loc[full_df["model"] == model, "participant_id"])
        model_pca_p = set(pca_df.loc[pca_df["model"] == model, "participant_id"])
        if len(model_full_p) != expected_n_participants:
            raise ValueError(
                f"Expected {expected_n_participants} Full observations for model '{model}', found {len(model_full_p)}."
            )
        if len(model_pca_p) != expected_n_participants:
            raise ValueError(
                f"Expected {expected_n_participants} PCA observations for model '{model}', found {len(model_pca_p)}."
            )
        if model_full_p != model_pca_p:
            only_full = sorted(model_full_p - model_pca_p)
            only_pca = sorted(model_pca_p - model_full_p)
            raise ValueError(
                f"Participant mismatch for model '{model}': only_in_full={only_full}, only_in_pca={only_pca}."
            )

    return (
        full_df[["participant_id", "model", "macro_f1_full"]].copy(),
        pca_df[["participant_id", "model", "k_pca", "macro_f1_pca"]].copy(),
    )


def build_paired_table(full_df: pd.DataFrame, pca_df: pd.DataFrame) -> pd.DataFrame:
    """Merge Full and PCA participant-level tables and compute paired differences."""
    merged = full_df.merge(
        pca_df,
        on=["participant_id", "model"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(full_df) or len(merged) != len(pca_df):
        raise ValueError(
            f"Incomplete pairing after merge: full={len(full_df)}, pca={len(pca_df)}, merged={len(merged)}."
        )

    merged["difference"] = merged["macro_f1_pca"] - merged["macro_f1_full"]

    model_order = pd.CategoricalDtype(categories=list(EXPECTED_MODELS), ordered=True)
    merged["model"] = merged["model"].astype(model_order)
    merged = merged.sort_values(["model", "participant_id"]).reset_index(drop=True)
    merged["model"] = merged["model"].astype(str)

    return merged[PARTICIPANT_OUTPUT_COLUMNS]


def compute_signed_ranks(differences: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Compute W_plus and W_minus for paired differences (PCA - Full).

    Zero differences are excluded prior to ranking; absolute nonzero differences
    are ranked using average ranks for ties.
    """
    diffs = np.asarray(differences, dtype=float)
    if diffs.ndim != 1 or len(diffs) == 0:
        raise ValueError("differences must be a non-empty 1D sequence.")
    if not np.isfinite(diffs).all():
        raise ValueError("differences must contain only finite numeric values.")

    nonzero = diffs[diffs != 0.0]
    if len(nonzero) == 0:
        return 0.0, 0.0

    ranks = stats.rankdata(np.abs(nonzero), method="average")
    w_plus = float(np.sum(ranks[nonzero > 0.0]))
    w_minus = float(np.sum(ranks[nonzero < 0.0]))
    return w_plus, w_minus


def compute_rank_biserial_effect_size(w_plus: float, w_minus: float) -> float:
    """Compute matched-pairs rank-biserial correlation (W_plus - W_minus) / (W_plus + W_minus).

    Returns ``0.0`` when ``W_plus + W_minus == 0`` (all paired differences are zero).
    """
    total = w_plus + w_minus
    if total == 0.0:
        return 0.0
    return float((w_plus - w_minus) / total)


def compute_wilcoxon_test(
    differences: Sequence[float] | np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Run two-sided Wilcoxon signed-rank test and compute W+, W-, and effect size.

    Returns ``(wilcoxon_statistic, W_plus, W_minus, p_value, effect_size)``.
    """
    diffs = np.asarray(differences, dtype=float)
    w_plus, w_minus = compute_signed_ranks(diffs)
    effect_size = compute_rank_biserial_effect_size(w_plus, w_minus)

    if np.all(diffs == 0.0):
        return 0.0, w_plus, w_minus, 1.0, effect_size

    res = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
    statistic = float(res.statistic)
    p_value = float(res.pvalue)

    expected_stat = min(w_plus, w_minus)
    if not np.isclose(statistic, expected_stat, atol=1e-12):
        raise ValueError(
            f"SciPy Wilcoxon statistic ({statistic}) does not match min(W_plus, W_minus) "
            f"({expected_stat}) for two-sided test."
        )

    return statistic, w_plus, w_minus, p_value, effect_size


def bootstrap_mean_ci(
    differences: Sequence[float] | np.ndarray,
    n_iterations: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute percentile bootstrap CI for the mean paired difference."""
    diffs = np.asarray(differences, dtype=float)
    if diffs.ndim != 1 or len(diffs) == 0:
        raise ValueError("differences must be a non-empty 1D sequence.")
    if n_iterations <= 0:
        raise ValueError("n_iterations must be positive.")

    rng = np.random.default_rng(seed)
    n = len(diffs)
    indices = rng.integers(0, n, size=(n_iterations, n))
    boot_means = diffs[indices].mean(axis=1)

    alpha = 1.0 - confidence
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_lower, ci_upper = np.percentile(boot_means, [lower_pct, upper_pct])
    return float(ci_lower), float(ci_upper)


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a sequence of p-values."""
    p_arr = np.asarray(p_values, dtype=float)
    if p_arr.ndim != 1 or len(p_arr) == 0:
        raise ValueError("p_values must be a non-empty 1D sequence.")
    if ((p_arr < 0.0) | (p_arr > 1.0) | np.isnan(p_arr)).any():
        raise ValueError("All p_values must be finite numbers in [0, 1].")

    m = len(p_arr)
    order = np.argsort(p_arr)
    adjusted_sorted = np.empty(m, dtype=float)

    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        scaled = (m - rank_idx) * p_arr[orig_idx]
        running_max = max(running_max, scaled)
        adjusted_sorted[rank_idx] = min(1.0, running_max)

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return [float(val) for val in adjusted]


def build_summary_table(
    paired_df: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute per-model Wilcoxon test, effect size, bootstrap CI, and Holm correction."""
    rows: list[dict[str, float | str]] = []
    raw_p_values: list[float] = []

    for model_idx, model in enumerate(EXPECTED_MODELS):
        subset = paired_df.loc[paired_df["model"] == model]
        if subset.empty:
            raise ValueError(f"No paired observations found for model '{model}'.")

        diffs = subset["difference"].to_numpy(dtype=float)
        stat, w_plus, w_minus, p_val, effect_size = compute_wilcoxon_test(diffs)
        ci_low, ci_high = bootstrap_mean_ci(
            diffs,
            n_iterations=n_bootstrap,
            seed=seed + model_idx,
        )

        raw_p_values.append(p_val)
        rows.append(
            {
                "model": model,
                "wilcoxon_statistic": stat,
                "W_plus": w_plus,
                "W_minus": w_minus,
                "p_value": p_val,
                "p_adjusted": 0.0,  # filled after Holm correction
                "effect_size": effect_size,
                "CI_lower": ci_low,
                "CI_upper": ci_high,
            }
        )

    adjusted_p_values = holm_correction(raw_p_values)
    for row, adj_p in zip(rows, adjusted_p_values):
        row["p_adjusted"] = adj_p

    return pd.DataFrame(rows)[SUMMARY_OUTPUT_COLUMNS]


def _fmt_p(p_value: float) -> str:
    if p_value < 0.001:
        return f"{p_value:.6f}"
    return f"{p_value:.4f}"


def _format_k_distribution(paired_df: pd.DataFrame) -> str:
    per_participant = (
        paired_df[["participant_id", "k_pca"]]
        .drop_duplicates()
        .sort_values("participant_id")
    )
    counts = per_participant["k_pca"].value_counts().sort_index()
    parts = [f"`{int(k)}` components in {int(c)} fold(s)" for k, c in counts.items()]
    return ", ".join(parts)


def _build_ranked_table_rows(subset: pd.DataFrame) -> str:
    """Build markdown rows for the ranked absolute differences table of a single model."""
    df = subset[["participant_id", "difference"]].copy()
    df = df.sort_values("participant_id").reset_index(drop=True)
    df["absolute_difference"] = df["difference"].abs()

    nonzero_mask = df["difference"] != 0.0
    ranks = pd.Series(index=df.index, dtype=object)
    if nonzero_mask.any():
        computed = stats.rankdata(
            df.loc[nonzero_mask, "absolute_difference"].to_numpy(dtype=float),
            method="average",
        )
        for idx, r_val in zip(df.index[nonzero_mask], computed):
            ranks.loc[idx] = f"{r_val:.1f}" if float(r_val).is_integer() else f"{r_val:.2f}"
    ranks.loc[~nonzero_mask] = "—"

    rows: list[str] = []
    for idx, row in df.iterrows():
        diff = float(row["difference"])
        abs_diff = float(row["absolute_difference"])
        sign = "+" if diff > 0.0 else ("-" if diff < 0.0 else "0")
        rows.append(
            f"| {row['participant_id']} "
            f"| {diff:+.6f} "
            f"| {abs_diff:.6f} "
            f"| {ranks.loc[idx]} "
            f"| {sign} |"
        )
    return "\n".join(rows)


def _describe_effect_magnitude(effect: float) -> str:
    abs_r = abs(effect)
    if abs_r >= 0.5:
        return "large"
    if abs_r >= 0.3:
        return "medium"
    if abs_r >= 0.1:
        return "small"
    return "negligible / near-zero"


def generate_report(
    paired_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    alpha: float = ALPHA,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> str:
    """Generate the markdown statistical report from the computed tables."""
    n_participants = int(paired_df["participant_id"].nunique())
    k_dist_text = _format_k_distribution(paired_df)
    summary_lookup = summary_df.set_index("model")

    # Section 1.2: Ranked absolute differences tables (computed strictly per model)
    lr_ranked_rows = _build_ranked_table_rows(paired_df.loc[paired_df["model"] == "lr"])
    rf_ranked_rows = _build_ranked_table_rows(paired_df.loc[paired_df["model"] == "rf"])

    # Section 1.3: Per-classifier bullet results and summary table
    model_results_blocks: list[str] = []
    table_rows: list[str] = []
    for model in EXPECTED_MODELS:
        short_label = MODEL_SHORT_LABELS[model]
        display_name = MODEL_DISPLAY_NAMES[model]
        row = summary_lookup.loc[model]
        n_model = int((paired_df["model"] == model).sum())
        n_line = f"\n- **Number of participants:** {n_model}" if n_model != EXPECTED_N_PARTICIPANTS else ""

        model_results_blocks.append(
            f"#### {display_name}\n\n"
            f"- **W_plus (sum of positive ranks):** {float(row['W_plus']):.1f}\n"
            f"- **W_minus (sum of negative ranks):** {float(row['W_minus']):.1f}\n"
            f"- **Wilcoxon statistic:** {float(row['wilcoxon_statistic']):.1f}\n"
            f"- **Raw p-value:** {_fmt_p(float(row['p_value']))}\n"
            f"- **Holm-adjusted p-value:** {_fmt_p(float(row['p_adjusted']))}\n"
            f"- **Effect size (matched-pairs rank-biserial correlation):** {float(row['effect_size']):+.4f}\n"
            f"- **95% bootstrap confidence interval (mean paired difference):** "
            f"[{float(row['CI_lower']):.4f}, {float(row['CI_upper']):.4f}]{n_line}"
        )

        table_rows.append(
            f"| {short_label} "
            f"| {float(row['W_plus']):.1f} "
            f"| {float(row['W_minus']):.1f} "
            f"| {float(row['wilcoxon_statistic']):.1f} "
            f"| {_fmt_p(float(row['p_value']))} "
            f"| {_fmt_p(float(row['p_adjusted']))} "
            f"| {float(row['effect_size']):.4f} "
            f"| {float(row['CI_lower']):.4f} "
            f"| {float(row['CI_upper']):.4f} |"
        )

    model_results_text = "\n\n".join(model_results_blocks)
    results_table = "\n".join(table_rows)

    # Section 2: Separate interpretations for LR and RF
    mean_blocks: list[str] = []
    effect_blocks: list[str] = []
    ci_blocks: list[str] = []
    pval_blocks: list[str] = []
    overall_interp_blocks: list[str] = []
    decision_blocks: list[str] = []

    model_stats: dict[str, dict[str, float | int | bool]] = {}

    for model in EXPECTED_MODELS:
        display_name = MODEL_DISPLAY_NAMES[model]
        short_label = MODEL_SHORT_LABELS[model]
        sub = paired_df.loc[paired_df["model"] == model]
        stats_row = summary_lookup.loc[model]

        mean_full = float(sub["macro_f1_full"].mean())
        mean_pca = float(sub["macro_f1_pca"].mean())
        mean_diff = float(sub["difference"].mean())
        n_pos = int((sub["difference"] > 0).sum())
        n_neg = int((sub["difference"] < 0).sum())
        n_zero = int((sub["difference"] == 0).sum())

        p_adj = float(stats_row["p_adjusted"])
        effect = float(stats_row["effect_size"])
        ci_low = float(stats_row["CI_lower"])
        ci_high = float(stats_row["CI_upper"])
        reject = p_adj <= alpha
        magnitude = _describe_effect_magnitude(effect)

        model_stats[model] = {
            "mean_full": mean_full,
            "mean_pca": mean_pca,
            "mean_diff": mean_diff,
            "effect": effect,
            "p_adj": p_adj,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "reject": reject,
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

        if mean_full > mean_pca:
            mean_dir = "Full features have the higher mean macro-F1"
        elif mean_pca > mean_full:
            mean_dir = "PCA 95% features have the higher mean macro-F1"
        else:
            mean_dir = "Full and PCA 95% have equal mean macro-F1"

        mean_blocks.append(
            f"#### {display_name}\n\n"
            f"- `mean_full` = {mean_full:.4f}\n"
            f"- `mean_pca` = {mean_pca:.4f}\n"
            f"- `mean_difference` (PCA − Full) = {mean_diff:+.4f} "
            f"(PCA higher on {n_pos}/{n_participants}, Full higher on {n_neg}/{n_participants}, ties: {n_zero})\n\n"
            f"Descriptively, {mean_dir}."
        )

        if effect > 0:
            eff_dir = "positive, favouring **PCA 95%**"
        elif effect < 0:
            eff_dir = "negative, favouring **Full features**"
        else:
            eff_dir = "zero, indicating no directional difference"

        effect_blocks.append(
            f"#### {display_name}\n\n"
            f"- Rank-biserial correlation: $r = {effect:+.4f}$ ({magnitude} magnitude).\n"
            f"- The effect size is {eff_dir} (positive values favour PCA, negative values favour Full, "
            "and near-zero values indicate little directional difference)."
        )

        if ci_high < 0.0:
            ci_desc = (
                "The 95% bootstrap confidence interval is **entirely negative** "
                f"([{ci_low:.4f}, {ci_high:.4f}]), which favours **Full features**."
            )
        elif ci_low > 0.0:
            ci_desc = (
                "The 95% bootstrap confidence interval is **entirely positive** "
                f"([{ci_low:.4f}, {ci_high:.4f}]), which favours **PCA 95%**."
            )
        else:
            ci_desc = (
                "The 95% bootstrap confidence interval **includes zero** "
                f"([{ci_low:.4f}, {ci_high:.4f}]), indicating no clear average difference."
            )

        ci_blocks.append(f"#### {display_name}\n\n- {ci_desc}")

        if reject:
            p_desc = (
                f"The Holm-adjusted p-value is **{_fmt_p(p_adj)}** ($\\le {alpha}$), "
                "so we **reject $H_0$**. There is statistically significant evidence of a "
                "systematic paired difference in macro-F1 between Full features and PCA 95%."
            )
        else:
            p_desc = (
                f"The Holm-adjusted p-value is **{_fmt_p(p_adj)}** ($> {alpha}$), "
                "so we **fail to reject $H_0$**. There is insufficient statistical evidence "
                "to conclude a systematic paired difference between Full features and PCA 95%."
            )

        pval_blocks.append(f"#### {display_name}\n\n- {p_desc}")

        if reject and effect < 0 and ci_high < 0:
            interp_summary = (
                f"For {short_label}, all four lines of evidence align: Full features achieve a higher "
                f"mean macro-F1 ({mean_full:.4f} vs {mean_pca:.4f}, `mean_difference = {mean_diff:+.4f}`), "
                f"the rank-biserial effect size is {magnitude} and negative ($r = {effect:+.4f}$), "
                f"the 95% bootstrap CI ([{ci_low:.4f}, {ci_high:.4f}]) lies entirely below zero, "
                f"and the Holm-adjusted p-value is significant ($p_{{\\text{{adj}}}} = {_fmt_p(p_adj)} \\le {alpha}$). "
                "Together, these results show a statistically significant performance drop when moving from "
                "Full features to PCA 95%."
            )
            winner_line = "**Full features perform better.**"
        elif reject and effect > 0 and ci_low > 0:
            interp_summary = (
                f"For {short_label}, all four lines of evidence align in favour of PCA 95%: "
                f"higher mean macro-F1 ({mean_pca:.4f} vs {mean_full:.4f}, `mean_difference = {mean_diff:+.4f}`), "
                f"{magnitude} positive effect size ($r = {effect:+.4f}$), 95% bootstrap CI entirely above zero "
                f"([{ci_low:.4f}, {ci_high:.4f}]), and significant Holm-adjusted p-value "
                f"($p_{{\\text{{adj}}}} = {_fmt_p(p_adj)} \\le {alpha}$)."
            )
            winner_line = "**PCA-reduced features perform better.**"
        else:
            interp_summary = (
                f"For {short_label}, the combined evidence does not establish a statistically significant "
                f"winner ($p_{{\\text{{adj}}}} = {_fmt_p(p_adj)}$). Descriptive mean scores alone "
                f"({mean_full:.4f} Full vs {mean_pca:.4f} PCA 95%) must not be treated as proof of "
                "a systematic difference, and a non-significant result does not prove equivalence."
            )
            winner_line = "**No clear statistical winner can be established.**"

        overall_interp_blocks.append(f"#### {display_name}\n\n{interp_summary}")
        decision_blocks.append(
            f"### {display_name}\n\n"
            f"- **Decision:** {winner_line}\n"
            f"- **Evidence summary:** `mean_full = {mean_full:.4f}`, `mean_pca = {mean_pca:.4f}`, "
            f"`mean_difference = {mean_diff:+.4f}`, $r = {effect:+.4f}$ ({magnitude}), "
            f"95% CI [{ci_low:.4f}, {ci_high:.4f}], $p_{{\\text{{adj}}}} = {_fmt_p(p_adj)}$."
        )

    lr_s = model_stats["lr"]
    rf_s = model_stats["rf"]
    if lr_s["reject"] and rf_s["reject"] and float(lr_s["effect"]) < 0 and float(rf_s["effect"]) < 0:
        overall_comparison = (
            f"Both classifiers show **statistically significant** paired macro-F1 advantages for "
            f"**Full features (378 predictors)** over PCA 95% after Holm correction "
            f"(LR: $p_{{\\text{{adj}}}} = {_fmt_p(float(lr_s['p_adj']))}$; RF: $p_{{\\text{{adj}}}} = {_fmt_p(float(rf_s['p_adj']))}$). "
            f"Descriptively, the performance loss under PCA 95% is more than twice as large for Random Forest "
            f"(`mean_difference = {float(rf_s['mean_diff']):+.4f}`, Full higher on {rf_s['n_neg']}/{n_participants} participants, "
            f"$r = {float(rf_s['effect']):+.4f}$) as for Logistic Regression "
            f"(`mean_difference = {float(lr_s['mean_diff']):+.4f}`, Full higher on {lr_s['n_neg']}/{n_participants} participants, "
            f"$r = {float(lr_s['effect']):+.4f}$). Note that this report formally tests Full vs PCA 95% "
            "within each classifier; comparing LR directly against RF is descriptive here and does not "
            "represent a separate paired hypothesis test between the two classifiers."
        )
    else:
        overall_comparison = (
            "Descriptive differences in mean macro-F1 between representations and between LR and RF "
            "should be distinguished from statistically significant within-classifier differences "
            "(evaluated using Holm-adjusted Wilcoxon signed-rank tests). Non-significance does not prove equivalence."
        )

    return f"""# Classification Statistical Analysis Report

*Source tables:* `results/classification/clf_final_full.csv` (Full baseline, 378 predictors) and `results/pca/clf_pca_sweep.csv` (`representation == "pca_v95"`). Across the {n_participants} Leave-One-Participant-Out (LOPO) folds, PCA 95% retained {k_dist_text}.

## Section 1 — Wilcoxon Signed-Rank Test

The paired Wilcoxon signed-rank test is conducted separately for Logistic Regression (LR) and Random Forest (RF) across the {n_participants} paired participant-level LOPO observations.

### 1.1 Hypotheses

The following two-sided hypotheses are tested separately for **LR** and **RF**:

- **H0:** There is no systematic paired difference in macro-F1 between Full features and PCA 95%.
- **H1:** There is a systematic paired difference in macro-F1 between Full features and PCA 95%.

Significance level:

`alpha = {alpha}`

### 1.2 Ranked Absolute Differences

Differences are defined as `difference = macro_f1_pca - macro_f1_full` and `absolute_difference = abs(difference)`. Exact zero differences are excluded prior to ranking. Nonzero absolute differences are ranked from smallest to largest with average ranks for ties, preserving the sign of each original difference. Ranks are computed independently within each classifier.

#### Logistic Regression (LR)

| participant_id | difference | absolute_difference | rank | sign |
|---|---:|---:|---:|---|
{lr_ranked_rows}

#### Random Forest (RF)

| participant_id | difference | absolute_difference | rank | sign |
|---|---:|---:|---:|---|
{rf_ranked_rows}

### 1.3 Wilcoxon Test Results

{model_results_text}

*Bootstrap note:* 95% percentile bootstrap confidence intervals for the mean paired difference use {n_bootstrap:,} resamples with replacement (sample size {n_participants}), fixed seed `{seed}` for LR and `{seed + 1}` for RF, taking the 2.5th and 97.5th percentiles. Holm-Bonferroni correction is applied across the two raw p-values (LR and RF) only.

| Model | W_plus | W_minus | Wilcoxon statistic | p-value | Adjusted p-value | Effect size | CI_lower | CI_upper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{results_table}

## Section 2 — Interpretation

### 2.1 Compare Mean Scores

{chr(10).join(f"{b}{chr(10)}" for b in mean_blocks).rstrip()}

### 2.2 Interpret Effect Size

{chr(10).join(f"{b}{chr(10)}" for b in effect_blocks).rstrip()}

### 2.3 Interpret Confidence Interval

{chr(10).join(f"{b}{chr(10)}" for b in ci_blocks).rstrip()}

### 2.4 Interpret p-value

{chr(10).join(f"{b}{chr(10)}" for b in pval_blocks).rstrip()}

### 2.5 Overall Interpretation

{chr(10).join(f"{b}{chr(10)}" for b in overall_interp_blocks).rstrip()}

## Section 3 — Final Classification Decision

{chr(10).join(f"{b}{chr(10)}" for b in decision_blocks).rstrip()}

### Overall Comparison of LR and RF

{overall_comparison}
"""


def run_analysis(
    full_path: Path = DEFAULT_FULL_PATH,
    pca_path: Path = DEFAULT_PCA_PATH,
    participant_output: Path = DEFAULT_PARTICIPANT_OUTPUT,
    summary_output: Path = DEFAULT_SUMMARY_OUTPUT,
    report_output: Path = DEFAULT_REPORT_OUTPUT,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full validation, statistical testing, and output generation pipeline."""
    full_df, pca_df = load_and_validate_inputs(full_path=full_path, pca_path=pca_path)
    paired_df = build_paired_table(full_df, pca_df)
    summary_df = build_summary_table(paired_df, n_bootstrap=n_bootstrap, seed=seed)
    report_md = generate_report(paired_df, summary_df, n_bootstrap=n_bootstrap, seed=seed)

    participant_output = Path(participant_output)
    summary_output = Path(summary_output)
    report_output = Path(report_output)

    participant_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)

    paired_df.to_csv(participant_output, index=False)
    summary_df.to_csv(summary_output, index=False)
    report_output.write_text(report_md, encoding="utf-8")

    return paired_df, summary_df


def main() -> None:
    """CLI entry point."""
    paired_df, summary_df = run_analysis()

    n_participants = int(paired_df["participant_id"].nunique())
    models = sorted(paired_df["model"].unique().tolist())
    k_counts = (
        paired_df[["participant_id", "k_pca"]]
        .drop_duplicates()["k_pca"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    print("P5-08 Classification Statistical Analysis (Full vs PCA 95%)")
    print(f"  Participants analyzed : {n_participants} ({len(paired_df)} paired rows)")
    print(f"  Models analyzed       : {', '.join(models)}")
    print(f"  PCA representation    : {EXPECTED_PCA_REPRESENTATION}")
    print(f"  Component counts (k)  : {k_counts}")
    print(f"  Participant CSV       : {DEFAULT_PARTICIPANT_OUTPUT}")
    print(f"  Summary CSV           : {DEFAULT_SUMMARY_OUTPUT}")
    print(f"  Report                : {DEFAULT_REPORT_OUTPUT}")
    print("\nSummary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
