"""
B19 — Statistical Significance Tests for Gaze Feature Comparisons.

For each gaze feature, tests whether real vs. fake distributions differ:
  - Mann-Whitney U test (non-parametric, no normality assumption)
  - Multiple comparison correction: Bonferroni and FDR (Benjamini-Hochberg)
  - Effect size: rank-biserial correlation (r)
  - Optional pairwise: real vs. GAN, real vs. diffusion, GAN vs. diffusion

Outputs:
  - JSON report with all statistics
  - CSV table for paper inclusion
  - Console summary of significant features

Run:
    python src/evaluation/statistical_tests.py --config configs/config.yaml \
        --features data/processed/gaze_features.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

NON_FEATURE_COLS = {"participant_id", "image_id", "label", "augmented", "algorithm", "generator"}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in NON_FEATURE_COLS
    ]


# ── Effect Size ───────────────────────────────────────────────────────────────

def rank_biserial_correlation(u_stat: float, n1: int, n2: int) -> float:
    """Compute rank-biserial correlation from Mann-Whitney U statistic.

    r = 1 - (2U / n1*n2)   (ranges from -1 to +1)

    Args:
        u_stat: Mann-Whitney U statistic.
        n1: Sample size of group 1.
        n2: Sample size of group 2.

    Returns:
        Rank-biserial correlation coefficient.
    """
    return float(1 - (2 * u_stat) / (n1 * n2))


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d effect size.

    d = (mean1 - mean2) / pooled_std

    Args:
        group1: Array of values for group 1.
        group2: Array of values for group 2.

    Returns:
        Cohen's d (positive = group1 > group2).
    """
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled_std)


def interpret_effect_size(r: float) -> str:
    """Interpret rank-biserial correlation magnitude (Cohen 1988 guidelines)."""
    abs_r = abs(r)
    if abs_r < 0.1:
        return "negligible"
    if abs_r < 0.3:
        return "small"
    if abs_r < 0.5:
        return "medium"
    return "large"


# ── Multiple Comparison Correction ───────────────────────────────────────────

def bonferroni_correction(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, float]:
    """Apply Bonferroni correction.

    Args:
        p_values: Array of raw p-values.
        alpha: Family-wise error rate.

    Returns:
        (corrected_p_values, adjusted_alpha) tuple.
    """
    n = len(p_values)
    adjusted_alpha = alpha / n
    corrected_p = np.minimum(p_values * n, 1.0)
    return corrected_p, adjusted_alpha


def fdr_correction(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR correction.

    Args:
        p_values: Array of raw p-values.
        alpha: False discovery rate threshold.

    Returns:
        (corrected_p_values, reject_flags) tuple.
    """
    n = len(p_values)
    order = np.argsort(p_values)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)

    # BH corrected p-values
    corrected = p_values * n / ranks
    # Enforce monotonicity: cumulative minimum from the end
    corrected_monotone = np.minimum.accumulate(corrected[order[::-1]])[::-1]
    corrected_final = np.empty(n)
    corrected_final[order] = corrected_monotone
    corrected_final = np.minimum(corrected_final, 1.0)

    reject = corrected_final <= alpha
    return corrected_final, reject


# ── Per-Feature Test ──────────────────────────────────────────────────────────

def run_feature_test(
    feature_name: str,
    group1: np.ndarray,
    group2: np.ndarray,
    group1_name: str = "real",
    group2_name: str = "fake",
) -> dict:
    """Run Mann-Whitney U test for one feature between two groups.

    Args:
        feature_name: Name of the gaze feature.
        group1: Values for group 1 (e.g., real).
        group2: Values for group 2 (e.g., fake).
        group1_name: Label for group 1.
        group2_name: Label for group 2.

    Returns:
        Dict with test statistics, p-value, and effect size.
    """
    group1 = group1[~np.isnan(group1)]
    group2 = group2[~np.isnan(group2)]

    if len(group1) < 2 or len(group2) < 2:
        return {
            "feature": feature_name,
            "comparison": f"{group1_name}_vs_{group2_name}",
            "n_group1": len(group1),
            "n_group2": len(group2),
            "u_statistic": None,
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
            "cohens_d": 0.0,
            "effect_size_label": "negligible",
            "mean_group1": float(np.mean(group1)) if len(group1) > 0 else None,
            "mean_group2": float(np.mean(group2)) if len(group2) > 0 else None,
            "median_group1": float(np.median(group1)) if len(group1) > 0 else None,
            "median_group2": float(np.median(group2)) if len(group2) > 0 else None,
        }

    u_stat, p_val = stats.mannwhitneyu(group1, group2, alternative="two-sided")
    r = rank_biserial_correlation(u_stat, len(group1), len(group2))
    d = cohens_d(group1, group2)

    return {
        "feature": feature_name,
        "comparison": f"{group1_name}_vs_{group2_name}",
        "n_group1": int(len(group1)),
        "n_group2": int(len(group2)),
        "u_statistic": float(u_stat),
        "p_value": float(p_val),
        "rank_biserial_r": float(r),
        "cohens_d": float(d),
        "effect_size_label": interpret_effect_size(r),
        "mean_group1": float(np.mean(group1)),
        "mean_group2": float(np.mean(group2)),
        "median_group1": float(np.median(group1)),
        "median_group2": float(np.median(group2)),
    }


# ── Full Statistical Analysis ─────────────────────────────────────────────────

def run_statistical_analysis(
    features_df: pd.DataFrame,
    alpha: float = 0.05,
    comparisons: Optional[list[tuple[str, str]]] = None,
) -> dict:
    """Run Mann-Whitney U tests for all features across all comparison pairs.

    Args:
        features_df: Feature DataFrame with a 'label' column.
        alpha: Significance threshold (before correction).
        comparisons: List of (label_a, label_b) tuples to compare.
                     If None, all pairwise label combinations are tested.

    Returns:
        Full statistical report dict.
    """
    feature_cols = get_feature_cols(features_df)
    available_labels = features_df["label"].unique().tolist()
    logger.info(
        "Running statistical tests on %d features across labels: %s",
        len(feature_cols), available_labels,
    )

    if comparisons is None:
        comparisons = [
            (a, b)
            for i, a in enumerate(sorted(available_labels))
            for b in sorted(available_labels)[i + 1:]
        ]

    all_results: dict[str, list] = {}

    for label_a, label_b in comparisons:
        comparison_key = f"{label_a}_vs_{label_b}"
        group_a_df = features_df[features_df["label"] == label_a]
        group_b_df = features_df[features_df["label"] == label_b]

        if len(group_a_df) == 0 or len(group_b_df) == 0:
            logger.warning("Skipping %s — one group is empty", comparison_key)
            continue

        logger.info(
            "Comparison: %s (n=%d) vs %s (n=%d)",
            label_a, len(group_a_df), label_b, len(group_b_df),
        )

        raw_results: list[dict] = []
        for feat in feature_cols:
            g1 = group_a_df[feat].values.astype(float)
            g2 = group_b_df[feat].values.astype(float)
            result = run_feature_test(feat, g1, g2, label_a, label_b)
            raw_results.append(result)

        # Multiple comparison correction
        p_values = np.array([r["p_value"] for r in raw_results])

        # Bonferroni
        bonf_p, bonf_alpha = bonferroni_correction(p_values, alpha)
        # FDR
        fdr_p, fdr_reject = fdr_correction(p_values, alpha)

        for i, result in enumerate(raw_results):
            result["p_bonferroni"] = float(bonf_p[i])
            result["p_fdr"] = float(fdr_p[i])
            result["significant_bonferroni"] = bool(bonf_p[i] <= alpha)
            result["significant_fdr"] = bool(fdr_reject[i])
            result["significant_uncorrected"] = bool(p_values[i] <= alpha)

        all_results[comparison_key] = raw_results

        # Log significant features
        sig_bonf = [r for r in raw_results if r["significant_bonferroni"]]
        sig_fdr = [r for r in raw_results if r["significant_fdr"]]
        logger.info(
            "%s: %d/%d features significant (Bonferroni), %d/%d (FDR)",
            comparison_key, len(sig_bonf), len(raw_results),
            len(sig_fdr), len(raw_results),
        )
        for r in sorted(sig_fdr, key=lambda x: x["p_fdr"]):
            logger.info(
                "  %-40s p=%.4e, r=%.3f (%s)",
                r["feature"], r["p_fdr"], r["rank_biserial_r"], r["effect_size_label"],
            )

    report = {
        "alpha": alpha,
        "n_features": len(feature_cols),
        "comparisons": all_results,
        "feature_cols": feature_cols,
    }
    return report


# ── Output Formatting ─────────────────────────────────────────────────────────

def results_to_dataframe(report: dict) -> pd.DataFrame:
    """Flatten statistical results into a single DataFrame for the paper table.

    Args:
        report: Output of run_statistical_analysis.

    Returns:
        DataFrame with all features × comparisons.
    """
    rows = []
    for comparison_key, results_list in report["comparisons"].items():
        for r in results_list:
            rows.append({
                "comparison": comparison_key,
                "feature": r["feature"],
                "n_group1": r["n_group1"],
                "n_group2": r["n_group2"],
                "mean_group1": round(r.get("mean_group1", float("nan")), 4),
                "mean_group2": round(r.get("mean_group2", float("nan")), 4),
                "median_group1": round(r.get("median_group1", float("nan")), 4),
                "median_group2": round(r.get("median_group2", float("nan")), 4),
                "u_statistic": r.get("u_statistic"),
                "p_value": r["p_value"],
                "p_bonferroni": r["p_bonferroni"],
                "p_fdr": r["p_fdr"],
                "rank_biserial_r": r["rank_biserial_r"],
                "cohens_d": r["cohens_d"],
                "effect_size": r["effect_size_label"],
                "sig_bonferroni": r["significant_bonferroni"],
                "sig_fdr": r["significant_fdr"],
            })
    return pd.DataFrame(rows)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical significance tests for gaze features")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--features", required=True, help="Gaze features CSV with 'label' column")
    parser.add_argument("--output-dir", default="results/statistical_tests/")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))

    features_df = pd.read_csv(args.features)
    if "label" not in features_df.columns:
        raise ValueError("Features CSV must contain a 'label' column.")

    report = run_statistical_analysis(features_df, alpha=args.alpha)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON report
    json_path = output_dir / "statistical_tests.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Statistical report saved: %s", json_path)

    # Save CSV table
    df = results_to_dataframe(report)
    csv_path = output_dir / "statistical_tests.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Results table saved: %s (%d rows)", csv_path, len(df))

    # Print summary of most significant features
    sig_df = df[df["sig_fdr"]].sort_values("p_fdr")
    if len(sig_df) > 0:
        logger.info("\n=== Significant features (FDR-corrected) ===")
        for _, row in sig_df.iterrows():
            logger.info(
                "[%s] %s: p_fdr=%.4e, r=%.3f (%s)",
                row["comparison"], row["feature"],
                row["p_fdr"], row["rank_biserial_r"], row["effect_size"],
            )
    else:
        logger.info("No features significant after FDR correction at alpha=%.2f", args.alpha)


if __name__ == "__main__":
    main()
