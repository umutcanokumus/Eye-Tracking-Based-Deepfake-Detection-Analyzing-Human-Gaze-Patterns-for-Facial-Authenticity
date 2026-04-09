"""
B15 — Metrics Computation Module.

Computes: accuracy, AUC-ROC, F1 (macro + binary), precision, recall,
confusion matrix with bootstrap 95% confidence intervals.

Evaluates GAN fakes and diffusion model fakes separately.

Run:
    python src/evaluation/metrics.py --predictions results/predictions.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import get_logger, load_config

logger = get_logger(__name__)


# ── Core Metrics ──────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute all classification metrics for a single evaluation.

    Args:
        y_true: Ground truth binary labels (0=real, 1=fake).
        y_prob: Predicted probabilities for the fake class.
        threshold: Decision threshold for converting probabilities to labels.

    Returns:
        Dict of metric name → scalar value.
    """
    y_pred = (y_prob >= threshold).astype(int)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_binary": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    if len(np.unique(y_true)) > 1:
        metrics["auc_roc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["auc_roc"] = 0.0

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["true_negative"] = float(tn)
        metrics["false_positive"] = float(fp)
        metrics["false_negative"] = float(fn)
        metrics["true_positive"] = float(tp)
        metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return metrics


# ── Bootstrap Confidence Intervals ────────────────────────────────────────────

def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_iterations: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for a single metric.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        metric_fn: Function(y_true, y_prob) → float.
        n_iterations: Number of bootstrap resamples.
        confidence_level: CI level (e.g., 0.95 for 95% CI).
        seed: Random seed.

    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper).
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point_estimate = metric_fn(y_true, y_prob)

    boot_scores: list[float] = []
    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        y_t = y_true[idx]
        y_p = y_prob[idx]
        if len(np.unique(y_t)) < 2:
            continue  # skip degenerate samples
        try:
            boot_scores.append(metric_fn(y_t, y_p))
        except Exception:
            continue

    if not boot_scores:
        return point_estimate, point_estimate, point_estimate

    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(boot_scores, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_scores, 100 * (1 - alpha / 2)))
    return point_estimate, ci_lower, ci_upper


def compute_metrics_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, dict]:
    """Compute all metrics with bootstrap confidence intervals.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        threshold: Decision threshold.
        n_bootstrap: Bootstrap iterations.
        confidence_level: CI confidence level.
        seed: Random seed.

    Returns:
        Dict of metric_name → {'value', 'ci_lower', 'ci_upper'}.
    """
    base_metrics = compute_metrics(y_true, y_prob, threshold)
    result: dict[str, dict] = {}

    for metric_name, value in base_metrics.items():
        if metric_name in ("auc_roc", "accuracy", "f1_binary", "f1_macro", "precision", "recall"):
            if metric_name == "auc_roc":
                fn = lambda yt, yp: roc_auc_score(yt, yp)
            elif metric_name == "accuracy":
                fn = lambda yt, yp: accuracy_score(yt, (yp >= threshold).astype(int))
            elif metric_name == "f1_binary":
                fn = lambda yt, yp: f1_score(yt, (yp >= threshold).astype(int), average="binary", zero_division=0)
            elif metric_name == "f1_macro":
                fn = lambda yt, yp: f1_score(yt, (yp >= threshold).astype(int), average="macro", zero_division=0)
            elif metric_name == "precision":
                fn = lambda yt, yp: precision_score(yt, (yp >= threshold).astype(int), zero_division=0)
            elif metric_name == "recall":
                fn = lambda yt, yp: recall_score(yt, (yp >= threshold).astype(int), zero_division=0)

            _, ci_low, ci_high = bootstrap_confidence_interval(
                y_true, y_prob, fn, n_bootstrap, confidence_level, seed
            )
            result[metric_name] = {
                "value": value,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "ci_level": confidence_level,
            }
        else:
            result[metric_name] = {"value": value}

    return result


# ── Per-Generator Evaluation ──────────────────────────────────────────────────

def evaluate_per_generator(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    generator_labels: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, dict]:
    """Evaluate metrics separately for each fake generator type.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities.
        generator_labels: Array identifying generator per sample
                          (e.g., 'real', 'gan_fake', 'diffusion_fake').
        threshold: Decision threshold.

    Returns:
        Dict of generator_name → metrics dict.
    """
    results: dict[str, dict] = {}

    unique_generators = np.unique(generator_labels)
    for gen in unique_generators:
        mask = generator_labels == gen
        if mask.sum() == 0:
            continue
        gen_y = y_true[mask]
        gen_prob = y_prob[mask]
        try:
            gen_metrics = compute_metrics(gen_y, gen_prob, threshold)
        except Exception as e:
            logger.warning("Metrics failed for generator %s: %s", gen, e)
            gen_metrics = {}
        results[gen] = gen_metrics
        logger.info(
            "Generator '%s' (%d samples): AUC=%.4f, F1=%.4f",
            gen, mask.sum(),
            gen_metrics.get("auc_roc", 0),
            gen_metrics.get("f1_binary", 0),
        )

    return results


# ── ROC Curve ────────────────────────────────────────────────────────────────

def compute_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve and AUC.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.

    Returns:
        Tuple of (fpr, tpr, auc_value).
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = auc(fpr, tpr)
    return fpr, tpr, auc_val


# ── Full Evaluation Report ────────────────────────────────────────────────────

def evaluate_predictions(
    predictions_df: pd.DataFrame,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Generate a comprehensive evaluation report from a predictions DataFrame.

    Expected columns: y_true (0/1), y_prob (float), generator (str, optional).

    Args:
        predictions_df: DataFrame with prediction results.
        threshold: Decision threshold.
        n_bootstrap: Bootstrap iterations for CIs.
        confidence_level: CI confidence level.
        seed: Random seed.

    Returns:
        Full evaluation report dict.
    """
    y_true = predictions_df["y_true"].values
    y_prob = predictions_df["y_prob"].values

    report: dict = {}

    # Overall metrics with CIs
    report["overall"] = compute_metrics_with_ci(
        y_true, y_prob, threshold, n_bootstrap, confidence_level, seed
    )

    # Per-generator metrics
    if "generator" in predictions_df.columns:
        report["per_generator"] = evaluate_per_generator(
            y_true, y_prob, predictions_df["generator"].values, threshold
        )

    # ROC curve data
    fpr, tpr, roc_auc = compute_roc_curve(y_true, y_prob)
    report["roc_curve"] = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "auc": roc_auc,
    }

    # Confusion matrix
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    report["confusion_matrix"] = cm.tolist()

    logger.info(
        "Evaluation complete: AUC=%.4f, F1=%.4f, Acc=%.4f",
        report["overall"]["auc_roc"]["value"],
        report["overall"]["f1_binary"]["value"],
        report["overall"]["accuracy"]["value"],
    )
    return report


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model predictions")
    parser.add_argument("--predictions", required=True, help="CSV with y_true, y_prob columns")
    parser.add_argument("--output", default="results/evaluation_report.json")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    predictions_df = pd.read_csv(args.predictions)

    report = evaluate_predictions(
        predictions_df,
        threshold=float(cfg.evaluation.threshold),
        n_bootstrap=int(cfg.evaluation.bootstrap_n),
        confidence_level=float(cfg.evaluation.confidence_level),
        seed=int(cfg.project.seed),
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Evaluation report saved: %s", out_path)


if __name__ == "__main__":
    main()
