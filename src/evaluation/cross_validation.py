"""
B14 — GroupKFold and LOSO Cross-Validation Utilities.

CRITICAL: GroupKFold with group=participant_id is mandatory for all models.
Using standard KFold would allow the same participant's data in both
train and test, causing the model to learn participant identity rather
than deepfake detection — a fundamental methodological flaw.

Exports:
  - get_cv_splits(): return train/test index splits
  - CrossValidationRunner: orchestrates CV for any sklearn-compatible model
"""

from __future__ import annotations

from typing import Generator, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from src.utils import get_logger

logger = get_logger(__name__)


def get_cv_splits(
    df: pd.DataFrame,
    method: str = "group_kfold",
    n_splits: int = 5,
    group_col: str = "participant_id",
    label_col: str = "label",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate train/test index splits using participant-based cross-validation.

    CRITICAL: group_col must be participant_id so that no participant's data
    appears in both train and test — prevents identity-based data leakage.

    Args:
        df: DataFrame containing samples.
        method: 'group_kfold' or 'loso' (Leave-One-Subject-Out).
        n_splits: Number of folds (only used for group_kfold).
        group_col: Column name to use as grouping variable.
        label_col: Target label column (used for logging only).

    Returns:
        List of (train_indices, test_indices) tuples.
    """
    if group_col not in df.columns:
        raise ValueError(
            f"Group column '{group_col}' not found in DataFrame. "
            "GroupKFold requires participant_id — standard KFold is NOT allowed."
        )

    groups = df[group_col].values
    y = df[label_col].values if label_col in df.columns else np.zeros(len(df))
    X_dummy = np.arange(len(df)).reshape(-1, 1)

    n_participants = len(np.unique(groups))
    logger.info(
        "CV method=%s, n_splits=%d, n_participants=%d, n_samples=%d",
        method, n_splits if method == "group_kfold" else n_participants,
        n_participants, len(df),
    )

    if method == "group_kfold":
        cv = GroupKFold(n_splits=n_splits)
    elif method == "loso":
        cv = LeaveOneGroupOut()
    else:
        raise ValueError(f"Unknown CV method: {method}. Use 'group_kfold' or 'loso'.")

    splits = list(cv.split(X_dummy, y, groups=groups))

    # Validate: confirm no participant appears in both train and test
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups & test_groups
        if overlap:
            raise RuntimeError(
                f"DATA LEAKAGE DETECTED in fold {fold_idx}: "
                f"participants {overlap} appear in both train and test!"
            )

    logger.info("GroupKFold validation passed — no participant overlap across %d folds", len(splits))
    return splits


def aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    """Aggregate per-fold metrics into mean ± std summary.

    Args:
        fold_metrics: List of dicts, each with scalar metric values.

    Returns:
        Dict with {metric}_mean and {metric}_std for all numeric metrics.
    """
    numeric_keys = [
        k for k in fold_metrics[0]
        if isinstance(fold_metrics[0][k], (int, float))
        and k != "fold"
    ]

    aggregate: dict = {"n_folds": len(fold_metrics), "fold_results": fold_metrics}

    for key in numeric_keys:
        values = [m[key] for m in fold_metrics]
        aggregate[f"{key}_mean"] = float(np.mean(values))
        aggregate[f"{key}_std"] = float(np.std(values))
        aggregate[f"{key}_min"] = float(np.min(values))
        aggregate[f"{key}_max"] = float(np.max(values))

    return aggregate


def log_cv_summary(aggregate: dict, model_name: str = "") -> None:
    """Print a formatted cross-validation summary to the logger."""
    prefix = f"[{model_name}] " if model_name else ""
    logger.info(
        "%sCross-validation summary (%d folds):", prefix, aggregate.get("n_folds", "?")
    )
    for key, val in aggregate.items():
        if key.endswith("_mean"):
            metric = key[:-5]
            std = aggregate.get(f"{metric}_std", 0.0)
            logger.info("  %s%s: %.4f ± %.4f", prefix, metric, val, std)
