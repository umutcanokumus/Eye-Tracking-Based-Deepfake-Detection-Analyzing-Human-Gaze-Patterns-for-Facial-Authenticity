"""
B6 — Gaze Feature Extraction Module.

Computes the full gaze feature vector per (participant_id, image_id) pair:

  Fixation-based (5):
    fixation_count, mean_fixation_duration, total_fixation_duration,
    median_fixation_duration, std_fixation_duration

  Saccade-based (4):
    saccade_count, mean_saccade_amplitude, total_saccade_duration,
    mean_saccade_duration

  Spatial (3):
    gaze_entropy (Shannon on 8×8 grid), convex_hull_area, scanpath_length

  AOI-based (14):
    aoi_fixation_counts (7-dim), aoi_transition_matrix (7×7 = 49, flattened)
    → but stored as separate aoi_* columns

Output: pandas DataFrame saved as both CSV and HDF5.

Run:
    python src/features/gaze_features.py --config configs/config.yaml \
        --fixations data/processed/fixations_aoi.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from src.features.aoi_labeling import AOI_NAMES, AOI_BACKGROUND
from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

ALL_AOI = AOI_NAMES  # ordered list of 7 AOI names
N_AOI = len(ALL_AOI)


# ── Feature Functions ─────────────────────────────────────────────────────────

def compute_fixation_features(fix: pd.DataFrame) -> dict[str, float]:
    """Compute fixation statistics for a single trial (participant × image).

    Args:
        fix: Fixation rows for one trial (columns: duration, x, y).

    Returns:
        Dict of fixation feature name → value.
    """
    if len(fix) == 0:
        return {
            "fixation_count": 0.0,
            "mean_fixation_duration": 0.0,
            "total_fixation_duration": 0.0,
            "median_fixation_duration": 0.0,
            "std_fixation_duration": 0.0,
        }

    durations = fix["duration"].values
    return {
        "fixation_count": float(len(fix)),
        "mean_fixation_duration": float(np.mean(durations)),
        "total_fixation_duration": float(np.sum(durations)),
        "median_fixation_duration": float(np.median(durations)),
        "std_fixation_duration": float(np.std(durations)),
    }


def compute_saccade_features(fix: pd.DataFrame) -> dict[str, float]:
    """Compute saccade statistics from consecutive fixation positions.

    Saccades are inferred as the Euclidean distance between consecutive
    fixation centroids. Saccade duration is approximated from the gap
    between fixation end and next fixation start.

    Args:
        fix: Fixation rows sorted by start_time.

    Returns:
        Dict of saccade feature name → value.
    """
    if len(fix) < 2:
        return {
            "saccade_count": 0.0,
            "mean_saccade_amplitude": 0.0,
            "total_saccade_duration": 0.0,
            "mean_saccade_duration": 0.0,
        }

    fix = fix.sort_values("start_time").reset_index(drop=True)
    xs = fix["x"].values
    ys = fix["y"].values

    amplitudes = np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)

    # Saccade duration = gap between end of fixation[i] and start of fixation[i+1]
    if "end_time" in fix.columns and "start_time" in fix.columns:
        gaps = fix["start_time"].values[1:] - fix["end_time"].values[:-1]
        gaps = np.maximum(gaps, 0)  # negative gaps are noise
    else:
        gaps = np.zeros(len(amplitudes))

    return {
        "saccade_count": float(len(amplitudes)),
        "mean_saccade_amplitude": float(np.mean(amplitudes)),
        "total_saccade_duration": float(np.sum(gaps)),
        "mean_saccade_duration": float(np.mean(gaps)) if len(gaps) > 0 else 0.0,
    }


def compute_gaze_entropy(
    xs: np.ndarray,
    ys: np.ndarray,
    screen_w: int = 1920,
    screen_h: int = 1080,
    grid_size: int = 8,
) -> float:
    """Compute Shannon entropy of gaze distribution on an N×N grid.

    Higher entropy → gaze spread more uniformly across the face.
    Lower entropy → gaze concentrated on fewer regions (typical for fakes).

    Args:
        xs: Fixation x-coordinates in pixels.
        ys: Fixation y-coordinates in pixels.
        screen_w: Screen width in pixels (for normalization).
        screen_h: Screen height in pixels.
        grid_size: Number of bins per axis for the 2D histogram.

    Returns:
        Shannon entropy in nats.
    """
    if len(xs) == 0:
        return 0.0

    hist, _, _ = np.histogram2d(
        xs, ys,
        bins=grid_size,
        range=[[0, screen_w], [0, screen_h]],
    )
    hist = hist.flatten()
    hist = hist / (hist.sum() + 1e-12)
    entropy = -np.sum(hist * np.log(hist + 1e-12))
    return float(entropy)


def compute_convex_hull_area(xs: np.ndarray, ys: np.ndarray) -> float:
    """Compute area of the convex hull of fixation points.

    Larger area → broader spatial coverage.

    Args:
        xs: Fixation x-coordinates.
        ys: Fixation y-coordinates.

    Returns:
        Convex hull area in pixels², or 0 if fewer than 3 unique points.
    """
    if len(xs) < 3:
        return 0.0
    try:
        points = np.column_stack([xs, ys])
        hull = ConvexHull(points)
        return float(hull.volume)  # In 2D, volume == area
    except Exception:
        return 0.0


def compute_scanpath_length(xs: np.ndarray, ys: np.ndarray) -> float:
    """Total Euclidean distance along the scanpath (fixation-to-fixation).

    Args:
        xs: Fixation x-coordinates in order.
        ys: Fixation y-coordinates in order.

    Returns:
        Total path length in pixels.
    """
    if len(xs) < 2:
        return 0.0
    return float(np.sum(np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)))


def compute_aoi_features(fix: pd.DataFrame) -> dict[str, float]:
    """Compute AOI-based features for a single trial.

    Features:
      - aoi_fixation_counts: N_AOI-dim vector (count per AOI + background)
      - aoi_transition_matrix: N_AOI × N_AOI matrix (normalized row-wise)

    Args:
        fix: Fixation rows with 'aoi_label' column, sorted by start_time.

    Returns:
        Dict with aoi_count_<name> and aoi_trans_<from>_<to> entries.
    """
    features: dict[str, float] = {}

    # Fixation counts per AOI
    aoi_counts = {name: 0.0 for name in ALL_AOI}
    aoi_counts["background"] = 0.0

    if len(fix) > 0 and "aoi_label" in fix.columns:
        for aoi_name, count in fix["aoi_label"].value_counts().items():
            aoi_counts[aoi_name] = float(count)

    for aoi_name in ALL_AOI:
        features[f"aoi_count_{aoi_name}"] = aoi_counts.get(aoi_name, 0.0)
    features["aoi_count_background"] = aoi_counts.get("background", 0.0)

    # AOI transition matrix (N_AOI × N_AOI), background excluded
    trans_matrix = np.zeros((N_AOI, N_AOI), dtype=float)

    if len(fix) >= 2 and "aoi_label" in fix.columns:
        labels = fix.sort_values("start_time")["aoi_label"].tolist()
        for a, b in zip(labels[:-1], labels[1:]):
            if a in ALL_AOI and b in ALL_AOI:
                i = ALL_AOI.index(a)
                j = ALL_AOI.index(b)
                trans_matrix[i, j] += 1

        # Normalize rows
        row_sums = trans_matrix.sum(axis=1, keepdims=True)
        trans_matrix = np.divide(trans_matrix, row_sums, where=row_sums > 0)

    for i, aoi_from in enumerate(ALL_AOI):
        for j, aoi_to in enumerate(ALL_AOI):
            features[f"aoi_trans_{aoi_from}_{aoi_to}"] = float(trans_matrix[i, j])

    return features


# ── Per-Trial Aggregation ─────────────────────────────────────────────────────

def extract_features_for_trial(
    fix: pd.DataFrame,
    screen_w: int = 1920,
    screen_h: int = 1080,
    grid_size: int = 8,
) -> dict[str, float]:
    """Extract all gaze features for a single (participant, image) trial.

    Args:
        fix: Fixation rows for one trial.
        screen_w: Screen width in pixels.
        screen_h: Screen height in pixels.
        grid_size: Grid size for entropy computation.

    Returns:
        Dict of all feature name → value pairs.
    """
    fix = fix.sort_values("start_time").reset_index(drop=True) if len(fix) > 0 else fix

    features: dict[str, float] = {}
    features.update(compute_fixation_features(fix))
    features.update(compute_saccade_features(fix))

    xs = fix["x"].values if len(fix) > 0 else np.array([])
    ys = fix["y"].values if len(fix) > 0 else np.array([])

    features["gaze_entropy"] = compute_gaze_entropy(xs, ys, screen_w, screen_h, grid_size)
    features["convex_hull_area"] = compute_convex_hull_area(xs, ys)
    features["scanpath_length"] = compute_scanpath_length(xs, ys)

    features.update(compute_aoi_features(fix))

    return features


# ── Full Dataset Feature Extraction ──────────────────────────────────────────

def extract_all_features(
    fixations_df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
    screen_w: int = 1920,
    screen_h: int = 1080,
    grid_size: int = 8,
) -> pd.DataFrame:
    """Extract gaze features for every (participant_id, image_id) trial.

    Args:
        fixations_df: Fixation DataFrame with columns including
                      participant_id, image_id, and optionally aoi_label.
        labels_df: Optional DataFrame with image_id → label ('real'/'gan_fake'/etc.).
        screen_w: Screen width in pixels.
        screen_h: Screen height in pixels.
        grid_size: Entropy grid size.

    Returns:
        Feature DataFrame (one row per trial).
    """
    records: list[dict] = []

    groups = fixations_df.groupby(["participant_id", "image_id"])
    logger.info("Extracting features from %d trials...", len(groups))

    for (pid, img_id), group in groups:
        feats = extract_features_for_trial(group, screen_w, screen_h, grid_size)
        feats["participant_id"] = pid
        feats["image_id"] = img_id

        # Merge label if provided
        if labels_df is not None:
            match = labels_df[labels_df["image_id"] == img_id]
            if len(match) > 0:
                feats["label"] = match.iloc[0]["label"]

        records.append(feats)

    df = pd.DataFrame(records)
    logger.info("Feature DataFrame shape: %s", df.shape)
    return df


# ── Persistence ───────────────────────────────────────────────────────────────

def save_features(df: pd.DataFrame, base_path: Path) -> None:
    """Save feature DataFrame as both CSV and HDF5.

    Args:
        df: Feature DataFrame.
        base_path: Output path without extension (e.g., data/processed/features).
    """
    base_path.parent.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = base_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    logger.info("Features saved (CSV): %s", csv_path)

    # HDF5
    h5_path = base_path.with_suffix(".h5")
    with h5py.File(h5_path, "w") as f:
        # Store numeric columns as dataset, strings separately
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        str_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        if numeric_cols:
            f.create_dataset("features", data=df[numeric_cols].values, compression="gzip")
            f.attrs["numeric_columns"] = numeric_cols

        for col in str_cols:
            dt = h5py.special_dtype(vlen=str)
            ds = f.create_dataset(col, data=df[col].astype(str).values, dtype=dt)

    logger.info("Features saved (HDF5): %s", h5_path)


def load_features(base_path: Path) -> pd.DataFrame:
    """Load features from CSV (preferred) or HDF5 fallback.

    Args:
        base_path: Path without extension.

    Returns:
        Feature DataFrame.
    """
    csv_path = base_path.with_suffix(".csv")
    if csv_path.exists():
        return pd.read_csv(csv_path)

    h5_path = base_path.with_suffix(".h5")
    if h5_path.exists():
        with h5py.File(h5_path, "r") as f:
            numeric_cols = list(f.attrs["numeric_columns"])
            arr = f["features"][:]
            df = pd.DataFrame(arr, columns=numeric_cols)
            for key in f.keys():
                if key != "features":
                    df[key] = f[key][:].astype(str)
        return df

    raise FileNotFoundError(f"No feature file found at {base_path}(.csv|.h5)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract gaze features from fixations")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fixations", required=True, help="Path to AOI-labeled fixations CSV")
    parser.add_argument("--labels", default=None, help="Path to image labels CSV (image_id, label)")
    parser.add_argument("--output", default="data/processed/gaze_features", help="Base output path (no ext)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)

    fixations_df = pd.read_csv(args.fixations)
    labels_df = pd.read_csv(args.labels) if args.labels else None

    features_df = extract_all_features(
        fixations_df,
        labels_df=labels_df,
        screen_w=int(cfg.gaze.screen_width_px),
        screen_h=int(cfg.gaze.screen_height_px),
        grid_size=int(cfg.gaze.grid_size),
    )

    save_features(features_df, Path(args.output))


if __name__ == "__main__":
    main()
