"""
B8 — Gaze Data Augmentation.

NOTE: The use of augmentation MUST be explicitly disclosed in the paper's
methodology section. Augmented samples should be clearly labelled in the
dataset and their effect evaluated in an ablation study.

Strategies:
  1. Gaussian noise injection (±0.5° gaze noise simulation)
  2. Temporal scaling (±10% scanpath time scaling)
  3. Fixation order shuffling (scanpath shuffling for non-temporal features)

All strategies are configurable via config.yaml (augmentation section)
and individually toggleable.

Run:
    python src/data/augmentation.py --config configs/config.yaml \
        --fixations data/processed/fixations_aoi.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, pixels_to_degrees, set_global_seed, degrees_to_pixels

logger = get_logger(__name__)


# ── Individual Augmentation Functions ────────────────────────────────────────

def add_gaussian_gaze_noise(
    fix: pd.DataFrame,
    noise_deg: float = 0.5,
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Add zero-mean Gaussian noise to fixation x/y coordinates.

    Simulates the typical ±0.5° spatial accuracy of desktop eye-trackers.
    NOTE: Disclosed in paper methodology — augmentation for training only.

    Args:
        fix: Fixation DataFrame with 'x' and 'y' columns.
        noise_deg: Standard deviation of noise in degrees of visual angle.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.
        rng: Optional NumPy random generator (for reproducibility).

    Returns:
        Copy of fix with noisy x, y coordinates.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Convert noise from degrees to pixels
    noise_px = degrees_to_pixels(noise_deg, screen_width_px, screen_width_cm, viewing_distance_cm)

    df = fix.copy()
    n = len(df)
    df["x"] = df["x"] + rng.normal(0, noise_px, n)
    df["y"] = df["y"] + rng.normal(0, noise_px, n)

    # Clamp to screen bounds
    df["x"] = df["x"].clip(0, screen_width_px - 1)
    df["y"] = df["y"].clip(0, 1079)  # assume 1080p

    return df


def scale_scanpath_temporally(
    fix: pd.DataFrame,
    scale_factor: float | None = None,
    scale_range: tuple[float, float] = (0.9, 1.1),
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Scale all temporal values (timestamps, durations) by a random factor.

    Simulates individual differences in viewing speed without changing
    spatial patterns.

    Args:
        fix: Fixation DataFrame with 'start_time', 'end_time', 'duration'.
        scale_factor: Fixed scale factor. If None, samples from scale_range.
        scale_range: (min, max) range for random scale factor.
        rng: NumPy random generator.

    Returns:
        Copy of fix with scaled temporal columns.
    """
    if rng is None:
        rng = np.random.default_rng()

    if scale_factor is None:
        scale_factor = float(rng.uniform(scale_range[0], scale_range[1]))

    df = fix.copy()
    for col in ("start_time", "end_time", "duration"):
        if col in df.columns:
            df[col] = df[col] * scale_factor

    return df


def shuffle_fixation_order(fix: pd.DataFrame, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Randomly shuffle the order of fixations in a scanpath.

    This breaks temporal order but preserves the set of fixated locations.
    Useful for augmenting feature-based (non-sequential) models.

    WARNING: Do NOT use for LSTM/sequence models as it destroys temporal info.

    Args:
        fix: Fixation DataFrame.
        rng: NumPy random generator.

    Returns:
        Copy of fix with shuffled row order and re-indexed start_time.
    """
    if rng is None:
        rng = np.random.default_rng()

    df = fix.sample(frac=1, random_state=rng.integers(0, 2**31)).reset_index(drop=True)

    # Re-index start_time/end_time to reflect new order
    if "duration" in df.columns:
        durations = df["duration"].values
        start_times = np.cumsum(np.concatenate([[0], durations[:-1]]))
        df["start_time"] = start_times
        df["end_time"] = start_times + durations

    return df


# ── Trial-Level Augmentation ──────────────────────────────────────────────────

def augment_trial(
    fix: pd.DataFrame,
    noise_deg: float = 0.5,
    scale_range: tuple[float, float] = (0.9, 1.1),
    do_noise: bool = True,
    do_temporal: bool = True,
    do_shuffle: bool = False,  # disabled by default for LSTM compatibility
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Apply all enabled augmentations to one fixation trial.

    Args:
        fix: Fixation rows for one (participant, image) trial.
        noise_deg: Gaussian noise std in degrees.
        scale_range: Temporal scale factor range.
        do_noise: Enable Gaussian noise injection.
        do_temporal: Enable temporal scaling.
        do_shuffle: Enable fixation order shuffling.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.
        rng: NumPy random generator.

    Returns:
        Augmented fixation DataFrame.
    """
    if rng is None:
        rng = np.random.default_rng()

    df = fix.copy()

    if do_noise:
        df = add_gaussian_gaze_noise(
            df, noise_deg, screen_width_px, screen_width_cm, viewing_distance_cm, rng
        )
    if do_temporal:
        df = scale_scanpath_temporally(df, scale_range=scale_range, rng=rng)
    if do_shuffle:
        df = shuffle_fixation_order(df, rng=rng)

    return df


# ── Dataset-Level Augmentation ────────────────────────────────────────────────

def augment_dataset(
    fixations_df: pd.DataFrame,
    augment_ratio: float = 0.3,
    noise_deg: float = 0.5,
    scale_range: tuple[float, float] = (0.9, 1.1),
    do_noise: bool = True,
    do_temporal: bool = True,
    do_shuffle: bool = False,
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply augmentation to a fraction of all trials in the dataset.

    Only augments training data — this function should never be called
    on validation or test splits.

    Args:
        fixations_df: Full fixation DataFrame.
        augment_ratio: Fraction of trials to augment (0–1).
        noise_deg: Gaussian noise std in degrees.
        scale_range: Temporal scale factor range.
        do_noise: Enable Gaussian noise.
        do_temporal: Enable temporal scaling.
        do_shuffle: Enable fixation shuffling.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.
        seed: Random seed.

    Returns:
        Original fixations combined with augmented copies, with
        an 'augmented' boolean column to distinguish them.
    """
    rng = np.random.default_rng(seed)

    # Mark all original samples as not augmented
    original = fixations_df.copy()
    original["augmented"] = False

    # Select trials to augment (by unique trial key)
    trials = fixations_df[["participant_id", "image_id"]].drop_duplicates()
    n_augment = max(1, int(len(trials) * augment_ratio))
    idx = rng.choice(len(trials), size=n_augment, replace=False)
    selected_trials = trials.iloc[idx]

    augmented_parts: list[pd.DataFrame] = []
    for _, trial_row in selected_trials.iterrows():
        pid = trial_row["participant_id"]
        img_id = trial_row["image_id"]
        trial_fix = fixations_df[
            (fixations_df["participant_id"] == pid) &
            (fixations_df["image_id"] == img_id)
        ].copy()

        aug_fix = augment_trial(
            trial_fix,
            noise_deg=noise_deg,
            scale_range=scale_range,
            do_noise=do_noise,
            do_temporal=do_temporal,
            do_shuffle=do_shuffle,
            screen_width_px=screen_width_px,
            screen_width_cm=screen_width_cm,
            viewing_distance_cm=viewing_distance_cm,
            rng=rng,
        )
        aug_fix["augmented"] = True
        # Mark augmented participant ID so it's distinguishable
        aug_fix["participant_id"] = f"{pid}_aug"
        augmented_parts.append(aug_fix)

    logger.info(
        "Augmented %d/%d trials (ratio=%.0f%%)", n_augment, len(trials), augment_ratio * 100
    )

    if augmented_parts:
        augmented_df = pd.concat(augmented_parts, ignore_index=True)
        return pd.concat([original, augmented_df], ignore_index=True)
    return original


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Augment gaze fixation data")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fixations", required=True, help="AOI-labeled fixations CSV")
    parser.add_argument("--output", default="data/processed/fixations_augmented.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)

    if not cfg.augmentation.enabled:
        logger.info("Augmentation disabled in config. Exiting.")
        return

    fixations_df = pd.read_csv(args.fixations)
    aug = cfg.augmentation
    g = cfg.gaze

    augmented = augment_dataset(
        fixations_df,
        augment_ratio=float(aug.augment_ratio),
        noise_deg=float(aug.gaussian_noise_std),
        scale_range=(float(aug.temporal_scale_min), float(aug.temporal_scale_max)),
        do_noise=True,
        do_temporal=True,
        do_shuffle=bool(aug.scanpath_shuffle),
        screen_width_px=int(g.screen_width_px),
        screen_width_cm=float(g.screen_width_cm),
        viewing_distance_cm=float(g.viewing_distance_cm),
        seed=int(cfg.project.seed),
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(out_path, index=False)
    logger.info("Augmented fixations saved: %s (%d rows)", out_path, len(augmented))


if __name__ == "__main__":
    main()
