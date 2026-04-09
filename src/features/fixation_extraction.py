"""
B4 — Raw Gaze Data → Fixation Extraction.

Implements two standard fixation detection algorithms:
  - IVT: Velocity-Threshold Identification (velocity threshold: 30 deg/s)
  - I-DT: Dispersion-Threshold Identification (dispersion: 1 deg, min dur: 100 ms)

Input CSV columns: timestamp (ms), x (px), y (px), participant_id, image_id
Output DataFrame: start_time, end_time, duration, x, y, participant_id, image_id

Run:
    python src/features/fixation_extraction.py --config configs/config.yaml --input data/raw/gaze.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from src.utils import get_logger, load_config, pixels_to_degrees, set_global_seed

logger = get_logger(__name__)


# ── Drift Correction ──────────────────────────────────────────────────────────

def apply_drift_correction(
    gaze_df: pd.DataFrame,
    reference_x: float,
    reference_y: float,
    window_ms: float = 500.0,
) -> pd.DataFrame:
    """Correct slow gaze drift relative to a central reference point.

    Computes a rolling mean of gaze position over `window_ms` milliseconds
    and subtracts the deviation from the reference point.

    Args:
        gaze_df: Raw gaze DataFrame with columns (timestamp, x, y).
        reference_x: Expected fixation x in pixels (e.g., screen centre).
        reference_y: Expected fixation y in pixels.
        window_ms: Size of the smoothing window in milliseconds.

    Returns:
        Copy of gaze_df with corrected x, y columns.
    """
    df = gaze_df.copy()

    # Estimate window in samples (assumes uniform sampling)
    if len(df) < 2:
        return df
    dt = np.median(np.diff(df["timestamp"].values))
    window_samples = max(1, int(window_ms / dt))

    df["x_smooth"] = uniform_filter1d(df["x"].values, size=window_samples)
    df["y_smooth"] = uniform_filter1d(df["y"].values, size=window_samples)

    x_drift = df["x_smooth"] - reference_x
    y_drift = df["y_smooth"] - reference_y

    df["x"] = df["x"] - x_drift
    df["y"] = df["y"] - y_drift
    df.drop(columns=["x_smooth", "y_smooth"], inplace=True)

    return df


# ── IVT Algorithm ─────────────────────────────────────────────────────────────

def compute_angular_velocity(
    x: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    screen_width_px: int,
    screen_width_cm: float,
    viewing_distance_cm: float,
) -> np.ndarray:
    """Compute instantaneous gaze velocity in degrees per second.

    Args:
        x: Gaze x-coordinates in pixels.
        y: Gaze y-coordinates in pixels.
        timestamps: Timestamps in milliseconds.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.

    Returns:
        Array of velocities in degrees/second (same length as input).
    """
    dt_sec = np.diff(timestamps) / 1000.0  # ms → s
    dt_sec = np.maximum(dt_sec, 1e-6)       # avoid division by zero

    dx_px = np.diff(x)
    dy_px = np.diff(y)
    dist_px = np.sqrt(dx_px**2 + dy_px**2)

    # Convert pixel distance to degrees
    dist_deg = np.array([
        pixels_to_degrees(d, screen_width_px, screen_width_cm, viewing_distance_cm)
        for d in dist_px
    ])

    velocity = dist_deg / dt_sec

    # Prepend 0 so output length matches input
    return np.concatenate([[0.0], velocity])


def ivt_fixation_detection(
    gaze_df: pd.DataFrame,
    velocity_threshold_dps: float = 30.0,
    min_duration_ms: float = 100.0,
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
) -> pd.DataFrame:
    """Detect fixations using the Velocity-Threshold Identification algorithm.

    Samples with velocity < threshold are classified as fixations.
    Consecutive fixation samples are merged; merged groups shorter than
    `min_duration_ms` are discarded.

    Args:
        gaze_df: Raw gaze data with columns (timestamp, x, y).
        velocity_threshold_dps: Maximum velocity (deg/s) for fixation classification.
        min_duration_ms: Minimum fixation duration in milliseconds.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Participant–screen distance in cm.

    Returns:
        DataFrame of fixations: start_time, end_time, duration, x, y.
    """
    df = gaze_df.sort_values("timestamp").reset_index(drop=True)

    velocities = compute_angular_velocity(
        df["x"].values,
        df["y"].values,
        df["timestamp"].values,
        screen_width_px,
        screen_width_cm,
        viewing_distance_cm,
    )
    df["velocity"] = velocities
    df["is_fixation"] = df["velocity"] < velocity_threshold_dps

    fixations = _merge_fixation_samples(df, min_duration_ms)
    return fixations


# ── I-DT Algorithm ────────────────────────────────────────────────────────────

def _dispersion(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Salvucci & Goldberg dispersion: (max-min x) + (max-min y) in pixels."""
    return float((x.max() - x.min()) + (y.max() - y.min()))


def idt_fixation_detection(
    gaze_df: pd.DataFrame,
    dispersion_threshold_deg: float = 1.0,
    min_duration_ms: float = 100.0,
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
) -> pd.DataFrame:
    """Detect fixations using the Dispersion-Threshold Identification algorithm.

    Uses a sliding window: if all points within the window have dispersion
    below threshold, a fixation is detected and the window expands.

    Args:
        gaze_df: Raw gaze data with columns (timestamp, x, y).
        dispersion_threshold_deg: Max dispersion in degrees for a fixation window.
        min_duration_ms: Minimum window duration to be called a fixation.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Participant–screen distance in cm.

    Returns:
        DataFrame of fixations: start_time, end_time, duration, x, y.
    """
    disp_px = pixels_to_degrees.__wrapped__ if hasattr(pixels_to_degrees, "__wrapped__") else None

    # Convert threshold from degrees to pixels
    import math
    threshold_cm = 2 * viewing_distance_cm * math.tan(math.radians(dispersion_threshold_deg / 2))
    cm_per_px = screen_width_cm / screen_width_px
    threshold_px = threshold_cm / cm_per_px

    df = gaze_df.sort_values("timestamp").reset_index(drop=True)
    timestamps = df["timestamp"].values
    xs = df["x"].values
    ys = df["y"].values
    n = len(df)

    fixations: list[dict] = []
    i = 0

    while i < n:
        # Find minimum window that meets min_duration
        j = i
        while j < n and (timestamps[j] - timestamps[i]) < min_duration_ms:
            j += 1

        if j >= n:
            break

        # Check dispersion in current window
        window_x = xs[i:j+1]
        window_y = ys[i:j+1]
        disp = _dispersion(window_x, window_y)

        if disp <= threshold_px:
            # Fixation detected — expand window
            while j + 1 < n:
                new_x = np.append(window_x, xs[j+1])
                new_y = np.append(window_y, ys[j+1])
                if _dispersion(new_x, new_y) <= threshold_px:
                    j += 1
                    window_x = new_x
                    window_y = new_y
                else:
                    break

            fixations.append(
                {
                    "start_time": float(timestamps[i]),
                    "end_time": float(timestamps[j]),
                    "duration": float(timestamps[j] - timestamps[i]),
                    "x": float(xs[i:j+1].mean()),
                    "y": float(ys[i:j+1].mean()),
                }
            )
            i = j + 1
        else:
            i += 1

    return pd.DataFrame(fixations) if fixations else _empty_fixation_df()


# ── Shared Helper ─────────────────────────────────────────────────────────────

def _merge_fixation_samples(df: pd.DataFrame, min_duration_ms: float) -> pd.DataFrame:
    """Merge consecutive fixation-classified samples into fixation events (IVT helper)."""
    fixations: list[dict] = []
    in_fix = False
    start_idx = 0

    for idx in range(len(df)):
        if df["is_fixation"].iloc[idx] and not in_fix:
            in_fix = True
            start_idx = idx
        elif not df["is_fixation"].iloc[idx] and in_fix:
            in_fix = False
            end_idx = idx - 1
            t_start = df["timestamp"].iloc[start_idx]
            t_end = df["timestamp"].iloc[end_idx]
            duration = t_end - t_start
            if duration >= min_duration_ms:
                fixations.append(
                    {
                        "start_time": float(t_start),
                        "end_time": float(t_end),
                        "duration": float(duration),
                        "x": float(df["x"].iloc[start_idx:end_idx+1].mean()),
                        "y": float(df["y"].iloc[start_idx:end_idx+1].mean()),
                    }
                )

    # Handle fixation at end of sequence
    if in_fix:
        end_idx = len(df) - 1
        t_start = df["timestamp"].iloc[start_idx]
        t_end = df["timestamp"].iloc[end_idx]
        duration = t_end - t_start
        if duration >= min_duration_ms:
            fixations.append(
                {
                    "start_time": float(t_start),
                    "end_time": float(t_end),
                    "duration": float(duration),
                    "x": float(df["x"].iloc[start_idx:end_idx+1].mean()),
                    "y": float(df["y"].iloc[start_idx:end_idx+1].mean()),
                }
            )

    return pd.DataFrame(fixations) if fixations else _empty_fixation_df()


def _empty_fixation_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["start_time", "end_time", "duration", "x", "y"])


# ── Per-Participant Pipeline ──────────────────────────────────────────────────

def extract_fixations_from_raw(
    raw_df: pd.DataFrame,
    algorithm: Literal["ivt", "idt", "both"] = "ivt",
    drift_correction: bool = True,
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
    ivt_velocity_threshold: float = 30.0,
    ivt_min_duration: float = 100.0,
    idt_dispersion_threshold: float = 1.0,
    idt_min_duration: float = 100.0,
) -> pd.DataFrame:
    """Extract fixations from a raw gaze DataFrame grouped by participant and image.

    Input columns: timestamp, x, y, participant_id, image_id
    Output columns: start_time, end_time, duration, x, y, participant_id, image_id

    Args:
        raw_df: Raw gaze data.
        algorithm: Fixation detection algorithm to use.
        drift_correction: Whether to apply drift correction.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Participant–screen distance in cm.
        ivt_velocity_threshold: IVT velocity threshold (deg/s).
        ivt_min_duration: IVT minimum fixation duration (ms).
        idt_dispersion_threshold: I-DT dispersion threshold (deg).
        idt_min_duration: I-DT minimum fixation duration (ms).

    Returns:
        Fixation DataFrame with participant and image metadata.
    """
    required = {"timestamp", "x", "y", "participant_id", "image_id"}
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Raw gaze DataFrame missing columns: {missing}")

    screen_cx = screen_width_px / 2
    screen_cy = 1080 / 2  # assume 1080p; configurable if needed

    all_fixations: list[pd.DataFrame] = []

    for (pid, img_id), group in raw_df.groupby(["participant_id", "image_id"]):
        group = group.sort_values("timestamp").reset_index(drop=True)

        if drift_correction:
            group = apply_drift_correction(group, screen_cx, screen_cy)

        if algorithm in ("ivt", "both"):
            fix_df = ivt_fixation_detection(
                group,
                velocity_threshold_dps=ivt_velocity_threshold,
                min_duration_ms=ivt_min_duration,
                screen_width_px=screen_width_px,
                screen_width_cm=screen_width_cm,
                viewing_distance_cm=viewing_distance_cm,
            )
            fix_df["algorithm"] = "ivt"
            fix_df["participant_id"] = pid
            fix_df["image_id"] = img_id
            all_fixations.append(fix_df)

        if algorithm in ("idt", "both"):
            fix_df = idt_fixation_detection(
                group,
                dispersion_threshold_deg=idt_dispersion_threshold,
                min_duration_ms=idt_min_duration,
                screen_width_px=screen_width_px,
                screen_width_cm=screen_width_cm,
                viewing_distance_cm=viewing_distance_cm,
            )
            fix_df["algorithm"] = "idt"
            fix_df["participant_id"] = pid
            fix_df["image_id"] = img_id
            all_fixations.append(fix_df)

    if not all_fixations:
        logger.warning("No fixations detected in the provided gaze data.")
        return pd.DataFrame()

    result = pd.concat(all_fixations, ignore_index=True)
    logger.info(
        "Extracted %d fixations from %d participants × %d images",
        len(result),
        raw_df["participant_id"].nunique(),
        raw_df["image_id"].nunique(),
    )
    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract fixations from raw gaze data")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input", required=True, help="Path to raw gaze CSV")
    parser.add_argument("--output", default="data/processed/fixations.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)

    raw_df = pd.read_csv(args.input)
    g = cfg.gaze

    fixations = extract_fixations_from_raw(
        raw_df,
        algorithm=g.fixation_algorithm,
        drift_correction=bool(g.drift_correction),
        screen_width_px=int(g.screen_width_px),
        screen_width_cm=float(g.screen_width_cm),
        viewing_distance_cm=float(g.viewing_distance_cm),
        ivt_velocity_threshold=float(g.ivt_velocity_threshold),
        ivt_min_duration=float(g.ivt_min_fixation_duration),
        idt_dispersion_threshold=float(g.idt_dispersion_threshold),
        idt_min_duration=float(g.idt_min_fixation_duration),
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fixations.to_csv(out_path, index=False)
    logger.info("Fixations saved to %s (%d rows)", out_path, len(fixations))


if __name__ == "__main__":
    main()
