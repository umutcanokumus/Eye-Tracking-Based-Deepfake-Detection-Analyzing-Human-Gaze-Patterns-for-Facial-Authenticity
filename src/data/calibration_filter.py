"""
B7 — Calibration Quality Filter.

Evaluates per-participant calibration data, excludes participants whose
mean calibration error exceeds 1 degree of visual angle, applies gaze
drift correction, and generates a per-participant quality report (JSON).

Run:
    python src/data/calibration_filter.py --config configs/config.yaml \
        --calibration data/raw/calibration.csv \
        --gaze data/raw/gaze.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, pixels_to_degrees, set_global_seed

logger = get_logger(__name__)

# ── Expected calibration CSV columns ─────────────────────────────────────────
# participant_id, point_index, target_x, target_y, gaze_x, gaze_y, timestamp
CALIBRATION_COLUMNS = {
    "participant_id", "point_index", "target_x", "target_y", "gaze_x", "gaze_y"
}


# ── Calibration Error Computation ────────────────────────────────────────────

def compute_calibration_error_deg(
    row: pd.Series,
    screen_width_px: int,
    screen_width_cm: float,
    viewing_distance_cm: float,
) -> float:
    """Compute angular error for one calibration point in degrees.

    Args:
        row: Row with target_x, target_y, gaze_x, gaze_y (all in pixels).
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.

    Returns:
        Euclidean angular error in degrees.
    """
    dx = float(row["gaze_x"]) - float(row["target_x"])
    dy = float(row["gaze_y"]) - float(row["target_y"])
    dist_px = float(np.sqrt(dx**2 + dy**2))
    return pixels_to_degrees(dist_px, screen_width_px, screen_width_cm, viewing_distance_cm)


def evaluate_participant_calibration(
    cal_df: pd.DataFrame,
    participant_id: str | int,
    screen_width_px: int,
    screen_width_cm: float,
    viewing_distance_cm: float,
    max_error_deg: float,
) -> dict:
    """Evaluate calibration quality for a single participant.

    Args:
        cal_df: Calibration data for this participant.
        participant_id: Participant identifier.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.
        max_error_deg: Exclusion threshold in degrees.

    Returns:
        Dict with calibration quality statistics and pass/fail status.
    """
    errors = cal_df.apply(
        lambda row: compute_calibration_error_deg(
            row, screen_width_px, screen_width_cm, viewing_distance_cm
        ),
        axis=1,
    ).values

    mean_error = float(np.mean(errors))
    max_point_error = float(np.max(errors))
    std_error = float(np.std(errors))

    passed = mean_error <= max_error_deg

    return {
        "participant_id": str(participant_id),
        "n_calibration_points": len(cal_df),
        "mean_error_deg": round(mean_error, 4),
        "max_point_error_deg": round(max_point_error, 4),
        "std_error_deg": round(std_error, 4),
        "threshold_deg": max_error_deg,
        "passed": passed,
        "excluded": not passed,
        "reason": f"mean error {mean_error:.3f}° > {max_error_deg}°" if not passed else "",
    }


# ── Drift Correction ──────────────────────────────────────────────────────────

def correct_drift_for_participant(
    gaze_df: pd.DataFrame,
    cal_df: pd.DataFrame,
) -> pd.DataFrame:
    """Apply gaze drift correction using calibration reference points.

    Estimates a global offset by comparing actual vs. expected gaze positions
    at calibration targets and subtracts this from all gaze samples.

    Args:
        gaze_df: Gaze samples for one participant (columns: x, y, timestamp).
        cal_df: Calibration data with target_x, target_y, gaze_x, gaze_y.

    Returns:
        Corrected gaze DataFrame.
    """
    if len(cal_df) == 0:
        return gaze_df

    x_offsets = cal_df["gaze_x"].values - cal_df["target_x"].values
    y_offsets = cal_df["gaze_y"].values - cal_df["target_y"].values

    mean_x_offset = float(np.mean(x_offsets))
    mean_y_offset = float(np.mean(y_offsets))

    corrected = gaze_df.copy()
    corrected["x"] = corrected["x"] - mean_x_offset
    corrected["y"] = corrected["y"] - mean_y_offset

    logger.debug(
        "Drift correction: Δx=%.2f px, Δy=%.2f px", mean_x_offset, mean_y_offset
    )
    return corrected


# ── Trial-Level Flagging ──────────────────────────────────────────────────────

def flag_low_quality_trials(
    gaze_df: pd.DataFrame,
    blink_threshold_hz: float = 0.3,
    min_samples_per_trial: int = 20,
) -> pd.DataFrame:
    """Flag individual gaze trials that have too many missing samples or blinks.

    Args:
        gaze_df: Gaze DataFrame with participant_id, image_id, and optionally
                 a 'valid' boolean column (True = valid gaze sample).
        blink_threshold_hz: Max proportion of invalid samples before flagging.
        min_samples_per_trial: Minimum valid samples required per trial.

    Returns:
        DataFrame with 'trial_quality_ok' boolean column added.
    """
    df = gaze_df.copy()

    if "valid" not in df.columns:
        df["valid"] = True  # assume all valid if not marked

    df["trial_quality_ok"] = True

    for (pid, img_id), group in df.groupby(["participant_id", "image_id"]):
        n_total = len(group)
        n_valid = group["valid"].sum()

        if n_total == 0:
            continue

        invalid_ratio = 1 - (n_valid / n_total)
        too_few = n_valid < min_samples_per_trial

        if invalid_ratio > blink_threshold_hz or too_few:
            mask = (df["participant_id"] == pid) & (df["image_id"] == img_id)
            df.loc[mask, "trial_quality_ok"] = False
            logger.debug(
                "Flagged trial (pid=%s, img=%s): invalid=%.1f%%, valid_n=%d",
                pid, img_id, invalid_ratio * 100, n_valid,
            )

    n_flagged = (~df["trial_quality_ok"]).sum()
    logger.info("Flagged %d/%d gaze samples from low-quality trials", n_flagged, len(df))
    return df


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def run_calibration_filter(
    calibration_csv: Path,
    gaze_csv: Path,
    output_gaze_csv: Path,
    report_path: Path,
    max_error_deg: float = 1.0,
    screen_width_px: int = 1920,
    screen_width_cm: float = 53.1,
    viewing_distance_cm: float = 65.0,
    apply_drift_correction: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Full calibration filtering and drift correction pipeline.

    Args:
        calibration_csv: Path to calibration data CSV.
        gaze_csv: Path to raw gaze data CSV.
        output_gaze_csv: Path to save filtered/corrected gaze data.
        report_path: Path to save JSON quality report.
        max_error_deg: Calibration error exclusion threshold.
        screen_width_px: Screen width in pixels.
        screen_width_cm: Physical screen width in cm.
        viewing_distance_cm: Viewing distance in cm.
        apply_drift_correction: Whether to correct gaze drift.

    Returns:
        Tuple of (filtered gaze DataFrame, report dict).
    """
    cal_df = pd.read_csv(calibration_csv)
    gaze_df = pd.read_csv(gaze_csv)

    # Check required columns
    missing = CALIBRATION_COLUMNS - set(cal_df.columns)
    if missing:
        raise ValueError(f"Calibration CSV missing columns: {missing}")

    participants = gaze_df["participant_id"].unique()
    report = {
        "generated_at": datetime.now().isoformat(),
        "threshold_deg": max_error_deg,
        "participants": [],
        "excluded_participants": [],
        "included_participants": [],
    }

    cleaned_gaze_parts: list[pd.DataFrame] = []

    for pid in participants:
        pid_cal = cal_df[cal_df["participant_id"] == pid]
        pid_gaze = gaze_df[gaze_df["participant_id"] == pid].copy()

        if len(pid_cal) == 0:
            logger.warning("No calibration data for participant %s — skipping", pid)
            continue

        # Evaluate calibration quality
        quality = evaluate_participant_calibration(
            pid_cal, pid, screen_width_px, screen_width_cm, viewing_distance_cm, max_error_deg
        )
        report["participants"].append(quality)

        if quality["excluded"]:
            logger.warning(
                "EXCLUDED participant %s: %s", pid, quality["reason"]
            )
            report["excluded_participants"].append(str(pid))
            continue

        report["included_participants"].append(str(pid))

        # Apply drift correction
        if apply_drift_correction:
            pid_gaze = correct_drift_for_participant(pid_gaze, pid_cal)

        cleaned_gaze_parts.append(pid_gaze)

    if not cleaned_gaze_parts:
        logger.error("All participants excluded! Check calibration data.")
        filtered_gaze = pd.DataFrame()
    else:
        filtered_gaze = pd.concat(cleaned_gaze_parts, ignore_index=True)
        filtered_gaze = flag_low_quality_trials(filtered_gaze)

    # Summary
    n_total = len(participants)
    n_excluded = len(report["excluded_participants"])
    report["summary"] = {
        "total_participants": n_total,
        "excluded": n_excluded,
        "included": n_total - n_excluded,
        "exclusion_rate_pct": round(100 * n_excluded / max(n_total, 1), 1),
    }

    # Save outputs
    output_gaze_csv.parent.mkdir(parents=True, exist_ok=True)
    filtered_gaze.to_csv(output_gaze_csv, index=False)
    logger.info("Filtered gaze saved: %s (%d rows)", output_gaze_csv, len(filtered_gaze))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Quality report saved: %s", report_path)

    logger.info(
        "Calibration filter: %d/%d participants passed (%.0f%% excluded)",
        n_total - n_excluded, n_total, 100 * n_excluded / max(n_total, 1),
    )
    return filtered_gaze, report


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Filter gaze data by calibration quality")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--calibration", required=True, help="Calibration CSV path")
    parser.add_argument("--gaze", required=True, help="Raw gaze CSV path")
    parser.add_argument("--output-gaze", default="data/processed/gaze_filtered.csv")
    parser.add_argument("--report", default="results/calibration_quality_report.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)
    g = cfg.gaze

    run_calibration_filter(
        calibration_csv=Path(args.calibration),
        gaze_csv=Path(args.gaze),
        output_gaze_csv=Path(args.output_gaze),
        report_path=Path(args.report),
        max_error_deg=float(g.max_calibration_error_deg),
        screen_width_px=int(g.screen_width_px),
        screen_width_cm=float(g.screen_width_cm),
        viewing_distance_cm=float(g.viewing_distance_cm),
        apply_drift_correction=bool(g.drift_correction),
    )


if __name__ == "__main__":
    main()
