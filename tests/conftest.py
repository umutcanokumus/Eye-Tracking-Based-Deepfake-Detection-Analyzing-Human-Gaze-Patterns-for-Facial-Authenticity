"""
Shared pytest fixtures for the eye-tracking deepfake detection test suite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── Minimal synthetic gaze data ───────────────────────────────────────────────

@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def screen_params() -> dict:
    return {
        "screen_width_px": 1920,
        "screen_width_cm": 53.1,
        "viewing_distance_cm": 65.0,
    }


@pytest.fixture
def raw_gaze_df(rng) -> pd.DataFrame:
    """Minimal raw gaze DataFrame for 2 participants × 3 images."""
    rows = []
    t = 0.0
    for pid in ["P01", "P02"]:
        for img_id in ["img_001", "img_002", "img_003"]:
            for _ in range(60):  # 60 samples per trial (1s at 60Hz)
                rows.append({
                    "participant_id": pid,
                    "image_id": img_id,
                    "timestamp": t,
                    "x": float(rng.integers(400, 1520)),
                    "y": float(rng.integers(200, 880)),
                    "valid": True,
                })
                t += 1000 / 60  # ms per sample at 60 Hz
    return pd.DataFrame(rows)


@pytest.fixture
def fixations_df(raw_gaze_df, screen_params) -> pd.DataFrame:
    """Fixation DataFrame extracted from raw gaze data (IVT)."""
    from src.features.fixation_extraction import extract_fixations_from_raw
    fix = extract_fixations_from_raw(
        raw_gaze_df,
        algorithm="ivt",
        drift_correction=False,
        **screen_params,
    )
    # Ensure participant_id and image_id survive the extraction
    if "participant_id" not in fix.columns:
        fix["participant_id"] = "P01"
    if "image_id" not in fix.columns:
        fix["image_id"] = "img_001"
    return fix


@pytest.fixture
def aoi_fixations_df(fixations_df) -> pd.DataFrame:
    """Fixation DataFrame with synthetic AOI labels."""
    df = fixations_df.copy()
    aoi_labels = ["left_eye", "right_eye", "nose", "mouth", "forehead", "left_cheek", "right_cheek", "background"]
    rng = np.random.default_rng(0)
    df["aoi_label"] = rng.choice(aoi_labels, size=len(df))
    return df


@pytest.fixture
def image_labels_df() -> pd.DataFrame:
    return pd.DataFrame({
        "image_id": ["img_001", "img_002", "img_003"],
        "label": ["real", "gan_fake", "diffusion_fake"],
    })


@pytest.fixture
def features_df(aoi_fixations_df, image_labels_df) -> pd.DataFrame:
    """Full gaze feature DataFrame for testing classifiers."""
    from src.features.gaze_features import extract_all_features
    return extract_all_features(
        aoi_fixations_df,
        labels_df=image_labels_df,
    )


@pytest.fixture
def calibration_df(rng) -> pd.DataFrame:
    """Synthetic calibration DataFrame."""
    rows = []
    for pid in ["P01", "P02"]:
        for pt_idx in range(9):  # 9-point calibration
            tx = float(rng.integers(200, 1720))
            ty = float(rng.integers(100, 980))
            rows.append({
                "participant_id": pid,
                "point_index": pt_idx,
                "target_x": tx,
                "target_y": ty,
                "gaze_x": tx + float(rng.normal(0, 15)),
                "gaze_y": ty + float(rng.normal(0, 15)),
                "timestamp": float(rng.integers(0, 10000)),
            })
    return pd.DataFrame(rows)
