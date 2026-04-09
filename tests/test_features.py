"""
Tests for B4, B5, B6 — Fixation extraction, AOI labeling, gaze feature extraction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.fixation_extraction import (
    ivt_fixation_detection,
    idt_fixation_detection,
    extract_fixations_from_raw,
    compute_angular_velocity,
)
from src.features.gaze_features import (
    compute_fixation_features,
    compute_saccade_features,
    compute_gaze_entropy,
    compute_convex_hull_area,
    compute_scanpath_length,
    compute_aoi_features,
    extract_features_for_trial,
    extract_all_features,
)
from src.utils import pixels_to_degrees, degrees_to_pixels


# ── utils ─────────────────────────────────────────────────────────────────────

class TestPixelDegreeConversion:
    def test_roundtrip(self, screen_params):
        px = 100.0
        deg = pixels_to_degrees(px, **screen_params)
        px_back = degrees_to_pixels(deg, **screen_params)
        assert abs(px - px_back) < 1e-6

    def test_zero(self, screen_params):
        assert pixels_to_degrees(0, **screen_params) == pytest.approx(0.0, abs=1e-6)

    def test_positive(self, screen_params):
        assert pixels_to_degrees(50, **screen_params) > 0


# ── fixation extraction ───────────────────────────────────────────────────────

class TestIVT:
    def test_returns_dataframe(self, raw_gaze_df, screen_params):
        trial = raw_gaze_df[
            (raw_gaze_df["participant_id"] == "P01") &
            (raw_gaze_df["image_id"] == "img_001")
        ].copy()
        fix = ivt_fixation_detection(trial, **screen_params)
        assert isinstance(fix, pd.DataFrame)
        assert set(["start_time", "end_time", "duration", "x", "y"]).issubset(fix.columns)

    def test_durations_positive(self, raw_gaze_df, screen_params):
        trial = raw_gaze_df[
            (raw_gaze_df["participant_id"] == "P01") &
            (raw_gaze_df["image_id"] == "img_001")
        ]
        fix = ivt_fixation_detection(trial, **screen_params)
        if len(fix) > 0:
            assert (fix["duration"] >= 0).all()

    def test_min_duration_respected(self, raw_gaze_df, screen_params):
        trial = raw_gaze_df[
            (raw_gaze_df["participant_id"] == "P01") &
            (raw_gaze_df["image_id"] == "img_001")
        ]
        fix = ivt_fixation_detection(trial, min_duration_ms=100.0, **screen_params)
        if len(fix) > 0:
            assert (fix["duration"] >= 100.0 - 1e-3).all()


class TestIDT:
    def test_returns_dataframe(self, raw_gaze_df, screen_params):
        trial = raw_gaze_df[
            (raw_gaze_df["participant_id"] == "P01") &
            (raw_gaze_df["image_id"] == "img_001")
        ]
        fix = idt_fixation_detection(trial, **screen_params)
        assert isinstance(fix, pd.DataFrame)

    def test_durations_nonnegative(self, raw_gaze_df, screen_params):
        trial = raw_gaze_df[
            (raw_gaze_df["participant_id"] == "P01") &
            (raw_gaze_df["image_id"] == "img_001")
        ]
        fix = idt_fixation_detection(trial, **screen_params)
        if len(fix) > 0:
            assert (fix["duration"] >= 0).all()


class TestExtractFixationsFromRaw:
    def test_full_pipeline_ivt(self, raw_gaze_df, screen_params):
        result = extract_fixations_from_raw(raw_gaze_df, algorithm="ivt", drift_correction=False, **screen_params)
        assert isinstance(result, pd.DataFrame)
        assert "participant_id" in result.columns
        assert "image_id" in result.columns

    def test_full_pipeline_idt(self, raw_gaze_df, screen_params):
        result = extract_fixations_from_raw(raw_gaze_df, algorithm="idt", drift_correction=False, **screen_params)
        assert isinstance(result, pd.DataFrame)

    def test_both_algorithms(self, raw_gaze_df, screen_params):
        result = extract_fixations_from_raw(raw_gaze_df, algorithm="both", drift_correction=False, **screen_params)
        assert "algorithm" in result.columns
        algorithms = result["algorithm"].unique().tolist()
        assert "ivt" in algorithms
        assert "idt" in algorithms

    def test_missing_columns_raises(self):
        bad_df = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
        with pytest.raises(ValueError, match="missing columns"):
            extract_fixations_from_raw(bad_df)

    def test_no_participant_leakage(self, raw_gaze_df, screen_params):
        """Verify that participant_id is preserved per trial group."""
        result = extract_fixations_from_raw(raw_gaze_df, algorithm="ivt", drift_correction=False, **screen_params)
        if len(result) > 0:
            participant_ids = result["participant_id"].unique()
            assert set(participant_ids).issubset({"P01", "P02"})


# ── gaze feature extraction ───────────────────────────────────────────────────

class TestFixationFeatures:
    def test_zero_fixations(self):
        empty = pd.DataFrame(columns=["duration", "x", "y"])
        feats = compute_fixation_features(empty)
        assert feats["fixation_count"] == 0
        assert feats["mean_fixation_duration"] == 0

    def test_single_fixation(self):
        fix = pd.DataFrame({"duration": [250.0], "x": [960.0], "y": [540.0]})
        feats = compute_fixation_features(fix)
        assert feats["fixation_count"] == 1
        assert feats["mean_fixation_duration"] == pytest.approx(250.0)

    def test_keys_present(self):
        fix = pd.DataFrame({"duration": [200.0, 300.0, 150.0], "x": [100, 200, 300], "y": [100, 200, 300]})
        feats = compute_fixation_features(fix)
        expected_keys = {"fixation_count", "mean_fixation_duration", "total_fixation_duration", "median_fixation_duration", "std_fixation_duration"}
        assert expected_keys.issubset(feats.keys())


class TestSaccadeFeatures:
    def test_single_fixation_returns_zeros(self):
        fix = pd.DataFrame({"x": [960.0], "y": [540.0], "duration": [200.0], "start_time": [0.0], "end_time": [200.0]})
        feats = compute_saccade_features(fix)
        assert feats["saccade_count"] == 0

    def test_two_fixations(self):
        fix = pd.DataFrame({
            "x": [100.0, 300.0],
            "y": [100.0, 300.0],
            "duration": [200.0, 200.0],
            "start_time": [0.0, 250.0],
            "end_time": [200.0, 450.0],
        })
        feats = compute_saccade_features(fix)
        assert feats["saccade_count"] == 1
        expected_amp = np.sqrt((300 - 100) ** 2 + (300 - 100) ** 2)
        assert feats["mean_saccade_amplitude"] == pytest.approx(expected_amp)


class TestGazeEntropy:
    def test_empty_returns_zero(self):
        assert compute_gaze_entropy(np.array([]), np.array([])) == 0.0

    def test_concentrated_low_entropy(self):
        xs = np.full(50, 960.0)
        ys = np.full(50, 540.0)
        ent_concentrated = compute_gaze_entropy(xs, ys)

        xs2 = np.linspace(0, 1920, 50)
        ys2 = np.linspace(0, 1080, 50)
        ent_spread = compute_gaze_entropy(xs2, ys2)

        assert ent_concentrated < ent_spread

    def test_nonnegative(self):
        rng = np.random.default_rng(0)
        xs = rng.uniform(0, 1920, 30)
        ys = rng.uniform(0, 1080, 30)
        assert compute_gaze_entropy(xs, ys) >= 0


class TestConvexHullArea:
    def test_fewer_than_three_returns_zero(self):
        assert compute_convex_hull_area(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == 0.0

    def test_collinear_returns_zero_or_small(self):
        xs = np.linspace(0, 100, 10)
        ys = np.zeros(10)
        area = compute_convex_hull_area(xs, ys)
        assert area == pytest.approx(0.0, abs=1.0)

    def test_square_area(self):
        xs = np.array([0.0, 100.0, 100.0, 0.0])
        ys = np.array([0.0, 0.0, 100.0, 100.0])
        area = compute_convex_hull_area(xs, ys)
        assert area == pytest.approx(10000.0, rel=0.01)


class TestScanpathLength:
    def test_empty_returns_zero(self):
        assert compute_scanpath_length(np.array([]), np.array([])) == 0.0

    def test_single_point_returns_zero(self):
        assert compute_scanpath_length(np.array([100.0]), np.array([100.0])) == 0.0

    def test_two_points(self):
        length = compute_scanpath_length(np.array([0.0, 3.0]), np.array([0.0, 4.0]))
        assert length == pytest.approx(5.0)


class TestAOIFeatures:
    def test_keys_present(self, aoi_fixations_df):
        trial = aoi_fixations_df[
            (aoi_fixations_df["participant_id"] == "P01") &
            (aoi_fixations_df["image_id"] == "img_001")
        ]
        feats = compute_aoi_features(trial)
        assert "aoi_count_left_eye" in feats
        assert "aoi_count_right_eye" in feats
        assert "aoi_trans_left_eye_nose" in feats

    def test_counts_nonnegative(self, aoi_fixations_df):
        trial = aoi_fixations_df[
            (aoi_fixations_df["participant_id"] == "P01") &
            (aoi_fixations_df["image_id"] == "img_001")
        ]
        feats = compute_aoi_features(trial)
        count_feats = {k: v for k, v in feats.items() if k.startswith("aoi_count_")}
        assert all(v >= 0 for v in count_feats.values())


class TestExtractAllFeatures:
    def test_output_shape(self, aoi_fixations_df, image_labels_df):
        result = extract_all_features(aoi_fixations_df, labels_df=image_labels_df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "participant_id" in result.columns
        assert "image_id" in result.columns

    def test_no_nan_in_basic_features(self, aoi_fixations_df, image_labels_df):
        result = extract_all_features(aoi_fixations_df, labels_df=image_labels_df)
        basic_cols = ["fixation_count", "gaze_entropy", "scanpath_length"]
        for col in basic_cols:
            if col in result.columns:
                assert result[col].notna().all(), f"NaN found in {col}"

    def test_label_merged(self, aoi_fixations_df, image_labels_df):
        result = extract_all_features(aoi_fixations_df, labels_df=image_labels_df)
        if "label" in result.columns:
            assert result["label"].notna().any()
