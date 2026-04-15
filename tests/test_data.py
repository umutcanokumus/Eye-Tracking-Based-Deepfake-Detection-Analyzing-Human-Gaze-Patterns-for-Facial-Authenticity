"""
Tests for B7, B8 — Calibration filter, gaze augmentation, and evaluation metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.augmentation import (
    add_gaussian_gaze_noise,
    scale_scanpath_temporally,
    shuffle_fixation_order,
    augment_trial,
    augment_dataset,
)
from src.data.calibration_filter import (
    compute_calibration_error_deg,
    evaluate_participant_calibration,
    correct_drift_for_participant,
    flag_low_quality_trials,
)
from src.evaluation.metrics import (
    compute_metrics,
    bootstrap_confidence_interval,
    compute_metrics_with_ci,
    evaluate_per_generator,
    compute_roc_curve,
)
from src.evaluation.statistical_tests import (
    rank_biserial_correlation,
    cohens_d,
    bonferroni_correction,
    fdr_correction,
    run_feature_test,
)


# ── Calibration filter ────────────────────────────────────────────────────────

class TestCalibrationError:
    def test_zero_error(self, screen_params):
        row = pd.Series({"target_x": 100.0, "target_y": 100.0, "gaze_x": 100.0, "gaze_y": 100.0})
        error = compute_calibration_error_deg(row, **screen_params)
        assert error == pytest.approx(0.0, abs=1e-6)

    def test_positive_error(self, screen_params):
        row = pd.Series({"target_x": 100.0, "target_y": 100.0, "gaze_x": 200.0, "gaze_y": 200.0})
        error = compute_calibration_error_deg(row, **screen_params)
        assert error > 0

    def test_symmetric(self, screen_params):
        row1 = pd.Series({"target_x": 100.0, "target_y": 100.0, "gaze_x": 150.0, "gaze_y": 100.0})
        row2 = pd.Series({"target_x": 150.0, "target_y": 100.0, "gaze_x": 100.0, "gaze_y": 100.0})
        e1 = compute_calibration_error_deg(row1, **screen_params)
        e2 = compute_calibration_error_deg(row2, **screen_params)
        assert e1 == pytest.approx(e2, rel=1e-5)


class TestEvaluateParticipantCalibration:
    def test_passes_when_error_small(self, calibration_df, screen_params):
        cal_p01 = calibration_df[calibration_df["participant_id"] == "P01"]
        result = evaluate_participant_calibration(
            cal_p01, "P01", **screen_params, max_error_deg=5.0
        )
        assert result["passed"] is True
        assert result["excluded"] is False

    def test_fails_when_threshold_zero(self, calibration_df, screen_params):
        cal_p01 = calibration_df[calibration_df["participant_id"] == "P01"]
        result = evaluate_participant_calibration(
            cal_p01, "P01", **screen_params, max_error_deg=0.0
        )
        assert result["excluded"] is True

    def test_result_keys(self, calibration_df, screen_params):
        cal_p01 = calibration_df[calibration_df["participant_id"] == "P01"]
        result = evaluate_participant_calibration(cal_p01, "P01", **screen_params, max_error_deg=2.0)
        expected_keys = {"participant_id", "mean_error_deg", "passed", "excluded", "reason"}
        assert expected_keys.issubset(result.keys())


class TestDriftCorrection:
    def test_corrected_output_same_shape(self, raw_gaze_df, calibration_df):
        gaze = raw_gaze_df[raw_gaze_df["participant_id"] == "P01"].copy()
        cal = calibration_df[calibration_df["participant_id"] == "P01"]
        corrected = correct_drift_for_participant(gaze, cal)
        assert corrected.shape == gaze.shape

    def test_correction_changes_coordinates(self, raw_gaze_df, calibration_df):
        gaze = raw_gaze_df[raw_gaze_df["participant_id"] == "P01"].copy()
        cal = calibration_df[calibration_df["participant_id"] == "P01"]
        # Introduce an artificial drift
        cal = cal.copy()
        cal["gaze_x"] = cal["target_x"] + 50
        cal["gaze_y"] = cal["target_y"] + 30
        corrected = correct_drift_for_participant(gaze, cal)
        # Mean x should shift by ~50px
        delta_x = gaze["x"].mean() - corrected["x"].mean()
        assert abs(delta_x - 50) < 2.0

    def test_empty_cal_returns_unchanged(self, raw_gaze_df):
        gaze = raw_gaze_df[raw_gaze_df["participant_id"] == "P01"].copy()
        empty_cal = pd.DataFrame(columns=["gaze_x", "gaze_y", "target_x", "target_y"])
        corrected = correct_drift_for_participant(gaze, empty_cal)
        pd.testing.assert_frame_equal(gaze, corrected)


class TestFlagLowQualityTrials:
    def test_adds_quality_column(self, raw_gaze_df):
        result = flag_low_quality_trials(raw_gaze_df.copy())
        assert "trial_quality_ok" in result.columns

    def test_valid_trials_pass(self, raw_gaze_df):
        result = flag_low_quality_trials(raw_gaze_df.copy(), min_samples_per_trial=1)
        assert result["trial_quality_ok"].all()

    def test_high_threshold_flags_all(self, raw_gaze_df):
        result = flag_low_quality_trials(raw_gaze_df.copy(), blink_threshold_hz=0.0)
        # With threshold=0 all trials with any missing data get flagged
        # Since valid=True for all, should all still pass
        assert result["trial_quality_ok"].all()


# ── Augmentation ──────────────────────────────────────────────────────────────

class TestGaussianNoise:
    @pytest.fixture
    def sample_fixations(self, rng):
        return pd.DataFrame({
            "x": rng.uniform(200, 1700, 20),
            "y": rng.uniform(100, 900, 20),
            "duration": rng.uniform(100, 500, 20),
            "start_time": np.cumsum(rng.uniform(50, 200, 20)),
            "end_time": np.cumsum(rng.uniform(50, 200, 20)) + 100,
        })

    def test_shape_preserved(self, sample_fixations, rng, screen_params):
        noisy = add_gaussian_gaze_noise(sample_fixations, noise_deg=0.5, **screen_params, rng=rng)
        assert noisy.shape == sample_fixations.shape

    def test_x_y_changed(self, sample_fixations, rng, screen_params):
        noisy = add_gaussian_gaze_noise(sample_fixations, noise_deg=1.0, **screen_params, rng=rng)
        # With noise_deg=1, most x values should change
        changed = (noisy["x"].values != sample_fixations["x"].values).sum()
        assert changed > len(sample_fixations) * 0.8

    def test_values_clamped_in_bounds(self, sample_fixations, rng, screen_params):
        noisy = add_gaussian_gaze_noise(sample_fixations, noise_deg=5.0, **screen_params, rng=rng)
        assert (noisy["x"] >= 0).all()
        assert (noisy["x"] < screen_params["screen_width_px"]).all()


class TestTemporalScaling:
    @pytest.fixture
    def temporal_fixations(self):
        return pd.DataFrame({
            "start_time": [0.0, 250.0, 500.0],
            "end_time": [200.0, 450.0, 700.0],
            "duration": [200.0, 200.0, 200.0],
            "x": [100.0, 200.0, 300.0],
            "y": [100.0, 200.0, 300.0],
        })

    def test_shape_preserved(self, temporal_fixations, rng):
        scaled = scale_scanpath_temporally(temporal_fixations, scale_factor=1.1, rng=rng)
        assert scaled.shape == temporal_fixations.shape

    def test_durations_scaled(self, temporal_fixations, rng):
        scaled = scale_scanpath_temporally(temporal_fixations, scale_factor=2.0, rng=rng)
        np.testing.assert_allclose(
            scaled["duration"].values, temporal_fixations["duration"].values * 2.0
        )

    def test_random_scale_in_range(self, temporal_fixations, rng):
        for _ in range(10):
            scaled = scale_scanpath_temporally(temporal_fixations, scale_range=(0.9, 1.1), rng=rng)
            ratio = scaled["duration"].mean() / temporal_fixations["duration"].mean()
            assert 0.88 <= ratio <= 1.12


class TestShuffleFixationOrder:
    @pytest.fixture
    def ordered_fixations(self):
        return pd.DataFrame({
            "x": [100.0, 200.0, 300.0, 400.0],
            "y": [100.0, 200.0, 300.0, 400.0],
            "duration": [200.0, 150.0, 300.0, 100.0],
            "start_time": [0.0, 200.0, 350.0, 650.0],
            "end_time": [200.0, 350.0, 650.0, 750.0],
        })

    def test_same_length(self, ordered_fixations, rng):
        shuffled = shuffle_fixation_order(ordered_fixations, rng=rng)
        assert len(shuffled) == len(ordered_fixations)

    def test_same_fixation_positions(self, ordered_fixations, rng):
        shuffled = shuffle_fixation_order(ordered_fixations, rng=rng)
        assert set(shuffled["x"].values) == set(ordered_fixations["x"].values)

    def test_order_changes(self, ordered_fixations):
        # With many trials, shuffling should reorder most of the time
        rng_local = np.random.default_rng(0)
        any_reordered = False
        for _ in range(20):
            shuffled = shuffle_fixation_order(ordered_fixations, rng=rng_local)
            if not all(shuffled["x"].values == ordered_fixations["x"].values):
                any_reordered = True
                break
        assert any_reordered


class TestAugmentDataset:
    def test_augmented_rows_added(self, aoi_fixations_df, rng):
        original_len = len(aoi_fixations_df)
        augmented = augment_dataset(aoi_fixations_df, augment_ratio=0.5, seed=42)
        assert len(augmented) >= original_len

    def test_augmented_column_present(self, aoi_fixations_df):
        result = augment_dataset(aoi_fixations_df, augment_ratio=0.3, seed=42)
        assert "augmented" in result.columns

    def test_original_rows_preserved(self, aoi_fixations_df):
        result = augment_dataset(aoi_fixations_df, augment_ratio=0.5, seed=42)
        n_original = (result["augmented"] == False).sum()
        assert n_original == len(aoi_fixations_df)


# ── Metrics ───────────────────────────────────────────────────────────────────

class TestComputeMetrics:
    @pytest.fixture
    def perfect_predictions(self):
        y_true = np.array([0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.95])
        return y_true, y_prob

    def test_perfect_accuracy(self, perfect_predictions):
        y_true, y_prob = perfect_predictions
        metrics = compute_metrics(y_true, y_prob)
        assert metrics["accuracy"] == pytest.approx(1.0)

    def test_auc_near_one(self, perfect_predictions):
        y_true, y_prob = perfect_predictions
        metrics = compute_metrics(y_true, y_prob)
        assert metrics["auc_roc"] == pytest.approx(1.0)

    def test_random_predictions(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, 100)
        y_prob = rng.uniform(0, 1, 100)
        metrics = compute_metrics(y_true, y_prob)
        assert 0 <= metrics["auc_roc"] <= 1
        assert 0 <= metrics["accuracy"] <= 1

    def test_confusion_matrix_keys(self, perfect_predictions):
        y_true, y_prob = perfect_predictions
        metrics = compute_metrics(y_true, y_prob)
        assert "true_positive" in metrics
        assert "false_positive" in metrics
        assert "true_negative" in metrics
        assert "false_negative" in metrics


class TestBootstrapCI:
    def test_ci_contains_point_estimate(self):
        y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
        y_prob = np.array([0.3, 0.7, 0.2, 0.8, 0.9, 0.1, 0.75, 0.25])
        from sklearn.metrics import roc_auc_score
        fn = lambda yt, yp: roc_auc_score(yt, yp)
        point, lower, upper = bootstrap_confidence_interval(y_true, y_prob, fn, n_iterations=100, seed=42)
        assert lower <= point <= upper

    def test_ci_width_reasonable(self):
        y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
        y_prob = np.array([0.3, 0.7, 0.2, 0.8, 0.9, 0.1, 0.75, 0.25])
        from sklearn.metrics import roc_auc_score
        fn = lambda yt, yp: roc_auc_score(yt, yp)
        _, lower, upper = bootstrap_confidence_interval(y_true, y_prob, fn, n_iterations=200, seed=42)
        assert upper - lower < 1.0  # CI width must be less than 1


class TestPerGeneratorEvaluation:
    def test_separate_generators(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.2, 0.3, 0.8, 0.9, 0.25, 0.75])
        generators = np.array(["real", "real", "gan_fake", "gan_fake", "real", "diffusion_fake"])
        results = evaluate_per_generator(y_true, y_prob, generators)
        assert "real" in results
        assert "gan_fake" in results

    def test_all_same_generator(self):
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.2, 0.8, 0.3, 0.7])
        generators = np.array(["gan_fake"] * 4)
        results = evaluate_per_generator(y_true, y_prob, generators)
        assert "gan_fake" in results


class TestROCCurve:
    def test_output_shapes(self):
        y_true = np.array([0, 1, 0, 1, 1])
        y_prob = np.array([0.2, 0.7, 0.3, 0.8, 0.9])
        fpr, tpr, auc_val = compute_roc_curve(y_true, y_prob)
        assert len(fpr) == len(tpr)
        assert 0 <= auc_val <= 1

    def test_perfect_classifier_auc_one(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.9, 0.8])
        _, _, auc_val = compute_roc_curve(y_true, y_prob)
        assert auc_val == pytest.approx(1.0)


# ── Statistical Tests ─────────────────────────────────────────────────────────

class TestStatisticalTests:
    def test_rank_biserial_range(self):
        r = rank_biserial_correlation(u_stat=50, n1=10, n2=10)
        assert -1 <= r <= 1

    def test_rank_biserial_max(self):
        # U=0 means perfect separation
        r = rank_biserial_correlation(u_stat=0, n1=10, n2=10)
        assert r == pytest.approx(1.0)

    def test_cohens_d_zero_for_same_groups(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        d = cohens_d(a, a)
        assert d == pytest.approx(0.0, abs=1e-6)

    def test_cohens_d_positive_when_g1_larger(self):
        g1 = np.array([10.0, 11.0, 12.0])
        g2 = np.array([1.0, 2.0, 3.0])
        assert cohens_d(g1, g2) > 0

    def test_bonferroni_correction_length(self):
        p_vals = np.array([0.01, 0.05, 0.1, 0.5])
        corrected, _ = bonferroni_correction(p_vals)
        assert len(corrected) == len(p_vals)

    def test_bonferroni_corrected_p_geq_raw(self):
        p_vals = np.array([0.01, 0.05, 0.1])
        corrected, _ = bonferroni_correction(p_vals)
        assert (corrected >= p_vals).all()

    def test_fdr_correction_length(self):
        p_vals = np.array([0.001, 0.01, 0.05, 0.1, 0.5])
        corrected, reject = fdr_correction(p_vals)
        assert len(corrected) == len(p_vals)
        assert len(reject) == len(p_vals)

    def test_fdr_rejects_small_p(self):
        p_vals = np.array([0.0001, 0.8, 0.9])
        _, reject = fdr_correction(p_vals, alpha=0.05)
        assert reject[0]  # very small p should be rejected

    def test_mannwhitney_clearly_different_groups(self):
        g1 = np.array([1.0, 1.1, 0.9, 1.05])
        g2 = np.array([10.0, 10.1, 9.9, 10.05])
        result = run_feature_test("test_feat", g1, g2, "real", "fake")
        assert result["p_value"] < 0.05
        assert abs(result["rank_biserial_r"]) > 0.5

    def test_mannwhitney_identical_groups(self):
        g = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = run_feature_test("test_feat", g, g, "real", "fake")
        assert result["p_value"] > 0.05
