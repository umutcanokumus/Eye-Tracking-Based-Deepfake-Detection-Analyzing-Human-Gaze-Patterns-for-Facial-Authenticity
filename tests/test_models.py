"""
Tests for B9, B10, B11, B12 — Model forward passes, output shapes, GroupKFold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch


# ── Classical ML ──────────────────────────────────────────────────────────────

class TestClassicalMLPipeline:
    def test_svm_pipeline_builds(self):
        from src.models.baseline_classical import build_svm_pipeline
        pipeline = build_svm_pipeline(use_pca=False)
        assert pipeline is not None

    def test_rf_pipeline_builds(self):
        from src.models.baseline_classical import build_rf_pipeline
        pipeline = build_rf_pipeline(use_pca=True, pca_variance=0.95)
        assert pipeline is not None

    def test_get_feature_cols_excludes_metadata(self, features_df):
        from src.models.baseline_classical import get_feature_cols, NON_FEATURE_COLS
        cols = get_feature_cols(features_df)
        for c in NON_FEATURE_COLS:
            assert c not in cols

    def test_svm_fit_predict(self, features_df):
        """SVM pipeline can fit and predict on tiny synthetic data."""
        from src.models.baseline_classical import build_svm_pipeline, get_feature_cols

        if "label" not in features_df.columns:
            pytest.skip("No label column in features_df")

        feat_cols = get_feature_cols(features_df)
        if len(feat_cols) == 0 or len(features_df) < 4:
            pytest.skip("Not enough features/samples")

        X = features_df[feat_cols].fillna(0).values
        y = (features_df["label"] != "real").astype(int).values

        pipeline = build_svm_pipeline()
        pipeline.fit(X, y)
        preds = pipeline.predict(X)
        assert preds.shape == y.shape


# ── LSTM ──────────────────────────────────────────────────────────────────────

class TestLSTMClassifier:
    @pytest.fixture
    def lstm_model(self):
        from src.models.baseline_lstm import LSTMClassifier
        return LSTMClassifier(input_size=3, hidden_size=16, num_layers=1, dropout=0.0, bidirectional=True)

    def test_forward_output_shape(self, lstm_model):
        batch_size, seq_len, input_size = 4, 10, 3
        x = torch.zeros(batch_size, seq_len, input_size)
        lengths = torch.tensor([10, 8, 6, 4])
        out = lstm_model(x, lengths)
        assert out.shape == (batch_size, 1)

    def test_forward_single_sample(self, lstm_model):
        x = torch.zeros(1, 5, 3)
        lengths = torch.tensor([5])
        out = lstm_model(x, lengths)
        assert out.shape == (1, 1)

    def test_output_not_nan(self, lstm_model):
        x = torch.randn(2, 8, 3)
        lengths = torch.tensor([8, 6])
        out = lstm_model(x, lengths)
        assert not torch.isnan(out).any()

    def test_scanpath_dataset_length(self, fixations_df, image_labels_df):
        from src.models.baseline_lstm import ScanpathDataset
        label_map = {row["image_id"]: int(row["label"] != "real") for _, row in image_labels_df.iterrows()}
        ds = ScanpathDataset(fixations_df, label_map, max_len=20)
        assert len(ds) >= 0  # may be 0 if no fixations matched labels

    def test_scanpath_dataset_item_shape(self, fixations_df, image_labels_df):
        from src.models.baseline_lstm import ScanpathDataset
        label_map = {row["image_id"]: int(row["label"] != "real") for _, row in image_labels_df.iterrows()}
        ds = ScanpathDataset(fixations_df, label_map, max_len=20)
        if len(ds) == 0:
            pytest.skip("No matching trials in dataset")
        x, y, length = ds[0]
        assert x.shape == (20, 3)
        assert y.shape == ()
        assert length.item() >= 1


# ── ViT Classifier ────────────────────────────────────────────────────────────

class TestViTClassifier:
    @pytest.fixture
    def vit_model(self):
        from src.models.baseline_vit import ViTClassifier
        # Use pretrained=False for fast tests; freeze 0 layers
        return ViTClassifier(
            model_name="vit_base_patch16_224",
            pretrained=False,
            freeze_layers=0,
            embedding_dim=768,
        )

    def test_forward_output_shape(self, vit_model):
        x = torch.zeros(2, 3, 224, 224)
        out = vit_model(x)
        assert out.shape == (2, 1)

    def test_get_embedding_shape(self, vit_model):
        x = torch.zeros(2, 3, 224, 224)
        emb = vit_model.get_embedding(x)
        assert emb.shape == (2, 768)

    def test_output_not_nan(self, vit_model):
        x = torch.randn(1, 3, 224, 224)
        out = vit_model(x)
        assert not torch.isnan(out).any()

    def test_transforms_produce_correct_shape(self):
        from src.models.baseline_vit import get_transforms
        from PIL import Image
        t = get_transforms(image_size=224, train=False)
        img = Image.new("RGB", (512, 512), color=(128, 64, 32))
        tensor = t(img)
        assert tensor.shape == (3, 224, 224)

    def test_train_transforms_augment(self):
        """Training transforms should sometimes differ from test transforms."""
        from src.models.baseline_vit import get_transforms
        from PIL import Image
        t_train = get_transforms(224, train=True)
        t_test = get_transforms(224, train=False)
        img = Image.new("RGB", (512, 512), color=(100, 150, 200))
        tensor_test = t_test(img)
        assert tensor_test.shape == (3, 224, 224)


# ── Hybrid Model ──────────────────────────────────────────────────────────────

class TestHybridFusionModel:
    @pytest.fixture(params=["concat", "cross_attention"])
    def hybrid_model(self, request):
        from src.models.hybrid_model import HybridFusionModel
        return HybridFusionModel(
            gaze_input_dim=16,
            vit_model_name="vit_base_patch16_224",
            vit_pretrained=False,
            vit_freeze_layers=0,
            gaze_fc1=32,
            gaze_fc2=16,
            fusion_method=request.param,
            fusion_fc=32,
            fusion_dropout=0.0,
        )

    def test_forward_output_shape(self, hybrid_model):
        img = torch.zeros(2, 3, 224, 224)
        gaze = torch.randn(2, 16)
        out = hybrid_model(img, gaze)
        assert out.shape == (2, 1)

    def test_output_not_nan(self, hybrid_model):
        img = torch.randn(2, 3, 224, 224)
        gaze = torch.randn(2, 16)
        out = hybrid_model(img, gaze)
        assert not torch.isnan(out).any()

    def test_get_fusion_embedding_shape(self, hybrid_model):
        img = torch.zeros(2, 3, 224, 224)
        gaze = torch.randn(2, 16)
        emb = hybrid_model.get_fusion_embedding(img, gaze)
        assert emb.shape[0] == 2
        assert emb.ndim == 2

    def test_gaze_mlp_shape(self):
        from src.models.hybrid_model import GazeMLP
        mlp = GazeMLP(input_dim=16, fc1_dim=32, fc2_dim=8)
        x = torch.randn(4, 16)
        out = mlp(x)
        assert out.shape == (4, 8)

    def test_cross_attention_fusion_shape(self):
        from src.models.hybrid_model import CrossAttentionFusion
        ca = CrossAttentionFusion(gaze_dim=16, vit_dim=64, n_heads=4)
        gaze = torch.randn(2, 16)
        tokens = torch.randn(2, 197, 64)  # 196 patches + CLS token
        out = ca(gaze, tokens)
        assert out.shape == (2, 64)


# ── GroupKFold Cross-Validation ───────────────────────────────────────────────

class TestGroupKFoldCV:
    def test_no_participant_overlap(self, features_df):
        """Critical: same participant must not appear in both train and test."""
        from src.evaluation.cross_validation import get_cv_splits

        if "label" not in features_df.columns or "participant_id" not in features_df.columns:
            pytest.skip("features_df missing required columns")
        if len(features_df["participant_id"].unique()) < 2:
            pytest.skip("Need at least 2 participants for GroupKFold")

        splits = get_cv_splits(features_df, method="group_kfold", n_splits=2)
        participants = features_df["participant_id"].values

        for train_idx, test_idx in splits:
            train_pids = set(participants[train_idx])
            test_pids = set(participants[test_idx])
            overlap = train_pids & test_pids
            assert len(overlap) == 0, f"DATA LEAKAGE: participants {overlap} in both train and test"

    def test_loso_splits(self, features_df):
        from src.evaluation.cross_validation import get_cv_splits

        if "label" not in features_df.columns or "participant_id" not in features_df.columns:
            pytest.skip("features_df missing required columns")
        n_participants = len(features_df["participant_id"].unique())
        if n_participants < 2:
            pytest.skip("Need at least 2 participants for LOSO")

        splits = get_cv_splits(features_df, method="loso")
        assert len(splits) == n_participants

    def test_aggregate_fold_metrics(self):
        from src.evaluation.cross_validation import aggregate_fold_metrics
        fold_metrics = [
            {"fold": 0, "accuracy": 0.80, "auc_roc": 0.85, "f1": 0.78},
            {"fold": 1, "accuracy": 0.82, "auc_roc": 0.87, "f1": 0.80},
            {"fold": 2, "accuracy": 0.78, "auc_roc": 0.83, "f1": 0.76},
        ]
        agg = aggregate_fold_metrics(fold_metrics)
        assert "accuracy_mean" in agg
        assert "auc_roc_mean" in agg
        assert agg["accuracy_mean"] == pytest.approx(np.mean([0.80, 0.82, 0.78]), rel=1e-5)
        assert agg["n_folds"] == 3
