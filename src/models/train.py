"""
B13 — Complete Training Script with Focal Loss, Schedulers, and WandB/MLflow Logging.

Unified entry point for training any model variant. Reads all settings
from config.yaml — no hardcoded hyperparameters.

Run:
    python src/models/train.py --config configs/config.yaml --model hybrid
    python src/models/train.py --config configs/config.yaml --model lstm
    python src/models/train.py --config configs/config.yaml --model vit
    python src/models/train.py --config configs/config.yaml --model svm
    python src/models/train.py --config configs/config.yaml --model rf
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.tracking import ExperimentTracker
from src.utils import get_logger, get_device, load_config, set_global_seed, ensure_dirs

logger = get_logger(__name__)


# ── Loss Functions ────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weighting factor for positive class (default 0.25).
        gamma: Focusing parameter. gamma=0 → standard BCE (default 2.0).
        reduction: 'mean' or 'sum'.
    """

    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        p_t = torch.exp(-bce)
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def get_criterion(loss_type: str = "bce", alpha: float = 0.25, gamma: float = 2.0) -> nn.Module:
    """Return loss function by name.

    Args:
        loss_type: 'bce' or 'focal'.
        alpha: Focal loss alpha.
        gamma: Focal loss gamma.

    Returns:
        PyTorch loss module.
    """
    if loss_type == "focal":
        return FocalLoss(alpha=alpha, gamma=gamma)
    return nn.BCEWithLogitsLoss()


# ── Training Curve Saving ─────────────────────────────────────────────────────

def save_training_curves(history: dict, output_path: Path) -> None:
    """Save loss/metric training curves as a figure.

    Args:
        history: Dict with keys like 'train_loss', 'val_loss', 'val_auc'.
        output_path: File path for the figure (PNG/PDF).
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curves
    if "train_loss" in history and "val_loss" in history:
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label="Train Loss")
        axes[0].plot(epochs, history["val_loss"], label="Val Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Loss Curves")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    # Metric curves
    metric_keys = [k for k in history if k not in ("train_loss", "val_loss")]
    for key in metric_keys:
        epochs = range(1, len(history[key]) + 1)
        axes[1].plot(epochs, history[key], label=key)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric")
    axes[1].set_title("Validation Metrics")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Training curves saved: %s", output_path)


# ── Unified Training Entry Point ──────────────────────────────────────────────

def train_model(model_type: str, cfg, args) -> dict:
    """Route to the appropriate training function based on model_type.

    Args:
        model_type: One of 'hybrid', 'lstm', 'vit', 'svm', 'rf'.
        cfg: Config DotDict.
        args: Parsed CLI arguments.

    Returns:
        Results dict.
    """
    set_global_seed(int(cfg.project.seed))
    ensure_dirs(cfg)
    device = get_device()

    run_name = f"{model_type}_{cfg.model.fusion_method if model_type == 'hybrid' else ''}_{int(time.time())}"

    # Build config dict for logging
    config_dict = {
        "model": model_type,
        "seed": cfg.project.seed,
        "learning_rate": cfg.training.learning_rate,
        "batch_size": cfg.training.batch_size,
        "max_epochs": cfg.training.max_epochs,
        "loss": cfg.training.loss,
        "n_splits": cfg.cross_validation.n_splits,
        "fusion_method": cfg.model.fusion_method if model_type == "hybrid" else "n/a",
    }

    exp_logger = ExperimentTracker(cfg, run_name, tags={"model": model_type})
    exp_logger.start(params=config_dict)
    logger.info("=== Training %s | run=%s ===", model_type.upper(), run_name)

    start_time = time.time()

    if model_type in ("svm", "rf"):
        from src.models.baseline_classical import train_classical_model
        features_df = pd.read_csv(args.features)
        results = train_classical_model(
            features_df, model_type=model_type,
            n_splits=int(cfg.cross_validation.n_splits),
            use_pca=bool(cfg.model.use_pca),
            pca_variance=float(cfg.model.pca_variance_ratio),
            output_dir=Path(cfg.paths.baselines),
        )

    elif model_type == "lstm":
        from src.models.baseline_lstm import train_lstm
        fixations_df = pd.read_csv(args.fixations)
        image_labels = pd.read_csv(args.labels)
        results = train_lstm(
            fixations_df, image_labels, cfg, Path(cfg.paths.baselines), device
        )

    elif model_type == "vit":
        from src.models.baseline_vit import train_vit
        image_labels_df = pd.read_csv(args.labels)
        fixations_df = pd.read_csv(args.fixations)
        results = train_vit(
            image_labels_df, fixations_df, Path(args.image_dir),
            cfg, Path(cfg.paths.baselines), device,
        )

    elif model_type == "hybrid":
        from src.models.hybrid_model import train_hybrid
        features_df = pd.read_csv(args.features)
        image_labels_df = pd.read_csv(args.labels)
        results = train_hybrid(
            features_df, image_labels_df, Path(args.image_dir),
            cfg, Path(cfg.paths.checkpoints), device,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    elapsed = time.time() - start_time
    results["training_time_sec"] = elapsed
    results["run_name"] = run_name

    # Log final metrics
    final_metrics = {
        "final/auc_roc_mean": results.get("auc_roc_mean", 0),
        "final/f1_mean": results.get("f1_mean", 0),
        "final/accuracy_mean": results.get("accuracy_mean", 0),
        "training_time_sec": elapsed,
    }
    exp_logger.log_metrics(final_metrics)
    exp_logger.finish()

    logger.info("Training complete in %.1f s", elapsed)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train deepfake detection model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--model",
        choices=["hybrid", "lstm", "vit", "svm", "rf", "all"],
        required=True,
        help="Model to train",
    )
    parser.add_argument("--features", default="data/processed/gaze_features.csv")
    parser.add_argument("--fixations", default="data/processed/fixations_aoi.csv")
    parser.add_argument("--labels", default="data/processed/image_labels.csv")
    parser.add_argument("--image-dir", default="data/stimuli/")
    args = parser.parse_args()

    cfg = load_config(args.config)

    models_to_train = ["svm", "rf", "lstm", "vit", "hybrid"] if args.model == "all" else [args.model]

    all_results = {}
    for model_type in models_to_train:
        results = train_model(model_type, cfg, args)
        all_results[model_type] = results

    # Save combined results
    out_path = Path(cfg.paths.results) / "all_model_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("All results saved: %s", out_path)


if __name__ == "__main__":
    main()
