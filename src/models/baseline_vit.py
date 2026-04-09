"""
B11 — Baseline 3: ViT-Only Image Classifier.

Loads ViT-B/16 from timm (ImageNet pretrained), freezes first N layers,
fine-tunes the rest for binary real/fake classification.
GroupKFold CV by participant_id.

Run:
    python src/models/baseline_vit.py --config configs/config.yaml \
        --image-dir data/stimuli/ --labels data/processed/image_labels.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils import get_logger, get_device, load_config, set_global_seed

logger = get_logger(__name__)

# ── ImageNet normalization ────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: int = 224, train: bool = True) -> transforms.Compose:
    """Build image preprocessing transform pipeline.

    Args:
        image_size: Target image size (ViT-B/16 expects 224).
        train: Whether to apply training augmentations.

    Returns:
        torchvision Compose transform.
    """
    if train:
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class FaceImageDataset(Dataset):
    """Image dataset that loads face images by image_id and participant assignment.

    Args:
        image_ids: List of image IDs.
        participant_ids: Corresponding participant IDs (for GroupKFold tracking).
        labels: Dict image_id → int label (0=real, 1=fake).
        image_dir: Root directory containing stimulus images.
        transform: torchvision transform.
    """

    def __init__(
        self,
        image_ids: list[str],
        participant_ids: list[str],
        labels: dict[str, int],
        image_dir: Path,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.image_ids = image_ids
        self.participant_ids = participant_ids
        self.labels = labels
        self.image_dir = image_dir
        self.transform = transform or get_transforms(train=False)
        self.extensions = [".png", ".jpg", ".jpeg"]

    def _find_image(self, image_id: str) -> Optional[Path]:
        for ext in self.extensions:
            p = self.image_dir / f"{image_id}{ext}"
            if p.exists():
                return p
        return None

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_id = self.image_ids[idx]
        img_path = self._find_image(img_id)

        if img_path is None:
            # Return blank image if not found (for testing)
            img_tensor = torch.zeros(3, 224, 224)
        else:
            img = Image.open(img_path).convert("RGB")
            img_tensor = self.transform(img)

        label = torch.tensor(self.labels.get(img_id, 0), dtype=torch.float32)
        return img_tensor, label


# ── Model ─────────────────────────────────────────────────────────────────────

class ViTClassifier(nn.Module):
    """ViT-B/16 with frozen early layers and a binary classification head.

    Args:
        model_name: timm model name (default: 'vit_base_patch16_224').
        pretrained: Whether to load ImageNet pretrained weights.
        freeze_layers: Number of transformer blocks to freeze (0 = freeze none).
        embedding_dim: Output embedding dimension (768 for ViT-B/16).
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        freeze_layers: int = 8,
        embedding_dim: int = 768,
    ) -> None:
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self._freeze_early_layers(freeze_layers)
        self.head = nn.Linear(embedding_dim, 1)

    def _freeze_early_layers(self, n: int) -> None:
        """Freeze patch embedding and first n transformer blocks."""
        # Always freeze patch embedding + positional embedding
        for param in self.vit.patch_embed.parameters():
            param.requires_grad = False
        if hasattr(self.vit, "pos_embed"):
            self.vit.pos_embed.requires_grad = False

        # Freeze first n blocks
        for i, block in enumerate(self.vit.blocks):
            if i < n:
                for param in block.parameters():
                    param.requires_grad = False

        n_frozen = sum(1 for p in self.parameters() if not p.requires_grad)
        n_total = sum(1 for _ in self.parameters())
        logger.info("Frozen %d/%d parameter tensors (%d blocks)", n_frozen, n_total, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Image batch (batch, 3, H, W).

        Returns:
            Logits (batch, 1).
        """
        embedding = self.vit(x)   # (batch, embedding_dim)
        return self.head(embedding)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 768-dim embedding (used by hybrid model)."""
        return self.vit(x)


# ── Training ──────────────────────────────────────────────────────────────────

def train_epoch_vit(
    model: ViTClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x).squeeze(-1)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_vit(
    model: ViTClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, float]:
    model.eval()
    total_loss = 0.0
    all_y, all_prob = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x).squeeze(-1)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        all_prob.extend(torch.sigmoid(logits).cpu().tolist())
        all_y.extend(y.cpu().tolist())

    all_y_arr = np.array(all_y)
    all_prob_arr = np.array(all_prob)
    all_pred = (all_prob_arr >= 0.5).astype(int)
    return (
        total_loss / max(len(loader.dataset), 1),
        float(accuracy_score(all_y_arr, all_pred)),
        float(roc_auc_score(all_y_arr, all_prob_arr)) if len(np.unique(all_y_arr)) > 1 else 0.0,
        float(f1_score(all_y_arr, all_pred, zero_division=0)),
    )


def train_vit(
    image_labels_df: pd.DataFrame,
    fixations_df: pd.DataFrame,
    image_dir: Path,
    cfg,
    output_dir: Path,
    device: Optional[torch.device] = None,
) -> dict:
    """GroupKFold training of the ViT-only baseline.

    CRITICAL: GroupKFold split is based on participant_id derived from fixations_df.
    Each image has been seen by multiple participants; we split by participant to
    prevent identity leakage.

    Args:
        image_labels_df: DataFrame with image_id and label.
        fixations_df: Fixation data (used to determine participant-image assignments).
        image_dir: Stimulus image directory.
        cfg: Config DotDict.
        output_dir: Model save directory.
        device: Torch device.

    Returns:
        Aggregate metrics dict.
    """
    if device is None:
        device = get_device()

    m = cfg.model
    t = cfg.training
    cv_cfg = cfg.cross_validation

    label_map = {
        row["image_id"]: int(row["label"] != "real")
        for _, row in image_labels_df.iterrows()
    }

    # Build participant-image assignment for GroupKFold
    assignments = (
        fixations_df[["participant_id", "image_id"]]
        .drop_duplicates()
        .merge(image_labels_df[["image_id"]], on="image_id")
        .reset_index(drop=True)
    )
    assignments = assignments[assignments["image_id"].isin(label_map)]
    image_ids = assignments["image_id"].values
    groups = assignments["participant_id"].values
    y = np.array([label_map[i] for i in image_ids])

    gkf = GroupKFold(n_splits=int(cv_cfg.n_splits))
    fold_results: list[dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(image_ids, y, groups=groups)):
        train_img_ids = image_ids[train_idx].tolist()
        test_img_ids = image_ids[test_idx].tolist()
        train_groups = groups[train_idx].tolist()
        test_groups = groups[test_idx].tolist()

        train_ds = FaceImageDataset(
            train_img_ids, train_groups, label_map, image_dir,
            transform=get_transforms(int(cfg.data.image_size), train=True),
        )
        test_ds = FaceImageDataset(
            test_img_ids, test_groups, label_map, image_dir,
            transform=get_transforms(int(cfg.data.image_size), train=False),
        )

        train_loader = DataLoader(train_ds, batch_size=int(t.batch_size), shuffle=True, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=int(t.batch_size), shuffle=False, num_workers=2)

        model = ViTClassifier(
            model_name=str(m.vit_model),
            pretrained=bool(m.vit_pretrained),
            freeze_layers=int(m.vit_freeze_layers),
        ).to(device)

        # Only optimize unfrozen parameters
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=float(t.learning_rate), weight_decay=float(t.weight_decay))
        criterion = nn.BCEWithLogitsLoss()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(t.max_epochs), eta_min=1e-6
        )

        best_val_loss = float("inf")
        patience = 0
        best_metrics = (0.0, 0.0, 0.0, 0.0)

        for epoch in range(int(t.max_epochs)):
            train_loss = train_epoch_vit(model, train_loader, optimizer, criterion, device, float(t.gradient_clip_norm))
            val_loss, val_acc, val_auc, val_f1 = evaluate_vit(model, test_loader, criterion, device)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = (val_loss, val_acc, val_auc, val_f1)
                patience = 0
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), output_dir / f"vit_fold{fold_idx}_best.pth")
            else:
                patience += 1
                if patience >= int(t.early_stopping_patience):
                    logger.info("Early stopping fold %d at epoch %d", fold_idx, epoch)
                    break

            if (epoch + 1) % 5 == 0:
                logger.info(
                    "Fold %d Ep %d — train_loss=%.4f val_loss=%.4f val_auc=%.4f",
                    fold_idx, epoch + 1, train_loss, val_loss, val_auc,
                )

        fold_results.append({
            "fold": fold_idx,
            "accuracy": best_metrics[1],
            "auc_roc": best_metrics[2],
            "f1": best_metrics[3],
        })
        logger.info("Fold %d: auc=%.4f, f1=%.4f", fold_idx, best_metrics[2], best_metrics[3])

    aucs = [r["auc_roc"] for r in fold_results]
    f1s = [r["f1"] for r in fold_results]
    accs = [r["accuracy"] for r in fold_results]

    aggregate = {
        "model": "vit_only",
        "n_splits": cv_cfg.n_splits,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "auc_roc_mean": float(np.mean(aucs)),
        "auc_roc_std": float(np.std(aucs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fold_results": fold_results,
    }
    logger.info(
        "ViT final: AUC=%.4f±%.4f, F1=%.4f±%.4f",
        aggregate["auc_roc_mean"], aggregate["auc_roc_std"],
        aggregate["f1_mean"], aggregate["f1_std"],
    )

    result_path = output_dir / "vit_results.json"
    with open(result_path, "w") as f:
        json.dump(aggregate, f, indent=2)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT-only baseline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--labels", required=True, help="CSV with image_id, label")
    parser.add_argument("--fixations", required=True, help="Fixations CSV for participant assignment")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)
    device = get_device()
    logger.info("Device: %s", device)

    image_labels_df = pd.read_csv(args.labels)
    fixations_df = pd.read_csv(args.fixations)

    train_vit(
        image_labels_df, fixations_df, Path(args.image_dir), cfg, Path(cfg.paths.baselines), device
    )


if __name__ == "__main__":
    main()
