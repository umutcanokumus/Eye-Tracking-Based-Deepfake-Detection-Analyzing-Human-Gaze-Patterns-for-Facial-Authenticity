"""
B12 — Main Model: Hybrid Fusion Architecture.

Two branches:
  1. ViT branch: timm ViT-B/16 → 768-dim image embedding
  2. Gaze branch: BatchNorm → FC(256) → ReLU → FC(128) → ReLU

Fusion modes (selectable via config.yaml):
  - concat: concatenate embeddings → FC(256) → Dropout → FC(1)
  - cross_attention: gaze features attend over ViT patch tokens

Both fusion modes are implemented. Select with cfg.model.fusion_method.

Run:
    python src/models/hybrid_model.py --config configs/config.yaml \
        --features data/processed/gaze_features.csv \
        --labels data/processed/image_labels.csv \
        --image-dir data/stimuli/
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
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.models.baseline_vit import get_transforms, IMAGENET_MEAN, IMAGENET_STD
from src.utils import get_logger, get_device, load_config, set_global_seed

logger = get_logger(__name__)


# ── Cross-Attention Fusion Module ─────────────────────────────────────────────

class CrossAttentionFusion(nn.Module):
    """Gaze feature vector attends over ViT patch token sequence.

    The gaze feature vector is projected to a query; ViT patch tokens form
    the key-value sequence. Output is a context vector summarizing which
    image regions the gaze pattern matches.

    Args:
        gaze_dim: Dimension of the gaze feature vector (query).
        vit_dim: Dimension of ViT patch tokens (key/value), default 768.
        n_heads: Number of attention heads.
    """

    def __init__(
        self, gaze_dim: int = 128, vit_dim: int = 768, n_heads: int = 4
    ) -> None:
        super().__init__()
        self.query_proj = nn.Linear(gaze_dim, vit_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=vit_dim, num_heads=n_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(vit_dim)
        self.out_proj = nn.Linear(vit_dim, vit_dim)

    def forward(self, gaze_emb: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gaze_emb: (batch, gaze_dim) — gaze feature vector.
            patch_tokens: (batch, n_patches, vit_dim) — ViT intermediate tokens.

        Returns:
            (batch, vit_dim) — attended context vector.
        """
        query = self.query_proj(gaze_emb).unsqueeze(1)  # (batch, 1, vit_dim)
        attn_out, _ = self.attn(query, patch_tokens, patch_tokens)
        attn_out = attn_out.squeeze(1)  # (batch, vit_dim)
        return self.out_proj(self.norm(attn_out))


# ── Gaze Feature MLP Branch ───────────────────────────────────────────────────

class GazeMLP(nn.Module):
    """Two-layer MLP for processing the gaze feature vector.

    Args:
        input_dim: Length of the gaze feature vector.
        fc1_dim: First FC layer output dimension.
        fc2_dim: Second FC layer output dimension (gaze embedding size).
    """

    def __init__(self, input_dim: int, fc1_dim: int = 256, fc2_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, fc1_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fc1_dim, fc2_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Hybrid Model ─────────────────────────────────────────────────────────────

class HybridFusionModel(nn.Module):
    """Eye-tracking + ViT hybrid model for deepfake detection.

    The model's core novelty: combines human observer gaze patterns with
    ViT image embeddings via learnable fusion.

    Args:
        gaze_input_dim: Dimension of input gaze feature vector.
        vit_model_name: timm model name.
        vit_pretrained: Load ImageNet weights.
        vit_freeze_layers: Number of ViT blocks to freeze.
        gaze_fc1: Gaze MLP first FC size.
        gaze_fc2: Gaze MLP second FC size (gaze embedding).
        fusion_method: 'concat' or 'cross_attention'.
        fusion_fc: Fusion head FC size.
        fusion_dropout: Dropout in fusion head.
    """

    def __init__(
        self,
        gaze_input_dim: int = 64,
        vit_model_name: str = "vit_base_patch16_224",
        vit_pretrained: bool = True,
        vit_freeze_layers: int = 8,
        gaze_fc1: int = 256,
        gaze_fc2: int = 128,
        fusion_method: str = "concat",
        fusion_fc: int = 256,
        fusion_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.fusion_method = fusion_method
        self.vit_dim = 768  # ViT-B/16 embedding dimension

        # ViT branch — return tokens for cross-attention
        self.vit = timm.create_model(
            vit_model_name,
            pretrained=vit_pretrained,
            num_classes=0,
            global_pool="" if fusion_method == "cross_attention" else "token",
        )
        self._freeze_vit_layers(vit_freeze_layers)

        # Gaze branch
        self.gaze_mlp = GazeMLP(gaze_input_dim, gaze_fc1, gaze_fc2)

        # Fusion
        if fusion_method == "concat":
            self.fusion_head = nn.Sequential(
                nn.Linear(self.vit_dim + gaze_fc2, fusion_fc),
                nn.ReLU(),
                nn.Dropout(fusion_dropout),
                nn.Linear(fusion_fc, 1),
            )
        elif fusion_method == "cross_attention":
            self.cross_attn = CrossAttentionFusion(
                gaze_dim=gaze_fc2, vit_dim=self.vit_dim
            )
            self.fusion_head = nn.Sequential(
                nn.Linear(self.vit_dim, fusion_fc),
                nn.ReLU(),
                nn.Dropout(fusion_dropout),
                nn.Linear(fusion_fc, 1),
            )
        else:
            raise ValueError(f"Unknown fusion_method: {fusion_method}")

    def _freeze_vit_layers(self, n: int) -> None:
        for param in self.vit.patch_embed.parameters():
            param.requires_grad = False
        if hasattr(self.vit, "pos_embed"):
            self.vit.pos_embed.requires_grad = False
        for i, block in enumerate(self.vit.blocks):
            if i < n:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(
        self, image: torch.Tensor, gaze_feat: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            image: Face image batch (batch, 3, H, W).
            gaze_feat: Gaze feature vector (batch, gaze_input_dim).

        Returns:
            Logits (batch, 1).
        """
        gaze_emb = self.gaze_mlp(gaze_feat)  # (batch, gaze_fc2)

        if self.fusion_method == "concat":
            vit_emb = self.vit(image)  # (batch, 768)
            fused = torch.cat([vit_emb, gaze_emb], dim=-1)
        elif self.fusion_method == "cross_attention":
            # Get all patch tokens (batch, n_patches+1, 768)
            patch_tokens = self.vit.forward_features(image)
            if patch_tokens.dim() == 2:
                patch_tokens = patch_tokens.unsqueeze(1)
            fused = self.cross_attn(gaze_emb, patch_tokens)
        else:
            raise ValueError(f"Unknown fusion_method: {self.fusion_method}")

        return self.fusion_head(fused)

    def get_fusion_embedding(
        self, image: torch.Tensor, gaze_feat: torch.Tensor
    ) -> torch.Tensor:
        """Extract fusion layer embedding for t-SNE/UMAP visualization.

        Args:
            image: Image batch.
            gaze_feat: Gaze feature batch.

        Returns:
            Pre-classification embedding (batch, fusion_fc).
        """
        gaze_emb = self.gaze_mlp(gaze_feat)
        if self.fusion_method == "concat":
            vit_emb = self.vit(image)
            fused = torch.cat([vit_emb, gaze_emb], dim=-1)
        elif self.fusion_method == "cross_attention":
            patch_tokens = self.vit.forward_features(image)
            if patch_tokens.dim() == 2:
                patch_tokens = patch_tokens.unsqueeze(1)
            fused = self.cross_attn(gaze_emb, patch_tokens)

        # Extract intermediate representation before final FC
        head = self.fusion_head
        x = fused
        for layer in list(head.children())[:-1]:
            x = layer(x)
        return x


# ── Dataset ───────────────────────────────────────────────────────────────────

class HybridDataset(Dataset):
    """Dataset combining face images with gaze feature vectors.

    Each sample is one (participant, image) trial:
      - Face image tensor (3, H, W)
      - Gaze feature vector (gaze_input_dim,)
      - Label (0 or 1)
    """

    def __init__(
        self,
        features_df: pd.DataFrame,
        image_dir: Path,
        feature_cols: list[str],
        label_map: dict[str, int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.df = features_df.reset_index(drop=True)
        self.image_dir = image_dir
        self.feature_cols = feature_cols
        self.label_map = label_map
        self.transform = transform or get_transforms(train=False)
        self.extensions = [".png", ".jpg", ".jpeg"]

    def _find_image(self, image_id: str) -> Optional[Path]:
        for ext in self.extensions:
            p = self.image_dir / f"{image_id}{ext}"
            if p.exists():
                return p
        return None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])

        # Load image
        img_path = self._find_image(img_id)
        if img_path is not None:
            img = Image.open(img_path).convert("RGB")
            img_tensor = self.transform(img)
        else:
            img_tensor = torch.zeros(3, 224, 224)

        # Gaze features
        gaze_feat = torch.tensor(
            row[self.feature_cols].values.astype(np.float32), dtype=torch.float32
        )
        gaze_feat = torch.nan_to_num(gaze_feat, nan=0.0)

        label = torch.tensor(
            self.label_map.get(img_id, 0), dtype=torch.float32
        )
        return img_tensor, gaze_feat, label


# ── Training ──────────────────────────────────────────────────────────────────

NON_FEATURE_COLS = {"participant_id", "image_id", "label", "augmented", "algorithm"}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in NON_FEATURE_COLS
    ]


def train_epoch_hybrid(model, loader, optimizer, criterion, device, grad_clip):
    model.train()
    total_loss = 0.0
    for img, gaze, y in loader:
        img, gaze, y = img.to(device), gaze.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(img, gaze).squeeze(-1)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate_hybrid(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_y, all_prob = [], []
    for img, gaze, y in loader:
        img, gaze, y = img.to(device), gaze.to(device), y.to(device)
        logits = model(img, gaze).squeeze(-1)
        total_loss += criterion(logits, y).item() * len(y)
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


def train_hybrid(
    features_df: pd.DataFrame,
    image_labels_df: pd.DataFrame,
    image_dir: Path,
    cfg,
    output_dir: Path,
    device: Optional[torch.device] = None,
) -> dict:
    """Full GroupKFold training of the hybrid fusion model.

    CRITICAL: GroupKFold uses participant_id as group — same participant
    NEVER appears in both train and test splits.

    Args:
        features_df: Gaze feature DataFrame (one row per trial).
        image_labels_df: DataFrame with image_id and label.
        image_dir: Stimulus image directory.
        cfg: Config DotDict.
        output_dir: Model checkpoint directory.
        device: Torch device.

    Returns:
        Aggregate metrics dict.
    """
    if device is None:
        device = get_device()

    m = cfg.model
    t = cfg.training
    cv_cfg = cfg.cross_validation

    feature_cols = get_feature_cols(features_df)
    label_map = {
        row["image_id"]: int(row["label"] != "real")
        for _, row in image_labels_df.iterrows()
    }

    df = features_df[features_df["image_id"].isin(label_map)].reset_index(drop=True)
    groups = df["participant_id"].values
    y = np.array([label_map[img_id] for img_id in df["image_id"]])

    gkf = GroupKFold(n_splits=int(cv_cfg.n_splits))
    fold_results: list[dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, y, groups=groups)):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        train_ds = HybridDataset(
            train_df, image_dir, feature_cols, label_map,
            transform=get_transforms(int(cfg.data.image_size), train=True),
        )
        test_ds = HybridDataset(
            test_df, image_dir, feature_cols, label_map,
            transform=get_transforms(int(cfg.data.image_size), train=False),
        )

        train_loader = DataLoader(train_ds, batch_size=int(t.batch_size), shuffle=True, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=int(t.batch_size), shuffle=False, num_workers=2)

        model = HybridFusionModel(
            gaze_input_dim=len(feature_cols),
            vit_model_name=str(m.vit_model),
            vit_pretrained=bool(m.vit_pretrained),
            vit_freeze_layers=int(m.vit_freeze_layers),
            gaze_fc1=int(m.gaze_fc1),
            gaze_fc2=int(m.gaze_fc2),
            fusion_method=str(m.fusion_method),
            fusion_fc=int(m.fusion_fc),
            fusion_dropout=float(m.fusion_dropout),
        ).to(device)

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
            train_loss = train_epoch_hybrid(model, train_loader, optimizer, criterion, device, float(t.gradient_clip_norm))
            val_loss, val_acc, val_auc, val_f1 = evaluate_hybrid(model, test_loader, criterion, device)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = (val_loss, val_acc, val_auc, val_f1)
                patience = 0
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"state_dict": model.state_dict(), "fusion_method": m.fusion_method},
                    output_dir / f"hybrid_fold{fold_idx}_best.pth",
                )
            else:
                patience += 1
                if patience >= int(t.early_stopping_patience):
                    logger.info("Early stopping fold %d epoch %d", fold_idx, epoch)
                    break

            if (epoch + 1) % 5 == 0:
                logger.info(
                    "Fold %d Ep %d — train_loss=%.4f val_auc=%.4f",
                    fold_idx, epoch + 1, train_loss, val_auc,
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
        "model": "hybrid",
        "fusion_method": str(m.fusion_method),
        "n_splits": cv_cfg.n_splits,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "auc_roc_mean": float(np.mean(aucs)),
        "auc_roc_std": float(np.std(aucs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fold_results": fold_results,
        "feature_cols": feature_cols,
        "n_gaze_features": len(feature_cols),
    }
    logger.info(
        "Hybrid final: AUC=%.4f±%.4f, F1=%.4f±%.4f",
        aggregate["auc_roc_mean"], aggregate["auc_roc_std"],
        aggregate["f1_mean"], aggregate["f1_std"],
    )

    result_path = output_dir / "hybrid_results.json"
    with open(result_path, "w") as f:
        json.dump(aggregate, f, indent=2)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hybrid fusion model")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--features", required=True, help="Gaze features CSV")
    parser.add_argument("--labels", required=True, help="Image labels CSV")
    parser.add_argument("--image-dir", required=True, help="Stimulus images directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)
    device = get_device()
    logger.info("Device: %s | Fusion: %s", device, cfg.model.fusion_method)

    features_df = pd.read_csv(args.features)
    image_labels_df = pd.read_csv(args.labels)

    train_hybrid(
        features_df, image_labels_df, Path(args.image_dir),
        cfg, Path(cfg.paths.checkpoints), device,
    )


if __name__ == "__main__":
    main()
