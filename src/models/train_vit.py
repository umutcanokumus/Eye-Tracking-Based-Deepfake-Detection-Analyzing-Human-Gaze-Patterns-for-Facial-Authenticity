"""
Standalone ViT-B/16 binary classifier training script.

Dataset:
  Train  — 1000 real (data/stimuli/real/) + 1000 fake (real_vs_fake/train/fake/)
  Valid  — 200 real (data/stimuli/real/)   + 200 fake (real_vs_fake/valid/fake/)
  Test   — all images in real_vs_fake/test/

Run:
    python src/models/train_vit.py
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data/stimuli/real"
TRAIN_FAKE_DIR = ROOT / "data/stimuli/real_vs_fake/real-vs-fake/train/fake"
VALID_FAKE_DIR = ROOT / "data/stimuli/real_vs_fake/real-vs-fake/valid/fake"
TEST_DIR = ROOT / "data/stimuli/real_vs_fake/real-vs-fake/test"
CHECKPOINT_DIR = ROOT / "models/checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "vit_best.pth"

# ── Config ────────────────────────────────────────────────────────────────────
IMAGE_SIZE = 224
BATCH_SIZE = 16
LR = 1e-4
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 20
EARLY_STOP_PATIENCE = 5
FREEZE_BLOCKS = 8
SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMG_EXTS)


# ── Dataset ───────────────────────────────────────────────────────────────────

def get_transform(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], train: bool = False) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = get_transform(train)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), torch.tensor(self.labels[idx], dtype=torch.float32)


def build_splits() -> tuple[ImageDataset, ImageDataset, ImageDataset, list[int]]:
    set_seed(SEED)

    all_real = list_images(REAL_DIR)
    assert len(all_real) >= 201, f"Expected ≥201 real images, got {len(all_real)}"
    random.shuffle(all_real)
    # Non-overlapping split: reserve 200 for val, rest (up to 1000) for train
    val_real = all_real[:200]
    train_real = all_real[200:1200]  # up to 1000 images

    all_train_fake = list_images(TRAIN_FAKE_DIR)
    train_fake = random.sample(all_train_fake, min(1000, len(all_train_fake)))

    all_val_fake = list_images(VALID_FAKE_DIR)
    val_fake = random.sample(all_val_fake, min(200, len(all_val_fake)))

    train_paths = train_real + train_fake
    train_labels = [0] * len(train_real) + [1] * len(train_fake)

    val_paths = val_real + val_fake
    val_labels = [0] * len(val_real) + [1] * len(val_fake)

    # Test split: real_vs_fake/test/ has sub-folders real/ and fake/
    test_paths: list[Path] = []
    test_labels: list[int] = []
    for sub, lbl in (("real", 0), ("fake", 1)):
        sub_dir = TEST_DIR / sub
        if sub_dir.exists():
            for p in list_images(sub_dir):
                test_paths.append(p)
                test_labels.append(lbl)
    if not test_paths:
        # Fallback: flat directory, infer label from path
        for p in list_images(TEST_DIR):
            test_paths.append(p)
            test_labels.append(-1)

    train_ds = ImageDataset(train_paths, train_labels, train=True)
    val_ds = ImageDataset(val_paths, val_labels, train=False)
    test_ds = ImageDataset(test_paths, test_labels, train=False)

    print(f"Train : {len(train_ds)} ({sum(1 for l in train_labels if l==0)} real, {sum(1 for l in train_labels if l==1)} fake)")
    print(f"Val   : {len(val_ds)} ({sum(1 for l in val_labels if l==0)} real, {sum(1 for l in val_labels if l==1)} fake)")
    print(f"Test  : {len(test_ds)}")

    return train_ds, val_ds, test_ds, test_labels


# ── Model ─────────────────────────────────────────────────────────────────────

class ViTBinaryClassifier(nn.Module):
    def __init__(self, freeze_blocks: int = 8) -> None:
        super().__init__()
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
        self._freeze(freeze_blocks)
        self.head = nn.Sequential(nn.Linear(768, 1), nn.Sigmoid())

    def _freeze(self, n: int) -> None:
        for param in self.vit.patch_embed.parameters():
            param.requires_grad = False
        if hasattr(self.vit, "pos_embed"):
            self.vit.pos_embed.requires_grad = False
        for i, block in enumerate(self.vit.blocks):
            if i < n:
                for param in block.parameters():
                    param.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"Trainable params: {trainable:,} / {total:,} (blocks {n}–{len(self.vit.blocks)-1} + head)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.vit(x)).squeeze(-1)


# ── Train / Eval loops ────────────────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        prob = model(x)
        loss = criterion(prob, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += ((prob >= 0.5).float() == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, n = 0.0, 0
    all_probs, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        prob = model(x)
        loss = criterion(prob, y)
        total_loss += loss.item() * len(y)
        n += len(y)
        all_probs.extend(prob.cpu().tolist())
        all_labels.extend(y.cpu().tolist())

    labels_arr = np.array(all_labels)
    probs_arr = np.array(all_probs)
    preds_arr = (probs_arr >= 0.5).astype(int)

    acc = accuracy_score(labels_arr, preds_arr)
    auc = roc_auc_score(labels_arr, probs_arr) if len(np.unique(labels_arr)) > 1 else 0.0
    return total_loss / n, acc, auc, labels_arr, probs_arr


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds, val_ds, test_ds, test_labels_list = build_splits()

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = ViTBinaryClassifier(freeze_blocks=FREEZE_BLOCKS).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_val_auc = 0.0
    patience_counter = 0

    print("\n── Training ──────────────────────────────────────────────────────────")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>9} {'Val Acc':>8} {'Val AUC':>8}")
    print("─" * 60)

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_auc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"{epoch:>5} {train_loss:>11.4f} {train_acc:>10.4f} {val_loss:>9.4f} {val_acc:>8.4f} {val_auc:>8.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"         -> saved best model (val_auc={val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch} (patience={EARLY_STOP_PATIENCE})")
                break

    print("\n── Results ───────────────────────────────────────────────────────────")
    print(f"Best Val AUC: {best_val_auc:.4f}")
    print(f"Checkpoint : {CHECKPOINT_PATH}")

    # ── Test evaluation ───────────────────────────────────────────────────────
    if not CHECKPOINT_PATH.exists():
        print("No checkpoint found; skipping test evaluation.")
        return

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    test_loss, test_acc, test_auc, y_true, y_prob = evaluate(model, test_loader, criterion, device)
    y_pred = (y_prob >= 0.5).astype(int)

    # Skip test reporting if labels are unknown (-1)
    has_labels = all(l != -1 for l in test_labels_list)

    print(f"\nTest Loss : {test_loss:.4f}")
    print(f"Test Acc  : {test_acc:.4f}")

    if has_labels and len(np.unique(y_true)) > 1:
        print(f"Test AUC  : {test_auc:.4f}")
        print("\nConfusion Matrix (rows=true, cols=pred):")
        cm = confusion_matrix(y_true, y_pred)
        print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
        print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=["real", "fake"]))
    else:
        print("(Test labels unavailable — skipping AUC / confusion matrix)")


if __name__ == "__main__":
    main()
