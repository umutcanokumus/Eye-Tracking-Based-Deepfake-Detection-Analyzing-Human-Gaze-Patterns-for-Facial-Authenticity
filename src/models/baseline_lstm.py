"""
B10 — Baseline 2: Bidirectional LSTM Scanpath Classifier.

Input: fixation sequence [(x1,y1,t1), (x2,y2,t2), ...] — coordinates + durations.
Architecture: BiLSTM(128 units) → Dropout(0.3) → FC(1, sigmoid)
GroupKFold CV by participant_id.

Run:
    python src/models/baseline_lstm.py --config configs/config.yaml \
        --fixations data/processed/fixations_aoi.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from src.utils import get_logger, get_device, load_config, set_global_seed

logger = get_logger(__name__)


# ── Dataset ───────────────────────────────────────────────────────────────────

class ScanpathDataset(Dataset):
    """Dataset that represents each (participant, image) trial as a fixation sequence.

    Each sample is a padded/truncated tensor of shape (max_len, 3):
    columns = [x_norm, y_norm, duration_norm].
    """

    def __init__(
        self,
        fixations_df: pd.DataFrame,
        labels: dict[str, int],  # image_id → 0/1
        max_len: int = 50,
        screen_w: int = 1920,
        screen_h: int = 1080,
        max_duration_ms: float = 5000.0,
    ) -> None:
        self.max_len = max_len
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.max_duration = max_duration_ms

        # Build trial list
        self.trials: list[dict] = []
        for (pid, img_id), group in fixations_df.groupby(["participant_id", "image_id"]):
            if img_id not in labels:
                continue
            group = group.sort_values("start_time")
            self.trials.append(
                {
                    "participant_id": pid,
                    "image_id": img_id,
                    "fixations": group[["x", "y", "duration"]].values,
                    "label": labels[img_id],
                }
            )

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        trial = self.trials[idx]
        seq = trial["fixations"].astype(np.float32)

        # Normalize: x→[0,1], y→[0,1], duration→[0,1]
        seq[:, 0] /= self.screen_w
        seq[:, 1] /= self.screen_h
        seq[:, 2] /= self.max_duration

        n = len(seq)
        seq_len = torch.tensor(min(n, self.max_len), dtype=torch.long)

        # Pad or truncate to max_len
        if n >= self.max_len:
            seq = seq[: self.max_len]
        else:
            pad = np.zeros((self.max_len - n, 3), dtype=np.float32)
            seq = np.vstack([seq, pad])

        x = torch.tensor(seq, dtype=torch.float32)
        y = torch.tensor(trial["label"], dtype=torch.float32)
        return x, y, seq_len


# ── Model ─────────────────────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    """Bidirectional LSTM for scanpath-based deepfake classification.

    Args:
        input_size: Number of features per fixation step (default 3: x, y, dur).
        hidden_size: LSTM hidden units per direction.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout probability after LSTM.
        bidirectional: Use bidirectional LSTM.
    """

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        n_dir = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size * n_dir, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Padded sequences (batch, max_len, input_size).
            lengths: Actual sequence lengths per sample (batch,).

        Returns:
            Logits (batch, 1).
        """
        # Pack sequences for efficient LSTM computation
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)

        # Concatenate last hidden states from both directions
        if self.bidirectional:
            # h_n: (num_layers * 2, batch, hidden)
            h_fwd = h_n[-2]  # last layer, forward
            h_bwd = h_n[-1]  # last layer, backward
            h = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            h = h_n[-1]

        out = self.dropout(h)
        return self.fc(out)  # (batch, 1)


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_epoch(
    model: LSTMClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    """Run one training epoch. Returns mean loss."""
    model.train()
    total_loss = 0.0
    for x, y, lengths in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        optimizer.zero_grad()
        logits = model(x, lengths).squeeze(-1)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: LSTMClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Evaluate model. Returns (loss, accuracy, auc, f1)."""
    model.eval()
    total_loss = 0.0
    all_y, all_prob = [], []
    for x, y, lengths in loader:
        x, y, lengths = x.to(device), y.to(device), lengths.to(device)
        logits = model(x, lengths).squeeze(-1)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        prob = torch.sigmoid(logits).cpu().numpy()
        all_prob.extend(prob.tolist())
        all_y.extend(y.cpu().numpy().tolist())

    all_y_arr = np.array(all_y)
    all_prob_arr = np.array(all_prob)
    all_pred = (all_prob_arr >= 0.5).astype(int)

    return (
        total_loss / max(len(loader.dataset), 1),
        float(accuracy_score(all_y_arr, all_pred)),
        float(roc_auc_score(all_y_arr, all_prob_arr)) if len(np.unique(all_y_arr)) > 1 else 0.0,
        float(f1_score(all_y_arr, all_pred, zero_division=0)),
    )


def train_lstm(
    fixations_df: pd.DataFrame,
    image_labels: pd.DataFrame,
    cfg,
    output_dir: Path,
    device: Optional[torch.device] = None,
) -> dict:
    """Full GroupKFold training of the LSTM scanpath classifier.

    Args:
        fixations_df: Fixation DataFrame.
        image_labels: DataFrame with image_id and label columns.
        cfg: Config DotDict.
        output_dir: Directory to save model checkpoints and results.
        device: Torch device.

    Returns:
        Dict with per-fold and aggregate metrics.
    """
    if device is None:
        device = get_device()

    m = cfg.model
    t = cfg.training
    cv_cfg = cfg.cross_validation

    label_map = {
        row["image_id"]: int(row["label"] != "real")
        for _, row in image_labels.iterrows()
    }

    # Build trial-level index for GroupKFold
    trials = fixations_df[["participant_id", "image_id"]].drop_duplicates().reset_index(drop=True)
    trials = trials[trials["image_id"].isin(label_map)].reset_index(drop=True)
    y_trial = np.array([label_map[img_id] for img_id in trials["image_id"]])
    groups = trials["participant_id"].values

    gkf = GroupKFold(n_splits=int(cv_cfg.n_splits))
    fold_results: list[dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(trials, y_trial, groups=groups)):
        train_trials = trials.iloc[train_idx]
        test_trials = trials.iloc[test_idx]

        train_ids = set(zip(train_trials["participant_id"], train_trials["image_id"]))
        test_ids = set(zip(test_trials["participant_id"], test_trials["image_id"]))

        def subset(df: pd.DataFrame, id_set: set) -> pd.DataFrame:
            mask = [
                (row["participant_id"], row["image_id"]) in id_set
                for _, row in df[["participant_id", "image_id"]].iterrows()
            ]
            return df[mask]

        train_fix = fixations_df[fixations_df.apply(
            lambda r: (r["participant_id"], r["image_id"]) in train_ids, axis=1
        )]
        test_fix = fixations_df[fixations_df.apply(
            lambda r: (r["participant_id"], r["image_id"]) in test_ids, axis=1
        )]

        train_ds = ScanpathDataset(
            train_fix, label_map, max_len=int(m.lstm_max_len),
            screen_w=int(cfg.gaze.screen_width_px), screen_h=int(cfg.gaze.screen_height_px),
        )
        test_ds = ScanpathDataset(
            test_fix, label_map, max_len=int(m.lstm_max_len),
            screen_w=int(cfg.gaze.screen_width_px), screen_h=int(cfg.gaze.screen_height_px),
        )

        train_loader = DataLoader(train_ds, batch_size=int(t.batch_size), shuffle=True, drop_last=False)
        test_loader = DataLoader(test_ds, batch_size=int(t.batch_size), shuffle=False)

        model = LSTMClassifier(
            input_size=3,
            hidden_size=int(m.lstm_hidden_size),
            num_layers=int(m.lstm_num_layers),
            dropout=float(m.lstm_dropout),
            bidirectional=bool(m.lstm_bidirectional),
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(t.learning_rate), weight_decay=float(t.weight_decay)
        )
        criterion = nn.BCEWithLogitsLoss()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(t.max_epochs), eta_min=1e-6
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_metrics: tuple = (0, 0, 0, 0)

        for epoch in range(int(t.max_epochs)):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device, float(t.gradient_clip_norm))
            val_loss, val_acc, val_auc, val_f1 = evaluate(model, test_loader, criterion, device)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = (val_loss, val_acc, val_auc, val_f1)
                patience_counter = 0
                ckpt_path = output_dir / f"lstm_fold{fold_idx}_best.pth"
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= int(t.early_stopping_patience):
                    logger.info("Early stopping at epoch %d (fold %d)", epoch, fold_idx)
                    break

            if (epoch + 1) % 10 == 0:
                logger.info(
                    "Fold %d Epoch %d — train_loss=%.4f val_loss=%.4f val_auc=%.4f",
                    fold_idx, epoch + 1, train_loss, val_loss, val_auc,
                )

        fold_results.append({
            "fold": fold_idx,
            "val_loss": best_metrics[0],
            "accuracy": best_metrics[1],
            "auc_roc": best_metrics[2],
            "f1": best_metrics[3],
        })
        logger.info("Fold %d best: auc=%.4f, f1=%.4f", fold_idx, best_metrics[2], best_metrics[3])

    # Aggregate
    aucs = [r["auc_roc"] for r in fold_results]
    f1s = [r["f1"] for r in fold_results]
    accs = [r["accuracy"] for r in fold_results]

    aggregate = {
        "model": "lstm",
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
        "LSTM final: AUC=%.4f±%.4f, F1=%.4f±%.4f",
        aggregate["auc_roc_mean"], aggregate["auc_roc_std"],
        aggregate["f1_mean"], aggregate["f1_std"],
    )

    result_path = output_dir / "lstm_results.json"
    with open(result_path, "w") as f:
        json.dump(aggregate, f, indent=2)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM scanpath baseline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fixations", required=True)
    parser.add_argument("--labels", required=True, help="CSV with image_id, label")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)
    device = get_device()
    logger.info("Device: %s", device)

    fixations_df = pd.read_csv(args.fixations)
    image_labels = pd.read_csv(args.labels)

    train_lstm(fixations_df, image_labels, cfg, Path(cfg.paths.baselines), device)


if __name__ == "__main__":
    main()
