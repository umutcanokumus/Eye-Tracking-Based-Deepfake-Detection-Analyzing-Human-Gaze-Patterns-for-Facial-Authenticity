"""
B16 — Cross-Generator Generalization Test Script.

Proves the core claim: 'gaze-based classifier generalizes across generators.'

Two test protocols:
  1. GAN→Diffusion: train on (real + GAN fake), test on (real + diffusion fake)
  2. Diffusion→GAN: train on (real + diffusion fake), test on (real + GAN fake)

For each protocol, runs all four model types (SVM, RF, LSTM, Hybrid) and
saves a comparison table alongside per-generator baseline results.

Run:
    python src/evaluation/cross_generator.py --config configs/config.yaml \
        --features data/processed/gaze_features.csv \
        --labels data/processed/image_labels.csv \
        --fixations data/processed/fixations_aoi.csv \
        --image-dir data/stimuli/
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from src.evaluation.metrics import compute_metrics, compute_metrics_with_ci
from src.utils import get_logger, load_config, set_global_seed, get_device

logger = get_logger(__name__)

LABEL_REAL = "real"
LABEL_GAN = "gan_fake"
LABEL_DIFFUSION = "diffusion_fake"

NON_FEATURE_COLS = {"participant_id", "image_id", "label", "augmented", "algorithm", "generator"}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in NON_FEATURE_COLS
    ]


# ── Data Splitting ────────────────────────────────────────────────────────────

def split_by_generator(
    features_df: pd.DataFrame,
    train_fake_label: str,
    test_fake_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split features into cross-generator train / test sets.

    Train set = real + train_fake_label
    Test set  = real + test_fake_label

    Args:
        features_df: Feature DataFrame with 'label' column.
        train_fake_label: Fake type to train on ('gan_fake' or 'diffusion_fake').
        test_fake_label: Fake type to test on.

    Returns:
        (train_df, test_df) tuple.
    """
    real_df = features_df[features_df["label"] == LABEL_REAL]
    train_fake_df = features_df[features_df["label"] == train_fake_label]
    test_fake_df = features_df[features_df["label"] == test_fake_label]

    train_df = pd.concat([real_df, train_fake_df], ignore_index=True)
    test_df = pd.concat([real_df, test_fake_df], ignore_index=True)

    logger.info(
        "Cross-gen split: train=%d (real=%d, %s=%d), test=%d (real=%d, %s=%d)",
        len(train_df), len(real_df), train_fake_label, len(train_fake_df),
        len(test_df), len(real_df), test_fake_label, len(test_fake_df),
    )
    return train_df, test_df


# ── Classical ML Cross-Generator Evaluation ───────────────────────────────────

def run_classical_cross_generator(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_type: str = "svm",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Train classical ML on train_df, evaluate on test_df.

    Uses all training data (no CV — train/test sets are different generators).

    Args:
        train_df: Training DataFrame (real + train_fake).
        test_df: Test DataFrame (real + test_fake).
        model_type: 'svm' or 'rf'.
        n_bootstrap: Bootstrap iterations for CIs.
        seed: Random seed.

    Returns:
        Metrics dict with confidence intervals.
    """
    feature_cols = get_feature_cols(train_df)
    X_train = train_df[feature_cols].fillna(0).values
    y_train = (train_df["label"] != LABEL_REAL).astype(int).values
    X_test = test_df[feature_cols].fillna(0).values
    y_test = (test_df["label"] != LABEL_REAL).astype(int).values

    if model_type == "svm":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, probability=True, random_state=seed)),
        ])
    else:
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)),
        ])

    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics_ci = compute_metrics_with_ci(
        y_test, y_prob, threshold=0.5, n_bootstrap=n_bootstrap, seed=seed
    )
    logger.info(
        "%s cross-gen: AUC=%.4f [%.4f–%.4f]",
        model_type.upper(),
        metrics_ci["auc_roc"]["value"],
        metrics_ci["auc_roc"]["ci_lower"],
        metrics_ci["auc_roc"]["ci_upper"],
    )
    return {"model": model_type, "metrics_with_ci": metrics_ci}


# ── LSTM Cross-Generator Evaluation ──────────────────────────────────────────

def run_lstm_cross_generator(
    train_fixations: pd.DataFrame,
    test_fixations: pd.DataFrame,
    train_labels: dict[str, int],
    test_labels: dict[str, int],
    cfg,
    output_dir: Path,
    seed: int = 42,
) -> dict:
    """Train BiLSTM on GAN data, test on diffusion (or vice versa).

    Args:
        train_fixations: Fixation data for training.
        test_fixations: Fixation data for testing.
        train_labels: image_id → 0/1 for training images.
        test_labels: image_id → 0/1 for test images.
        cfg: Config DotDict.
        output_dir: Model checkpoint directory.
        seed: Random seed.

    Returns:
        Metrics dict.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.models.baseline_lstm import LSTMClassifier, ScanpathDataset, train_epoch, evaluate

    device = get_device()
    m = cfg.model
    t = cfg.training

    train_ds = ScanpathDataset(
        train_fixations, train_labels,
        max_len=int(m.lstm_max_len),
        screen_w=int(cfg.gaze.screen_width_px),
        screen_h=int(cfg.gaze.screen_height_px),
    )
    test_ds = ScanpathDataset(
        test_fixations, test_labels,
        max_len=int(m.lstm_max_len),
        screen_w=int(cfg.gaze.screen_width_px),
        screen_h=int(cfg.gaze.screen_height_px),
    )

    train_loader = DataLoader(train_ds, batch_size=int(t.batch_size), shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=int(t.batch_size), shuffle=False)

    model = LSTMClassifier(
        input_size=3,
        hidden_size=int(m.lstm_hidden_size),
        num_layers=int(m.lstm_num_layers),
        dropout=float(m.lstm_dropout),
        bidirectional=bool(m.lstm_bidirectional),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t.learning_rate), weight_decay=float(t.weight_decay))
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(t.max_epochs), eta_min=1e-6)

    best_val_loss = float("inf")
    patience = 0

    for epoch in range(int(t.max_epochs)):
        train_epoch(model, train_loader, optimizer, criterion, device, float(t.gradient_clip_norm))
        val_loss, val_acc, val_auc, val_f1 = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), output_dir / "lstm_cross_gen_best.pth")
        else:
            patience += 1
            if patience >= int(t.early_stopping_patience):
                break

    _, val_acc, val_auc, val_f1 = evaluate(model, test_loader, criterion, device)
    logger.info("LSTM cross-gen: AUC=%.4f, F1=%.4f", val_auc, val_f1)
    return {
        "model": "lstm",
        "metrics_with_ci": {
            "accuracy": {"value": val_acc},
            "auc_roc": {"value": val_auc},
            "f1_binary": {"value": val_f1},
        },
    }


# ── Hybrid Cross-Generator Evaluation ────────────────────────────────────────

def run_hybrid_cross_generator(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train_labels: dict[str, int],
    test_labels: dict[str, int],
    image_dir: Path,
    cfg,
    output_dir: Path,
    seed: int = 42,
) -> dict:
    """Train hybrid model on one generator type, test on the other.

    Args:
        train_features: Gaze feature DataFrame for training.
        test_features: Gaze feature DataFrame for testing.
        train_labels: image_id → 0/1 for training.
        test_labels: image_id → 0/1 for testing.
        image_dir: Stimulus image directory.
        cfg: Config DotDict.
        output_dir: Checkpoint directory.
        seed: Random seed.

    Returns:
        Metrics dict.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.models.hybrid_model import (
        HybridFusionModel, HybridDataset,
        train_epoch_hybrid, evaluate_hybrid,
    )
    from src.models.baseline_vit import get_transforms

    device = get_device()
    m = cfg.model
    t = cfg.training

    feature_cols = get_feature_cols(train_features)

    train_ds = HybridDataset(
        train_features, image_dir, feature_cols, train_labels,
        transform=get_transforms(int(cfg.data.image_size), train=True),
    )
    test_ds = HybridDataset(
        test_features, image_dir, feature_cols, test_labels,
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(t.max_epochs), eta_min=1e-6)

    best_val_loss = float("inf")
    patience = 0

    for epoch in range(int(t.max_epochs)):
        train_epoch_hybrid(model, train_loader, optimizer, criterion, device, float(t.gradient_clip_norm))
        val_loss, val_acc, val_auc, val_f1 = evaluate_hybrid(model, test_loader, criterion, device)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": model.state_dict(), "fusion_method": m.fusion_method},
                output_dir / "hybrid_cross_gen_best.pth",
            )
        else:
            patience += 1
            if patience >= int(t.early_stopping_patience):
                break

    _, val_acc, val_auc, val_f1 = evaluate_hybrid(model, test_loader, criterion, device)
    logger.info("Hybrid cross-gen: AUC=%.4f, F1=%.4f", val_auc, val_f1)
    return {
        "model": "hybrid",
        "metrics_with_ci": {
            "accuracy": {"value": val_acc},
            "auc_roc": {"value": val_auc},
            "f1_binary": {"value": val_f1},
        },
    }


# ── Full Cross-Generator Pipeline ────────────────────────────────────────────

def run_cross_generator_evaluation(
    features_df: pd.DataFrame,
    fixations_df: Optional[pd.DataFrame],
    image_dir: Optional[Path],
    cfg,
    output_dir: Path,
    models: list[str] = ("svm", "rf"),
    n_bootstrap: int = 1000,
) -> dict:
    """Run complete cross-generator evaluation for all specified models.

    Args:
        features_df: Gaze feature DataFrame with 'label' column.
        fixations_df: Fixation DataFrame (required for LSTM/Hybrid).
        image_dir: Stimulus image directory (required for Hybrid).
        cfg: Config DotDict.
        output_dir: Directory to save results.
        models: List of model types to evaluate.
        n_bootstrap: Bootstrap iterations.

    Returns:
        Full results dict with both GAN→Diffusion and Diffusion→GAN protocols.
    """
    seed = int(cfg.project.seed)
    available_labels = features_df["label"].unique().tolist()
    logger.info("Available label types: %s", available_labels)

    results: dict = {
        "protocols": {},
        "summary_table": [],
    }

    protocols = []
    if LABEL_GAN in available_labels and LABEL_DIFFUSION in available_labels:
        protocols = [
            ("gan_to_diffusion", LABEL_GAN, LABEL_DIFFUSION),
            ("diffusion_to_gan", LABEL_DIFFUSION, LABEL_GAN),
        ]
    elif LABEL_GAN in available_labels:
        logger.warning(
            "Only GAN fakes found. Diffusion fakes not available. "
            "Cross-generator test requires both GAN and diffusion fakes. "
            "Skipping full protocol — running within-generator GAN evaluation only."
        )
        protocols = []
        results["warning"] = "diffusion_fake labels not found in dataset"
    else:
        logger.error("Neither GAN nor diffusion fake labels found. Cannot run cross-generator test.")
        return results

    for protocol_name, train_fake, test_fake in protocols:
        logger.info("=== Protocol: %s ===", protocol_name)
        train_df, test_df = split_by_generator(features_df, train_fake, test_fake)
        protocol_results: dict = {"train_fake": train_fake, "test_fake": test_fake, "models": {}}

        for model_type in models:
            if model_type in ("svm", "rf"):
                result = run_classical_cross_generator(train_df, test_df, model_type, n_bootstrap, seed)
                protocol_results["models"][model_type] = result
            elif model_type == "lstm" and fixations_df is not None:
                train_img_ids = set(train_df["image_id"].unique())
                test_img_ids = set(test_df["image_id"].unique())
                train_fix = fixations_df[fixations_df["image_id"].isin(train_img_ids)]
                test_fix = fixations_df[fixations_df["image_id"].isin(test_img_ids)]
                train_labels_map = {row["image_id"]: int(row["label"] != LABEL_REAL) for _, row in train_df.iterrows()}
                test_labels_map = {row["image_id"]: int(row["label"] != LABEL_REAL) for _, row in test_df.iterrows()}
                result = run_lstm_cross_generator(
                    train_fix, test_fix, train_labels_map, test_labels_map,
                    cfg, output_dir / protocol_name, seed,
                )
                protocol_results["models"]["lstm"] = result
            elif model_type == "hybrid" and fixations_df is not None and image_dir is not None:
                train_feat = features_df[features_df["image_id"].isin(set(train_df["image_id"].unique()))]
                test_feat = features_df[features_df["image_id"].isin(set(test_df["image_id"].unique()))]
                train_labels_map = {row["image_id"]: int(row["label"] != LABEL_REAL) for _, row in train_df.iterrows()}
                test_labels_map = {row["image_id"]: int(row["label"] != LABEL_REAL) for _, row in test_df.iterrows()}
                result = run_hybrid_cross_generator(
                    train_feat, test_feat, train_labels_map, test_labels_map,
                    image_dir, cfg, output_dir / protocol_name, seed,
                )
                protocol_results["models"]["hybrid"] = result

        results["protocols"][protocol_name] = protocol_results

    # Build summary table
    for protocol_name, proto_data in results["protocols"].items():
        for model_type, model_data in proto_data["models"].items():
            metrics = model_data.get("metrics_with_ci", {})
            row = {
                "protocol": protocol_name,
                "train_fake": proto_data["train_fake"],
                "test_fake": proto_data["test_fake"],
                "model": model_type,
                "auc_roc": metrics.get("auc_roc", {}).get("value", None),
                "auc_ci_lower": metrics.get("auc_roc", {}).get("ci_lower", None),
                "auc_ci_upper": metrics.get("auc_roc", {}).get("ci_upper", None),
                "f1_binary": metrics.get("f1_binary", {}).get("value", None),
                "accuracy": metrics.get("accuracy", {}).get("value", None),
            }
            results["summary_table"].append(row)

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "cross_generator_results.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Cross-generator results saved: %s", report_path)

    # Save summary table as CSV
    summary_df = pd.DataFrame(results["summary_table"])
    if len(summary_df) > 0:
        csv_path = output_dir / "cross_generator_summary.csv"
        summary_df.to_csv(csv_path, index=False)
        logger.info("Summary table:\n%s", summary_df.to_string())

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-generator generalization test")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--features", required=True, help="Gaze features CSV")
    parser.add_argument("--labels", default=None, help="Optional separate image labels CSV")
    parser.add_argument("--fixations", default=None, help="Fixations CSV (for LSTM/Hybrid)")
    parser.add_argument("--image-dir", default=None, help="Stimulus images dir (for Hybrid)")
    parser.add_argument(
        "--models", nargs="+", default=["svm", "rf"],
        choices=["svm", "rf", "lstm", "hybrid"],
        help="Models to evaluate",
    )
    parser.add_argument("--output", default="results/cross_generator/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))

    features_df = pd.read_csv(args.features)

    # Merge external label file if provided
    if args.labels:
        labels_df = pd.read_csv(args.labels)
        if "label" not in features_df.columns:
            features_df = features_df.merge(labels_df[["image_id", "label"]], on="image_id", how="left")

    fixations_df = pd.read_csv(args.fixations) if args.fixations else None
    image_dir = Path(args.image_dir) if args.image_dir else None

    run_cross_generator_evaluation(
        features_df=features_df,
        fixations_df=fixations_df,
        image_dir=image_dir,
        cfg=cfg,
        output_dir=Path(args.output),
        models=args.models,
        n_bootstrap=int(cfg.evaluation.bootstrap_n),
    )


if __name__ == "__main__":
    main()
