"""
B18 — t-SNE / UMAP Embedding Visualization Script.

Extracts fusion-layer embeddings from the trained Hybrid model using
HybridFusionModel.get_fusion_embedding(), then reduces to 2D via
UMAP (preferred) or t-SNE and produces a scatter plot colored by label.

Cluster separation (real vs. GAN vs. diffusion) in this plot provides
qualitative evidence of learned discriminative representations.

Run:
    python src/visualization/embeddings.py --config configs/config.yaml \
        --features data/processed/gaze_features.csv \
        --labels data/processed/image_labels.csv \
        --image-dir data/stimuli/ \
        --checkpoint models/checkpoints/hybrid_fold0_best.pth \
        --output results/figures/embeddings/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils import get_logger, load_config, set_global_seed, get_device

logger = get_logger(__name__)

LABEL_ORDER = ["real", "gan_fake", "diffusion_fake"]
LABEL_DISPLAY = {
    "real": "Real (FFHQ)",
    "gan_fake": "GAN Fake (StyleGAN3)",
    "diffusion_fake": "Diffusion Fake (SD)",
}
NON_FEATURE_COLS = {"participant_id", "image_id", "label", "augmented", "algorithm"}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in NON_FEATURE_COLS
    ]


# ── Embedding Extraction ──────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Extract pre-classification embeddings from the hybrid model.

    Uses HybridFusionModel.get_fusion_embedding() which returns the
    representation just before the final classification FC layer.

    Args:
        model: Trained HybridFusionModel (in eval mode).
        loader: DataLoader yielding (image, gaze_feat, label) batches.
        device: Torch device.

    Returns:
        Embedding matrix (n_samples, embedding_dim).
    """
    model.eval()
    all_embeddings: list[np.ndarray] = []

    for batch in loader:
        img, gaze, _ = batch
        img = img.to(device)
        gaze = gaze.to(device)
        emb = model.get_fusion_embedding(img, gaze)
        all_embeddings.append(emb.cpu().numpy())

    return np.vstack(all_embeddings) if all_embeddings else np.array([])


def load_hybrid_model(
    checkpoint_path: Path,
    gaze_input_dim: int,
    cfg,
    device: torch.device,
):
    """Load a saved HybridFusionModel from a checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        gaze_input_dim: Number of gaze features (must match training).
        cfg: Config DotDict.
        device: Torch device.

    Returns:
        Loaded HybridFusionModel in eval mode.
    """
    from src.models.hybrid_model import HybridFusionModel

    ckpt = torch.load(checkpoint_path, map_location=device)
    fusion_method = ckpt.get("fusion_method", cfg.model.fusion_method)
    state_dict = ckpt.get("state_dict", ckpt)

    model = HybridFusionModel(
        gaze_input_dim=gaze_input_dim,
        vit_model_name=str(cfg.model.vit_model),
        vit_pretrained=False,  # weights loaded from checkpoint
        vit_freeze_layers=int(cfg.model.vit_freeze_layers),
        gaze_fc1=int(cfg.model.gaze_fc1),
        gaze_fc2=int(cfg.model.gaze_fc2),
        fusion_method=fusion_method,
        fusion_fc=int(cfg.model.fusion_fc),
        fusion_dropout=float(cfg.model.fusion_dropout),
    ).to(device)

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    logger.info("Loaded hybrid model from %s (fusion=%s)", checkpoint_path, fusion_method)
    return model


# ── Dimensionality Reduction ──────────────────────────────────────────────────

def reduce_umap(
    embeddings: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Reduce embeddings to 2D using UMAP.

    Args:
        embeddings: High-dimensional embedding matrix (n, d).
        n_components: Target dimensionality (default 2).
        n_neighbors: UMAP n_neighbors parameter.
        min_dist: UMAP min_dist parameter.
        seed: Random seed for reproducibility.

    Returns:
        2D array of shape (n, 2).
    """
    try:
        import umap  # type: ignore
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=seed,
            verbose=False,
        )
        return reducer.fit_transform(embeddings)
    except ImportError:
        logger.warning("umap-learn not installed. Falling back to t-SNE. pip install umap-learn")
        return reduce_tsne(embeddings, n_components, seed=seed)


def reduce_tsne(
    embeddings: np.ndarray,
    n_components: int = 2,
    perplexity: float = 30.0,
    n_iter: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Reduce embeddings to 2D using t-SNE.

    Args:
        embeddings: High-dimensional embedding matrix (n, d).
        n_components: Target dimensionality (default 2).
        perplexity: t-SNE perplexity (5–50 typical).
        n_iter: Number of optimization iterations.
        seed: Random seed.

    Returns:
        2D array of shape (n, 2).
    """
    from sklearn.manifold import TSNE
    # Clamp perplexity to valid range (< n_samples / 3)
    perplexity = min(perplexity, max(5, len(embeddings) // 3 - 1))
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        n_iter=n_iter,
        random_state=seed,
        verbose=0,
    )
    return tsne.fit_transform(embeddings)


# ── Scatter Plot ──────────────────────────────────────────────────────────────

def plot_embedding(
    coords_2d: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    method: str = "UMAP",
    color_map: Optional[dict] = None,
    alpha: float = 0.65,
    point_size: float = 18.0,
    figsize: tuple = (8, 6),
    dpi: int = 300,
    title: Optional[str] = None,
) -> None:
    """Produce and save a 2D scatter plot of reduced embeddings.

    Args:
        coords_2d: 2D coordinates (n, 2).
        labels: Label array (n,) — strings like 'real', 'gan_fake'.
        output_path: Path to save the figure.
        method: Dimensionality reduction method name (for axis labels).
        color_map: Optional dict mapping label → matplotlib color.
        alpha: Point transparency.
        point_size: Marker size.
        figsize: Figure dimensions in inches.
        dpi: Output DPI.
        title: Figure title.
    """
    if color_map is None:
        color_map = {
            "real": "#2196F3",
            "gan_fake": "#F44336",
            "diffusion_fake": "#FF9800",
        }

    fig, ax = plt.subplots(figsize=figsize)

    unique_labels = [l for l in LABEL_ORDER if l in labels]
    for label in unique_labels:
        mask = labels == label
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            c=color_map.get(label, "gray"),
            label=LABEL_DISPLAY.get(label, label),
            alpha=alpha,
            s=point_size,
            edgecolors="none",
            rasterized=True,
        )

    ax.set_xlabel(f"{method} Dimension 1", fontsize=11)
    ax.set_ylabel(f"{method} Dimension 2", fontsize=11)
    ax.set_title(title or f"{method} of Hybrid Model Fusion Embeddings", fontsize=12, fontweight="bold")

    legend_handles = [
        mpatches.Patch(color=color_map.get(l, "gray"), label=LABEL_DISPLAY.get(l, l))
        for l in unique_labels
    ]
    ax.legend(handles=legend_handles, fontsize=10, framealpha=0.8, loc="best")
    ax.grid(True, alpha=0.2, linestyle="--")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    logger.info("Embedding plot saved: %s (+ PDF)", output_path)


def plot_embedding_both_methods(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    color_map: Optional[dict] = None,
    seed: int = 42,
    dpi: int = 300,
) -> None:
    """Generate both UMAP and t-SNE plots side-by-side in one figure.

    Args:
        embeddings: High-dimensional embedding matrix (n, d).
        labels: Label array (n,).
        output_dir: Directory to save figures.
        color_map: Optional label → color mapping.
        seed: Random seed.
        dpi: Output DPI.
    """
    if color_map is None:
        color_map = {
            "real": "#2196F3",
            "gan_fake": "#F44336",
            "diffusion_fake": "#FF9800",
        }

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    methods = []

    # UMAP
    try:
        import umap as umap_lib  # type: ignore
        coords_umap = reduce_umap(embeddings, seed=seed)
        methods.append(("UMAP", coords_umap, axes[0]))
    except ImportError:
        axes[0].text(0.5, 0.5, "umap-learn not installed", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("UMAP (unavailable)")

    # t-SNE
    coords_tsne = reduce_tsne(embeddings, seed=seed)
    methods.append(("t-SNE", coords_tsne, axes[1]))

    unique_labels = [l for l in LABEL_ORDER if l in labels]
    for method_name, coords, ax in methods:
        for label in unique_labels:
            mask = labels == label
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=color_map.get(label, "gray"),
                label=LABEL_DISPLAY.get(label, label),
                alpha=0.65, s=18, edgecolors="none", rasterized=True,
            )
        ax.set_xlabel(f"{method_name} dim 1", fontsize=10)
        ax.set_ylabel(f"{method_name} dim 2", fontsize=10)
        ax.set_title(f"{method_name}", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.2, linestyle="--")

    legend_handles = [
        mpatches.Patch(color=color_map.get(l, "gray"), label=LABEL_DISPLAY.get(l, l))
        for l in unique_labels
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(unique_labels),
               fontsize=10, framealpha=0.8, bbox_to_anchor=(0.5, -0.05))

    fig.suptitle("Hybrid Model Fusion Embeddings", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "embeddings_comparison.png"
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    logger.info("Side-by-side embedding plot saved: %s", out_path)


# ── Gaze-Only Embedding (No ViT) ─────────────────────────────────────────────

def plot_gaze_feature_embedding(
    features_df: pd.DataFrame,
    output_dir: Path,
    method: str = "umap",
    color_map: Optional[dict] = None,
    seed: int = 42,
    dpi: int = 300,
) -> None:
    """Visualize gaze features (no ViT) reduced to 2D — useful baseline comparison.

    Args:
        features_df: Gaze feature DataFrame with 'label' column.
        output_dir: Output directory.
        method: 'umap' or 'tsne'.
        color_map: Optional label → color.
        seed: Random seed.
        dpi: Output DPI.
    """
    from sklearn.preprocessing import StandardScaler

    feature_cols = get_feature_cols(features_df)
    X = features_df[feature_cols].fillna(0).values
    labels = features_df["label"].values

    X_scaled = StandardScaler().fit_transform(X)

    if method == "umap":
        coords = reduce_umap(X_scaled, seed=seed)
        method_label = "UMAP"
    else:
        coords = reduce_tsne(X_scaled, seed=seed)
        method_label = "t-SNE"

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"gaze_features_{method}.png"
    plot_embedding(
        coords_2d=coords,
        labels=labels,
        output_path=out_path,
        method=method_label,
        color_map=color_map,
        title=f"{method_label} of Gaze Features (no ViT)",
        dpi=dpi,
    )


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def run_embedding_pipeline(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    image_dir: Path,
    checkpoint_path: Optional[Path],
    cfg,
    output_dir: Path,
    method: str = "both",
    seed: int = 42,
    dpi: int = 300,
) -> None:
    """Full embedding visualization pipeline.

    1. Gaze-feature-only UMAP/t-SNE (always).
    2. Hybrid model fusion embedding UMAP/t-SNE (if checkpoint provided).

    Args:
        features_df: Gaze feature DataFrame.
        labels_df: Image labels DataFrame.
        image_dir: Stimulus image directory.
        checkpoint_path: Path to hybrid model checkpoint (optional).
        cfg: Config DotDict.
        output_dir: Output directory.
        method: 'umap', 'tsne', or 'both'.
        seed: Random seed.
        dpi: Output DPI.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    merged = features_df.merge(labels_df[["image_id", "label"]], on="image_id", how="inner")

    color_map = {
        "real": str(cfg.figures.color_palette.real),
        "gan_fake": str(cfg.figures.color_palette.gan_fake),
        "diffusion_fake": str(cfg.figures.color_palette.diffusion_fake),
    }

    # ── Gaze-feature-only embedding ──────────────────────────────────────────
    logger.info("Generating gaze-feature-only embedding plots...")
    for m in (["umap", "tsne"] if method == "both" else [method]):
        plot_gaze_feature_embedding(
            merged, output_dir / "gaze_only",
            method=m, color_map=color_map, seed=seed, dpi=dpi,
        )

    # ── Hybrid model embedding ───────────────────────────────────────────────
    if checkpoint_path is None or not checkpoint_path.exists():
        logger.info("No hybrid model checkpoint provided — skipping hybrid embedding plot.")
        return

    device = get_device()
    feature_cols = get_feature_cols(merged)
    label_map = {
        row["image_id"]: int(row["label"] != "real")
        for _, row in merged.iterrows()
    }

    from src.models.hybrid_model import HybridDataset
    from src.models.baseline_vit import get_transforms

    model = load_hybrid_model(checkpoint_path, len(feature_cols), cfg, device)

    dataset = HybridDataset(
        merged, image_dir, feature_cols, label_map,
        transform=get_transforms(int(cfg.data.image_size), train=False),
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)

    logger.info("Extracting hybrid model fusion embeddings...")
    embeddings = extract_embeddings(model, loader, device)
    labels_arr = merged["label"].values

    if len(embeddings) == 0:
        logger.warning("No embeddings extracted.")
        return

    # Save raw embeddings
    np.save(output_dir / "hybrid_embeddings.npy", embeddings)
    np.save(output_dir / "hybrid_labels.npy", labels_arr)
    logger.info("Raw embeddings saved: %s", output_dir / "hybrid_embeddings.npy")

    hybrid_dir = output_dir / "hybrid"
    if method == "both":
        plot_embedding_both_methods(embeddings, labels_arr, hybrid_dir, color_map, seed, dpi)
    else:
        if method == "umap":
            coords = reduce_umap(embeddings, seed=seed)
            method_label = "UMAP"
        else:
            coords = reduce_tsne(embeddings, seed=seed)
            method_label = "t-SNE"
        plot_embedding(
            coords, labels_arr,
            hybrid_dir / f"hybrid_{method}.png",
            method=method_label, color_map=color_map, dpi=dpi,
        )

    logger.info("Embedding pipeline complete. Output: %s", output_dir)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate t-SNE/UMAP embedding visualizations")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--features", required=True, help="Gaze features CSV")
    parser.add_argument("--labels", required=True, help="Image labels CSV")
    parser.add_argument("--image-dir", required=True, help="Stimulus image directory")
    parser.add_argument("--checkpoint", default=None, help="Hybrid model .pth checkpoint")
    parser.add_argument("--output", default="results/figures/embeddings/")
    parser.add_argument("--method", choices=["umap", "tsne", "both"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))

    features_df = pd.read_csv(args.features)
    labels_df = pd.read_csv(args.labels)
    checkpoint = Path(args.checkpoint) if args.checkpoint else None

    run_embedding_pipeline(
        features_df=features_df,
        labels_df=labels_df,
        image_dir=Path(args.image_dir),
        checkpoint_path=checkpoint,
        cfg=cfg,
        output_dir=Path(args.output),
        method=args.method,
        seed=int(cfg.project.seed),
        dpi=int(cfg.figures.dpi),
    )


if __name__ == "__main__":
    main()
