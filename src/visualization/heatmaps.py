"""
B17 — Gaze Heatmap Generation Pipeline.

Produces Gaussian KDE density heatmaps overlaid on face images.
Generates side-by-side figures: Real | GAN Fake | Diffusion Fake.

Uses scipy.stats.gaussian_kde for density estimation and matplotlib
for publication-quality figures (300 DPI, configurable palette).

Run:
    python src/visualization/heatmaps.py --config configs/config.yaml \
        --fixations data/processed/fixations_aoi.csv \
        --image-dir data/stimuli/ \
        --output results/figures/heatmaps/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

# Label ordering and display names for the paper
LABEL_ORDER = ["real", "gan_fake", "diffusion_fake"]
LABEL_DISPLAY = {
    "real": "Real (FFHQ)",
    "gan_fake": "GAN Fake (StyleGAN3)",
    "diffusion_fake": "Diffusion Fake (SD)",
}


# ── Gaussian KDE Density Map ──────────────────────────────────────────────────

def compute_kde_heatmap(
    xs: np.ndarray,
    ys: np.ndarray,
    width: int,
    height: int,
    bandwidth: str | float = "scott",
    n_grid: int = 200,
) -> np.ndarray:
    """Compute a Gaussian KDE density map over a 2D image grid.

    Args:
        xs: Fixation x-coordinates in pixels.
        ys: Fixation y-coordinates in pixels.
        width: Image width in pixels.
        height: Image height in pixels.
        bandwidth: KDE bandwidth selector ('scott', 'silverman', or float).
        n_grid: Resolution of the density grid.

    Returns:
        2D float array of shape (height, width) with density values in [0, 1].
    """
    if len(xs) < 2:
        return np.zeros((height, width), dtype=np.float32)

    # Normalize coordinates to [0, 1] for KDE stability
    xs_norm = xs / width
    ys_norm = ys / height

    try:
        kde = gaussian_kde(np.vstack([xs_norm, ys_norm]), bw_method=bandwidth)
    except np.linalg.LinAlgError:
        return np.zeros((height, width), dtype=np.float32)

    # Evaluate on grid
    x_grid = np.linspace(0, 1, n_grid)
    y_grid = np.linspace(0, 1, n_grid)
    xx, yy = np.meshgrid(x_grid, y_grid)
    grid_coords = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(grid_coords).reshape(n_grid, n_grid)

    # Resize to full image size
    density_full = cv2.resize(
        density.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR
    )

    # Normalize to [0, 1]
    d_min, d_max = density_full.min(), density_full.max()
    if d_max > d_min:
        density_full = (density_full - d_min) / (d_max - d_min)

    return density_full


def overlay_heatmap_on_image(
    image: np.ndarray,
    density: np.ndarray,
    colormap: str = "jet",
    alpha: float = 0.55,
    threshold: float = 0.05,
) -> np.ndarray:
    """Blend a KDE density map onto an image as a colored overlay.

    Args:
        image: BGR image (H, W, 3).
        density: Normalized density array (H, W) in [0, 1].
        colormap: Matplotlib colormap name.
        alpha: Blend factor for the heatmap.
        threshold: Density values below this are not overlaid.

    Returns:
        Blended BGR image.
    """
    cmap = plt.get_cmap(colormap)
    rgba = cmap(density)
    heatmap_rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    heatmap_bgr = cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR)

    # Only blend where density exceeds threshold
    mask = density > threshold
    result = image.copy()
    result[mask] = cv2.addWeighted(
        heatmap_bgr, alpha, image, 1 - alpha, 0
    )[mask]

    return result


# ── Aggregate Fixations Per Label ─────────────────────────────────────────────

def aggregate_fixations_by_label(
    fixations_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Aggregate all fixation coordinates grouped by image label.

    Args:
        fixations_df: Fixation DataFrame with x, y, image_id columns.
        labels_df: DataFrame mapping image_id → label.

    Returns:
        Dict of label → (xs, ys) arrays of all fixations with that label.
    """
    merged = fixations_df.merge(labels_df[["image_id", "label"]], on="image_id", how="inner")

    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label in merged["label"].unique():
        subset = merged[merged["label"] == label]
        result[label] = (subset["x"].values.astype(float), subset["y"].values.astype(float))
        logger.info("Label '%s': %d fixations", label, len(subset))

    return result


# ── Per-Image Heatmap ─────────────────────────────────────────────────────────

def generate_single_image_heatmap(
    image_path: Path,
    fixations_df: pd.DataFrame,
    output_path: Path,
    colormap: str = "jet",
    alpha: float = 0.55,
    figsize: tuple = (6, 6),
    dpi: int = 300,
) -> None:
    """Generate and save a heatmap overlay for one stimulus image.

    Args:
        image_path: Path to the face image.
        fixations_df: Fixation rows for this image (x, y columns).
        output_path: Where to save the output figure.
        colormap: Matplotlib colormap.
        alpha: Heatmap blend alpha.
        figsize: Figure size in inches.
        dpi: Output resolution.
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        logger.warning("Could not read image: %s", image_path)
        return

    h, w = image_bgr.shape[:2]
    xs = fixations_df["x"].values.astype(float)
    ys = fixations_df["y"].values.astype(float)

    density = compute_kde_heatmap(xs, ys, w, h)
    overlay = overlay_heatmap_on_image(image_bgr, density, colormap, alpha)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(overlay_rgb)
    ax.axis("off")
    plt.tight_layout(pad=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()


# ── Side-by-Side Comparison Figure ───────────────────────────────────────────

def generate_comparison_heatmap(
    fixations_by_label: dict[str, tuple[np.ndarray, np.ndarray]],
    reference_image: Optional[np.ndarray],
    output_path: Path,
    screen_w: int = 1920,
    screen_h: int = 1080,
    colormap: str = "jet",
    alpha: float = 0.55,
    figsize: tuple = (15, 5),
    dpi: int = 300,
    title: str = "Human Gaze Density: Real vs. GAN vs. Diffusion Fakes",
) -> None:
    """Generate a side-by-side heatmap comparison figure for the paper.

    Columns correspond to label categories (real, gan_fake, diffusion_fake).
    If reference_image is None, heatmaps are drawn on a gray background.

    Args:
        fixations_by_label: Dict of label → (xs, ys).
        reference_image: Optional BGR background image (H, W, 3).
        output_path: Path to save the figure (PDF + PNG).
        screen_w: Screen width in pixels.
        screen_h: Screen height in pixels.
        colormap: Matplotlib colormap name.
        alpha: Heatmap alpha for overlay.
        figsize: Figure size in inches.
        dpi: Output DPI.
        title: Figure title.
    """
    labels_present = [l for l in LABEL_ORDER if l in fixations_by_label]
    n_cols = len(labels_present)
    if n_cols == 0:
        logger.warning("No fixation data available for comparison heatmap.")
        return

    # Create background image
    if reference_image is not None:
        bg = reference_image.copy()
        h, w = bg.shape[:2]
    else:
        h, w = screen_h, screen_w
        bg = np.full((h, w, 3), 128, dtype=np.uint8)

    fig, axes = plt.subplots(1, n_cols, figsize=figsize)
    if n_cols == 1:
        axes = [axes]

    for ax, label in zip(axes, labels_present):
        xs, ys = fixations_by_label[label]

        if len(xs) < 3:
            ax.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"{LABEL_DISPLAY.get(label, label)}\n(n={len(xs)} fixations)",
                fontsize=11, pad=8,
            )
            ax.axis("off")
            continue

        density = compute_kde_heatmap(xs, ys, w, h)
        overlay = overlay_heatmap_on_image(bg, density, colormap, alpha)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        ax.imshow(overlay_rgb)
        ax.set_title(
            f"{LABEL_DISPLAY.get(label, label)}\n(n={len(xs):,} fixations)",
            fontsize=11, pad=8,
        )
        ax.axis("off")

    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.015, pad=0.02)
    cbar.set_label("Fixation density (normalized)", fontsize=10)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    # Also save as PDF
    pdf_path = output_path.with_suffix(".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    logger.info("Comparison heatmap saved: %s (+ PDF)", output_path)


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def run_heatmap_pipeline(
    fixations_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    image_dir: Path,
    output_dir: Path,
    screen_w: int = 1920,
    screen_h: int = 1080,
    colormap: str = "jet",
    alpha: float = 0.55,
    n_sample_images: int = 5,
    dpi: int = 300,
) -> None:
    """Full heatmap pipeline: aggregated comparison + per-image samples.

    Args:
        fixations_df: Fixation DataFrame.
        labels_df: DataFrame with image_id → label.
        image_dir: Root directory with stimulus images.
        output_dir: Directory to save all heatmap figures.
        screen_w: Screen width in pixels.
        screen_h: Screen height in pixels.
        colormap: Matplotlib colormap.
        alpha: Heatmap overlay alpha.
        n_sample_images: Number of per-image heatmaps to generate per label.
        dpi: Output DPI.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Aggregated heatmaps ──────────────────────────────────────────────────
    fixations_by_label = aggregate_fixations_by_label(fixations_df, labels_df)

    # Try to find a representative reference image
    reference_image = None
    real_images = labels_df[labels_df["label"] == "real"]["image_id"].values
    for img_id in real_images[:10]:
        for ext in [".png", ".jpg", ".jpeg"]:
            p = image_dir / f"{img_id}{ext}"
            if p.exists():
                reference_image = cv2.imread(str(p))
                if reference_image is not None:
                    # Resize to screen dims for consistent overlay
                    reference_image = cv2.resize(reference_image, (screen_w, screen_h))
                    break
        if reference_image is not None:
            break

    generate_comparison_heatmap(
        fixations_by_label=fixations_by_label,
        reference_image=reference_image,
        output_path=output_dir / "heatmap_comparison.png",
        screen_w=screen_w,
        screen_h=screen_h,
        colormap=colormap,
        alpha=alpha,
        dpi=dpi,
    )

    # ── Per-image heatmaps ───────────────────────────────────────────────────
    merged = fixations_df.merge(labels_df[["image_id", "label"]], on="image_id", how="inner")

    extensions = [".png", ".jpg", ".jpeg"]
    for label in LABEL_ORDER:
        label_df = merged[merged["label"] == label]
        sampled_images = label_df["image_id"].unique()[:n_sample_images]

        for img_id in sampled_images:
            img_fix = label_df[label_df["image_id"] == img_id]

            img_path: Optional[Path] = None
            for ext in extensions:
                candidate = image_dir / f"{img_id}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            out_path = output_dir / label / f"{img_id}_heatmap.png"
            generate_single_image_heatmap(
                image_path=img_path,
                fixations_df=img_fix,
                output_path=out_path,
                colormap=colormap,
                alpha=alpha,
                dpi=dpi,
            )
            logger.debug("Saved per-image heatmap: %s", out_path)

    logger.info("Heatmap pipeline complete. Output: %s", output_dir)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate gaze heatmaps")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fixations", required=True, help="Fixations CSV")
    parser.add_argument("--labels", required=True, help="Image labels CSV (image_id, label)")
    parser.add_argument("--image-dir", required=True, help="Stimulus image directory")
    parser.add_argument("--output", default="results/figures/heatmaps/")
    parser.add_argument("--n-samples", type=int, default=5, help="Per-label sample images")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))

    fixations_df = pd.read_csv(args.fixations)
    labels_df = pd.read_csv(args.labels)

    run_heatmap_pipeline(
        fixations_df=fixations_df,
        labels_df=labels_df,
        image_dir=Path(args.image_dir),
        output_dir=Path(args.output),
        screen_w=int(cfg.gaze.screen_width_px),
        screen_h=int(cfg.gaze.screen_height_px),
        n_sample_images=args.n_samples,
        dpi=int(cfg.figures.dpi),
    )


if __name__ == "__main__":
    main()
