"""
B3 — StyleGAN3 Image Generation Script.

Generates synthetic face images using pretrained StyleGAN3 FFHQ weights,
applies a quality filter (CLIP-score), and demographic balancing.

Prerequisites:
    pip install clip-by-openai
    pip install dlib  (for demographic estimation)
    Clone NVIDIA StyleGAN3: https://github.com/NVlabs/stylegan3

Run:
    python src/data/generate_stylegan.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.utils import get_logger, get_device, load_config, set_global_seed

logger = get_logger(__name__)


# ── Quality Filtering ─────────────────────────────────────────────────────────

def compute_clip_score(image: Image.Image, model, preprocess, device: torch.device) -> float:
    """Compute CLIP similarity score between an image and 'a photo of a human face'.

    Higher score → more realistic face-like image.

    Args:
        image: PIL Image.
        model: Loaded CLIP model.
        preprocess: CLIP preprocessing transform.
        device: Torch device.

    Returns:
        Scalar similarity score.
    """
    import clip  # type: ignore

    image_tensor = preprocess(image).unsqueeze(0).to(device)
    text = clip.tokenize(["a photo of a human face"]).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        score = (image_features @ text_features.T).item()

    return float(score)


def load_clip_model(device: torch.device):
    """Load CLIP ViT-B/32 model and preprocessing pipeline."""
    try:
        import clip  # type: ignore
        model, preprocess = clip.load("ViT-B/32", device=device)
        model.eval()
        return model, preprocess
    except ImportError:
        logger.warning("CLIP not installed. Quality filtering disabled. pip install clip-by-openai")
        return None, None


# ── Demographic Estimation ────────────────────────────────────────────────────

def estimate_demographics(image_path: Path) -> dict[str, str]:
    """Estimate age and gender using DeepFace.

    Args:
        image_path: Path to the generated face image.

    Returns:
        Dict with 'gender' and 'age_group' keys.
    """
    try:
        from deepface import DeepFace  # type: ignore
        result = DeepFace.analyze(
            str(image_path),
            actions=["age", "gender"],
            enforce_detection=False,
            silent=True,
        )
        if isinstance(result, list):
            result = result[0]
        age = result.get("age", 30)
        gender = result.get("dominant_gender", "Unknown")
        age_group = "young" if age < 30 else ("middle" if age < 55 else "old")
        return {"gender": gender, "age_group": age_group}
    except Exception as e:
        logger.debug("Demographic estimation failed for %s: %s", image_path, e)
        return {"gender": "unknown", "age_group": "unknown"}


def compute_demographic_balance(metadata: list[dict]) -> dict[str, dict[str, int]]:
    """Compute current demographic distribution from metadata list."""
    from collections import defaultdict
    dist: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for m in metadata:
        dist["gender"][m.get("gender", "unknown")] += 1
        dist["age_group"][m.get("age_group", "unknown")] += 1
    return {k: dict(v) for k, v in dist.items()}


# ── StyleGAN3 Generator ────────────────────────────────────────────────────────

class StyleGAN3Generator:
    """Wrapper around the NVIDIA StyleGAN3 generator model.

    Handles model loading, latent sampling, and image generation.
    Requires the NVIDIA StyleGAN3 codebase on sys.path.
    """

    def __init__(
        self,
        weights_path: str | Path,
        device: torch.device,
        truncation_psi: float = 0.7,
    ) -> None:
        self.device = device
        self.truncation_psi = truncation_psi
        self._load_model(weights_path)

    def _load_model(self, weights_path: str | Path) -> None:
        """Load pretrained StyleGAN3 weights via pickle."""
        import pickle  # noqa: S403

        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"StyleGAN3 weights not found: {weights_path}\n"
                "Download from: https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3"
            )

        # StyleGAN3 repo must be on sys.path
        stylegan3_dir = Path(__file__).parent.parent.parent / "stylegan3"
        if stylegan3_dir.exists() and str(stylegan3_dir) not in sys.path:
            sys.path.insert(0, str(stylegan3_dir))

        with open(weights_path, "rb") as f:
            data = pickle.load(f)  # noqa: S301

        self.G = data["G_ema"].to(self.device)
        self.G.eval()
        logger.info("StyleGAN3 model loaded from %s", weights_path)

    @torch.no_grad()
    def generate_batch(self, batch_size: int = 8) -> list[Image.Image]:
        """Generate a batch of face images.

        Args:
            batch_size: Number of images to generate.

        Returns:
            List of PIL Images (RGB, 1024×1024).
        """
        z = torch.randn(batch_size, self.G.z_dim, device=self.device)
        c = torch.zeros(batch_size, self.G.c_dim, device=self.device)

        imgs = self.G(z, c, truncation_psi=self.truncation_psi, noise_mode="const")
        imgs = (imgs * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        imgs = imgs.permute(0, 2, 3, 1).cpu().numpy()

        return [Image.fromarray(img) for img in imgs]


# ── Main Generation Pipeline ──────────────────────────────────────────────────

def generate_images(
    weights_path: str | Path,
    output_dir: Path,
    n_generate: int = 600,
    n_keep: int = 500,
    batch_size: int = 8,
    truncation_psi: float = 0.7,
    clip_threshold: float = 0.25,
    quality_method: str = "clip",
    device: Optional[torch.device] = None,
) -> pd.DataFrame:  # type: ignore[name-defined]
    """Full StyleGAN3 generation pipeline with quality filtering.

    Args:
        weights_path: Path to pretrained .pkl weights.
        output_dir: Directory to save generated images.
        n_generate: Total number of images to generate before filtering.
        n_keep: Number of images to keep after quality filtering.
        batch_size: Generation batch size.
        truncation_psi: StyleGAN3 truncation trick parameter (lower = higher quality).
        clip_threshold: Minimum CLIP score to retain an image.
        quality_method: 'clip' or 'none'.
        device: Torch device.

    Returns:
        DataFrame with per-image metadata.
    """
    import pandas as pd

    if device is None:
        device = get_device()

    output_dir.mkdir(parents=True, exist_ok=True)
    generator = StyleGAN3Generator(weights_path, device, truncation_psi)

    # Load CLIP model for quality filtering
    clip_model, clip_preprocess = None, None
    if quality_method == "clip":
        clip_model, clip_preprocess = load_clip_model(device)

    metadata: list[dict] = []
    n_batches = (n_generate + batch_size - 1) // batch_size

    logger.info(
        "Generating %d images (%d batches of %d)...", n_generate, n_batches, batch_size
    )

    img_idx = 0
    with tqdm(total=n_generate, desc="Generating") as pbar:
        for _ in range(n_batches):
            if img_idx >= n_generate:
                break

            current_batch = min(batch_size, n_generate - img_idx)
            try:
                images = generator.generate_batch(current_batch)
            except Exception as e:
                logger.error("Generation batch failed: %s", e)
                continue

            for img in images:
                # Quality filter
                clip_score = 0.0
                if clip_model is not None:
                    clip_score = compute_clip_score(img, clip_model, clip_preprocess, device)
                    if clip_score < clip_threshold:
                        pbar.update(1)
                        img_idx += 1
                        continue

                # Save image
                filename = f"stylegan3_{img_idx:05d}.png"
                filepath = output_dir / filename
                img.save(filepath)

                # Demographic estimation
                demo = estimate_demographics(filepath)

                metadata.append(
                    {
                        "filename": filename,
                        "filepath": str(filepath),
                        "clip_score": clip_score,
                        "label": "gan_fake",
                        **demo,
                    }
                )
                img_idx += 1
                pbar.update(1)

    # Trim to n_keep (highest quality first)
    df = pd.DataFrame(metadata)
    if len(df) > n_keep and "clip_score" in df.columns:
        df = df.nlargest(n_keep, "clip_score").reset_index(drop=True)

    # Save metadata
    meta_path = output_dir / "metadata.csv"
    df.to_csv(meta_path, index=False)

    # Log demographic balance
    dist = compute_demographic_balance(df.to_dict("records"))
    logger.info("Demographic distribution: %s", dist)

    logger.info(
        "Generated %d images (kept %d after filtering). Saved to %s",
        img_idx,
        len(df),
        output_dir,
    )
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate StyleGAN3 fake face images")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--weights", default=None, help="Path to StyleGAN3 .pkl weights")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)
    device = get_device()

    weights_path = args.weights or Path("models") / "stylegan3-r-ffhq-1024x1024.pkl"

    import pandas as pd  # deferred import for clarity

    generate_images(
        weights_path=weights_path,
        output_dir=Path(cfg.paths.stimuli_gan),
        n_generate=cfg.stylegan3.n_generate,
        n_keep=cfg.stylegan3.n_keep,
        batch_size=cfg.stylegan3.batch_size,
        truncation_psi=cfg.stylegan3.truncation_psi,
        clip_threshold=cfg.stylegan3.clip_threshold,
        quality_method=cfg.stylegan3.quality_method,
        device=device,
    )


if __name__ == "__main__":
    main()
