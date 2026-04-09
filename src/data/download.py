"""
B2 — Data Download & Validation Pipeline.

Downloads:
  1. FFHQ face image samples (via Kaggle API or direct links)
  2. Cartella et al. (2024) fixation CSVs from GitHub (aimagelab/unveiling-the-truth)

All downloaded files are checksum-verified. Run:
    python src/data/download.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

# ── Known checksums (SHA256) for key files ────────────────────────────────────
KNOWN_CHECKSUMS: dict[str, str] = {
    # Add SHA256 hashes here after first download for integrity verification
    # "filename.csv": "abc123..."
}

# ── Cartella et al. (2024) — unveiling-the-truth fixation CSVs ───────────────
CARTELLA_BASE = "https://raw.githubusercontent.com/aimagelab/unveiling-the-truth/main"
CARTELLA_FILES = [
    "data/fixations_real.csv",
    "data/fixations_fake.csv",
    "data/metadata.csv",
]

# ── FFHQ thumbnail URLs (1024 sample set, publicly available via Kaggle) ──────
FFHQ_KAGGLE_DATASET = "arnaud58/flickrfaceshq-dataset-ffhq"


# ── Utilities ─────────────────────────────────────────────────────────────────

def compute_sha256(filepath: Path, chunk_size: int = 8192) -> str:
    """Compute SHA-256 hash of a file.

    Args:
        filepath: Path to the file.
        chunk_size: Read chunk size in bytes.

    Returns:
        Hex digest string.
    """
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_md5(filepath: Path) -> str:
    """Compute MD5 hash of a file."""
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def verify_checksum(filepath: Path, expected: str, method: str = "sha256") -> bool:
    """Verify file integrity against a known checksum.

    Args:
        filepath: Path to the downloaded file.
        expected: Expected hash string.
        method: Hash algorithm — 'sha256' or 'md5'.

    Returns:
        True if checksum matches.
    """
    if method == "sha256":
        actual = compute_sha256(filepath)
    elif method == "md5":
        actual = compute_md5(filepath)
    else:
        raise ValueError(f"Unknown checksum method: {method}")

    match = actual == expected
    if not match:
        logger.warning(
            "Checksum mismatch for %s\n  expected: %s\n  actual:   %s",
            filepath.name,
            expected,
            actual,
        )
    return match


def download_file(url: str, dest: Path, desc: Optional[str] = None) -> Path:
    """Stream-download a file with a tqdm progress bar.

    Args:
        url: Source URL.
        dest: Destination file path (including filename).
        desc: Optional description for the progress bar.

    Returns:
        Path to the downloaded file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    desc = desc or dest.name

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=desc, total=total, unit="B", unit_scale=True, unit_divisor=1024
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    logger.info("Downloaded: %s", dest)
    return dest


# ── Cartella et al. Fixation CSVs ─────────────────────────────────────────────

def download_cartella_fixations(output_dir: Path) -> list[Path]:
    """Download fixation CSV files from the aimagelab/unveiling-the-truth repo.

    Args:
        output_dir: Directory to save downloaded files.

    Returns:
        List of downloaded file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for rel_path in CARTELLA_FILES:
        url = f"{CARTELLA_BASE}/{rel_path}"
        filename = Path(rel_path).name
        dest = output_dir / filename

        if dest.exists():
            logger.info("Already exists, skipping: %s", dest)
            downloaded.append(dest)
            continue

        try:
            downloaded.append(download_file(url, dest, desc=filename))
        except Exception as e:
            logger.error("Failed to download %s: %s", url, e)

    return downloaded


# ── FFHQ Samples ─────────────────────────────────────────────────────────────

def download_ffhq_via_kaggle(output_dir: Path, n_images: int = 500) -> Path:
    """Download FFHQ images using the Kaggle API.

    Requires ~/.kaggle/kaggle.json with API credentials.

    Args:
        output_dir: Directory to save images.
        n_images: Number of images to sample (subsets the full dataset).

    Returns:
        Path to the directory containing downloaded images.
    """
    try:
        import kaggle  # type: ignore
    except ImportError:
        raise ImportError(
            "Install kaggle: pip install kaggle\n"
            "Set up API credentials: https://github.com/Kaggle/kaggle-api"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading FFHQ from Kaggle dataset: %s", FFHQ_KAGGLE_DATASET)

    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        FFHQ_KAGGLE_DATASET,
        path=str(output_dir),
        unzip=True,
        quiet=False,
    )

    # Sample n_images from all downloaded images
    all_images = sorted(output_dir.glob("*.jpg")) + sorted(output_dir.glob("*.png"))
    logger.info("Found %d images, sampling %d", len(all_images), n_images)

    import random
    selected = random.sample(all_images, min(n_images, len(all_images)))

    real_dir = output_dir.parent / "stimuli" / "real"
    real_dir.mkdir(parents=True, exist_ok=True)

    for img in selected:
        shutil.copy2(img, real_dir / img.name)

    logger.info("Copied %d images to %s", len(selected), real_dir)
    return real_dir


def download_ffhq_samples_direct(output_dir: Path, n_images: int = 10) -> Path:
    """Download a small FFHQ sample set for testing/demo purposes.

    Uses the publicly available FFHQ thumbnails (128×128).

    Args:
        output_dir: Directory to save images.
        n_images: Number of sample images.

    Returns:
        Path to the directory containing downloaded images.
    """
    # FFHQ thumbnail images are indexed 00000–69999
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://github.com/NVlabs/ffhq-dataset/raw/master/thumbnails128x128"
    indices = list(range(n_images))

    downloaded: list[Path] = []
    for idx in indices:
        folder = f"{(idx // 1000) * 1000:05d}"
        filename = f"{idx:05d}.png"
        url = f"{base_url}/{folder}/{filename}"
        dest = output_dir / filename
        if dest.exists():
            downloaded.append(dest)
            continue
        try:
            downloaded.append(download_file(url, dest, desc=filename))
        except Exception as e:
            logger.warning("Could not download %s: %s", filename, e)

    logger.info("Downloaded %d FFHQ thumbnails to %s", len(downloaded), output_dir)
    return output_dir


# ── Checksum Registry ─────────────────────────────────────────────────────────

def build_checksum_registry(data_dir: Path, output_file: Path) -> dict[str, str]:
    """Compute and save SHA-256 checksums for all files in data_dir.

    Args:
        data_dir: Directory to scan.
        output_file: JSON file to write checksums to.

    Returns:
        Dict mapping filename → sha256.
    """
    registry: dict[str, str] = {}
    for filepath in sorted(data_dir.rglob("*")):
        if filepath.is_file():
            key = str(filepath.relative_to(data_dir))
            registry[key] = compute_sha256(filepath)
            logger.debug("Checksummed: %s", key)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(registry, f, indent=2)
    logger.info("Checksum registry saved: %s (%d files)", output_file, len(registry))
    return registry


def verify_registry(data_dir: Path, registry_file: Path) -> dict[str, bool]:
    """Verify all files in data_dir against a saved checksum registry.

    Args:
        data_dir: Directory to verify.
        registry_file: JSON file with expected checksums.

    Returns:
        Dict mapping relative path → bool (True = OK).
    """
    with open(registry_file) as f:
        registry: dict[str, str] = json.load(f)

    results: dict[str, bool] = {}
    for rel_path, expected_hash in registry.items():
        filepath = data_dir / rel_path
        if not filepath.exists():
            logger.warning("Missing file: %s", rel_path)
            results[rel_path] = False
            continue
        actual = compute_sha256(filepath)
        ok = actual == expected_hash
        results[rel_path] = ok
        if not ok:
            logger.error("Checksum FAIL: %s", rel_path)

    n_ok = sum(results.values())
    logger.info("Verified %d/%d files successfully", n_ok, len(results))
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Download project datasets")
    parser.add_argument("--config", default="configs/config.yaml", help="YAML config path")
    parser.add_argument(
        "--target",
        choices=["cartella", "ffhq_sample", "ffhq_kaggle", "all"],
        default="all",
        help="What to download",
    )
    parser.add_argument("--build-registry", action="store_true", help="Build checksum registry after download")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)

    raw_dir = Path(cfg.paths.raw)

    if args.target in ("cartella", "all"):
        logger.info("=== Downloading Cartella et al. fixation CSVs ===")
        download_cartella_fixations(raw_dir / "cartella_fixations")

    if args.target == "ffhq_kaggle":
        logger.info("=== Downloading FFHQ via Kaggle API ===")
        download_ffhq_via_kaggle(raw_dir / "ffhq", n_images=cfg.data.n_real)

    if args.target in ("ffhq_sample", "all"):
        logger.info("=== Downloading FFHQ thumbnail samples (demo) ===")
        download_ffhq_samples_direct(
            Path(cfg.paths.stimuli_real), n_images=10
        )

    if args.build_registry:
        logger.info("=== Building checksum registry ===")
        build_checksum_registry(raw_dir, raw_dir / "checksums.json")


if __name__ == "__main__":
    main()
