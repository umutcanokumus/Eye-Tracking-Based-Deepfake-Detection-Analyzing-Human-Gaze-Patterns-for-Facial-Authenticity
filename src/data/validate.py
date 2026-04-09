"""
B2 — Data Integrity Validator.

Detects corrupted or missing files and generates a per-file report.

Run:
    python src/data/validate.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from src.data.download import compute_sha256, verify_registry
from src.utils import get_logger, load_config

logger = get_logger(__name__)


# ── Image Validation ──────────────────────────────────────────────────────────

def is_valid_image(filepath: Path, min_size: int = 64) -> tuple[bool, str]:
    """Check whether an image file is readable and meets minimum size.

    Args:
        filepath: Path to the image file.
        min_size: Minimum pixel dimension (width and height).

    Returns:
        Tuple of (is_valid, reason). reason is empty string if valid.
    """
    try:
        img = cv2.imread(str(filepath))
        if img is None:
            return False, "cv2 could not decode image"
        h, w = img.shape[:2]
        if h < min_size or w < min_size:
            return False, f"Image too small: {w}×{h}"
        return True, ""
    except Exception as e:
        return False, str(e)


def validate_image_directory(
    image_dir: Path, min_size: int = 64
) -> pd.DataFrame:
    """Validate all images in a directory.

    Args:
        image_dir: Directory containing image files.
        min_size: Minimum acceptable pixel dimension.

    Returns:
        DataFrame with columns: filepath, valid, reason, sha256, size_bytes.
    """
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [
        p for p in sorted(image_dir.rglob("*"))
        if p.suffix.lower() in extensions
    ]

    records = []
    for filepath in image_files:
        valid, reason = is_valid_image(filepath, min_size)
        sha = compute_sha256(filepath) if valid else ""
        records.append(
            {
                "filepath": str(filepath),
                "valid": valid,
                "reason": reason,
                "sha256": sha,
                "size_bytes": filepath.stat().st_size,
            }
        )

    df = pd.DataFrame(records)
    n_valid = df["valid"].sum() if len(df) else 0
    logger.info(
        "Image validation: %d/%d valid in %s", n_valid, len(df), image_dir
    )
    return df


# ── CSV Validation ────────────────────────────────────────────────────────────

REQUIRED_GAZE_COLUMNS = {"timestamp", "x", "y", "participant_id", "image_id"}
REQUIRED_FIXATION_COLUMNS = {
    "start_time", "end_time", "duration", "x", "y", "participant_id", "image_id"
}


def validate_csv(filepath: Path, required_cols: set[str]) -> tuple[bool, str]:
    """Check that a CSV file is parseable and contains required columns.

    Args:
        filepath: Path to the CSV file.
        required_cols: Set of column names that must be present.

    Returns:
        Tuple of (is_valid, reason).
    """
    try:
        df = pd.read_csv(filepath, nrows=5)
    except Exception as e:
        return False, f"CSV parse error: {e}"

    missing = required_cols - set(df.columns)
    if missing:
        return False, f"Missing columns: {missing}"

    return True, ""


def validate_gaze_directory(gaze_dir: Path) -> pd.DataFrame:
    """Validate all gaze CSV files in a directory.

    Args:
        gaze_dir: Directory containing raw gaze CSV files.

    Returns:
        DataFrame with validation results per file.
    """
    csv_files = sorted(gaze_dir.glob("*.csv"))
    records = []
    for filepath in csv_files:
        valid, reason = validate_csv(filepath, REQUIRED_GAZE_COLUMNS)
        records.append(
            {
                "filepath": str(filepath),
                "valid": valid,
                "reason": reason,
                "size_bytes": filepath.stat().st_size,
            }
        )
    df = pd.DataFrame(records)
    logger.info(
        "Gaze CSV validation: %d/%d valid", df["valid"].sum() if len(df) else 0, len(df)
    )
    return df


# ── Full Report ───────────────────────────────────────────────────────────────

def generate_integrity_report(
    cfg_paths: dict,
    registry_file: Optional[Path] = None,
    output_file: Optional[Path] = None,
) -> dict:
    """Generate a comprehensive data integrity report.

    Checks image files, gaze CSVs, and optionally verifies against a
    checksum registry.

    Args:
        cfg_paths: paths section from config (dict with directory keys).
        registry_file: Optional JSON file with expected SHA-256 checksums.
        output_file: Where to write the JSON report.

    Returns:
        Dict with full report data.
    """
    report: dict = {
        "generated_at": datetime.now().isoformat(),
        "sections": {},
    }

    # Real images
    real_dir = Path(cfg_paths["stimuli_real"])
    if real_dir.exists():
        img_df = validate_image_directory(real_dir)
        report["sections"]["real_images"] = {
            "directory": str(real_dir),
            "total": len(img_df),
            "valid": int(img_df["valid"].sum()) if len(img_df) else 0,
            "invalid_files": img_df[~img_df["valid"]]["filepath"].tolist() if len(img_df) else [],
        }

    # GAN fake images
    gan_dir = Path(cfg_paths["stimuli_gan"])
    if gan_dir.exists():
        img_df = validate_image_directory(gan_dir)
        report["sections"]["gan_fake_images"] = {
            "directory": str(gan_dir),
            "total": len(img_df),
            "valid": int(img_df["valid"].sum()) if len(img_df) else 0,
            "invalid_files": img_df[~img_df["valid"]]["filepath"].tolist() if len(img_df) else [],
        }

    # Gaze CSVs
    raw_dir = Path(cfg_paths["raw"])
    gaze_dirs = list(raw_dir.glob("*"))
    for gaze_dir in gaze_dirs:
        if gaze_dir.is_dir() and any(gaze_dir.glob("*.csv")):
            gaze_df = validate_gaze_directory(gaze_dir)
            report["sections"][f"gaze_{gaze_dir.name}"] = {
                "directory": str(gaze_dir),
                "total": len(gaze_df),
                "valid": int(gaze_df["valid"].sum()) if len(gaze_df) else 0,
                "invalid_files": gaze_df[~gaze_df["valid"]]["filepath"].tolist() if len(gaze_df) else [],
            }

    # Checksum registry verification
    if registry_file and registry_file.exists():
        data_root = Path(cfg_paths["data_root"])
        results = verify_registry(data_root, registry_file)
        n_fail = sum(1 for v in results.values() if not v)
        report["sections"]["checksum_verification"] = {
            "registry_file": str(registry_file),
            "total_checked": len(results),
            "n_failed": n_fail,
            "failed_files": [k for k, v in results.items() if not v],
        }

    # Summary
    all_valid = all(
        s.get("invalid_files", []) == [] and s.get("n_failed", 0) == 0
        for s in report["sections"].values()
    )
    report["summary"] = {
        "all_valid": all_valid,
        "n_sections_checked": len(report["sections"]),
    }

    # Save report
    if output_file is None:
        output_file = Path(cfg_paths["results"]) / "data_integrity_report.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Integrity report saved: %s", output_file)

    if not all_valid:
        logger.warning("DATA INTEGRITY ISSUES FOUND — review %s", output_file)
    else:
        logger.info("All data integrity checks passed.")

    return report


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dataset integrity")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--registry", default=None, help="Optional checksums.json path")
    parser.add_argument("--output", default=None, help="Output report path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    registry = Path(args.registry) if args.registry else None
    output = Path(args.output) if args.output else None

    generate_integrity_report(dict(cfg.paths), registry_file=registry, output_file=output)


if __name__ == "__main__":
    main()
