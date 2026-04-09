"""
B5 — AOI-Based Fixation Labeling.

Maps each fixation point to one of 7 facial Areas of Interest (AOIs)
using MediaPipe Face Mesh (468 landmarks):
  left_eye, right_eye, nose, mouth, forehead, left_cheek, right_cheek

Adds an 'aoi_label' column to the fixations DataFrame.

Run:
    python src/features/aoi_labeling.py --config configs/config.yaml \
        --fixations data/processed/fixations.csv \
        --image-dir data/stimuli/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python

from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

# ── MediaPipe Face Mesh landmark index groups ─────────────────────────────────
# Based on the MediaPipe canonical face model (468 landmarks, 0-indexed)

LANDMARK_GROUPS: dict[str, list[int]] = {
    "left_eye": [
        33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144,
        163, 7,
    ],
    "right_eye": [
        362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380,
        381, 382,
    ],
    "nose": [
        1, 2, 5, 4, 19, 94, 2, 370, 64, 48, 115, 218, 219, 220, 221, 222,
        223, 224, 225,
    ],
    "mouth": [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314,
        17, 84, 181, 91, 146,
    ],
    "forehead": [10, 108, 67, 69, 104, 54, 21, 162, 127, 234, 93, 132],
    "left_cheek": [
        116, 117, 118, 119, 120, 121, 122, 123, 147, 213, 192, 214, 210, 211,
        32,
    ],
    "right_cheek": [
        345, 346, 347, 348, 349, 350, 351, 352, 376, 433, 416, 434, 430, 431,
        262,
    ],
}

AOI_NAMES: list[str] = [
    "left_eye", "right_eye", "nose", "mouth",
    "forehead", "left_cheek", "right_cheek",
]
AOI_BACKGROUND = "background"

# Visualization colors (BGR)
AOI_COLORS: dict[str, tuple[int, int, int]] = {
    "left_eye": (255, 200, 0),
    "right_eye": (255, 200, 0),
    "nose": (0, 200, 255),
    "mouth": (0, 100, 255),
    "forehead": (200, 255, 0),
    "left_cheek": (100, 255, 100),
    "right_cheek": (100, 255, 100),
    AOI_BACKGROUND: (50, 50, 50),
}


# ── MediaPipe Interface ───────────────────────────────────────────────────────

class FaceMeshDetector:
    """Wraps MediaPipe Face Mesh for repeated use across many images."""

    def __init__(self, max_num_faces: int = 1, min_detection_confidence: float = 0.5) -> None:
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            refine_landmarks=True,
        )

    def detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Detect face landmarks in an image.

        Args:
            image: BGR image (H×W×3).

        Returns:
            Array of shape (468, 2) with (x_px, y_px) per landmark,
            or None if no face detected.
        """
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        lm = results.multi_face_landmarks[0].landmark
        coords = np.array([[l.x * w, l.y * h] for l in lm], dtype=np.float32)
        return coords

    def close(self) -> None:
        self.face_mesh.close()

    def __enter__(self) -> "FaceMeshDetector":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ── AOI Mask Generation ───────────────────────────────────────────────────────

def build_aoi_masks(
    landmarks: np.ndarray, image_shape: tuple[int, int]
) -> dict[str, np.ndarray]:
    """Build binary AOI masks from landmark coordinates.

    Args:
        landmarks: (468, 2) array of (x, y) pixel coordinates.
        image_shape: (height, width) of the image.

    Returns:
        Dict mapping AOI name → binary mask (H×W, uint8).
    """
    h, w = image_shape
    masks: dict[str, np.ndarray] = {}

    for aoi_name, indices in LANDMARK_GROUPS.items():
        pts = landmarks[indices].astype(np.int32)
        hull = cv2.convexHull(pts)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        masks[aoi_name] = mask

    return masks


def classify_fixation_point(
    fx: float,
    fy: float,
    masks: dict[str, np.ndarray],
    image_shape: tuple[int, int],
) -> str:
    """Determine which AOI a fixation point falls into.

    Priority order matches AOI_NAMES; first match wins.
    Returns AOI_BACKGROUND if no mask covers the point.

    Args:
        fx: Fixation x-coordinate in pixels.
        fy: Fixation y-coordinate in pixels.
        masks: Dict of binary masks from build_aoi_masks.
        image_shape: (height, width) for bounds checking.

    Returns:
        AOI name string.
    """
    h, w = image_shape
    xi, yi = int(np.clip(round(fx), 0, w - 1)), int(np.clip(round(fy), 0, h - 1))

    for aoi_name in AOI_NAMES:
        if aoi_name in masks and masks[aoi_name][yi, xi] == 1:
            return aoi_name

    return AOI_BACKGROUND


# ── Visualization ─────────────────────────────────────────────────────────────

def visualize_aoi_masks(
    image: np.ndarray,
    masks: dict[str, np.ndarray],
    alpha: float = 0.4,
) -> np.ndarray:
    """Overlay colored AOI masks on an image.

    Args:
        image: BGR image (H×W×3).
        masks: Dict from build_aoi_masks.
        alpha: Blending factor for overlay.

    Returns:
        Annotated BGR image.
    """
    overlay = image.copy()
    for aoi_name, mask in masks.items():
        color = AOI_COLORS.get(aoi_name, (128, 128, 128))
        colored = np.zeros_like(image)
        colored[mask == 1] = color
        cv2.addWeighted(colored, alpha, overlay, 1 - alpha, 0, overlay)

        # Draw contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 1)

    return overlay


def save_aoi_visualization(
    image_path: Path,
    masks: dict[str, np.ndarray],
    output_dir: Path,
    fixations: Optional[pd.DataFrame] = None,
) -> Path:
    """Save an AOI-annotated image with optional fixation overlay.

    Args:
        image_path: Original stimulus image path.
        masks: AOI masks.
        output_dir: Where to save the visualization.
        fixations: Optional fixations DataFrame for this image (x, y, duration).

    Returns:
        Path to saved visualization.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    vis = visualize_aoi_masks(image, masks)

    # Draw fixation circles
    if fixations is not None and len(fixations) > 0:
        for _, row in fixations.iterrows():
            cx, cy = int(row["x"]), int(row["y"])
            radius = max(5, int(row.get("duration", 200) / 30))  # size ∝ duration
            aoi = row.get("aoi_label", AOI_BACKGROUND)
            color = AOI_COLORS.get(aoi, (255, 255, 255))
            cv2.circle(vis, (cx, cy), radius, color, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{image_path.stem}_aoi.png"
    cv2.imwrite(str(out_path), vis)
    return out_path


# ── Main Labeling Pipeline ────────────────────────────────────────────────────

def label_fixations_with_aoi(
    fixations_df: pd.DataFrame,
    image_dir: Path,
    output_dir: Optional[Path] = None,
    visualize: bool = True,
    n_visualize: int = 5,
) -> pd.DataFrame:
    """Add AOI labels to a fixations DataFrame.

    Loads each stimulus image, runs MediaPipe Face Mesh, builds AOI masks,
    and classifies each fixation point.

    Args:
        fixations_df: DataFrame with columns (x, y, image_id, participant_id, ...).
        image_dir: Root directory containing stimulus images.
        output_dir: Optional directory to save AOI visualizations.
        visualize: Whether to generate AOI visualization images.
        n_visualize: Maximum number of images to visualize.

    Returns:
        fixations_df with an additional 'aoi_label' column.
    """
    df = fixations_df.copy()
    df["aoi_label"] = AOI_BACKGROUND

    image_extensions = [".png", ".jpg", ".jpeg"]
    detector = FaceMeshDetector()
    n_visualized = 0

    image_ids = df["image_id"].unique()
    logger.info("Labeling fixations for %d unique images...", len(image_ids))

    for image_id in image_ids:
        # Locate image file
        img_path: Optional[Path] = None
        for ext in image_extensions:
            candidate = image_dir / f"{image_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            logger.debug("Image not found for image_id=%s, skipping", image_id)
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            logger.warning("Could not read image: %s", img_path)
            continue

        h, w = image.shape[:2]
        landmarks = detector.detect(image)

        if landmarks is None:
            logger.debug("No face detected in %s", img_path)
            continue

        masks = build_aoi_masks(landmarks, (h, w))

        # Classify fixations for this image
        img_mask = df["image_id"] == image_id
        for idx in df[img_mask].index:
            fx = df.at[idx, "x"]
            fy = df.at[idx, "y"]
            df.at[idx, "aoi_label"] = classify_fixation_point(fx, fy, masks, (h, w))

        # Visualize
        if visualize and output_dir is not None and n_visualized < n_visualize:
            img_fixations = df[img_mask]
            save_aoi_visualization(img_path, masks, output_dir, img_fixations)
            n_visualized += 1

    detector.close()

    aoi_counts = df["aoi_label"].value_counts()
    logger.info("AOI distribution:\n%s", aoi_counts.to_string())
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Label fixations with AOI regions")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fixations", required=True, help="Path to fixations CSV")
    parser.add_argument("--image-dir", required=True, help="Root directory with stimulus images")
    parser.add_argument("--output", default="data/processed/fixations_aoi.csv")
    parser.add_argument("--vis-dir", default="results/figures/aoi_samples/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)

    fixations_df = pd.read_csv(args.fixations)
    vis_dir = Path(args.vis_dir) if cfg.aoi.visualize else None

    labeled = label_fixations_with_aoi(
        fixations_df,
        image_dir=Path(args.image_dir),
        output_dir=vis_dir,
        visualize=bool(cfg.aoi.visualize),
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(out_path, index=False)
    logger.info("AOI-labeled fixations saved: %s", out_path)


if __name__ == "__main__":
    main()
