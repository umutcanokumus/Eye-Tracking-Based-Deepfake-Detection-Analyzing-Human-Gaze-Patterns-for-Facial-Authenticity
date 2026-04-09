"""
Shared utilities: seed setting, config loading, logging setup.

Every script calls set_global_seed(cfg.project.seed) at startup so all
NumPy / PyTorch / Python random operations are reproducible.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


# ── Logging ──────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ── Config ───────────────────────────────────────────────────────────────────

class DotDict(dict):
    """Dict subclass enabling attribute-style access: cfg.paths.raw"""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")
        return DotDict(value) if isinstance(value, dict) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_config(config_path: str | Path) -> DotDict:
    """Load a YAML config file and return as a nested DotDict.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Nested DotDict with all config values.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return DotDict(raw)


def save_config(cfg: DotDict, output_path: str | Path) -> None:
    """Persist config to YAML (useful for logging run configs)."""
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(dict(cfg), f, default_flow_style=False)


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_global_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch.

    Call this at the top of every script / training run.

    Args:
        seed: Integer seed value. Should be logged with every experiment.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic CuDNN ops (slight speed cost, full reproducibility)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ["PYTHONHASHSEED"] = str(seed)


# ── Device ───────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return CUDA if available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Paths ────────────────────────────────────────────────────────────────────

def ensure_dirs(cfg: DotDict) -> None:
    """Create all output directories defined in cfg.paths if they don't exist."""
    for key, path_str in cfg.paths.items():
        Path(path_str).mkdir(parents=True, exist_ok=True)


def project_root() -> Path:
    """Return absolute path to project root (directory containing src/)."""
    return Path(__file__).parent.parent


# ── Pixel ↔ Visual-Angle Conversions ─────────────────────────────────────────

def pixels_to_degrees(
    pixels: float,
    screen_width_px: int,
    screen_width_cm: float,
    viewing_distance_cm: float,
) -> float:
    """Convert pixel distance to degrees of visual angle.

    Uses: θ = 2 × arctan(size / (2 × distance))

    Args:
        pixels: Distance in pixels.
        screen_width_px: Screen resolution width in pixels.
        screen_width_cm: Physical screen width in centimetres.
        viewing_distance_cm: Participant-to-screen distance in centimetres.

    Returns:
        Visual angle in degrees.
    """
    cm_per_pixel = screen_width_cm / screen_width_px
    size_cm = pixels * cm_per_pixel
    import math
    return math.degrees(2 * math.atan(size_cm / (2 * viewing_distance_cm)))


def degrees_to_pixels(
    degrees: float,
    screen_width_px: int,
    screen_width_cm: float,
    viewing_distance_cm: float,
) -> float:
    """Inverse of pixels_to_degrees."""
    import math
    size_cm = 2 * viewing_distance_cm * math.tan(math.radians(degrees / 2))
    cm_per_pixel = screen_width_cm / screen_width_px
    return size_cm / cm_per_pixel
