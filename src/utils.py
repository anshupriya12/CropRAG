"""Utility helpers shared across CropRAG modules."""

from __future__ import annotations
import os
import yaml
from pathlib import Path
from typing import Any, Dict

import numpy as np
from dotenv import load_dotenv

load_dotenv()


def load_config(path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def normalise_patch_image(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 255] uint8 for display purposes."""
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - lo) / (hi - lo) * 255).astype(np.uint8)


def make_rgb_composite(s2: np.ndarray, bands: tuple = (3, 2, 1)) -> np.ndarray:
    """
    Create an RGB composite from S2 bands for display.
    Default bands: (Red=B4, Green=B3, Blue=B2) → true colour.
    Returns (H, W, 3) uint8.
    """
    channels = [normalise_patch_image(s2[b]) for b in bands]
    return np.stack(channels, axis=-1)


def igbp_color_map() -> Dict[int, str]:
    """Return hex colours for each IGBP class (for map visualisation)."""
    return {
        1:  "#006400",  # Evergreen Needleleaf Forests
        2:  "#228B22",  # Evergreen Broadleaf Forests
        3:  "#32CD32",  # Deciduous Needleleaf Forests
        4:  "#90EE90",  # Deciduous Broadleaf Forests
        5:  "#6B8E23",  # Mixed Forests
        6:  "#8B4513",  # Closed Shrublands
        7:  "#D2B48C",  # Open Shrublands
        8:  "#DAA520",  # Woody Savannas
        9:  "#F0E68C",  # Savannas
        10: "#ADFF2F",  # Grasslands
        11: "#00CED1",  # Permanent Wetlands
        12: "#FF8C00",  # Croplands  ← key class
        13: "#808080",  # Urban
        14: "#FFA500",  # Cropland/Natural Veg Mosaic  ← key class
        15: "#FFFFFF",  # Snow and Ice
        16: "#C2B280",  # Barren
        17: "#0000FF",  # Water Bodies
    }
