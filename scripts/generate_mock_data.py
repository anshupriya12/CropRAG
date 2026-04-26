"""
Mock SEN12MS Data Generator
============================
Generates realistic synthetic GeoTIFF patches that exactly mimic the
SEN12MS directory layout — so the full CropRAG pipeline can be tested
without downloading any real data.

Each patch is statistically calibrated per IGBP class:
  • S1 VV/VH backscatter drawn from class-specific Gaussian distributions
  • S2 reflectance shaped by realistic NDVI/band relationships
  • Land cover tile filled with the dominant class (+ 10% noise)

Usage:
    python scripts/generate_mock_data.py
    python scripts/generate_mock_data.py --n-patches 200 --n-rois 3 --out-dir ./data/raw/SEN12MS

Output layout (identical to real SEN12MS):
    data/raw/SEN12MS/
      ROIs0001_spring/
        s1_spring/   ROIs0001_spring_s1_p001.tif  ...
        s2_spring/   ROIs0001_spring_s2_p001.tif  ...
        lc_spring/   ROIs0001_spring_lc_p001.tif  ...
      ROIs0002_spring/  ...
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS
from loguru import logger
from tqdm import tqdm


# ─── Per-class SAR + S2 statistics ───────────────────────────────────────────
# (VV_mean, VV_std, VH_mean, VH_std)  all in dB
# S2 NDVI target used to shape NIR/Red bands
CLASS_STATS = {
    1:  dict(vv=(-12, 2), vh=(-18, 2), ndvi=0.75, label="Evergreen Needleleaf"),
    2:  dict(vv=(-10, 2), vh=(-15, 2), ndvi=0.85, label="Evergreen Broadleaf"),
    3:  dict(vv=(-13, 2), vh=(-19, 2), ndvi=0.55, label="Deciduous Needleleaf"),
    4:  dict(vv=(-12, 2), vh=(-18, 2), ndvi=0.65, label="Deciduous Broadleaf"),
    5:  dict(vv=(-12, 2), vh=(-18, 2), ndvi=0.60, label="Mixed Forests"),
    6:  dict(vv=(-14, 3), vh=(-20, 3), ndvi=0.40, label="Closed Shrublands"),
    7:  dict(vv=(-16, 3), vh=(-23, 3), ndvi=0.25, label="Open Shrublands"),
    8:  dict(vv=(-13, 3), vh=(-19, 3), ndvi=0.45, label="Woody Savannas"),
    9:  dict(vv=(-14, 3), vh=(-21, 3), ndvi=0.35, label="Savannas"),
    10: dict(vv=(-15, 3), vh=(-22, 3), ndvi=0.40, label="Grasslands"),
    11: dict(vv=(-10, 3), vh=(-16, 3), ndvi=0.50, label="Wetlands"),
    12: dict(vv=(-9,  2), vh=(-14, 2), ndvi=0.72, label="Croplands"),        # ★
    13: dict(vv=(-8,  3), vh=(-16, 3), ndvi=0.10, label="Urban"),
    14: dict(vv=(-11, 2), vh=(-17, 2), ndvi=0.55, label="Cropland Mosaic"), # ★
    15: dict(vv=(-18, 2), vh=(-25, 2), ndvi=-0.05,label="Snow/Ice"),
    16: dict(vv=(-17, 3), vh=(-24, 3), ndvi=0.05, label="Barren"),
    17: dict(vv=(-22, 2), vh=(-28, 2), ndvi=-0.10,label="Water"),
}

PATCH_SIZE = 256
CRS_WGS84 = CRS.from_epsg(4326)


def _fake_transform(patch_id: int) -> rasterio.Affine:
    """Return a fake geographic transform so rasterio is happy."""
    lon = (patch_id % 100) * 0.03          # spread patches across ~3 degrees
    lat = (patch_id // 100) * 0.03
    return from_bounds(lon, lat, lon + 0.025, lat + 0.025,
                       PATCH_SIZE, PATCH_SIZE)


def _make_s1(stats: dict, rng: np.random.Generator) -> np.ndarray:
    """Generate (2, 256, 256) float32 S1 array  [VV, VH] in dB."""
    vv = rng.normal(stats["vv"][0], stats["vv"][1], (PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    vh = rng.normal(stats["vh"][0], stats["vh"][1], (PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    # Add spatial texture (smooth noise)
    from scipy.ndimage import gaussian_filter
    vv = gaussian_filter(vv, sigma=8)
    vh = gaussian_filter(vh, sigma=8)
    return np.stack([vv, vh])


def _make_s2(stats: dict, rng: np.random.Generator) -> np.ndarray:
    """
    Generate (13, 256, 256) float32 S2 array in DN [0-10000].
    Shapes NIR and Red to produce realistic NDVI.
    """
    target_ndvi = float(np.clip(stats["ndvi"] + rng.normal(0, 0.05), -0.99, 0.99))
    # NDVI = (NIR - RED) / (NIR + RED)
    # solve for NIR given RED=0.08 (typical mid-canopy reflectance)
    red = 0.08
    nir = red * (1 + target_ndvi) / (1 - target_ndvi + 1e-8)
    nir = float(np.clip(nir, 0.0, 1.0))

    base = rng.uniform(0.03, 0.12, (13, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    # Band 3=Red (idx 3), Band 7=NIR (idx 7)
    base[3] = np.clip(rng.normal(red, 0.01, (PATCH_SIZE, PATCH_SIZE)), 0, 1).astype(np.float32)
    base[7] = np.clip(rng.normal(nir, 0.02, (PATCH_SIZE, PATCH_SIZE)), 0, 1).astype(np.float32)
    # SWIR bands (11, 12) inversely related to vegetation
    swir_scale = 1.0 - 0.6 * max(0, target_ndvi)
    base[11] = (rng.uniform(0.05, 0.20, (PATCH_SIZE, PATCH_SIZE)) * swir_scale).astype(np.float32)
    base[12] = (rng.uniform(0.03, 0.15, (PATCH_SIZE, PATCH_SIZE)) * swir_scale).astype(np.float32)

    return (base * 10_000).astype(np.float32)   # convert to DN


def _make_lc(class_id: int, rng: np.random.Generator) -> np.ndarray:
    """Generate (256, 256) int16 land-cover tile. 90% dominant class, 10% noise."""
    lc = np.full((PATCH_SIZE, PATCH_SIZE), class_id, dtype=np.int16)
    # Add 10% boundary noise
    noise_mask = rng.random((PATCH_SIZE, PATCH_SIZE)) < 0.10
    noise_classes = rng.integers(1, 18, (PATCH_SIZE, PATCH_SIZE)).astype(np.int16)
    lc[noise_mask] = noise_classes[noise_mask]
    return lc


def _write_tif(path: Path, data: np.ndarray, transform: rasterio.Affine, dtype: str):
    """Write a GeoTIFF to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bands = data.shape[0] if data.ndim == 3 else 1
    arr   = data[np.newaxis] if data.ndim == 2 else data

    with rasterio.open(
        path, "w",
        driver="GTiff",
        height=PATCH_SIZE, width=PATCH_SIZE,
        count=bands, dtype=dtype,
        crs=CRS_WGS84, transform=transform,
        compress="lzw",          # keeps file size small
    ) as dst:
        dst.write(arr)


def generate_mock_dataset(
    out_dir: str | Path,
    n_patches_per_roi: int = 100,
    n_rois: int = 2,
    seed: int = 42,
):
    """
    Generate synthetic SEN12MS-layout data.

    Parameters
    ----------
    out_dir            : root output directory (SEN12MS_ROOT)
    n_patches_per_roi  : patches per ROI (total = n_rois × this)
    n_rois             : number of simulated ROI directories
    seed               : random seed for reproducibility
    """
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)

    # Weighted class sampling — oversample crop classes (12, 14) for relevance
    class_ids  = list(CLASS_STATS.keys())
    weights    = [3 if c in (12, 14) else 1 for c in class_ids]
    w_arr      = np.array(weights, dtype=float)
    w_arr     /= w_arr.sum()

    total = n_rois * n_patches_per_roi
    logger.info(f"Generating {total} mock patches across {n_rois} ROIs → {out_dir}")

    with tqdm(total=total, desc="Generating patches") as pbar:
        for roi_idx in range(1, n_rois + 1):
            roi_name = f"ROIs{roi_idx:04d}_spring"
            roi_dir  = out_dir / roi_name

            s1_dir = roi_dir / "s1_spring"
            s2_dir = roi_dir / "s2_spring"
            lc_dir = roi_dir / "lc_spring"
            for d in (s1_dir, s2_dir, lc_dir):
                d.mkdir(parents=True, exist_ok=True)

            for p in range(1, n_patches_per_roi + 1):
                class_id = int(rng.choice(class_ids, p=w_arr))
                stats    = CLASS_STATS[class_id]
                transform = _fake_transform(p)

                # Try scipy for gaussian_filter, fall back to plain noise if unavailable
                try:
                    s1 = _make_s1(stats, rng)
                except ImportError:
                    vv = rng.normal(stats["vv"][0], stats["vv"][1], (PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
                    vh = rng.normal(stats["vh"][0], stats["vh"][1], (PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
                    s1 = np.stack([vv, vh])

                s2 = _make_s2(stats, rng)
                lc = _make_lc(class_id, rng)

                base = f"{roi_name}"
                _write_tif(s1_dir / f"{base}_s1_p{p:03d}.tif", s1, transform, "float32")
                _write_tif(s2_dir / f"{base}_s2_p{p:03d}.tif", s2, transform, "float32")
                _write_tif(lc_dir / f"{base}_lc_p{p:03d}.tif", lc, transform, "int16")

                pbar.update(1)

    logger.success(f"Done! {total} mock patches written to {out_dir}")
    logger.info(f"Set SEN12MS_ROOT={out_dir} in your .env and run the pipeline.")

    # Print class distribution summary
    print("\nClass distribution (approximate):")
    for c in class_ids:
        w = weights[class_ids.index(c)]
        approx = int(round(w / sum(weights) * total))
        flag = " ★ crop" if c in (12, 14) else ""
        print(f"  Class {c:2d} ({CLASS_STATS[c]['label']:<28}): ~{approx:4d} patches{flag}")


def parse_args():
    p = argparse.ArgumentParser(description="Generate mock SEN12MS data for pipeline testing.")
    p.add_argument("--n-patches", type=int, default=100,
                   help="Patches per ROI (default: 100).")
    p.add_argument("--n-rois",    type=int, default=2,
                   help="Number of mock ROI directories (default: 2).")
    p.add_argument("--out-dir",   type=str, default="./data/raw/SEN12MS",
                   help="Output directory (default: ./data/raw/SEN12MS).")
    p.add_argument("--seed",      type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_mock_dataset(
        out_dir=args.out_dir,
        n_patches_per_roi=args.n_patches,
        n_rois=args.n_rois,
        seed=args.seed,
    )
