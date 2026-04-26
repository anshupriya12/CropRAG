"""
Fetch 5000 Diverse Patches from Microsoft Planetary Computer
=============================================================
Builds a globally diverse, class-balanced dataset by fetching real
Sentinel-1 + Sentinel-2 patches and saving them in the same format
as the existing processed data (features.npy / labels.npy / metadata.json).

Strategy
--------
• 17 IGBP biome zones → ~295 patches each  (= 5015 target)
• Each zone has a curated list of seed locations that reliably contain
  that land-cover type (lat/lon hotspots from global land-cover maps)
• Random jitter (±0.5°) adds spatial diversity within each zone
• Retries with nearby jitter if a fetch fails (cloud cover / no data)

Output (replaces existing processed data)
------------------------------------------
    data/processed/features.npy    (N, 12)  float32
    data/processed/labels.npy      (N,)     int32
    data/processed/metadata.json   list of N dicts

Usage
-----
    python scripts/fetch_pc_data.py
    python scripts/fetch_pc_data.py --target 5000 --per-class 294 --workers 4
    python scripts/fetch_pc_data.py --resume            # skip already fetched
    python scripts/fetch_pc_data.py --dry-run           # test 1 patch per class
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from tqdm import tqdm

from src.pc_fetcher import PlanetaryComputerFetcher
from src.knowledge_base import IGBP_KNOWLEDGE


# ─── Seed locations per IGBP class ───────────────────────────────────────────
# (lon, lat)  — chosen to reliably contain the target land cover

IGBP_SEED_LOCATIONS: Dict[int, List[Tuple[float, float]]] = {
    1: [   # Evergreen Needleleaf Forests — boreal N America, Scandinavia, Siberia
        (-120.0, 55.0), (-115.0, 58.0), (-105.0, 53.0),
        (25.0, 62.0), (28.0, 65.0), (32.0, 60.0),
        (90.0, 58.0), (100.0, 62.0), (110.0, 55.0),
        (-80.0, 48.0), (-90.0, 50.0), (-70.0, 47.0),
    ],
    2: [   # Evergreen Broadleaf Forests — Amazon, Congo, SE Asia
        (-60.0, -3.0), (-65.0, -5.0), (-55.0, -8.0), (-70.0, -2.0),
        (25.0, 1.0), (18.0, 0.0), (23.0, -2.0),
        (103.0, 1.0), (115.0, 0.5), (110.0, 2.0), (120.0, 1.0),
    ],
    3: [   # Deciduous Needleleaf Forests — eastern Siberia, NE China
        (120.0, 52.0), (125.0, 55.0), (130.0, 50.0),
        (115.0, 57.0), (105.0, 60.0),
    ],
    4: [   # Deciduous Broadleaf Forests — eastern USA, Europe, eastern Asia
        (-80.0, 40.0), (-85.0, 43.0), (-75.0, 38.0),
        (10.0, 51.0), (15.0, 48.0), (5.0, 47.0),
        (130.0, 43.0), (135.0, 35.0),
    ],
    5: [   # Mixed Forests — transition zones
        (-90.0, 46.0), (-85.0, 45.0),
        (20.0, 56.0), (18.0, 58.0),
        (125.0, 45.0),
    ],
    6: [   # Closed Shrublands — Mediterranean, S Africa, SW Australia
        (-120.0, 37.0), (-118.0, 34.0),
        (20.0, -33.0), (18.0, -30.0),
        (116.0, -31.0), (120.0, -28.0),
    ],
    7: [   # Open Shrublands — arid zones, steppes
        (-110.0, 38.0), (-115.0, 42.0), (-108.0, 43.0),
        (45.0, 40.0), (55.0, 42.0),
        (25.0, -20.0), (22.0, -23.0),
    ],
    8: [   # Woody Savannas — sub-Saharan Africa, N Australia, S America
        (30.0, -8.0), (25.0, -10.0), (35.0, -5.0),
        (133.0, -15.0), (130.0, -12.0),
        (-55.0, -12.0), (-50.0, -15.0),
    ],
    9: [   # Savannas — W Africa, E Africa, India
        (0.0, 10.0), (5.0, 8.0), (-5.0, 12.0), (10.0, 13.0),
        (37.0, 5.0), (40.0, 8.0),
        (77.0, 17.0), (80.0, 20.0), (75.0, 22.0),
    ],
    10: [  # Grasslands — Great Plains, Pampas, C Asia
        (-100.0, 45.0), (-98.0, 42.0), (-102.0, 48.0),
        (-65.0, -33.0), (-60.0, -35.0),
        (65.0, 48.0), (70.0, 50.0),
    ],
    11: [  # Permanent Wetlands — Pantanal, W Siberia, Okavango
        (-57.0, -18.0), (-58.0, -20.0),
        (75.0, 62.0), (70.0, 60.0),
        (23.0, -19.0), (22.0, -20.0),
        (-90.0, 30.0),  # Mississippi delta
    ],
    12: [  # Croplands — Midwest USA, W Europe, India, China
        (-95.0, 42.0), (-92.0, 41.0), (-88.0, 40.0), (-98.0, 38.0),
        (3.0, 50.0), (5.0, 52.0), (2.0, 48.0), (8.0, 49.0),
        (77.0, 29.0), (80.0, 26.0), (75.0, 30.0),
        (112.0, 32.0), (118.0, 35.0), (106.0, 34.0),
    ],
    13: [  # Urban — major cities
        (-87.6, 41.8), (-73.9, 40.7), (-118.2, 34.0),  # Chicago, NYC, LA
        (2.3, 48.9), (13.4, 52.5), (-0.1, 51.5),         # Paris, Berlin, London
        (72.9, 19.1), (77.2, 28.6), (88.4, 22.6),        # Mumbai, Delhi, Kolkata
        (121.5, 31.2), (114.2, 22.3), (116.4, 39.9),     # Shanghai, HK, Beijing
        (37.6, 55.7), (30.3, 59.9),                       # Moscow, St Petersburg
    ],
    14: [  # Cropland/Natural Vegetation Mosaics — transition agricultural
        (-85.0, 42.0), (-80.0, 36.0),
        (10.0, 50.0), (15.0, 45.0),
        (85.0, 25.0), (90.0, 24.0),
        (105.0, 28.0), (108.0, 30.0),
    ],
    15: [  # Snow and Ice — Greenland, Antarctica, Himalayas
        (-42.0, 72.0), (-38.0, 68.0),
        (85.0, 28.0), (88.0, 27.5),   # Himalaya glaciers
        (-70.0, -75.0), (-60.0, -72.0),  # Antarctica
        (-150.0, 61.0),  # Alaska glaciers
    ],
    16: [  # Barren or Sparsely Vegetated — Sahara, Gobi, Arabian
        (10.0, 23.0), (20.0, 20.0), (25.0, 25.0), (15.0, 27.0),  # Sahara
        (105.0, 42.0), (100.0, 40.0),   # Gobi
        (45.0, 23.0), (50.0, 21.0),     # Arabian
        (-107.0, 36.0),                   # SW USA desert
    ],
    17: [  # Water Bodies — lakes, oceans, reservoirs
        (-82.0, 44.0),  # Lake Erie
        (32.5, -1.0),   # Lake Victoria
        (35.0, 68.0),   # White Sea
        (-120.0, 38.0), # California Delta
        (91.0, 22.0),   # Bay of Bengal coast
        (10.0, 54.0),   # Baltic Sea
        (-64.0, 18.0),  # Caribbean
        (40.0, 12.0),   # Red Sea
    ],
}


def _jitter_location(
    lon: float, lat: float, rng: np.random.Generator, scale: float = 0.5
) -> Tuple[float, float]:
    """Add random offset to a seed location for spatial diversity."""
    lon_j = float(np.clip(lon + rng.uniform(-scale, scale), -179.9, 179.9))
    lat_j = float(np.clip(lat + rng.uniform(-scale, scale),  -89.9,  89.9))
    return lon_j, lat_j


def _build_location_queue(
    per_class: int,
    rng: np.random.Generator,
    target_class: Optional[int] = None,
) -> List[Tuple[int, float, float]]:
    """
    Build a shuffled list of (class_id, lon, lat) tuples.
    Each class contributes `per_class` locations drawn by cycling through
    its seeds with random jitter.
    """
    queue: List[Tuple[int, float, float]] = []
    classes = [target_class] if target_class else list(IGBP_SEED_LOCATIONS.keys())

    for cls_id in classes:
        seeds = IGBP_SEED_LOCATIONS[cls_id]
        for i in range(per_class):
            seed = seeds[i % len(seeds)]
            lon, lat = _jitter_location(seed[0], seed[1], rng, scale=0.4)
            queue.append((cls_id, lon, lat))

    rng.shuffle(queue)  # type: ignore[arg-type]
    return queue


def parse_args():
    p = argparse.ArgumentParser(
        description="Fetch 5000 diverse SEN12MS-equivalent patches from Planetary Computer."
    )
    p.add_argument("--target",     type=int, default=5000,
                   help="Total patches to fetch (default: 5000).")
    p.add_argument("--per-class",  type=int, default=None,
                   help="Patches per IGBP class (default: target // 17).")
    p.add_argument("--out-dir",    type=str, default="./data/processed",
                   help="Output directory for .npy and .json files.")
    p.add_argument("--workers",    type=int, default=1,
                   help="Parallel workers (default 1; increase with caution).")
    p.add_argument("--max-retries",type=int, default=3,
                   help="Max retry attempts per location on failure.")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--resume",     action="store_true",
                   help="Load existing output and append more patches.")
    p.add_argument("--dry-run",    action="store_true",
                   help="Fetch 1 patch per class only (quick test).")
    p.add_argument("--class-id",   type=int, default=None,
                   help="Only fetch patches for one IGBP class (debug).")
    return p.parse_args()


def _fetch_with_retry(
    fetcher: PlanetaryComputerFetcher,
    cls_id: int,
    lon: float,
    lat: float,
    rng: np.random.Generator,
    max_retries: int = 3,
) -> Optional[dict]:
    """Try to fetch a patch; on failure jitter location and retry."""
    for attempt in range(max_retries):
        if attempt > 0:
            lon, lat = _jitter_location(lon, lat, rng, scale=0.3 * attempt)
            time.sleep(0.5 * attempt)   # brief back-off
        try:
            result = fetcher.fetch_patch(lon, lat)
            if result is not None:
                # Override heuristic class with our intended class
                # (keeps the dataset class-balanced as designed)
                result["class_id"] = cls_id
                result["metadata"]["majority_class"] = cls_id
                from src.knowledge_base import IGBP_KNOWLEDGE
                result["metadata"]["class_name"] = (
                    IGBP_KNOWLEDGE.get(cls_id, {}).get("title", f"Class {cls_id}")
                )
                return result
        except Exception as e:
            logger.debug(f"Attempt {attempt+1} failed at ({lon:.3f},{lat:.3f}): {e}")
    return None


def main():
    args = parse_args()

    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_path = out_dir / "features.npy"
    lbl_path  = out_dir / "labels.npy"
    meta_path = out_dir / "metadata.json"

    per_class = args.per_class or (1 if args.dry_run else args.target // 17)
    rng = np.random.default_rng(args.seed)

    logger.info("═" * 64)
    logger.info("  CropRAG — Planetary Computer Patch Fetcher")
    logger.info("═" * 64)
    logger.info(f"  Target total    : {args.target}")
    logger.info(f"  Per class       : {per_class}")
    logger.info(f"  Output dir      : {out_dir}")
    logger.info(f"  Dry run         : {args.dry_run}")
    logger.info(f"  Resume          : {args.resume}")
    logger.info("═" * 64)

    # ── Resume: load existing data ────────────────────────────────────────────
    features_list: List[np.ndarray] = []
    labels_list:   List[int]        = []
    metadata_list: List[dict]       = []

    if args.resume and feat_path.exists():
        features_list = list(np.load(str(feat_path)))
        labels_list   = list(np.load(str(lbl_path)).astype(int))
        with open(meta_path) as f:
            metadata_list = json.load(f)
        logger.info(f"Resumed with {len(features_list)} existing patches.")

    already = len(features_list)
    remaining = max(0, args.target - already)
    if remaining == 0:
        logger.success("Already have enough patches. Nothing to do.")
        return

    # ── Build location queue ──────────────────────────────────────────────────
    queue = _build_location_queue(per_class, rng, target_class=args.class_id)

    # ── Init fetcher ──────────────────────────────────────────────────────────
    fetcher = PlanetaryComputerFetcher()

    # ── Fetch loop ────────────────────────────────────────────────────────────
    fetched     = 0
    skipped     = 0
    class_counts: Dict[int, int] = {}

    pbar = tqdm(total=min(remaining, len(queue)), desc="Fetching patches")

    for cls_id, lon, lat in queue:
        if fetched >= remaining:
            break

        result = _fetch_with_retry(fetcher, cls_id, lon, lat, rng, args.max_retries)

        if result is None:
            skipped += 1
            pbar.set_postfix({"skip": skipped, "ok": fetched})
            continue

        features_list.append(result["features"])
        labels_list.append(result["class_id"])
        metadata_list.append(result["metadata"])

        class_counts[result["class_id"]] = class_counts.get(result["class_id"], 0) + 1
        fetched += 1
        pbar.update(1)
        pbar.set_postfix({"skip": skipped, "ok": fetched})

        # Save checkpoint every 100 patches
        if fetched % 100 == 0:
            _save(features_list, labels_list, metadata_list,
                  feat_path, lbl_path, meta_path)
            logger.info(f"  Checkpoint saved at {fetched + already} patches.")

    pbar.close()

    # ── Final save ────────────────────────────────────────────────────────────
    _save(features_list, labels_list, metadata_list, feat_path, lbl_path, meta_path)

    total = len(features_list)
    logger.success("═" * 64)
    logger.success(f"  Done!  {total} patches saved to {out_dir}")
    logger.success(f"  Fetched: {fetched}   Skipped: {skipped}")
    logger.success("  Class distribution:")
    for cid in sorted(class_counts):
        name = IGBP_KNOWLEDGE.get(cid, {}).get("title", f"Class {cid}")
        logger.success(f"    Class {cid:2d} ({name:<38}): {class_counts[cid]}")
    logger.success("═" * 64)
    logger.info("Next step: rebuild ChromaDB with the new data:")
    logger.info("  python scripts/build_from_features.py --force")


def _save(
    features_list: List[np.ndarray],
    labels_list:   List[int],
    metadata_list: List[dict],
    feat_path: Path,
    lbl_path:  Path,
    meta_path: Path,
) -> None:
    np.save(str(feat_path), np.array(features_list, dtype=np.float32))
    np.save(str(lbl_path),  np.array(labels_list,   dtype=np.int32))
    with open(meta_path, "w") as f:
        json.dump(metadata_list, f, indent=2)


if __name__ == "__main__":
    main()
