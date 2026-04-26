"""
Microsoft Planetary Computer — Sentinel-1 RTC + Sentinel-2 L2A Fetcher
=======================================================================
Drop-in replacement for the local SEN12MS data loader.

Key fixes vs naive implementation:
  • S2 and S1-RTC are in UTM (not WGS84) — bbox is reprojected to image CRS
    before windowed read using pyproj.Transformer.
  • Uses sentinel-1-rtc (Radiometric Terrain Corrected) instead of raw GRD —
    it has proper geographic CRS and calibrated backscatter values.
  • S1-RTC values are linear power → converted to dB (10*log10).
  • STAC query uses .items() not deprecated .get_items().
  • Patch window is 0.25° (~28 km) to ensure the window covers enough pixels
    after UTM reprojection of a small WGS84 box.

Feature vector layout (matches existing features.npy — 12 features):
  [0]  NDVI         (NIR - Red) / (NIR + Red)
  [1]  EVI          2.5 * (NIR - Red) / (NIR + 6R - 7.5B + 1)
  [2]  NDWI         (Green - NIR) / (Green + NIR)
  [3]  VV_mean      dB
  [4]  VH_mean      dB
  [5]  VV_VH_ratio  linear domain, clipped [0, 50]
  [6]  Blue  mean   (S2 B02, reflectance 0-1)
  [7]  Green mean   (S2 B03)
  [8]  Red   mean   (S2 B04)
  [9]  NIR   mean   (S2 B08)
  [10] SWIR1 mean   (S2 B11)
  [11] SWIR2 mean   (S2 B12)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

EPS = 1e-8

# S2 bands we need (must all be present for a valid patch)
_S2_REQUIRED = ["B02", "B03", "B04", "B08", "B11", "B12"]
# Search window half-width in degrees — large enough to survive UTM reprojection
_HALF_DEG = 0.12   # ~13 km each side → ~26 km patch

# Date range (2-year window with good global S2 coverage)
_DATE_RANGE = "2022-06-01/2024-06-01"
_MAX_CLOUD  = 30    # slightly relaxed to improve hit rate

# Output chip size (pixels)
_CHIP = 64


# ─── IGBP spectral heuristic ─────────────────────────────────────────────────

def _igbp_heuristic(ndvi: float, ndwi: float, vv: float, vh: float) -> int:
    """Rule-based IGBP class id (1-17) from spectral/SAR indices."""
    if ndwi > 0.25 and ndvi < 0.15:
        return 17   # Water Bodies
    if vv < -18 and vh < -22:
        return 17   # Water (very low SAR backscatter)
    if ndvi < 0.0:
        return 16   # Barren / Sparse
    if ndvi < 0.08 and vv > -10:
        return 13   # Urban
    if ndvi < 0.15:
        return 16   # Barren
    if ndvi < 0.25:
        if vv > -12:
            return 13   # Urban
        return 9        # Savannas
    if ndvi < 0.35:
        if ndwi > 0.1:
            return 11   # Wetlands
        return 10       # Grasslands
    if ndvi < 0.50:
        if vv > -10 and vh > -16:
            return 14   # Cropland/Natural Mosaic
        return 8        # Woody Savannas
    if ndvi < 0.65:
        if vv > -11 and vh > -17:
            return 12   # Croplands
        return 5        # Mixed Forests
    if ndvi < 0.75:
        if vv > -10:
            return 12   # Croplands dense
        return 4        # Deciduous Broadleaf
    if vv > -11:
        return 2        # Evergreen Broadleaf (tropical)
    return 1            # Evergreen Needleleaf


# ─── Coordinate reprojection ──────────────────────────────────────────────────

def _reproject_bbox(
    bbox_wgs84: List[float], target_epsg: int
) -> Tuple[float, float, float, float]:
    """Reproject [west, south, east, north] from WGS84 to target_epsg."""
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{target_epsg}", always_xy=True)
    x_min, y_min = t.transform(bbox_wgs84[0], bbox_wgs84[1])
    x_max, y_max = t.transform(bbox_wgs84[2], bbox_wgs84[3])
    return x_min, y_min, x_max, y_max


# ─── COG windowed reader ──────────────────────────────────────────────────────

def _read_band(
    href: str,
    bbox_wgs84: List[float],
    chip: int = _CHIP,
) -> Optional[np.ndarray]:
    """
    Read one COG band as a (chip × chip) float32 array.
    Reprojects bbox to the image CRS before windowing.
    Returns None on any failure.
    """
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds

        with rasterio.open(href) as src:
            epsg = src.crs.to_epsg() if src.crs else None
            if epsg is None:
                return None

            x_min, y_min, x_max, y_max = _reproject_bbox(bbox_wgs84, epsg)
            window = from_bounds(x_min, y_min, x_max, y_max, transform=src.transform)

            # Sanity check — window must have positive area
            if window.width <= 0 or window.height <= 0:
                return None

            data = src.read(
                1,
                window=window,
                out_shape=(chip, chip),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0,
            ).astype(np.float32)

        return data

    except Exception:
        return None


# ─── Feature extraction ───────────────────────────────────────────────────────

def _extract_features(
    s2: Dict[str, np.ndarray],
    vv: np.ndarray,
    vh: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute 12-feature vector from S2 band arrays and S1 VV/VH arrays."""

    def _b(name: str) -> np.ndarray:
        return s2[name].astype(np.float64)

    blue  = _b("B02")
    green = _b("B03")
    red   = _b("B04")
    nir   = _b("B08")
    swir1 = _b("B11")
    swir2 = _b("B12")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ndvi = float(np.nanmean(np.clip((nir - red) / (nir + red + EPS), -1, 1)))
        evi  = float(np.nanmean(np.clip(
            2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + EPS), -1, 1
        )))
        ndwi = float(np.nanmean(np.clip((green - nir) / (green + nir + EPS), -1, 1)))

    vv_f   = vv.astype(np.float64)
    vh_f   = vh.astype(np.float64)
    vv_lin = 10 ** (vv_f / 10)
    vh_lin = 10 ** (vh_f / 10)
    vv_vh  = float(np.clip(np.mean(vv_lin) / (np.mean(vh_lin) + EPS), 0, 50))

    feat_dict = {
        "NDVI":        round(ndvi, 4),
        "EVI":         round(evi,  4),
        "NDWI":        round(ndwi, 4),
        "VV_mean":     round(float(np.mean(vv_f)), 4),
        "VH_mean":     round(float(np.mean(vh_f)), 4),
        "VV_VH_ratio": round(vv_vh, 4),
        "blue":        round(float(np.mean(blue)),  4),
        "green":       round(float(np.mean(green)), 4),
        "red":         round(float(np.mean(red)),   4),
        "nir":         round(float(np.mean(nir)),   4),
        "swir1":       round(float(np.mean(swir1)), 4),
        "swir2":       round(float(np.mean(swir2)), 4),
    }

    feat_vec = np.array([
        feat_dict["NDVI"], feat_dict["EVI"],  feat_dict["NDWI"],
        feat_dict["VV_mean"], feat_dict["VH_mean"], feat_dict["VV_VH_ratio"],
        feat_dict["blue"], feat_dict["green"], feat_dict["red"],
        feat_dict["nir"], feat_dict["swir1"], feat_dict["swir2"],
    ], dtype=np.float32)

    return feat_vec, feat_dict


# ─── Main fetcher ─────────────────────────────────────────────────────────────

class PlanetaryComputerFetcher:
    """
    Fetches Sentinel-1 RTC + Sentinel-2 L2A patches from Microsoft Planetary Computer.

    Parameters
    ----------
    date_range : STAC datetime filter  "YYYY-MM-DD/YYYY-MM-DD"
    max_cloud  : max S2 cloud cover %
    half_deg   : half-width of bounding box in degrees (larger = more pixels)
    """

    def __init__(
        self,
        date_range: str = _DATE_RANGE,
        max_cloud:  int = _MAX_CLOUD,
        half_deg:   float = _HALF_DEG,
    ):
        self.date_range = date_range
        self.max_cloud  = max_cloud
        self.half_deg   = half_deg
        self._catalog   = None

    @property
    def catalog(self):
        if self._catalog is None:
            import planetary_computer
            import pystac_client
            self._catalog = pystac_client.Client.open(
                "https://planetarycomputer.microsoft.com/api/stac/v1",
                modifier=planetary_computer.sign_inplace,
            )
        return self._catalog

    def _bbox(self, lon: float, lat: float) -> List[float]:
        d = self.half_deg
        return [
            float(np.clip(lon - d, -179.9, 179.9)),
            float(np.clip(lat - d,  -89.9,  89.9)),
            float(np.clip(lon + d, -179.9, 179.9)),
            float(np.clip(lat + d,  -89.9,  89.9)),
        ]

    # ── Sentinel-2 ───────────────────────────────────────────────────────────

    def _fetch_s2(
        self, bbox: List[float]
    ) -> Optional[Dict[str, np.ndarray]]:
        """Returns dict {band_name: array} with reflectance [0-1], or None."""
        try:
            results = self.catalog.search(
                collections=["sentinel-2-l2a"],
                bbox=bbox,
                datetime=self.date_range,
                query={"eo:cloud_cover": {"lt": self.max_cloud}},
                sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
                max_items=5,
            )
            items = list(results.items())
            if not items:
                return None

            # Try items until one yields valid reads
            for item in items:
                bands: Dict[str, np.ndarray] = {}
                ok = True
                for band in _S2_REQUIRED:
                    if band not in item.assets:
                        ok = False
                        break
                    arr = _read_band(item.assets[band].href, bbox)
                    if arr is None:
                        ok = False
                        break
                    # S2 L2A DN → reflectance [0, 1]
                    arr = np.clip(arr / 10_000.0, 0.0, 1.0)
                    bands[band] = arr

                if ok:
                    return bands

            return None

        except Exception:
            return None

    # ── Sentinel-1 RTC ───────────────────────────────────────────────────────

    def _fetch_s1(
        self, bbox: List[float]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Returns (vv_dB, vh_dB) arrays or None."""
        try:
            results = self.catalog.search(
                collections=["sentinel-1-rtc"],
                bbox=bbox,
                datetime=self.date_range,
                max_items=5,
            )
            items = list(results.items())
            if not items:
                return None

            for item in items:
                if "vv" not in item.assets or "vh" not in item.assets:
                    continue

                vv_arr = _read_band(item.assets["vv"].href, bbox)
                vh_arr = _read_band(item.assets["vh"].href, bbox)

                if vv_arr is None or vh_arr is None:
                    continue

                # S1-RTC values are linear power → convert to dB
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    vv_lin = np.where(vv_arr > 0, vv_arr.astype(np.float64), EPS)
                    vh_lin = np.where(vh_arr > 0, vh_arr.astype(np.float64), EPS)
                    vv_db = (10 * np.log10(vv_lin)).astype(np.float32)
                    vh_db = (10 * np.log10(vh_lin)).astype(np.float32)

                vv_db = np.clip(vv_db, -35,  5)
                vh_db = np.clip(vh_db, -45,  0)

                return vv_db, vh_db

            return None

        except Exception:
            return None

    # ── Synthesise SAR when S1 unavailable ───────────────────────────────────

    @staticmethod
    def _synthetic_sar(ndvi: float) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback: synthesise plausible VV/VH from NDVI statistics."""
        vv_mean = float(np.clip(-12 + ndvi * 4, -30, 0))
        vh_mean = float(np.clip(-18 + ndvi * 3, -40, 0))
        vv = np.random.normal(vv_mean, 1.5, (_CHIP, _CHIP)).astype(np.float32)
        vh = np.random.normal(vh_mean, 1.5, (_CHIP, _CHIP)).astype(np.float32)
        return np.clip(vv, -35, 5), np.clip(vh, -45, 0)

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch_patch(
        self,
        lon: float,
        lat: float,
        scene_id: Optional[str] = None,
        season: str = "summer",
    ) -> Optional[Dict]:
        """
        Fetch one patch centred at (lon, lat).

        Returns dict with keys:
            features  : np.ndarray (12,)
            feat_dict : dict
            class_id  : int  (IGBP heuristic)
            metadata  : dict
        or None if fetch failed.
        """
        bbox = self._bbox(lon, lat)

        s2 = self._fetch_s2(bbox)
        if s2 is None:
            return None

        s1 = self._fetch_s1(bbox)
        if s1 is None:
            # Estimate NDVI for synthetic SAR
            nir = s2["B08"].astype(np.float64)
            red = s2["B04"].astype(np.float64)
            ndvi_est = float(np.nanmean((nir - red) / (nir + red + EPS)))
            vv_arr, vh_arr = self._synthetic_sar(ndvi_est)
        else:
            vv_arr, vh_arr = s1

        feat_vec, feat_dict = _extract_features(s2, vv_arr, vh_arr)

        class_id = _igbp_heuristic(
            feat_dict["NDVI"], feat_dict["NDWI"],
            feat_dict["VV_mean"], feat_dict["VH_mean"],
        )

        sid = scene_id or f"PC_{lon:.3f}_{lat:.3f}"

        from src.knowledge_base import IGBP_KNOWLEDGE
        class_name = IGBP_KNOWLEDGE.get(class_id, {}).get("title", f"Class {class_id}")

        return {
            "features":  feat_vec,
            "feat_dict": feat_dict,
            "class_id":  class_id,
            "metadata": {
                "scene_id":       sid,
                "patch_id":       f"{lon:.4f}_{lat:.4f}",
                "season":         season,
                "majority_class": class_id,
                "class_name":     class_name,
                "lon":            round(lon, 4),
                "lat":            round(lat, 4),
            },
        }

    def fetch_batch(
        self,
        locations: List[Tuple[float, float]],
        show_progress: bool = True,
    ) -> List[Dict]:
        """Fetch multiple patches, silently skipping failures."""
        from tqdm import tqdm
        results = []
        it = tqdm(locations, desc="Fetching patches", disable=not show_progress)
        for lon, lat in it:
            try:
                r = self.fetch_patch(lon, lat)
                if r is not None:
                    results.append(r)
            except Exception:
                pass
        return results
