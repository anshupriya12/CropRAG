"""
Crop & Land-Cover Knowledge Base
=================================
Curated textual knowledge documents that get embedded into ChromaDB
alongside the patch feature vectors.  These ground the LLM's answers.

Three tiers of knowledge:
  1. IGBP class descriptions  — one doc per class
  2. SAR backscatter rules    — radar signatures per crop/cover type
  3. Vegetation index thresholds — NDVI/EVI/NDWI interpretation guide
"""

from __future__ import annotations
from typing import List, Dict


# ─── IGBP class descriptions ─────────────────────────────────────────────────

IGBP_KNOWLEDGE: Dict[int, Dict[str, str]] = {
    1: {
        "title": "Evergreen Needleleaf Forests",
        "description": (
            "Dense canopy of needle-leaved trees that retain foliage year-round. "
            "High NDVI (0.6–0.9), low seasonal variation. Low SAR backscatter due to "
            "vertical trunk alignment. Found in boreal and montane regions."
        ),
    },
    2: {
        "title": "Evergreen Broadleaf Forests",
        "description": (
            "Tropical and subtropical forests with broad, evergreen leaves. Highest NDVI "
            "values globally (0.7–0.9). High moisture content → elevated SAR VV and VH "
            "backscatter. Dominant in Amazon, Congo basin, SE Asia."
        ),
    },
    3: {
        "title": "Deciduous Needleleaf Forests",
        "description": (
            "Needle-leaved forests that lose foliage in autumn/winter. Strong seasonal "
            "NDVI cycle (winter 0.1–0.3, summer 0.5–0.8). SAR backscatter rises when "
            "snow-free ground is exposed in winter."
        ),
    },
    4: {
        "title": "Deciduous Broadleaf Forests",
        "description": (
            "Temperate forests that shed leaves seasonally. NDVI drops to 0.1–0.2 in "
            "dormancy and peaks at 0.7+ in summer. Moderate VV backscatter. Common in "
            "eastern USA, Europe, eastern Asia."
        ),
    },
    5: {
        "title": "Mixed Forests",
        "description": (
            "Combination of needleleaf and broadleaf trees, neither exceeding 60 % cover. "
            "Intermediate NDVI (0.4–0.7). Heterogeneous SAR texture due to canopy mixing."
        ),
    },
    6: {
        "title": "Closed Shrublands",
        "description": (
            "Shrubs covering > 60 % of ground. Medium NDVI (0.2–0.5). VH backscatter "
            "moderately high due to branching structure. Typical in Mediterranean climate."
        ),
    },
    7: {
        "title": "Open Shrublands",
        "description": (
            "Sparse shrubs with bare soil between. Low–medium NDVI (0.1–0.4). Low overall "
            "SAR backscatter, soil moisture dominates signal. Common in semi-arid regions."
        ),
    },
    8: {
        "title": "Woody Savannas",
        "description": (
            "Herbaceous layer with 30–60 % tree/shrub cover. Moderate NDVI (0.3–0.6). "
            "SAR shows mixed volume/surface scattering. Extensive in sub-Saharan Africa."
        ),
    },
    9: {
        "title": "Savannas",
        "description": (
            "Grassy biome with < 30 % woody cover. Seasonal NDVI peaks during wet season "
            "(0.4–0.6) and drops in dry season (0.1–0.2). SAR VV correlates with soil "
            "moisture and grass biomass."
        ),
    },
    10: {
        "title": "Grasslands",
        "description": (
            "Continuous grass cover, essentially no trees. NDVI moderate (0.2–0.6) with "
            "strong seasonal cycle. SAR VV/VH ratio lower than crops because no row "
            "structure. Common on prairies and steppes."
        ),
    },
    11: {
        "title": "Permanent Wetlands",
        "description": (
            "Marshes, swamps, fens with water near surface. High NDWI (0.3–0.7). "
            "Double-bounce SAR backscatter from stems + water surface can be very high. "
            "Temporal SAR coherence low due to water motion."
        ),
    },
    12: {
        "title": "Croplands",
        "description": (
            "Cultivated agricultural fields. NDVI highly seasonal: near 0 at planting, "
            "0.6–0.9 at peak canopy, dropping at harvest. Spring Kharif crops (rice, "
            "maize, soybean) show rapid NDVI rise. SAR VV backscatter −10 to −5 dB at "
            "peak canopy; VH −18 to −12 dB. Row-crop structure creates periodic SAR "
            "signature. VV/VH ratio typically 2–4 for cereal crops."
        ),
    },
    13: {
        "title": "Urban and Built-up Lands",
        "description": (
            "Impervious surfaces, buildings, roads. Very low NDVI (< 0.2). High SAR "
            "double-bounce backscatter from building corners; high VV, moderate VH. "
            "SAR texture variance highest of all classes."
        ),
    },
    14: {
        "title": "Cropland/Natural Vegetation Mosaics",
        "description": (
            "Mixed patches of crops and natural vegetation. Intermediate, spatially "
            "variable NDVI. SAR backscatter intermediate between pure cropland and "
            "natural land cover. Common in smallholder farming landscapes of Africa and "
            "South/Southeast Asia."
        ),
    },
    15: {
        "title": "Permanent Snow and Ice",
        "description": (
            "Glaciers, ice sheets, permanent snowfields. Very low NDVI (< 0.0) due to "
            "high visible reflectance. SAR backscatter low (smooth surface) or high "
            "(volume scattering in dry snow). High SWIR absorption."
        ),
    },
    16: {
        "title": "Barren",
        "description": (
            "Desert, dry salt flats, exposed rock. Near-zero NDVI. Very low SAR VH. "
            "High visible reflectance, low NIR. Soil moisture only driver of SAR "
            "temporal variation."
        ),
    },
    17: {
        "title": "Water Bodies",
        "description": (
            "Open water — lakes, rivers, sea. High NDWI (> 0.3). Very low SAR "
            "backscatter (specular reflection), VV typically < −20 dB. "
            "Dark in all SAR polarisations under calm conditions."
        ),
    },
}

# ─── SAR backscatter reference ───────────────────────────────────────────────

SAR_KNOWLEDGE: List[Dict[str, str]] = [
    {
        "title": "SAR VV Backscatter — Crop Growth Stages",
        "content": (
            "At bare-soil stage VV is ~−15 to −10 dB driven by soil roughness and "
            "moisture. Emergence stage raises VV slightly (~−12 dB) as seedlings add "
            "volume scattering. Full canopy (maize/soybean) brings VV to −8 to −5 dB "
            "with peak biomass. Post-harvest VV drops back toward −15 dB. "
            "Rice shows distinctly high VV (−7 dB) due to water-beneath-canopy "
            "double-bounce effect."
        ),
    },
    {
        "title": "SAR VH Backscatter — Vegetation Volume",
        "content": (
            "VH is more sensitive to vegetation volume scattering than VV. "
            "Wheat at anthesis shows VH ~−14 dB; maize at tasseling shows VH ~−12 dB. "
            "Forest VH typically −10 to −6 dB. Urban VH moderate due to diffuse "
            "scattering from irregular facades. Water VH < −25 dB."
        ),
    },
    {
        "title": "SAR VV/VH Ratio — Land Cover Discrimination",
        "content": (
            "Forests: VV/VH ratio 1.5–3 dB (volume scattering equalises polarisations). "
            "Crops: VV/VH ratio 3–8 dB (surface + direct scattering dominate). "
            "Urban: VV/VH > 6 dB (double-bounce lifts VV). "
            "Water: VV/VH highly variable, often 0–3 dB under calm conditions. "
            "Bare soil: VV/VH 3–6 dB depending on moisture."
        ),
    },
    {
        "title": "Sentinel-1 Phenology Tracking",
        "content": (
            "Temporal SAR coherence drops during rapid vegetative growth due to "
            "leaf/stem motion. Rice paddy flooding is identifiable by abrupt VV "
            "decrease (−20 dB) followed by gradual rise with plant growth. "
            "Winter wheat shows coherence high over bare winter field and drops "
            "sharply at stem elongation in spring."
        ),
    },
]

# ─── Vegetation index thresholds ─────────────────────────────────────────────

VEGETATION_INDEX_KNOWLEDGE: List[Dict[str, str]] = [
    {
        "title": "NDVI Interpretation Guide",
        "content": (
            "NDVI = (NIR − Red) / (NIR + Red). Range −1 to +1. "
            "< 0.1: bare soil, water, snow, urban. "
            "0.1–0.2: sparse shrub, dry grassland, Barren. "
            "0.2–0.4: open savanna, sparse cropland early season. "
            "0.4–0.6: moderate vegetation — grasslands, shrubs, crops mid-season. "
            "0.6–0.8: dense healthy vegetation — crops peak, temperate forests. "
            "> 0.8: tropical forests, irrigated crops at peak biomass. "
            "Spring-season Kharif croplands typically reach 0.6–0.85 at peak."
        ),
    },
    {
        "title": "EVI Interpretation Guide",
        "content": (
            "EVI reduces atmospheric and soil background noise compared with NDVI. "
            "Range −1 to +1 (typical 0–0.9 for vegetated surfaces). "
            "EVI > NDVI in dense canopy (> 0.7) where NDVI saturates. "
            "Maize fields at peak show EVI 0.6–0.8 vs NDVI 0.7–0.85. "
            "Useful for distinguishing high-biomass croplands from forests."
        ),
    },
    {
        "title": "NDWI Interpretation Guide",
        "content": (
            "NDWI = (Green − NIR) / (Green + NIR). Highlights water content. "
            "Positive values (> 0.3) strongly indicate open water or flooded fields. "
            "0.0–0.3: moist soils, paddy rice in early flooding stage. "
            "Negative values (−0.3 to 0): dry vegetation, bare soil. "
            "Combined with NDVI: high NDVI + slightly positive NDWI → irrigated crops."
        ),
    },
    {
        "title": "SAVI Interpretation Guide",
        "content": (
            "SAVI = (NIR − Red) / (NIR + Red + L) × (1 + L), L = 0.5. "
            "Designed for sparse vegetation where bright soil background inflates NDVI. "
            "Values 0.1–0.4 indicate sparse crop early season on bright soils. "
            "Useful in arid/semi-arid regions (Sahel, dryland farming)."
        ),
    },
]


# ─── Per-class numeric Sentinel-1/2 feature profiles ─────────────────────────
# Physically grounded ranges derived from SEN12MS statistics and published
# Sentinel literature.  These ground the LLM with precise numeric thresholds
# so it can match query values (e.g. NDVI=0.72, VH=−14 dB) to IGBP classes.

IGBP_NUMERIC_PROFILES: List[Dict[str, str]] = [
    {
        "class_id": "1",
        "title": "Evergreen Needleleaf Forests (Class 1) — Sentinel Feature Profile",
        "content": (
            "IGBP 1 Evergreen Needleleaf Forests. "
            "NDVI: 0.65–0.90 (high year-round, low seasonal variation). "
            "EVI: 0.45–0.70. NDWI: −0.55 to −0.25. "
            "S2 NIR: 0.45–0.65; Red: 0.03–0.06; SWIR1: 0.08–0.18. "
            "S1 VV: −14 to −10 dB; VH: −20 to −16 dB; VV/VH: 1.5–3 dB. "
            "Low VV/VH ratio distinguishes from crops. Boreal and montane zones."
        ),
    },
    {
        "class_id": "2",
        "title": "Evergreen Broadleaf Forests (Class 2) — Sentinel Feature Profile",
        "content": (
            "IGBP 2 Evergreen Broadleaf Forests (tropical rainforest). "
            "Highest NDVI globally: 0.75–0.92. EVI: 0.55–0.80. NDWI: −0.40 to −0.10. "
            "S2 NIR: 0.55–0.75; Red: 0.02–0.05; SWIR1: 0.05–0.14. "
            "S1 VV: −12 to −8 dB; VH: −17 to −12 dB; VV/VH: 1.5–3 dB. "
            "Very high moisture → elevated VH. Amazon, Congo, SE Asia."
        ),
    },
    {
        "class_id": "3",
        "title": "Deciduous Needleleaf Forests (Class 3) — Sentinel Feature Profile",
        "content": (
            "IGBP 3 Deciduous Needleleaf Forests. "
            "Strong seasonal NDVI: 0.10–0.30 (winter) to 0.50–0.80 (summer). "
            "EVI: 0.35–0.60 summer peak. NDWI: −0.50 to −0.20. "
            "S2 NIR: 0.40–0.60; SWIR1: 0.10–0.22. "
            "S1 VV: −14 to −10 dB summer, rises in winter (bare ground); "
            "VH: −20 to −16 dB. VV/VH: 2–4 dB."
        ),
    },
    {
        "class_id": "4",
        "title": "Deciduous Broadleaf Forests (Class 4) — Sentinel Feature Profile",
        "content": (
            "IGBP 4 Deciduous Broadleaf Forests (temperate). "
            "NDVI: 0.10–0.20 dormancy → 0.65–0.85 summer peak. "
            "EVI: 0.45–0.65 peak. NDWI: −0.45 to −0.15. "
            "S2 NIR: 0.48–0.68; Red: 0.03–0.07; SWIR1: 0.08–0.20. "
            "S1 VV: −13 to −9 dB; VH: −19 to −15 dB; VV/VH: 2–4 dB. "
            "Eastern USA, Europe, East Asia."
        ),
    },
    {
        "class_id": "5",
        "title": "Mixed Forests (Class 5) — Sentinel Feature Profile",
        "content": (
            "IGBP 5 Mixed Forests (neither needleleaf nor broadleaf > 60 %). "
            "NDVI: 0.50–0.75. EVI: 0.40–0.60. NDWI: −0.50 to −0.20. "
            "S2 NIR: 0.42–0.62; SWIR1: 0.10–0.22. "
            "S1 VV: −14 to −10 dB; VH: −20 to −16 dB; VV/VH: 2–4 dB. "
            "Intermediate between needleleaf and broadleaf signatures."
        ),
    },
    {
        "class_id": "6",
        "title": "Closed Shrublands (Class 6) — Sentinel Feature Profile",
        "content": (
            "IGBP 6 Closed Shrublands (shrub cover > 60 %). "
            "NDVI: 0.25–0.50. EVI: 0.18–0.38. NDWI: −0.55 to −0.30. "
            "S2 NIR: 0.25–0.45; SWIR1: 0.15–0.30. "
            "S1 VV: −15 to −11 dB; VH: −22 to −17 dB; VV/VH: 3–6 dB. "
            "Mediterranean climate. Moderate VH from branching structure."
        ),
    },
    {
        "class_id": "7",
        "title": "Open Shrublands (Class 7) — Sentinel Feature Profile",
        "content": (
            "IGBP 7 Open Shrublands (sparse shrub, bare soil visible). "
            "NDVI: 0.08–0.35. EVI: 0.06–0.25. NDWI: −0.60 to −0.35. "
            "S2 NIR: 0.15–0.35; SWIR1: 0.18–0.38. "
            "S1 VV: −18 to −13 dB; VH: −25 to −20 dB; VV/VH: 3–7 dB. "
            "Semi-arid regions. Soil moisture dominates SAR signal."
        ),
    },
    {
        "class_id": "8",
        "title": "Woody Savannas (Class 8) — Sentinel Feature Profile",
        "content": (
            "IGBP 8 Woody Savannas (30–60 % tree/shrub cover). "
            "NDVI: 0.30–0.60. EVI: 0.22–0.45. NDWI: −0.50 to −0.20. "
            "S2 NIR: 0.30–0.50; SWIR1: 0.14–0.28. "
            "S1 VV: −14 to −10 dB; VH: −20 to −16 dB; VV/VH: 2.5–5 dB. "
            "Mixed volume + surface scattering. Sub-Saharan Africa dominant."
        ),
    },
    {
        "class_id": "9",
        "title": "Savannas (Class 9) — Sentinel Feature Profile",
        "content": (
            "IGBP 9 Savannas (< 30 % woody cover). "
            "NDVI: 0.15–0.55 seasonal (peaks wet season, drops dry season). "
            "EVI: 0.10–0.40. NDWI: −0.55 to −0.25. "
            "S2 NIR: 0.20–0.42; SWIR1: 0.16–0.32. "
            "S1 VV: −16 to −12 dB; VH: −23 to −18 dB; VV/VH: 3–7 dB. "
            "SAR VV correlates with soil moisture and grass biomass."
        ),
    },
    {
        "class_id": "10",
        "title": "Grasslands (Class 10) — Sentinel Feature Profile",
        "content": (
            "IGBP 10 Grasslands (continuous grass, no trees). "
            "NDVI: 0.20–0.60 seasonal. EVI: 0.15–0.45. NDWI: −0.45 to −0.15. "
            "S2 NIR: 0.25–0.50; SWIR1: 0.14–0.28. "
            "S1 VV: −17 to −12 dB; VH: −24 to −18 dB; VV/VH: 3–6 dB. "
            "Lower VV/VH than row crops (no row structure). Prairies, steppes."
        ),
    },
    {
        "class_id": "11",
        "title": "Permanent Wetlands (Class 11) — Sentinel Feature Profile",
        "content": (
            "IGBP 11 Permanent Wetlands (marshes, swamps, fens). "
            "NDVI: 0.30–0.65. NDWI: 0.10–0.50 (water near surface → positive). "
            "EVI: 0.25–0.50. S2 NIR: 0.30–0.55; SWIR1: 0.05–0.18. "
            "S1 VV: −12 to −7 dB (double-bounce stems+water); VH: −18 to −12 dB. "
            "High VV double-bounce and low temporal coherence are key discriminators."
        ),
    },
    {
        "class_id": "12",
        "title": "Croplands (Class 12) — Sentinel Feature Profile",
        "content": (
            "IGBP 12 Croplands (cultivated agricultural fields). "
            "Peak canopy: NDVI 0.60–0.88, EVI 0.40–0.68, NDWI −0.30 to +0.15. "
            "S2 NIR: 0.42–0.68; Red: 0.03–0.10; SWIR1: 0.08–0.22. "
            "S1 VV: −12 to −7 dB (peak), −18 to −14 (bare soil); "
            "VH: −18 to −13 dB (peak); VV/VH ratio: 3–8 dB. "
            "Bare/early season: NDVI 0.05–0.25, VV −18 to −14 dB. "
            "Key: rapid NDVI rise in spring, high VV/VH ratio vs forests, "
            "NDVI 0.72 + VH −14 dB strongly indicates peak-canopy cropland."
        ),
    },
    {
        "class_id": "13",
        "title": "Urban and Built-up Lands (Class 13) — Sentinel Feature Profile",
        "content": (
            "IGBP 13 Urban and Built-up Lands. "
            "Very low NDVI: 0.02–0.20. EVI: 0.02–0.15. NDWI: −0.40 to −0.10. "
            "S2 NIR: 0.08–0.20; Red: 0.07–0.18; SWIR1: 0.18–0.40. "
            "S1 VV: −10 to −5 dB (high double-bounce from buildings); "
            "VH: −16 to −11 dB; VV/VH > 6 dB (highest of all classes). "
            "High SAR texture variance. Impervious surface → low NDWI, high SWIR1."
        ),
    },
    {
        "class_id": "14",
        "title": "Cropland/Natural Vegetation Mosaics (Class 14) — Sentinel Feature Profile",
        "content": (
            "IGBP 14 Cropland/Natural Vegetation Mosaics (smallholder landscapes). "
            "NDVI: 0.30–0.70 (spatially heterogeneous). EVI: 0.22–0.55. "
            "NDWI: −0.40 to 0.00. S2 NIR: 0.32–0.58; SWIR1: 0.10–0.25. "
            "S1 VV: −14 to −9 dB; VH: −20 to −14 dB; VV/VH: 2.5–6 dB. "
            "Intermediate between pure cropland and natural cover. "
            "Common in Africa, South Asia smallholder farming landscapes."
        ),
    },
    {
        "class_id": "15",
        "title": "Permanent Snow and Ice (Class 15) — Sentinel Feature Profile",
        "content": (
            "IGBP 15 Permanent Snow and Ice (glaciers, ice sheets). "
            "NDVI: −0.15 to 0.02. EVI: −0.10 to 0.02. NDWI: 0.30–0.70. "
            "S2 NIR: 0.65–0.90 (very high reflectance); "
            "Red: 0.60–0.85; SWIR1: 0.02–0.08 (strong SWIR absorption). "
            "S1 VV: −22 to −15 dB (dry snow surface scattering); "
            "VH: −28 to −20 dB. Very low NDVI + high NIR + low SWIR1."
        ),
    },
    {
        "class_id": "16",
        "title": "Barren (Class 16) — Sentinel Feature Profile",
        "content": (
            "IGBP 16 Barren (desert, dry salt flats, exposed rock). "
            "NDVI: −0.05 to 0.10. EVI: −0.03 to 0.08. NDWI: −0.65 to −0.35. "
            "S2 NIR: 0.12–0.28; Red: 0.18–0.38; SWIR1: 0.20–0.45. "
            "S1 VV: −20 to −14 dB; VH: −27 to −20 dB; VV/VH: 3–7 dB. "
            "Near-zero NDVI + high SWIR1 + very low VH are diagnostic."
        ),
    },
    {
        "class_id": "17",
        "title": "Water Bodies (Class 17) — Sentinel Feature Profile",
        "content": (
            "IGBP 17 Water Bodies (lakes, rivers, sea — open water). "
            "NDVI: −0.25 to 0.05. EVI: −0.15 to 0.02. NDWI: > 0.30 (up to 0.80). "
            "S2 NIR: 0.02–0.10; Red: 0.02–0.08; SWIR1: 0.00–0.04. "
            "S1 VV: −28 to −18 dB (specular, calm water); "
            "VH: −35 to −24 dB; VV/VH: 0–4 dB (low under calm conditions). "
            "Lowest SAR backscatter of all classes. Very low SWIR1 + high NDWI."
        ),
    },
]


# ─── Public helper ───────────────────────────────────────────────────────────

def get_all_documents() -> List[Dict[str, str]]:
    """
    Return all knowledge documents as a flat list for ingestion into ChromaDB.
    Each dict has keys: 'id', 'text', 'source'.
    """
    docs: List[Dict[str, str]] = []

    for class_id, info in IGBP_KNOWLEDGE.items():
        docs.append({
            "id":     f"igbp_{class_id:02d}",
            "text":   f"{info['title']}: {info['description']}",
            "source": "IGBP_class_description",
            "class_id": str(class_id),
        })

    for i, doc in enumerate(SAR_KNOWLEDGE):
        docs.append({
            "id":     f"sar_{i:02d}",
            "text":   f"{doc['title']}: {doc['content']}",
            "source": "SAR_knowledge",
            "class_id": "-1",
        })

    for i, doc in enumerate(VEGETATION_INDEX_KNOWLEDGE):
        docs.append({
            "id":     f"vi_{i:02d}",
            "text":   f"{doc['title']}: {doc['content']}",
            "source": "vegetation_index_knowledge",
            "class_id": "-1",
        })

    for doc in IGBP_NUMERIC_PROFILES:
        docs.append({
            "id":     f"num_profile_{doc['class_id']}",
            "text":   f"{doc['title']}: {doc['content']}",
            "source": "IGBP_numeric_profile",
            "class_id": doc["class_id"],
        })

    return docs
