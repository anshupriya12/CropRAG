"""
ChromaDB Vector Store Builder
==============================
Two ChromaDB collections:

  1. `croprag_patches`   — one document per patch
       • embedding : StandardScaler-normalized 12-dim feature vector stored DIRECTLY
                     (bypasses text embedding — numeric similarity, not text semantics)
       • documents : human-readable text description (stored for display only)
       • metadata  : scene_id, patch_id, majority_class, NDVI, VV_mean, …

  2. `croprag_knowledge` — curated crop/SAR/VI knowledge documents
       • embedding : SentenceTransformer on text  ← correct for text documents
       • used for knowledge retrieval during Q&A

Why direct numeric embeddings for patches?
  SentenceTransformer (text LM) cannot distinguish "NDVI=0.43" from "NDVI=0.72"
  — they are semantically identical strings.  Only a numeric distance metric on
  the actual feature values gives meaningful patch similarity.
"""

from __future__ import annotations

import json as _json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
import numpy as np
from chromadb.utils import embedding_functions
from loguru import logger
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.knowledge_base import get_all_documents, IGBP_KNOWLEDGE


# ─── Constants ───────────────────────────────────────────────────────────────

PATCH_COLLECTION     = "croprag_patches"
KNOWLEDGE_COLLECTION = "croprag_knowledge"
SCALER_PATH          = "./data/processed/scaler.pkl"

# Feature vector layout (12 features, index → name):
FEAT_NAMES = ["ndvi", "evi", "ndwi", "vv", "vh", "vv_vh",
              "blue", "green", "red", "nir", "swir1", "swir2"]


# ─── Text description (for display only, NOT used for similarity) ─────────────

def _feats_to_text(
    feat_vec: np.ndarray,
    class_id: int,
    scene_id: str,
    patch_id: str,
) -> str:
    """Human-readable description stored as document text. Never used for embedding."""
    class_name = IGBP_KNOWLEDGE.get(class_id, {}).get("title", f"Class {class_id}")
    ndvi, evi, ndwi = float(feat_vec[0]), float(feat_vec[1]), float(feat_vec[2])
    vv,   vh,  ratio = float(feat_vec[3]), float(feat_vec[4]), float(feat_vec[5])
    blue, green, red = float(feat_vec[6]), float(feat_vec[7]), float(feat_vec[8])
    nir, swir1, swir2 = float(feat_vec[9]), float(feat_vec[10]), float(feat_vec[11])
    return (
        f"Land cover: {class_name} (IGBP class {class_id}). "
        f"Vegetation: NDVI={ndvi:.3f}, EVI={evi:.3f}, NDWI={ndwi:.3f}. "
        f"SAR: VV={vv:.2f}, VH={vh:.2f}, VV/VH={ratio:.3f}. "
        f"Optical: Blue={blue:.4f}, Green={green:.4f}, Red={red:.4f}, "
        f"NIR={nir:.4f}, SWIR1={swir1:.4f}, SWIR2={swir2:.4f}. "
        f"Scene={scene_id}, patch={patch_id}."
    )


# ─── Scaler helpers ───────────────────────────────────────────────────────────

def _save_scaler(scaler: StandardScaler, path: str = SCALER_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"Scaler saved → {path}")


def _load_scaler(path: str = SCALER_PATH) -> Optional[StandardScaler]:
    if not Path(path).exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ─── Weighted cosine query ────────────────────────────────────────────────────

def _weighted_cosine_query(
    feat_vec: np.ndarray,
    specified_mask: np.ndarray,
    scaler: StandardScaler,
    collection,
    top_k: int = 5,
    where: Optional[Dict] = None,
) -> Dict:
    """
    Query ChromaDB using dimension-weighted cosine similarity.

    Specified dimensions get weight 3.0 — they dominate similarity.
    Unspecified dimensions get weight 0.1 — they barely contribute,
    preventing the all-same-distance collapse on sparse queries.
    """
    # Per-feature importance weights for IGBP classification.
    # Indexed to FEAT_NAMES: [ndvi, evi, ndwi, vv, vh, vv_vh, blue, green, red, nir, swir1, swir2]
    _FEATURE_WEIGHTS   = np.array([20., 15., 10., 5., 8., 6., 2., 2., 2., 4., 3., 3.], dtype=np.float64)
    UNSPECIFIED_WEIGHT = 0.01

    scaled  = scaler.transform(feat_vec.reshape(1, -1))[0].astype(np.float64)
    weights = np.where(specified_mask, _FEATURE_WEIGHTS, UNSPECIFIED_WEIGHT)
    weighted_query = (scaled * weights).astype(np.float32).tolist()

    n_results = min(top_k, collection.count())
    kwargs: Dict = dict(
        query_embeddings=[weighted_query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    return collection.query(**kwargs)


# ─── Class-name → IGBP id lookup ─────────────────────────────────────────────

_CLASS_KEYWORDS: List[Tuple[str, int]] = [
    # class 13 — Urban
    ("urban",               13),
    ("built-up",            13),
    ("built up",            13),
    ("city",                13),
    ("cities",              13),
    ("impervious",          13),
    # class 12 — Croplands
    ("cropland",            12),
    ("crop",                12),
    ("agriculture",         12),
    ("agricultural",        12),
    ("farm",                12),
    ("wheat",               12),
    ("maize",               12),
    ("rice",                12),
    ("soybean",             12),
    # class 14 — Cropland mosaics
    ("mosaic",              14),
    # class 17 — Water
    ("water",               17),
    ("lake",                17),
    ("river",               17),
    ("ocean",               17),
    # class 11 — Wetlands
    ("wetland",             11),
    ("marsh",               11),
    ("swamp",               11),
    # class 2 — Evergreen Broadleaf
    ("tropical forest",     2),
    ("rainforest",          2),
    ("rain forest",         2),
    ("evergreen broadleaf", 2),
    # class 1 — Evergreen Needleleaf
    ("evergreen needleleaf", 1),
    ("boreal",              1),
    # class 4 — Deciduous Broadleaf
    ("deciduous broadleaf", 4),
    ("temperate forest",    4),
    # class 3 — Deciduous Needleleaf
    ("deciduous needleleaf", 3),
    # class 5 — Mixed Forests
    ("mixed forest",        5),
    # class 1/2/3/4/5 — generic forest (after specifics)
    ("forest",              2),
    # class 10 — Grasslands
    ("grassland",           10),
    ("prairie",             10),
    ("steppe",              10),
    # class 9 — Savannas
    ("savanna",             9),
    # class 8 — Woody Savannas
    ("woody savanna",       8),
    # class 6 — Closed Shrublands
    ("closed shrub",        6),
    ("shrubland",           7),
    ("shrub",               7),
    # class 16 — Barren
    ("barren",              16),
    ("desert",              16),
    # class 15 — Snow/Ice
    ("snow",                15),
    ("glacier",             15),
    ("ice",                 15),
]


def _parse_class_from_text(text: str) -> Optional[int]:
    """
    Scan query text for IGBP land-cover class keywords.
    Returns the IGBP class integer if found, else None.
    """
    t = text.lower()
    for keyword, class_id in _CLASS_KEYWORDS:
        if keyword in t:
            return class_id
    return None


# ─── Numeric feature extractor ───────────────────────────────────────────────

def _extract_numeric_features(text: str) -> Tuple[np.ndarray, int]:
    """
    Extract all recognisable numeric feature values from a natural-language
    query using domain-aware regex patterns.

    Returns
    -------
    feat   : np.ndarray, shape (12,), float32 — NaN for unspecified dims
    n_found: int — number of features successfully extracted
    """
    import re

    feat  = np.full(12, np.nan, dtype=np.float32)
    found = 0

    patterns = {
        0:  r"ndvi\s*[=:≈~]?\s*(-?\d+\.?\d*)",
        1:  r"evi\s*[=:≈~]?\s*(-?\d+\.?\d*)",
        2:  r"ndwi\s*[=:≈~]?\s*(-?\d+\.?\d*)",
        3:  r"\bvv\b\s*[=:≈~]?\s*(-?\d+\.?\d*)",
        4:  r"\bvh\b\s*[=:≈~]?\s*(-?\d+\.?\d*)",
        9:  r"\bnir\b\s*[=:≈~]?\s*(-?\d+\.?\d*)",
        10: r"swir\s*1?\s*[=:≈~]?\s*(-?\d+\.?\d*)",
    }

    t = text.lower()
    for idx, pat in patterns.items():
        m = re.search(pat, t)
        if m:
            val = float(m.group(1))
            feat[idx] = val
            found += 1

    return feat, found


# ─── Store class ─────────────────────────────────────────────────────────────

class CropRAGVectorStore:
    """
    Manages ChromaDB collections for CropRAG.

    Patch collection  → numeric cosine similarity on 12-dim StandardScaler vectors.
    Knowledge collection → SentenceTransformer text similarity (correct for text docs).

    Parameters
    ----------
    persist_dir     : ChromaDB data directory.
    embedding_model : SentenceTransformer model (used ONLY for knowledge collection).
    device          : 'cpu', 'cuda', or 'auto'.
    scaler_path     : Path to saved StandardScaler pickle.
    """

    def __init__(
        self,
        persist_dir:     str | Path = "./data/chromadb",
        embedding_model: str = "all-MiniLM-L6-v2",
        device:          str = "auto",
        scaler_path:     str = SCALER_PATH,
    ):
        self.persist_dir  = Path(persist_dir)
        self.scaler_path  = scaler_path
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        logger.info(f"Using device: {self.device}")

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        # Store params for lazy embedding function init (knowledge collection only)
        self._embedding_model = embedding_model
        self._ef = None

        # Load scaler if available
        self._scaler: Optional[StandardScaler] = _load_scaler(scaler_path)

        self._patch_col:     Optional[chromadb.Collection] = None
        self._knowledge_col: Optional[chromadb.Collection] = None

    # ── Collection access ────────────────────────────────────────────────────

    @property
    def patch_collection(self) -> chromadb.Collection:
        if self._patch_col is None:
            self._patch_col = self.client.get_or_create_collection(
                name=PATCH_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
        return self._patch_col

    @property
    def knowledge_collection(self) -> chromadb.Collection:
        if self._knowledge_col is None:
            if self._ef is None:
                self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self._embedding_model,
                    device=self.device,
                )
            self._knowledge_col = self.client.get_or_create_collection(
                name=KNOWLEDGE_COLLECTION,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
        return self._knowledge_col

    # ── Knowledge ingestion ──────────────────────────────────────────────────

    def build_knowledge_collection(self, force: bool = False) -> None:
        """Embed and store all curated knowledge documents using SentenceTransformer."""
        col = self.knowledge_collection

        if col.count() > 0 and not force:
            logger.info(f"Knowledge collection already has {col.count()} docs. Skipping.")
            return

        if force:
            self.client.delete_collection(KNOWLEDGE_COLLECTION)
            self._knowledge_col = None

        docs  = get_all_documents()
        ids   = [d["id"]   for d in docs]
        texts = [d["text"] for d in docs]
        metas = [{"source": d["source"], "class_id": d["class_id"]} for d in docs]

        self.knowledge_collection.add(ids=ids, documents=texts, metadatas=metas)
        logger.success(f"Added {len(docs)} knowledge documents to ChromaDB.")

    # ── Patch ingestion ──────────────────────────────────────────────────────

    def build_from_numpy(
        self,
        features_path: str = "./data/processed/features.npy",
        labels_path:   str = "./data/processed/labels.npy",
        metadata_path: str = "./data/processed/metadata.json",
        batch_size:    int = 64,
        force:         bool = False,
    ) -> None:
        """
        Build patch collection from pre-extracted numpy arrays.

        Steps:
          1. Fit StandardScaler on ALL features.
          2. Store scaled 12-dim vectors as embeddings DIRECTLY (no text LM).
          3. Store text descriptions for display only.
        """
        if force:
            try:
                self.client.delete_collection(PATCH_COLLECTION)
                logger.info("Deleted existing patch collection.")
            except Exception:
                logger.info("Patch collection did not exist — skipping delete.")
            self._patch_col = None

        if self.patch_collection.count() > 0 and not force:
            logger.info(
                f"Patch collection already has {self.patch_collection.count()} entries. "
                "Use force=True to rebuild."
            )
            return

        features = np.load(features_path).astype(np.float32)
        labels   = np.load(labels_path)
        with open(metadata_path) as f:
            metadata_list = _json.load(f)

        N = len(features)
        logger.info(f"Building patch collection from {N} patches…")

        logger.info("Fitting StandardScaler on all features…")
        scaler = StandardScaler()
        scaler.fit(features)
        self._scaler = scaler
        _save_scaler(scaler, self.scaler_path)

        scaled = scaler.transform(features).astype(np.float32)

        total_added = 0
        for start in tqdm(range(0, N, batch_size), desc="Ingesting patches"):
            end  = min(start + batch_size, N)
            ids, texts, metas, embeddings = [], [], [], []

            for idx in range(start, end):
                feat_raw    = features[idx]
                feat_scaled = scaled[idx]
                class_id    = int(labels[idx])
                meta_entry  = metadata_list[idx]

                scene_id   = meta_entry.get("scene_id", "unknown")
                patch_id   = str(meta_entry.get("patch_id", idx))
                season     = meta_entry.get("season", "summer")
                class_name = IGBP_KNOWLEDGE.get(class_id, {}).get(
                    "title", f"Class {class_id}"
                )

                doc_id = f"{scene_id}_p{patch_id}"
                text   = _feats_to_text(feat_raw, class_id, scene_id, patch_id)

                metadata = {
                    "scene_id":        scene_id,
                    "patch_id":        patch_id,
                    "season":          season,
                    "majority_class":  class_id,
                    "class_name":      class_name,
                    "spectral_class":  int(meta_entry.get("spectral_class",  class_id)),
                    "label_agreement": bool(meta_entry.get("label_agreement", True)),
                    "NDVI":            round(float(feat_raw[0]), 4),
                    "EVI":             round(float(feat_raw[1]), 4),
                    "NDWI":            round(float(feat_raw[2]), 4),
                    "VV_mean":         round(float(feat_raw[3]), 4),
                    "VH_mean":         round(float(feat_raw[4]), 4),
                    "VV_VH_ratio":     round(float(feat_raw[5]), 4),
                    "blue":            round(float(feat_raw[6]), 4),
                    "green":           round(float(feat_raw[7]), 4),
                    "red":             round(float(feat_raw[8]), 4),
                    "nir":             round(float(feat_raw[9]), 4),
                    "swir1":           round(float(feat_raw[10]), 4),
                    "swir2":           round(float(feat_raw[11]), 4),
                }

                ids.append(doc_id)
                texts.append(text)
                metas.append(metadata)
                embeddings.append(feat_scaled.tolist())

            self.patch_collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metas,
            )
            total_added += (end - start)

        logger.success(f"Ingested {total_added} patches with StandardScaler embeddings.")

    # ── Query by numeric feature vector (primary method) ─────────────────────

    def query_patches_by_vector(
        self,
        feat_vec: np.ndarray,
        top_k: int = 5,
        where: Optional[Dict] = None,
        specified_mask: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Query the patch collection using a raw 12-dim feature vector.
        Normalizes with StandardScaler then applies dimension weights:
          - specified dims (mask=True)  → weight 3.0  (dominate cosine)
          - unspecified dims (mask=False) → weight 0.1 (barely contribute)

        When specified_mask is None all dims are treated equally.
        """
        if self._scaler is None:
            self._scaler = _load_scaler(self.scaler_path)
        if self._scaler is None:
            raise RuntimeError(
                "StandardScaler not found. Run build_from_numpy() first to fit and save the scaler."
            )

        feat_arr = np.array(feat_vec, dtype=np.float32).reshape(1, -1)

        if specified_mask is None:
            specified_mask = np.ones(12, dtype=bool)

        return _weighted_cosine_query(
            feat_arr[0], specified_mask, self._scaler,
            self.patch_collection, top_k=top_k, where=where,
        )

    # ── Query by text (smart hybrid: numeric + class-keyword routing) ─────────

    def query_patches(
        self,
        query_text: str,
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> Dict:
        """
        Query patches from a natural-language text query.

        Routing strategy
        ----------------
        Case A — 2+ numeric values found:
          Build a full feature vector, fill unspecified dims with scaler.mean_
          (→ 0 in scaled space, neutral).  Specified dims get 3x cosine weight.
          Also add a class WHERE filter if a land-cover keyword is detected.

        Case B — exactly 1 numeric value + class keyword:
          Fill remaining dims with scaler.mean_, add class WHERE filter.
          The single dim still steers cosine similarity via weighted query.

        Case C — class keyword only (no numbers):
          Use the dataset-mean vector (all 0 in scaled space) with a WHERE
          filter on majority_class.  All dims get low weight — class filter
          does the discrimination.

        Case D — nothing parseable:
          Dataset-mean vector, no filter, equal weights.
        """
        if self._scaler is None:
            self._scaler = _load_scaler(self.scaler_path)

        mean_vec: np.ndarray = (
            self._scaler.mean_.astype(np.float32)
            if self._scaler is not None
            else np.zeros(12, dtype=np.float32)
        )

        feat_raw, n_found = _extract_numeric_features(query_text)
        detected_class    = _parse_class_from_text(query_text)

        # specified_mask tracks which dims the user actually provided
        specified_mask = ~np.isnan(feat_raw)

        if n_found >= 2:
            feat_vec = feat_raw.copy()
            nan_mask = np.isnan(feat_vec)
            if nan_mask.any():
                feat_vec[nan_mask] = mean_vec[nan_mask]

            if detected_class is not None:
                class_filter = {"majority_class": detected_class}
                where = class_filter if where is None else {**where, **class_filter}
                logger.debug(
                    f"Text query [{n_found} features + class {detected_class}]: "
                    "weighted numeric search with class filter."
                )
            else:
                logger.debug(
                    f"Text query [{n_found} features]: weighted numeric search. "
                    f"Specified dims: {np.where(specified_mask)[0].tolist()}"
                )

        elif n_found == 1 and detected_class is not None:
            feat_vec = feat_raw.copy()
            nan_mask = np.isnan(feat_vec)
            if nan_mask.any():
                feat_vec[nan_mask] = mean_vec[nan_mask]

            class_filter = {"majority_class": detected_class}
            where = class_filter if where is None else {**where, **class_filter}
            logger.debug(
                f"Text query [1 feature + class {detected_class}]: "
                "weighted numeric + class-filter search."
            )

        elif detected_class is not None:
            feat_vec       = mean_vec.copy()
            specified_mask = np.zeros(12, dtype=bool)

            class_filter = {"majority_class": detected_class}
            where = class_filter if where is None else {**where, **class_filter}
            logger.debug(
                f"Text query [class keyword only → class {detected_class}]: "
                "class-filtered search, dataset-mean vector."
            )

        else:
            feat_vec       = mean_vec.copy()
            specified_mask = np.zeros(12, dtype=bool)
            logger.debug("Text query [nothing parseable]: dataset-mean, no filter.")

        return self.query_patches_by_vector(
            feat_vec,
            top_k=top_k,
            where=where,
            specified_mask=specified_mask,
        )

    # ── Knowledge query (text-based) ─────────────────────────────────────────

    def query_knowledge(self, query_text: str, top_k: int = 3) -> Dict:
        """Retrieve top-k knowledge documents relevant to the query."""
        count = self.knowledge_collection.count()
        if count == 0:
            logger.warning("Knowledge collection is empty — skipping retrieval.")
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        try:
            return self.knowledge_collection.query(
                query_texts=[query_text],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"Knowledge collection query failed ({e}). Rebuilding…")
            self.build_knowledge_collection(force=True)
            return self.knowledge_collection.query(
                query_texts=[query_text],
                n_results=min(top_k, self.knowledge_collection.count()),
                include=["documents", "metadatas", "distances"],
            )

    def stats(self) -> Dict[str, int]:
        return {
            "patch_count":     self.patch_collection.count(),
            "knowledge_count": self.knowledge_collection.count(),
        }
