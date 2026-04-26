"""
RAG Query Pipeline
==================
Implements the four-stage pipeline:

  Stage 1 — Retriever   : query ChromaDB patch + knowledge collections
  Stage 2 — Reranker    : cross-encoder scoring (sentence-transformers)
  Stage 3 — Context     : build grounded context string
  Stage 4 — Generator   : Groq llama-3.3-70b-versatile via LangChain

LLM: Groq llama-3.3-70b-versatile
Vector Store: ChromaDB
Framework: LangChain

Usage
-----
    from src.rag_pipeline import CropRAGPipeline
    pipe = CropRAGPipeline()
    answer = pipe.query("What crop is likely in a patch with NDVI 0.72 and VH −14 dB?")
    print(answer["answer"])
    print(answer["citations"])
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from loguru import logger

from src.knowledge_base import IGBP_NUMERIC_PROFILES
from src.vector_store import CropRAGVectorStore, _extract_numeric_features

load_dotenv()


# ─── Class-range extraction from IGBP_NUMERIC_PROFILES (Fix 2) ───────────────

def _parse_profile_ranges(content: str) -> Dict[str, Tuple[float, float]]:
    """
    Parse a single IGBP_NUMERIC_PROFILE content string and return
    {feature_key: (lo, hi)} for each feature whose range can be extracted.

    Handles both "X to Y" (negative-safe) and "A-B" (positive dash) formats.
    Unicode minus/dashes are normalised to ASCII hyphen before parsing.
    The snippet used for each feature is clipped at the first sentence/list
    boundary (`. `, `; `, `, `) to prevent bleeding into the next feature.
    """
    text = (
        content
        .replace("−", "-")   # unicode minus −
        .replace("–", "-")   # en dash –
        .replace("—", "-")   # em dash —
    )

    def _bounded_snippet(raw_snippet: str) -> str:
        """Clip to the first `. `, `; `, or `, ` boundary."""
        m = re.search(r"[.,;]\s", raw_snippet)
        return raw_snippet[:m.start()] if m else raw_snippet

    def _first_range(snippet: str) -> Optional[Tuple[float, float]]:
        _NUM = r"([+\-]?\d+(?:\.\d+)?)"
        # "X to Y" — handles negatives cleanly
        m = re.search(rf"{_NUM}\s+to\s+{_NUM}", snippet)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            return min(a, b), max(a, b)
        # "A-B" dash format — only for non-negative numbers
        m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", snippet)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            return min(a, b), max(a, b)
        return None

    # Each anchor locates the feature label; range is parsed from the bounded
    # 60-char window that immediately follows it.
    _ANCHORS = [
        ("ndvi",  r"NDVI"),
        ("evi",   r"\bEVI\b"),
        ("ndwi",  r"NDWI"),
        ("vv",    r"S1\s+VV"),                   # "S1 VV:" → avoids matching VV/VH
        ("vh",    r"(?<![/\w])VH"),              # negative lookbehind skips VV/VH
        ("vv_vh", r"VV/VH(?:\s+ratio)?"),
        ("nir",   r"(?:S2\s+)?NIR"),
        ("swir1", r"SWIR1"),
    ]

    ranges: Dict[str, Tuple[float, float]] = {}
    for feat, anchor in _ANCHORS:
        m = re.search(anchor, text, re.IGNORECASE)
        if m:
            raw = text[m.end(): m.end() + 60]
            snippet = _bounded_snippet(raw)
            rng = _first_range(snippet)
            if rng is not None:
                ranges[feat] = rng
    return ranges


# Module-level cache — built once on first query, never rebuilt.
_CLASS_RANGES_CACHE: Optional[Dict[int, Dict[str, Tuple[float, float]]]] = None


def _get_class_ranges() -> Dict[int, Dict[str, Tuple[float, float]]]:
    """Return {class_id: {feat_key: (lo, hi)}} parsed from IGBP_NUMERIC_PROFILES."""
    global _CLASS_RANGES_CACHE
    if _CLASS_RANGES_CACHE is None:
        _CLASS_RANGES_CACHE = {}
        for profile in IGBP_NUMERIC_PROFILES:
            class_id = int(profile["class_id"])
            ranges = _parse_profile_ranges(profile["content"])
            if ranges:
                _CLASS_RANGES_CACHE[class_id] = ranges
    return _CLASS_RANGES_CACHE


# Maps feature vector index → profile key used in _parse_profile_ranges.
# Only the 8 features that appear in profile text are included.
_FEAT_IDX_TO_PROFILE_KEY: Dict[int, str] = {
    0: "ndvi", 1: "evi", 2: "ndwi",
    3: "vv",   4: "vh",  5: "vv_vh",
    9: "nir",  10: "swir1",
}


def compute_class_scores(feat_raw: np.ndarray) -> Optional[List[int]]:
    """
    Rank all 17 IGBP classes by how many of the specified query features
    fall within that class's known range from IGBP_NUMERIC_PROFILES.

    Parameters
    ----------
    feat_raw : np.ndarray, shape (12,)
        Raw feature vector with np.nan for unspecified dimensions.

    Returns
    -------
    List[int] — top-3 IGBP class IDs sorted by match score, or None if:
      - no specified feature maps to a profile key, OR
      - every class scores 0.0 (avoid over-constraining retrieval).
    """
    named_feats: Dict[str, float] = {
        _FEAT_IDX_TO_PROFILE_KEY[i]: float(feat_raw[i])
        for i in _FEAT_IDX_TO_PROFILE_KEY
        if not np.isnan(feat_raw[i])
    }
    if not named_feats:
        return None

    class_ranges = _get_class_ranges()
    scores: Dict[int, float] = {}

    for class_id, ranges in class_ranges.items():
        matches = total = 0
        for feat_name, val in named_feats.items():
            if feat_name in ranges:
                lo, hi = ranges[feat_name]
                total += 1
                if lo <= val <= hi:
                    matches += 1
        scores[class_id] = matches / total if total > 0 else 0.0

    if not scores or max(scores.values()) == 0.0:
        return None     # all classes score zero → no useful filter

    top3 = sorted(scores, key=lambda c: scores[c], reverse=True)[:3]
    return top3


# ─── Prompt template ─────────────────────────────────────────────────────────

_RAG_PROMPT = PromptTemplate(
    input_variables=["question", "patch_context", "knowledge_context"],
    template="""You are CropRAG, an expert AI system specialising in agricultural remote sensing
and satellite-based land cover classification using Sentinel-1 SAR and Sentinel-2 optical data
(SEN12MS / Planetary Computer global dataset, all IGBP land-cover classes 1–17).

Your answer must be scientifically precise and grounded entirely in the retrieved evidence
below.  Do NOT hallucinate values or classes not supported by the evidence.
STRICT RULE: If the numeric values in the query fall outside the known feature ranges
for a class shown in the knowledge context, you MUST explicitly state that class is
unlikely and explain which feature caused the mismatch.  Do not confirm a class purely
from SAR similarity if NDVI contradicts it.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RETRIEVED PATCH EXAMPLES — most similar patches in the vector database:
{patch_context}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DOMAIN KNOWLEDGE — SAR backscatter rules, vegetation indices, IGBP numeric profiles:
{knowledge_context}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

USER QUESTION:
{question}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Structure your answer EXACTLY as follows:

**1. Prediction**
State the most likely IGBP land cover class (name + class number).
If multiple classes are plausible, list them ranked by likelihood.

**2. Evidence — Retrieved Patches**
Quote the specific NDVI, VV dB, VH dB values from the retrieved patches
that match (or conflict with) the query. Note any mismatches honestly.

**3. Evidence — Domain Knowledge**
Cite the relevant numeric thresholds from the knowledge documents
(e.g., "NDVI 0.6–0.85 at peak canopy confirms Croplands").

**4. Confidence & Reasoning**
Rate confidence: High / Medium / Low.
Explain the key discriminating feature(s) that led to your prediction.

**5. Alternative Classes**
List 1–2 alternative IGBP classes that could produce similar signatures
and how to distinguish them (seasonal pattern, VV/VH ratio, NIR, etc.).

GROUNDED ANSWER:""",
)


# ─── Pipeline ────────────────────────────────────────────────────────────────

class CropRAGPipeline:
    """
    End-to-end RAG pipeline for CropRAG.

    Parameters
    ----------
    vector_store : CropRAGVectorStore
        Pre-built ChromaDB store (must already be populated).
    top_k_patches : int
        Number of patch examples to retrieve.
    top_k_knowledge : int
        Number of knowledge documents to retrieve.
    use_reranker : bool
        Whether to apply cross-encoder reranking.
    gemini_model : str
        Gemini model ID.
    temperature : float
        LLM temperature (keep low for factual answers).
    """

    def __init__(
        self,
        vector_store: Optional[CropRAGVectorStore] = None,
        top_k_patches: int = 5,
        top_k_knowledge: int = 3,
        use_reranker: bool = True,
        gemini_model: str = "gemini-2.0-flash",
        temperature: float = 0.2,
    ):
        self.store = vector_store or CropRAGVectorStore(
            persist_dir=os.getenv("CHROMA_DB_DIR", "./data/chromadb"),
        )
        self.top_k_patches = top_k_patches
        self.top_k_knowledge = top_k_knowledge
        self.use_reranker = use_reranker

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. Add it to your .env file.\n"
                "Get a free key at: https://console.groq.com"
            )

        resolved_model = os.getenv("GROQ_MODEL", gemini_model)
        self.llm = ChatGroq(
            model=resolved_model,
            temperature=temperature,
            groq_api_key=api_key,
        )
        logger.info(f"Using Groq model: {resolved_model}")

        # Reranker (loaded lazily to avoid slow import at startup)
        self._reranker = None

    # ── Reranker ─────────────────────────────────────────────────────────────

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            logger.info("Loading cross-encoder reranker…")
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._reranker

    def _rerank(
        self,
        query: str,
        docs: List[str],
        metadatas: List[Dict],
        confidences: List[float],
    ) -> Tuple[List[str], List[Dict], List[float]]:
        """
        Re-order retrieved docs using cross-encoder scores.
        Returns reordered (docs, metadatas, confidences) — confidence values
        are the original cosine similarities, just reordered, never replaced.
        """
        reranker = self._get_reranker()
        pairs  = [(query, doc) for doc in docs]
        scores = reranker.predict(pairs)
        order  = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return (
            [docs[i]        for i in order],
            [metadatas[i]   for i in order],
            [confidences[i] for i in order],   # cosine-based, not cross-encoder scores
        )

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _retrieve(
        self, query: str
    ) -> Tuple[List[str], List[str], List[Dict], List[Dict], List[float]]:
        """
        Returns (patch_docs, knowledge_docs, patch_metas, knowledge_metas, confidences).
        Confidence = cosine similarity (1 - cosine_distance), always in [0, 1].
        """
        # Fix 2+3: Soft class scoring → pre-retrieval WHERE filter.
        # Fails gracefully to None (no filter) on any error.
        top_classes: Optional[List[int]] = None
        try:
            feat_raw, n_found = _extract_numeric_features(query)
            if n_found > 0:
                top_classes = compute_class_scores(feat_raw)
                if top_classes is not None:
                    logger.debug(f"Soft class filter: top_classes={top_classes}")
        except Exception as exc:
            logger.debug(f"Class scoring skipped ({exc})")

        class_where: Optional[Dict] = (
            {"majority_class": {"$in": top_classes}} if top_classes else None
        )

        patch_results     = self.store.query_patches(
            query, top_k=self.top_k_patches, where=class_where
        )
        knowledge_results = self.store.query_knowledge(query, top_k=self.top_k_knowledge)

        patch_docs  = patch_results["documents"][0]
        patch_metas = [dict(m) for m in patch_results["metadatas"][0]]  # mutable copies
        patch_dists = patch_results["distances"][0]

        know_docs  = knowledge_results["documents"][0]
        know_metas = knowledge_results["metadatas"][0]

        # ChromaDB cosine distance range is [0, 2], NOT [0, 1].
        # Correct similarity: 1 - (dist / 2)  →  always in [0, 1]
        # dist=0 → 100% (identical), dist=1 → 50% (orthogonal), dist=2 → 0% (opposite)
        confidences = [round(max(0.0, min(1.0, 1.0 - d / 2.0)), 4) for d in patch_dists]

        if self.use_reranker and patch_docs:
            # Reranker only changes the ORDER — confidences stay cosine-based
            patch_docs, patch_metas, confidences = self._rerank(
                query, patch_docs, patch_metas, confidences
            )

        # Fix 4: Flag patches whose class falls outside the soft top-class candidates.
        # Does NOT remove them — the LLM receives the annotation and can reason about it.
        if top_classes is not None:
            for meta in patch_metas:
                if meta.get("majority_class") not in top_classes:
                    meta["low_confidence"] = True

        return patch_docs, know_docs, patch_metas, know_metas, confidences

    # ── Context builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_patch_context(docs: List[str], metas: List[Dict]) -> str:
        lines = []
        for i, (doc, meta) in enumerate(zip(docs, metas), 1):
            # Fix 4: surface low_confidence annotation so LLM can weight it accordingly
            confidence_note = (
                " [LOW CONFIDENCE — class inconsistent with query feature ranges]"
                if meta.get("low_confidence") else ""
            )
            lines.append(
                f"[Patch {i}]{confidence_note} ROI={meta.get('roi_id','?')} "
                f"id={meta.get('patch_id','?')} "
                f"class={meta.get('class_name','?')} "
                f"NDVI={meta.get('NDVI','?')} VV={meta.get('VV_mean','?')} dB "
                f"VH={meta.get('VH_mean','?')} dB | {doc}"
            )
        return "\n".join(lines) if lines else "No matching patches found."

    @staticmethod
    def _build_knowledge_context(docs: List[str], metas: List[Dict]) -> str:
        lines = []
        for i, (doc, meta) in enumerate(zip(docs, metas), 1):
            source = meta.get("source", "reference")
            lines.append(f"[Ref {i} | {source}] {doc}")
        return "\n".join(lines) if lines else "No knowledge documents retrieved."

    # ── Main query entry point ────────────────────────────────────────────────

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run the full RAG pipeline for a natural-language question.

        Returns
        -------
        dict with keys:
          'answer'    : str   — LLM-generated grounded answer
          'citations' : list  — patch metadata used as evidence
          'patch_docs': list  — raw retrieved patch descriptions
          'know_docs' : list  — raw retrieved knowledge snippets
        """
        logger.info(f"Query: {question}")

        patch_docs, know_docs, patch_metas, know_metas, confidences = self._retrieve(question)

        patch_ctx = self._build_patch_context(patch_docs, patch_metas)
        know_ctx  = self._build_knowledge_context(know_docs, know_metas)

        prompt = _RAG_PROMPT.format(
            question=question,
            patch_context=patch_ctx,
            knowledge_context=know_ctx,
        )

        import time
        for attempt in range(3):
            try:
                response = self.llm.invoke(prompt)
                break
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    wait = 30 * (attempt + 1)
                    logger.warning(f"Rate limited. Waiting {wait}s before retry {attempt+2}/3…")
                    time.sleep(wait)
                else:
                    raise
        answer = response.content if hasattr(response, "content") else str(response)

        return {
            "answer":      answer,
            "citations":   patch_metas,
            "patch_docs":  patch_docs,
            "know_docs":   know_docs,
            "confidences": confidences,
        }

    # ── Feature-based query ───────────────────────────────────────────────────

    def query_from_features(
        self,
        ndvi: float,
        evi: float,
        ndwi: float,
        vv_mean: float,
        vh_mean: float,
        nir: float = 0.0,
        swir1: float = 0.0,
        vv_vh_ratio: Optional[float] = None,
        extra_context: str = "",
    ) -> Dict[str, Any]:
        """
        Feature-based RAG query.

        Retrieves patches by NUMERIC vector similarity on a fully-populated
        12-dim feature vector, then generates a grounded LLM answer.

        Missing optical bands (blue, green, red, swir2) are estimated from
        the spectral indices and available bands using physically grounded
        relationships, then any remaining unknowns are filled with the
        dataset mean (→ 0 in scaled space, neutral for cosine similarity).
        """
        import numpy as np
        from src.vector_store import _load_scaler, SCALER_PATH

        EPS = 1e-8

        # ── VV/VH linear ratio ────────────────────────────────────────────
        if vv_vh_ratio is None:
            vv_lin = 10 ** (vv_mean / 10)
            vh_lin = 10 ** (vh_mean / 10)
            vv_vh_ratio = float(np.clip(vv_lin / (vh_lin + EPS), 0, 50))

        # ── Estimate unmeasured optical bands from spectral physics ───────
        #
        #  NDVI = (NIR − Red) / (NIR + Red)  →  Red  = NIR·(1−NDVI)/(1+NDVI)
        #  NDWI = (Green − NIR)/(Green + NIR) →  Green = NIR·(1+NDWI)/(1−NDWI)
        #  Blue ≈ 0.60 × Red  (empirical across all IGBP classes)
        #  SWIR2 ≈ 1.05 × SWIR1  (tight linear correlation across classes)
        #
        nir_given   = nir   > 0.01
        swir1_given = swir1 > 0.001

        if nir_given:
            red   = float(np.clip(nir * (1.0 - ndvi) / (1.0 + ndvi + EPS), 0.0, 1.0))
            green = float(np.clip(nir * (1.0 + ndwi) / (1.0 - ndwi + EPS), 0.0, 1.0))
            blue  = float(np.clip(red * 0.60, 0.0, 0.5))
        else:
            red = green = blue = np.nan   # filled with scaler mean below

        swir2 = float(np.clip(swir1 * 1.05, 0.0, 1.0)) if swir1_given else np.nan

        # ── Assemble 12-dim vector (NaN = unresolvable) ───────────────────
        feat_vec = np.array([
            ndvi, evi, ndwi,                                  # 0-2
            vv_mean, vh_mean, vv_vh_ratio,                    # 3-5
            blue, green, red,                                 # 6-8
            nir if nir_given else np.nan,                     # 9
            swir1 if swir1_given else np.nan,                 # 10
            swir2,                                            # 11
        ], dtype=np.float64)   # float64 preserves NaN through conversions

        # ── Fill NaN dims with scaler mean (neutral after StandardScaler) ─
        scaler = self.store._scaler
        if scaler is None:
            scaler = _load_scaler(SCALER_PATH)
            if scaler is not None:
                self.store._scaler = scaler

        nan_mask = np.isnan(feat_vec)
        if nan_mask.any() and scaler is not None:
            feat_vec[nan_mask] = scaler.mean_[nan_mask]

        feat_vec = feat_vec.astype(np.float32)

        logger.debug(
            f"query_from_features: {(~nan_mask).sum()} directly specified, "
            f"{nan_mask.sum()} filled with scaler mean."
        )

        # ── Numeric patch retrieval ───────────────────────────────────────
        patch_results = self.store.query_patches_by_vector(
            feat_vec, top_k=self.top_k_patches
        )
        patch_docs  = patch_results["documents"][0]
        patch_metas = patch_results["metadatas"][0]
        patch_dists = patch_results["distances"][0]
        confidences = [round(max(0.0, min(1.0, 1.0 - d / 2.0)), 4) for d in patch_dists]

        # ── Knowledge retrieval (text-based) ──────────────────────────────
        question = (
            f"A satellite patch has NDVI={ndvi:.3f}, EVI={evi:.3f}, NDWI={ndwi:.3f}, "
            f"SAR VV={vv_mean:.1f} dB, VH={vh_mean:.1f} dB, VV/VH ratio={vv_vh_ratio:.2f}."
        )
        if nir_given:
            question += f" NIR={nir:.3f}, SWIR1={swir1:.3f}."
        question += f" What land cover or crop type is most likely? {extra_context}"

        knowledge_results = self.store.query_knowledge(question, top_k=self.top_k_knowledge)
        know_docs  = knowledge_results["documents"][0]
        know_metas = knowledge_results["metadatas"][0]

        if self.use_reranker and patch_docs:
            patch_docs, patch_metas, confidences = self._rerank(
                question, patch_docs, patch_metas, confidences
            )

        patch_ctx = self._build_patch_context(patch_docs, patch_metas)
        know_ctx  = self._build_knowledge_context(know_docs, know_metas)

        prompt = _RAG_PROMPT.format(
            question=question,
            patch_context=patch_ctx,
            knowledge_context=know_ctx,
        )

        import time
        for attempt in range(3):
            try:
                response = self.llm.invoke(prompt)
                break
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    wait = 30 * (attempt + 1)
                    logger.warning(f"Rate limited. Waiting {wait}s…")
                    time.sleep(wait)
                else:
                    raise

        answer = response.content if hasattr(response, "content") else str(response)
        return {
            "answer":      answer,
            "citations":   patch_metas,
            "patch_docs":  patch_docs,
            "know_docs":   know_docs,
            "confidences": confidences,
        }
