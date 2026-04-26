"""
CropRAG Streamlit Application
==============================
Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CropRAG",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Green Theme CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── App background + force dark text everywhere ── */
.stApp {
    background-color: #f0f7f0;
    color: #1b4332 !important;
}

/* Force dark text on all main content elements */
.stApp p, .stApp span, .stApp div, .stApp label,
.stApp li, .stApp td, .stApp th, .stApp caption,
.stApp .stMarkdown, .stApp .stText,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {
    color: #1b4332 !important;
}

/* Text inputs and text areas */
.stTextArea textarea, .stTextInput input {
    background-color: #ffffff !important;
    color: #1b4332 !important;
    border: 1px solid #52b788 !important;
}

/* Selectbox text */
[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #1b4332 !important;
    background-color: #ffffff !important;
}

/* Radio buttons */
.stRadio label, .stRadio span { color: #1b4332 !important; }

/* Slider labels */
.stSlider label, .stSlider span { color: #1b4332 !important; }

/* Captions */
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {
    color: #40916c !important;
}

/* Streamlit top toolbar / deploy bar */
[data-testid="stToolbar"], header[data-testid="stHeader"] {
    background-color: #d8f3dc !important;
}
[data-testid="stToolbar"] button svg,
[data-testid="stToolbar"] button {
    color: #1b4332 !important;
    fill: #1b4332 !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
}
[data-testid="stSidebar"] * {
    color: #ffffff !important;
}
[data-testid="stSidebar"] h1 {
    color: #ffffff !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #d8f3dc !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label {
    color: #ffffff !important;
    font-weight: 500 !important;
}
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #b7e4c7 !important;
    font-weight: 400 !important;
}
[data-testid="stSidebar"] hr {
    border-color: #74c69d !important;
    opacity: 0.6;
}
[data-testid="stSidebar"] code {
    background-color: rgba(0,0,0,0.25) !important;
    color: #d8f3dc !important;
    font-weight: 600 !important;
    border-radius: 4px !important;
    padding: 2px 6px !important;
}

/* ── Page title ── */
h1 { color: #1b4332 !important; }
h2 { color: #2d6a4f !important; }
h3 { color: #40916c !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background-color: #d8f3dc;
    border-radius: 10px;
    padding: 12px 16px;
    border-left: 4px solid #52b788;
}
[data-testid="stMetricLabel"]  { color: #1b4332 !important; font-weight: 600; }
[data-testid="stMetricValue"]  { color: #2d6a4f !important; }
[data-testid="stMetricDelta"]  { color: #40916c !important; }

/* ── Primary buttons ── */
.stButton > button[kind="primary"] {
    background-color: #2d6a4f !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #1b4332 !important;
}

/* ── Secondary buttons ── */
.stButton > button {
    border: 2px solid #52b788 !important;
    color: #2d6a4f !important;
    border-radius: 8px !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
    background-color: #d8f3dc;
    border-radius: 10px;
    padding: 4px;
}
button[role="tab"] {
    color: #2d6a4f !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
button[role="tab"][aria-selected="true"] {
    background-color: #2d6a4f !important;
    color: #ffffff !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    border: 1px solid #95d5b2 !important;
    border-radius: 8px !important;
    background-color: #f8fdf8 !important;
}
/* Expander header row */
[data-testid="stExpander"] > details > summary {
    background-color: #d8f3dc !important;
    border-radius: 8px !important;
    color: #1b4332 !important;
}
[data-testid="stExpander"] > details > summary:hover {
    background-color: #b7e4c7 !important;
}
[data-testid="stExpander"] > details > summary span,
[data-testid="stExpander"] > details > summary p,
[data-testid="stExpander"] > details > summary svg {
    color: #1b4332 !important;
    fill: #1b4332 !important;
}
/* Expander body */
[data-testid="stExpander"] > details {
    background-color: #f8fdf8 !important;
    border-radius: 8px !important;
}

/* ── Selectbox / text input ── */
[data-testid="stSelectbox"] > div,
[data-testid="stTextInput"] > div {
    border-color: #52b788 !important;
}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {
    background-color: #52b788 !important;
}
div[data-testid="stProgressBar"] {
    background-color: #d8f3dc !important;
    border-radius: 8px !important;
}

/* ── Sliders — green track & thumb ── */
[data-testid="stSlider"] [role="slider"] {
    background-color: #2d6a4f !important;
    border-color: #2d6a4f !important;
}
[data-testid="stSlider"] div[data-baseweb="slider"] div div div {
    background-color: #52b788 !important;
}
[data-testid="stSlider"] div[data-baseweb="slider"] div[role="progressbar"] {
    background-color: #52b788 !important;
}
/* Select slider (evaluation top-k) */
[data-testid="stSelectSlider"] [role="slider"] {
    background-color: #2d6a4f !important;
    border-color: #2d6a4f !important;
}

/* ── Divider ── */
hr { border-color: #b7e4c7 !important; }

/* ── Success / info boxes ── */
[data-testid="stAlert"][kind="success"] {
    background-color: #d8f3dc !important;
    border-left-color: #52b788 !important;
}

/* ── Confidence badge helper ── */
.conf-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.78em;
    font-weight: 700;
    margin-left: 6px;
}
.conf-high   { background:#d8f3dc; color:#1b4332; }
.conf-medium { background:#fef9c3; color:#713f12; }
.conf-low    { background:#fee2e2; color:#7f1d1d; }
</style>
""", unsafe_allow_html=True)

# ─── IGBP class distribution — loaded dynamically from processed data ────────
def _load_class_dist() -> tuple[dict, int]:
    """Read labels.npy and metadata.json to build class distribution dict."""
    import json
    from src.knowledge_base import IGBP_KNOWLEDGE
    labels_path = Path("./data/processed/labels.npy")
    meta_path   = Path("./data/processed/metadata.json")
    if not labels_path.exists():
        return {}, 0
    labels = np.load(str(labels_path))
    # Try to get class names from metadata
    class_names: dict[int, str] = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        for m in meta:
            cid = int(m.get("majority_class", 0))
            if cid and cid not in class_names:
                class_names[cid] = m.get("class_name", IGBP_KNOWLEDGE.get(cid, {}).get("title", f"Class {cid}"))
    unique, counts = np.unique(labels, return_counts=True)
    dist = {}
    for cls_id, cnt in zip(unique, counts):
        cid = int(cls_id)
        name = class_names.get(cid, IGBP_KNOWLEDGE.get(cid, {}).get("title", f"Class {cid}"))
        dist[cid] = (name, int(cnt))
    return dist, int(len(labels))

REAL_CLASS_DIST, TOTAL_PATCHES = _load_class_dist()


# ─── Helpers ─────────────────────────────────────────────────────────────────
def confidence_badge(score: float) -> str:
    """
    Cosine similarity in [0, 1] where dist/2 was used.
    Typical retrieved patches land in 0.40–0.75 range.
    High  : ≥ 0.65  (close match)
    Medium: ≥ 0.50  (moderate match)
    Low   : < 0.50  (weak match)
    """
    pct = f"{score*100:.1f}"
    if score >= 0.65:
        cls = "conf-high"
        label = f"● {pct}% High"
    elif score >= 0.50:
        cls = "conf-medium"
        label = f"◑ {pct}% Medium"
    else:
        cls = "conf-low"
        label = f"○ {pct}% Low"
    return f'<span class="conf-badge {cls}">{label}</span>'


# ─── Pipeline loader ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🌱 Loading CropRAG pipeline…")
def load_pipeline():
    from src.vector_store import CropRAGVectorStore
    from src.rag_pipeline import CropRAGPipeline
    db_dir   = os.getenv("CHROMA_DB_DIR", "./data/chromadb")
    store    = CropRAGVectorStore(persist_dir=db_dir)
    stats    = store.stats()
    pipeline = CropRAGPipeline(vector_store=store)
    return pipeline, store, stats


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/wheat.png", width=72)
    st.title("🌾 CropRAG")
    st.caption("Multimodal RAG · Crop Classification\nPlanetary Computer · Global")
    st.divider()

    st.markdown("**Dataset**")
    st.markdown(f"📡 **{TOTAL_PATCHES:,}** real patches (Planetary Computer)")
    st.markdown("🌍 Global coverage · All 4 seasons")
    st.markdown("🔭 Sentinel-1 RTC + Sentinel-2 L2A")
    st.divider()

    st.markdown("**Top IGBP Classes**")
    for cls_id, (cls_name, count) in sorted(REAL_CLASS_DIST.items(), key=lambda x: -x[1][1])[:5]:
        pct  = count / TOTAL_PATCHES * 100
        icon = "🌾" if cls_id in (12, 14) else "🌿"
        st.markdown(f"{icon} **{cls_id}** {cls_name[:20]}: `{count}` ({pct:.0f}%)")
    st.divider()

    st.markdown("**12-Feature Vector**")
    st.code("ndvi · evi · ndwi\nvv · vh · vv/vh\nblue · green · red\nnir · swir1 · swir2", language=None)
    st.divider()

    st.markdown("**Stack**")
    st.markdown("🤖 Groq llama-3.3-70b")
    st.markdown("🗄️ ChromaDB (cosine)")
    st.markdown("⛓️ LangChain")
    st.markdown("🔢 MiniLM-L6-v2 embeddings")


# ─── Header ──────────────────────────────────────────────────────────────────
st.title("🌾 CropRAG — Agricultural Land Cover Q&A")
st.markdown(
    f"Retrieval-Augmented Generation over **{TOTAL_PATCHES:,} real patches** · "
    "Sentinel-1 RTC + Sentinel-2 L2A (Planetary Computer) · "
    "Powered by **Groq llama-3.3-70b** + **ChromaDB**"
)

# ─── Load pipeline ────────────────────────────────────────────────────────────
try:
    pipeline, vector_store, db_stats = load_pipeline()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Patches in DB",  db_stats["patch_count"])
    c2.metric("Knowledge Docs", db_stats["knowledge_count"])
    c3.metric("IGBP Classes",   len(REAL_CLASS_DIST))
    c4.metric("Coverage",       "Global")
    c5.metric("Features",       "12")
except Exception as e:
    st.error(
        f"**Pipeline load failed:** {e}\n\n"
        "1. Add `GROQ_API_KEY` to `.env`\n"
        "2. Run `python scripts/build_from_features.py --force`"
    )
    st.stop()

st.divider()

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "💬  Text Q&A",
    "📊  Feature Query",
    "📈  Evaluation",
    "📚  Knowledge Base",
])

# ══════════════════════════════════════════════════════════════════════════════
# Tab 1 — Free-text Q&A
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ask anything about land cover & crop classification")

    examples = [
        "What land cover is likely in a patch with NDVI 0.72 and VH −14 dB?",
        "How do I distinguish tropical rainforest from savanna using Sentinel-2?",
        "What SAR backscatter values are typical for urban areas globally?",
        "Compare spectral signatures of Water Bodies vs Wetlands patches.",
        "What NDVI and SAR values indicate barren or desert land cover?",
        "Which land cover class shows the highest VV backscatter and why?",
        "How does NDWI help identify flooded fields vs permanent water bodies?",
        "What optical and SAR features distinguish evergreen from deciduous forest?",
    ]
    selected = st.selectbox("Try an example:", ["— type your own below —"] + examples)
    user_query = st.text_area(
        "Your question:",
        value=selected if selected != "— type your own below —" else "",
        height=80,
        placeholder="e.g. What land cover has high NDVI and low VH backscatter?",
    )

    if st.button("Ask CropRAG 🔍", type="primary", key="btn_qa"):
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("🌿 Retrieving evidence and generating answer…"):
                result = pipeline.query(user_query)

            st.success("Answer ready!")
            st.markdown("### 📋 Answer")
            st.markdown(result["answer"])

            with st.expander("🔎 Retrieved Patch Evidence", expanded=True):
                for i, (doc, meta, conf) in enumerate(
                    zip(result["patch_docs"], result["citations"], result["confidences"]), 1
                ):
                    badge = confidence_badge(conf)
                    st.markdown(
                        f"**Patch {i}** — Scene `{meta.get('scene_id','?')}` "
                        f"· patch `{meta.get('patch_id','?')}` "
                        f"· [{meta.get('season','?')}]"
                        f"{badge}",
                        unsafe_allow_html=True,
                    )
                    cols = st.columns(6)
                    cols[0].metric("Class",  meta.get("class_name", "?"))
                    cols[1].metric("NDVI",   f"{meta.get('NDVI',0):.3f}")
                    cols[2].metric("EVI",    f"{meta.get('EVI',0):.3f}")
                    cols[3].metric("VV",     f"{meta.get('VV_mean',0):.3f}")
                    cols[4].metric("VH",     f"{meta.get('VH_mean',0):.3f}")
                    cols[5].metric("Sim.",   f"{conf:.2%}")
                    st.caption(doc)
                    st.divider()

            with st.expander("📚 Knowledge Documents Used"):
                for i, doc in enumerate(result["know_docs"], 1):
                    st.markdown(f"**[Ref {i}]** {doc}")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 2 — Feature sliders
# ══════════════════════════════════════════════════════════════════════════════

# ── Per-class presets (physically grounded Sentinel-1 + Sentinel-2 values) ──
_IGBP_PRESETS = {
    "— Select a preset —":          None,
    "1 · Evergreen Needleleaf Forest": dict(ndvi=0.75, evi=0.55, ndwi=-0.40, vv=-12.0, vh=-18.0, nir=0.55, swir1=0.12),
    "2 · Evergreen Broadleaf Forest":  dict(ndvi=0.85, evi=0.65, ndwi=-0.30, vv=-10.0, vh=-15.0, nir=0.65, swir1=0.10),
    "3 · Deciduous Needleleaf Forest": dict(ndvi=0.60, evi=0.45, ndwi=-0.35, vv=-13.0, vh=-19.0, nir=0.50, swir1=0.14),
    "4 · Deciduous Broadleaf Forest":  dict(ndvi=0.65, evi=0.50, ndwi=-0.35, vv=-12.0, vh=-18.0, nir=0.52, swir1=0.13),
    "5 · Mixed Forests":               dict(ndvi=0.60, evi=0.45, ndwi=-0.35, vv=-12.0, vh=-18.0, nir=0.48, swir1=0.14),
    "6 · Closed Shrublands":           dict(ndvi=0.40, evi=0.30, ndwi=-0.45, vv=-14.0, vh=-20.0, nir=0.35, swir1=0.18),
    "7 · Open Shrublands":             dict(ndvi=0.22, evi=0.18, ndwi=-0.50, vv=-16.0, vh=-23.0, nir=0.22, swir1=0.20),
    "8 · Woody Savannas":              dict(ndvi=0.45, evi=0.35, ndwi=-0.40, vv=-13.0, vh=-19.0, nir=0.38, swir1=0.17),
    "9 · Savannas":                    dict(ndvi=0.35, evi=0.28, ndwi=-0.45, vv=-14.0, vh=-21.0, nir=0.30, swir1=0.19),
    "10 · Grasslands":                 dict(ndvi=0.40, evi=0.30, ndwi=-0.35, vv=-15.0, vh=-22.0, nir=0.35, swir1=0.18),
    "11 · Permanent Wetlands":         dict(ndvi=0.50, evi=0.38, ndwi= 0.20, vv=-10.0, vh=-16.0, nir=0.42, swir1=0.14),
    "12 · Croplands":                  dict(ndvi=0.65, evi=0.50, ndwi=-0.25, vv=-10.5, vh=-16.0, nir=0.50, swir1=0.18),
    "13 · Urban & Built-up":           dict(ndvi=0.10, evi=0.08, ndwi=-0.30, vv= -8.0, vh=-14.0, nir=0.12, swir1=0.22),
    "14 · Cropland/Veg Mosaic":        dict(ndvi=0.55, evi=0.42, ndwi=-0.28, vv=-11.0, vh=-17.0, nir=0.45, swir1=0.17),
    "15 · Snow and Ice":               dict(ndvi=-0.05,evi=-0.03,ndwi= 0.50, vv=-18.0, vh=-25.0, nir=0.80, swir1=0.05),
    "16 · Barren":                     dict(ndvi=0.05, evi=0.04, ndwi=-0.55, vv=-17.0, vh=-24.0, nir=0.15, swir1=0.25),
    "17 · Water Bodies":               dict(ndvi=-0.10,evi=-0.08,ndwi= 0.60, vv=-22.0, vh=-28.0, nir=0.05, swir1=0.03),
}

# Typical value ranges per slider for tooltip hints
_SLIDER_HINTS = {
    "NDVI":  "Dense forest/crop: 0.6–0.9 · Savanna: 0.2–0.5 · Urban/Barren: 0.0–0.1 · Water: < 0",
    "EVI":   "Forest: 0.4–0.7 · Cropland: 0.3–0.6 · Sparse veg: 0.1–0.3 · Water: < 0",
    "NDWI":  "Water/Wetland: > 0.3 · Vegetation: −0.5–0.0 · Barren: < −0.4",
    "NIR":   "Forest/Crop: 0.4–0.7 · Urban: 0.1–0.2 · Water: < 0.1 · Snow: > 0.7",
    "SWIR1": "Dry/Urban: 0.2–0.4 · Vegetation: 0.1–0.2 · Water/Snow: < 0.05",
    "VV":    "Urban: −10 to −5 dB · Crop: −12 to −8 dB · Forest: −14 to −10 dB · Water: −25 to −18 dB",
    "VH":    "Urban: −16 to −12 dB · Crop: −18 to −14 dB · Forest: −20 to −16 dB · Water: −30 to −22 dB",
}

_DEFAULTS = dict(ndvi=0.45, evi=0.35, ndwi=-0.25, vv=-10.5, vh=-16.0, nir=0.35, swir1=0.25)

with tab2:
    st.subheader("Classify a patch from its feature values")
    st.markdown(
        "Dial in spectral and SAR values — CropRAG retrieves the most similar "
        "real Planetary Computer patches and classifies the land cover."
    )

    # ── Preset selector ───────────────────────────────────────────────────────
    preset_col, reset_col = st.columns([4, 1])
    with preset_col:
        chosen_preset = st.selectbox(
            "Load class preset:",
            options=list(_IGBP_PRESETS.keys()),
            index=0,
            help="Auto-fills typical Sentinel-1 + Sentinel-2 values for the selected IGBP class",
        )
    with reset_col:
        st.markdown("<br>", unsafe_allow_html=True)   # align with selectbox
        reset = st.button("↺ Reset", help="Reset all sliders to default values")

    # Resolve active values: preset > reset > defaults
    if chosen_preset != "— Select a preset —" and _IGBP_PRESETS[chosen_preset]:
        vals = _IGBP_PRESETS[chosen_preset]
    elif reset:
        vals = _DEFAULTS
    else:
        vals = _DEFAULTS

    st.divider()

    # ── Sliders ───────────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🌿 Vegetation Indices**")
        ndvi = st.slider("NDVI",  -1.0, 1.0,  float(vals["ndvi"]), 0.01,
                         help=_SLIDER_HINTS["NDVI"])
        evi  = st.slider("EVI",   -1.0, 1.0,  float(vals["evi"]),  0.01,
                         help=_SLIDER_HINTS["EVI"])
        ndwi = st.slider("NDWI",  -1.0, 1.0,  float(vals["ndwi"]), 0.01,
                         help=_SLIDER_HINTS["NDWI"])
        st.markdown("**🔴 Optical Bands (S-2)**")
        nir   = st.slider("NIR",   0.0, 1.0, float(vals["nir"]),   0.01,
                          help=_SLIDER_HINTS["NIR"])
        swir1 = st.slider("SWIR1", 0.0, 1.0, float(vals["swir1"]), 0.01,
                          help=_SLIDER_HINTS["SWIR1"])

    with c2:
        st.markdown("**📡 SAR Backscatter (S-1 RTC, dB)**")
        vv_mean = st.slider("VV mean (dB)", -35.0, 0.0, float(vals["vv"]), 0.5,
                            help=_SLIDER_HINTS["VV"])
        vh_mean = st.slider("VH mean (dB)", -40.0, 0.0, float(vals["vh"]), 0.5,
                            help=_SLIDER_HINTS["VH"])
        st.markdown("**💬 Extra context**")
        extra = st.text_input(
            "Additional context (optional):",
            placeholder="e.g. Semi-arid region, monsoon season",
        )

    if st.button("Classify Patch 🌾", type="primary", key="btn_feat"):
        with st.spinner("🌿 Running RAG pipeline…"):
            result = pipeline.query_from_features(
                ndvi=ndvi, evi=evi, ndwi=ndwi,
                vv_mean=vv_mean, vh_mean=vh_mean,
                nir=nir, swir1=swir1,
                extra_context=extra,
            )

        st.success("Classification complete!")

        st.markdown("### 📥 Input Features")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("NDVI",  f"{ndvi:.2f}")
        m2.metric("EVI",   f"{evi:.2f}")
        m3.metric("NDWI",  f"{ndwi:.2f}")
        m4.metric("VV",    f"{vv_mean:.2f}")
        m5.metric("VH",    f"{vh_mean:.2f}")

        st.markdown("### 🤖 RAG Answer")
        st.markdown(result["answer"])

        with st.expander("🔎 Similar Real Patches Retrieved"):
            for i, (doc, meta, conf) in enumerate(
                zip(result["patch_docs"], result["citations"], result["confidences"]), 1
            ):
                badge = confidence_badge(conf)
                st.markdown(
                    f"**Patch {i}** — Class `{meta.get('class_name','?')}` "
                    f"(IGBP {meta.get('majority_class','?')}) | "
                    f"Scene: `{meta.get('scene_id','?')}`"
                    f"{badge}",
                    unsafe_allow_html=True,
                )
                cols = st.columns(4)
                cols[0].metric("NDVI", f"{meta.get('NDVI',0):.3f}")
                cols[1].metric("VV",   f"{meta.get('VV_mean',0):.3f}")
                cols[2].metric("VH",   f"{meta.get('VH_mean',0):.3f}")
                cols[3].metric("Sim.", f"{conf:.2%}")
                st.caption(doc)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 3 — Evaluation
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Retrieval-Based Classification Evaluation")
    st.markdown(
        f"Evaluates ChromaDB retrieval accuracy over all **{TOTAL_PATCHES:,} real patches** "
        "using **leave-one-out kNN majority voting** (no LLM — pure vector retrieval). "
        f"For each of the {TOTAL_PATCHES:,} patches: query by features → majority vote of top-K neighbours → compare to ground truth."
    )

    k_col, btn_col = st.columns([3, 1])
    with k_col:
        top_k_eval = st.radio(
            "Top-K neighbours for majority vote:",
            options=[1, 3, 5, 7, 9, 11],
            index=2,   # default = 5
            horizontal=True,
            key="top_k_radio",
            help="Odd values only to avoid ties in majority voting",
        )
    with btn_col:
        st.markdown("<br>", unsafe_allow_html=True)
        run_eval = st.button("▶ Run Evaluation", type="primary", key="btn_eval")

    def _run_evaluation(top_k: int):
        from src.evaluator import evaluate_retrieval
        from src.vector_store import CropRAGVectorStore
        db_dir = os.getenv("CHROMA_DB_DIR", "./data/chromadb")
        store  = CropRAGVectorStore(persist_dir=db_dir)
        return evaluate_retrieval(
            store=store,
            features_path="./data/processed/features.npy",
            labels_path="./data/processed/labels.npy",
            metadata_path="./data/processed/metadata.json",
            top_k=top_k,
        )

    if run_eval:
        # Clear previous results so stale K=5 results don't linger
        st.session_state.pop("eval_results", None)
        st.session_state.pop("eval_k", None)

        prog_bar  = st.progress(0, text="Evaluating patches…")
        with st.spinner(f"Running leave-one-out evaluation with K={top_k_eval}…"):
            eval_results = _run_evaluation(top_k_eval)
        prog_bar.progress(1.0, text="Done!")

        st.session_state["eval_results"] = eval_results
        st.session_state["eval_k"] = top_k_eval

    # ── Show results ────────────────────────────────────────────────────────
    if "eval_results" in st.session_state:
        res   = st.session_state["eval_results"]
        used_k = st.session_state.get("eval_k", "?")

        st.divider()
        st.caption(f"Results for K = {used_k}")

        # Top-level metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall Accuracy",   f"{res['overall_accuracy']:.1%}")
        m2.metric("Mean Confidence",    f"{res['mean_confidence']:.1%}")
        m3.metric("Patches Evaluated",  res["n_patches"])
        m4.metric("Top-K Used",         res["top_k"])

        st.divider()

        # ── Confusion Matrix ─────────────────────────────────────────────
        st.markdown("#### 🔲 Confusion Matrix")
        import plotly.figure_factory as ff
        import plotly.graph_objects as go

        cm        = res["confusion_matrix"]
        cls_names = [f"[{c}]\n{n[:14]}" for c, n in
                     zip(res["unique_classes"], res["class_names"])]

        # Row-normalise for percentage view
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_pct = cm_norm / row_sums * 100

        fig_cm = go.Figure(data=go.Heatmap(
            z=cm_pct,
            x=cls_names,
            y=cls_names,
            text=[[f"{cm[i][j]}<br>({cm_pct[i][j]:.0f}%)"
                   for j in range(len(cls_names))]
                  for i in range(len(cls_names))],
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale=[
                [0.0,  "#f0fdf4"],
                [0.3,  "#86efac"],
                [0.6,  "#22c55e"],
                [0.85, "#15803d"],
                [1.0,  "#14532d"],
            ],
            showscale=True,
            colorbar=dict(title="% correct", ticksuffix="%"),
            zmin=0, zmax=100,
        ))
        fig_cm.update_layout(
            title="Predicted (x-axis) vs True (y-axis) — row-normalised %",
            xaxis_title="Predicted Class",
            yaxis_title="True Class",
            height=520,
            plot_bgcolor="#f0f7f0",
            paper_bgcolor="#f0f7f0",
            font=dict(color="#1b4332"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        # ── Per-class bar chart ──────────────────────────────────────────
        st.markdown("#### 📊 Per-Class Accuracy & Confidence")

        cls_ids   = res["unique_classes"]
        cls_names_short = [f"[{c}] {res['class_names'][i][:18]}"
                           for i, c in enumerate(cls_ids)]
        acc_vals  = [res["per_class_accuracy"][c] * 100 for c in cls_ids]
        conf_vals = [res["per_class_conf"][c] * 100      for c in cls_ids]
        counts    = [res["per_class_counts"][c]           for c in cls_ids]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            name="Accuracy %",
            x=cls_names_short,
            y=acc_vals,
            marker_color="#2d6a4f",
            text=[f"{v:.0f}%" for v in acc_vals],
            textposition="outside",
        ))
        fig_bar.add_trace(go.Bar(
            name="Confidence %",
            x=cls_names_short,
            y=conf_vals,
            marker_color="#95d5b2",
            text=[f"{v:.0f}%" for v in conf_vals],
            textposition="outside",
        ))
        fig_bar.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 115], title="Percent (%)"),
            xaxis_tickangle=-35,
            height=420,
            legend=dict(orientation="h", y=1.08),
            plot_bgcolor="#f0f7f0",
            paper_bgcolor="#f0f7f0",
            font=dict(color="#1b4332"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── Classification report table ──────────────────────────────────
        st.markdown("#### 📋 Precision · Recall · F1 per Class")

        report     = res["report"]
        table_rows = []
        for cls_id, cls_name in zip(res["unique_classes"], res["class_names"]):
            row = report.get(cls_name, {})
            count = res["per_class_counts"][cls_id]
            table_rows.append({
                "IGBP": cls_id,
                "Class Name":  cls_name,
                "Patches":     count,
                "Accuracy":    f"{res['per_class_accuracy'][cls_id]:.1%}",
                "Precision":   f"{row.get('precision', 0):.1%}",
                "Recall":      f"{row.get('recall', 0):.1%}",
                "F1-Score":    f"{row.get('f1-score', 0):.1%}",
                "Confidence":  f"{res['per_class_conf'][cls_id]:.1%}",
            })

        df = pd.DataFrame(table_rows).set_index("IGBP")

        def _highlight(v):
            try:
                if isinstance(v, str) and v.endswith("%") and float(v[:-1]) >= 70:
                    return "background-color:#d8f3dc;color:#1b4332;font-weight:600"
            except ValueError:
                pass
            return ""

        st.dataframe(
            df.style
              .map(_highlight)
              .set_properties(**{"text-align": "center"}),
            use_container_width=True,
            height=380,
        )

        # ── Confidence histogram ─────────────────────────────────────────
        st.markdown("#### 📉 Retrieval Confidence Distribution")
        conf_arr = np.array(res["confidences"])

        fig_hist = go.Figure(go.Histogram(
            x=conf_arr,
            nbinsx=40,
            marker_color="#52b788",
            marker_line_color="#1b4332",
            marker_line_width=0.8,
        ))
        fig_hist.add_vline(
            x=float(conf_arr.mean()),
            line_dash="dash", line_color="#1b4332",
            annotation_text=f"Mean: {conf_arr.mean():.1%}",
            annotation_position="top right",
        )
        fig_hist.update_layout(
            xaxis_title="Cosine Similarity (confidence)",
            yaxis_title="Number of patches",
            height=320,
            plot_bgcolor="#f0f7f0",
            paper_bgcolor="#f0f7f0",
            font=dict(color="#1b4332"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    else:
        st.info(f"👆 Click **Run Evaluation** to evaluate all {TOTAL_PATCHES:,} patches. Takes ~1-2 minutes.")

        # Dataset stats preview
        st.divider()
        st.markdown("#### 📦 Dataset Overview")
        df_cls = pd.DataFrame([
            {
                "IGBP": k,
                "Class": v[0],
                "Patches": v[1],
                "Share": f"{v[1]/TOTAL_PATCHES*100:.1f}%",
                "Type": "🌾 Crop" if k in (12, 14) else "🌿 Other",
            }
            for k, v in sorted(REAL_CLASS_DIST.items(), key=lambda x: -x[1][1])
        ]).set_index("IGBP")
        st.dataframe(df_cls, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 4 — Knowledge browser
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Crop & Land Cover Knowledge Base")

    from src.knowledge_base import IGBP_KNOWLEDGE, SAR_KNOWLEDGE, VEGETATION_INDEX_KNOWLEDGE
    from src.utils import igbp_color_map

    colors = igbp_color_map()

    mode = st.radio(
        "Knowledge tier:",
        ["🌿 IGBP Land Cover Classes", "📡 SAR Backscatter Reference", "🌱 Vegetation Index Guide"],
        horizontal=True,
    )

    if mode == "🌿 IGBP Land Cover Classes":
        for cls_id in sorted(IGBP_KNOWLEDGE.keys()):
            info  = IGBP_KNOWLEDGE[cls_id]
            color = colors.get(cls_id, "#cccccc")
            in_db = cls_id in REAL_CLASS_DIST
            count_str = (
                f" · **{REAL_CLASS_DIST[cls_id][1]} patches** in dataset"
                if in_db else " · *not in current dataset*"
            )
            is_crop = cls_id in (12, 14)
            label   = f"{'🌾 ' if is_crop else '🌿 '}Class {cls_id} — {info['title']}{count_str}"
            with st.expander(label, expanded=is_crop):
                st.markdown(info["description"])
                st.markdown(
                    f'<div style="width:24px;height:24px;background:{color};'
                    f'border-radius:4px;display:inline-block;border:1px solid #52b788"></div>'
                    f'&nbsp; Map colour: <code>{color}</code>',
                    unsafe_allow_html=True,
                )

    elif mode == "📡 SAR Backscatter Reference":
        for doc in SAR_KNOWLEDGE:
            with st.expander(f"📡 {doc['title']}"):
                st.markdown(doc["content"])

    else:
        for doc in VEGETATION_INDEX_KNOWLEDGE:
            with st.expander(f"🌱 {doc['title']}"):
                st.markdown(doc["content"])

# ─── Footer ──────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "🌾 CropRAG · Multimodal RAG for Agricultural Crop Classification · "
    f"Planetary Computer · Sentinel-1 RTC + Sentinel-2 L2A · {TOTAL_PATCHES:,} patches · Global coverage · "
    "Groq llama-3.3-70b-versatile + LangChain + ChromaDB"
)
