# CropRAG 🌾
### Multimodal RAG System for Agricultural Crop Classification Q&A
**Dataset:** SEN12MS (Sentinel-1 SAR + Sentinel-2 Optical + MODIS land cover)

---

## Architecture

```
Phase 1 — Data Sources (SEN12MS)
  ├── Sentinel-1 SAR   → VV, VH backscatter (2 bands)
  ├── Sentinel-2 Opt.  → 13 spectral bands (B1-B12+B8a)
  └── MODIS LC         → IGBP 17-class labels

Phase 2 — Feature Extraction
  ├── SAR features      → VV_mean, VH_mean, VV/VH ratio  (dB, linear ratio)
  ├── Vegetation indices→ NDVI, EVI, NDWI
  ├── Optical bands     → Blue, Green, Red, NIR, SWIR1, SWIR2 (S2 reflectance)
  └── Fused vector      → 12-dim per patch

Phase 3 — Knowledge Base (ChromaDB)
  ├── Patch collection  → one doc per SEN12MS patch (embedded)
  └── Knowledge coll.   → IGBP descriptions + SAR/VI guides

Phase 4 — RAG Query Pipeline
  ├── Retriever         → ChromaDB cosine search (top-k)
  ├── Reranker          → cross-encoder/ms-marco-MiniLM-L-6-v2
  └── Generator         → Gemini 2.0 Flash via LangChain

Phase 5 — Streamlit UI
  ├── Text Q&A tab
  ├── Feature-slider tab
  └── Knowledge browser
```

## Quickstart

### 1. Clone & install
```bash
git clone <your-repo>
cd CropRAG
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.template .env
# Edit .env and add:
#   GOOGLE_API_KEY=your_key_here
#   SEN12MS_ROOT=./data/raw/SEN12MS
```

### 3. Download SEN12MS (spring subset only)
```bash
python scripts/download_sen12ms.py   # prints download instructions
```
Visit [https://mediatum.ub.tum.de/1474000](https://mediatum.ub.tum.de/1474000), accept the CC BY 4.0 license,
and download the `*_spring` archives (~95 GB total). Extract to `./data/raw/SEN12MS/`.

### 4. Build the vector store
```bash
# Start small (5 K patches) to verify the pipeline
python scripts/build_vector_store.py --max-patches 5000 --batch-size 16

# Full 20 K patches
python scripts/build_vector_store.py --max-patches 20000
```

### 5. Launch the Streamlit app
```bash
streamlit run app/streamlit_app.py
```

### 6. Explore in Jupyter
```
notebooks/01_data_exploration.ipynb      # visualise patches, class distribution
notebooks/02_feature_extraction_demo.ipynb  # features, PCA, RAG demo
```

---

## Project Structure
```
CropRAG/
├── app/
│   └── streamlit_app.py       Streamlit UI (3 tabs)
├── config/
│   └── config.yaml            Central configuration
├── data/
│   ├── raw/SEN12MS/           SEN12MS GeoTIFFs (you provide)
│   ├── processed/             Cached numpy arrays
│   └── chromadb/              ChromaDB persistence
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_feature_extraction_demo.ipynb
├── scripts/
│   ├── build_vector_store.py  One-time ingestion script
│   └── download_sen12ms.py    Download instructions
├── src/
│   ├── data_loader.py         SEN12MSLoader (generator-based)
│   ├── feature_extractor.py   NDVI/EVI/SAR feature computation
│   ├── knowledge_base.py      Curated crop/SAR text knowledge
│   ├── vector_store.py        ChromaDB builder & query API
│   ├── rag_pipeline.py        LangChain + Gemini RAG pipeline
│   └── utils.py               Shared helpers
├── .env.template              Copy → .env, add API keys
├── requirements.txt
└── README.md
```

---

## Feature Vector (12-dim)

| # | Feature | Source | Description |
|---|---------|--------|-------------|
| 0 | NDVI | S2 | (NIR−Red)/(NIR+Red) |
| 1 | EVI | S2 | 2.5·(NIR−Red)/(NIR+6R−7.5B+1) |
| 2 | NDWI | S2 | (Green−NIR)/(Green+NIR) |
| 3 | VV_mean | S1 | Mean VV backscatter (dB), clipped [−35, +5] |
| 4 | VH_mean | S1 | Mean VH backscatter (dB), clipped [−45, 0] |
| 5 | VV/VH ratio | S1 | Linear domain ratio, clipped [0, 50] |
| 6 | Blue mean | S2 | B02 spatial mean (reflectance 0–1) |
| 7 | Green mean | S2 | B03 spatial mean |
| 8 | Red mean | S2 | B04 spatial mean |
| 9 | NIR mean | S2 | B08 spatial mean |
| 10 | SWIR1 mean | S2 | B11 spatial mean |
| 11 | SWIR2 mean | S2 | B12 spatial mean |

---

## Memory Efficiency (4 GB GPU)

- `SEN12MSLoader.iter_patches()` is a **generator** — never loads all patches at once
- `batch_size=16–32` keeps GPU memory usage < 2 GB during embedding
- ChromaDB stores embeddings on disk — no full dataset in RAM at query time
- `all-MiniLM-L6-v2` (384-dim) is tiny and fast on CPU/GPU

---

## Key Classes & IGBP Labels

| IGBP ID | Class Name | Typical NDVI | VV (dB) |
|---------|-----------|-------------|---------|
| **12** | **Croplands** | 0.0→0.85 seasonal | −15 to −5 |
| **14** | **Cropland/NV Mosaic** | 0.2–0.6 mixed | −12 to −6 |
| 10 | Grasslands | 0.2–0.6 | −15 to −10 |
| 13 | Urban | < 0.2 | high VV |
| 17 | Water Bodies | < 0.0 | < −20 |

---

## Citation

If you use SEN12MS in your research, please cite:
```
Schmitt M., Hughes L.H., Qiu C., Zhu X.X. (2019).
SEN12MS — A Curated Dataset of Georeferenced Multi-Spectral Sentinel-1/2
Imagery for Deep Learning and Data Fusion.
ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences.
```
