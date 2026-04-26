# CropRAG — Full Pipeline Flowchart

> Open this file in VS Code and press **Ctrl + Shift + V** to see the rendered diagram.
> Also renders on GitHub automatically.

---

## Phase 1 — Offline Build  *(run once to populate the database)*

```mermaid
flowchart TD
    classDef source   fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef process  fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef store    fill:#fef9c3,stroke:#ca8a04,color:#713f12
    classDef model    fill:#ede9fe,stroke:#7c3aed,color:#3b0764

    subgraph SRC ["🛰️  Data Acquisition"]
        PC["Microsoft Planetary Computer\n─────────────────────────\nSentinel-1 RTC  →  VV, VH bands\nSentinel-2 L2A  →  B02 B03 B04 B08 B11 B12\nDate range: 2022 – 2024  |  Cloud < 30 %\n~295 patches × 17 IGBP classes  =  ~5000 total"]:::source
        MK["Mock Generator\n─────────────────────────\nGaussian stats per IGBP class\nNo internet — offline testing\nCrop classes 12 & 14 oversampled 3×"]:::source
    end

    FE["🔬  Feature Extraction  (per 64×64 patch)\n──────────────────────────────────────────────\nS1: linear power → 10·log₁₀ → dB  |  VV clipped [−35, +5]  VH clipped [−45, 0]\nS2: DN ÷ 10 000 → reflectance [0, 1]\n\nFeat 0  NDVI        = (NIR − Red) / (NIR + Red)\nFeat 1  EVI         = 2.5·(NIR − Red) / (NIR + 6R − 7.5B + 1)\nFeat 2  NDWI        = (Green − NIR) / (Green + NIR)\nFeat 3  VV_mean     dB\nFeat 4  VH_mean     dB\nFeat 5  VV/VH ratio linear, clipped [0, 50]\nFeat 6  Blue mean   S2 B02\nFeat 7  Green mean  S2 B03\nFeat 8  Red mean    S2 B04\nFeat 9  NIR mean    S2 B08\nFeat 10 SWIR1 mean  S2 B11\nFeat 11 SWIR2 mean  S2 B12"]:::process

    NP["📁  Numpy / JSON  (data/processed/)\n────────────────────────────────────\nfeatures.npy   shape (N, 12)  float32\nlabels.npy     shape (N,)    int32   ← IGBP class 1–17\nmetadata.json  N dicts  scene_id, patch_id, season …"]:::store

    SC["📐  StandardScaler\n───────────────────────\nFit on all N feature rows\nStores mean_ and scale_\nSaved → data/processed/scaler.pkl\nZero-centres each feature dim"]:::process

    subgraph KB_SRC ["📚  Knowledge Base  (hard-coded in src/knowledge_base.py)"]
        K1["17 IGBP class descriptions"]:::store
        K2["4 SAR backscatter rules\n(VV/VH by crop growth stage)"]:::store
        K3["4 Vegetation index guides\n(NDVI / EVI / NDWI / SAVI)"]:::store
        K4["17 numeric feature profiles\n(exact dB & NDVI ranges per class)"]:::store
    end

    ST["🤖  SentenceTransformer\nall-MiniLM-L6-v2\nText → 384-dim dense vectors"]:::model

    subgraph CHROMA ["🗄️  ChromaDB  (data/chromadb/)  — two collections"]
        C1["croprag_patches\n─────────────────────────────\n4 992 documents\nEmbedding: 12-dim scaled vector\n(stored directly — NO text LM)\nIndex: HNSW cosine\nMetadata: class, NDVI, VV, VH …"]:::store
        C2["croprag_knowledge\n─────────────────────────────\n42 documents\nEmbedding: 384-dim SentenceTransformer\nIndex: HNSW cosine\nMetadata: source, class_id"]:::store
    end

    PC  -->  FE
    MK  -->  FE
    FE  -->  NP
    NP  -->  SC
    SC  -->|"scaled 12-dim vectors\n stored as embeddings"| C1
    NP  -->|"text descriptions\n stored as documents"| C1
    K1 & K2 & K3 & K4 --> ST --> C2
```

---

## Phase 2 — Online Query Pipeline  *(per user question)*

```mermaid
flowchart TD
    classDef input    fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef parse    fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef retrieve fill:#fef9c3,stroke:#ca8a04,color:#713f12
    classDef llm      fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef output   fill:#fce7f3,stroke:#db2777,color:#831843
    classDef db       fill:#f1f5f9,stroke:#64748b,color:#1e293b

    UI_IN["🖥️  Streamlit Input\n────────────────────────────────────\nMode A — Text query\n  e.g.  'What crop has NDVI 0.72 and VH −14 dB?'\nMode B — Feature sliders\n  NDVI, EVI, NDWI, VV, VH controls"]:::input

    PARSE["🔍  Query Parser\n────────────────────────────────────────────────────────\nRegex extracts numeric values from text\n  ndvi, evi, ndwi, vv, vh, nir, swir\nKeyword scan → IGBP class ID  (cropland→12, forest→2…)\nBuilds: 12-dim feature vector  +  specified_mask\nFills missing dims with scaler.mean_  (→ 0 in scaled space)"]:::parse

    ROUTE{"Query\nRouting"}:::parse

    RA["Case A\n≥ 2 numeric values found\nWeighted cosine\n+ optional class\n  WHERE filter"]:::parse
    RB["Case B\n1 value + class keyword\nWeighted cosine\n+ class WHERE filter"]:::parse
    RC["Case C\nClass keyword only\nDataset-mean vector\n+ class WHERE filter"]:::parse
    RD["Case D\nNothing parseable\nDataset-mean vector\nno filter"]:::parse

    PQ["🔎  Patch Retrieval  (croprag_patches)\n─────────────────────────────────────────────\nScale query vector with StandardScaler\nApply dimension weights:\n  specified dims  →  weight × 10\n  unspecified dims →  weight × 0.01\nANN search via HNSW cosine\nReturn Top-5 patches + distances"]:::retrieve

    KQ["🔎  Knowledge Retrieval  (croprag_knowledge)\n──────────────────────────────────────────────────\nEncode query with SentenceTransformer\nANN search via HNSW cosine\nReturn Top-3 knowledge documents"]:::retrieve

    C1[("croprag_patches\n4 992 vectors")]:::db
    C2[("croprag_knowledge\n42 docs")]:::db

    RR["🔀  Cross-Encoder Reranker\n──────────────────────────────────\ncross-encoder/ms-marco-MiniLM-L-6-v2\nScores (query, patch_doc) pairs\nReorders top-5 by relevance\nConfidence kept as cosine similarity"]:::retrieve

    CTX["📝  Context Builder\n────────────────────────────────────────────────────────────────\nPatch context  (one line per patch):\n  class · NDVI · VV dB · VH dB · scene_id · patch_id\nKnowledge context  (one snippet per doc):\n  SAR rules, NDVI thresholds, IGBP numeric profiles"]:::parse

    PROMPT["📋  RAG Prompt\n────────────────────────────────────\nSystem role: expert agricultural\n  remote sensing AI\nQuestion + Patch Context\n  + Knowledge Context\nStrict grounding instruction:\n  no hallucination"]:::llm

    LLM["🤖  Groq LLM\nllama-3.3-70b-versatile\ntemperature = 0.2\nUp to 3 retries on rate-limit"]:::llm

    ANS["✅  Structured Answer\n───────────────────────────────────────\n1. Prediction   IGBP class name + number\n2. Patch Evidence   NDVI / VV / VH from retrieved patches\n3. Knowledge Evidence   numeric thresholds cited\n4. Confidence   High / Medium / Low + reasoning\n5. Alternative Classes   how to distinguish them"]:::output

    UI_OUT["🖥️  Streamlit Output\n──────────────────────────────────\nFormatted answer\nCitation cards (class · NDVI · VV · VH)\nSimilarity % per patch\nRaw retrieved docs expander"]:::output

    UI_IN  --> PARSE --> ROUTE
    ROUTE  -->|"≥ 2 nums"| RA
    ROUTE  -->|"1 num + class"| RB
    ROUTE  -->|"class only"| RC
    ROUTE  -->|"nothing"| RD
    RA & RB & RC & RD --> PQ

    C1 -. "HNSW\n cosine" .-> PQ
    C2 -. "HNSW\n cosine" .-> KQ

    UI_IN  -->|"raw query text"| KQ
    PQ     --> RR --> CTX
    KQ     --> CTX
    CTX    --> PROMPT --> LLM --> ANS --> UI_OUT
```

---

## At-a-Glance Summary

| Stage | What happens | Key technology |
|---|---|---|
| **Data fetch** | Pull S-1 + S-2 patches from Planetary Computer | `pystac-client`, `rasterio` |
| **Feature extraction** | Compute NDVI/EVI/NDWI + SAR dB → 12-dim vector | `numpy` |
| **Scaler fit** | Zero-centre all 12 features across the dataset | `sklearn.StandardScaler` |
| **Patch ingestion** | Store scaled vectors directly as ChromaDB embeddings | `chromadb` |
| **Knowledge ingestion** | Embed 42 curated text docs with SentenceTransformer | `sentence-transformers` |
| **Query parsing** | Extract numbers + class keywords from free-text | `regex` |
| **Patch retrieval** | Weighted cosine: specified dims ×10, rest ×0.01 | ChromaDB HNSW |
| **Knowledge retrieval** | SentenceTransformer similarity on text | ChromaDB HNSW |
| **Reranking** | Cross-encoder reorders top-5 patches | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Generation** | Grounded answer with prediction + evidence + confidence | Groq `llama-3.3-70b-versatile` |
| **UI** | Interactive query + citation display | `streamlit` |
