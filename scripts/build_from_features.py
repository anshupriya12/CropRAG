"""
Build ChromaDB from Extracted Features
=======================================
Reads pre-extracted features.npy / labels.npy / metadata.json
(produced by scripts/fetch_pc_data.py from Microsoft Planetary Computer)
and populates ChromaDB from scratch.

Usage:
    python scripts/build_from_features.py [--force] [--batch-size 64]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from src.vector_store import CropRAGVectorStore


def parse_args():
    p = argparse.ArgumentParser(description="Build ChromaDB from Planetary Computer numpy arrays.")
    p.add_argument("--force",       action="store_true", help="Wipe and rebuild collections.")
    p.add_argument("--batch-size",  type=int, default=64, help="Upsert batch size.")
    p.add_argument("--features",    type=str, default="./data/processed/features.npy")
    p.add_argument("--labels",      type=str, default="./data/processed/labels.npy")
    p.add_argument("--metadata",    type=str, default="./data/processed/metadata.json")
    p.add_argument("--db-dir",      type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    db_dir    = args.db_dir or os.getenv("CHROMA_DB_DIR", "./data/chromadb")
    emb_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    logger.info("═" * 60)
    logger.info("  CropRAG — Build from Real SEN12MS Features")
    logger.info("═" * 60)
    logger.info(f"  features  : {args.features}")
    logger.info(f"  labels    : {args.labels}")
    logger.info(f"  metadata  : {args.metadata}")
    logger.info(f"  ChromaDB  : {db_dir}")
    logger.info(f"  Embedding : {emb_model}")
    logger.info(f"  Force     : {args.force}")
    logger.info("═" * 60)

    store = CropRAGVectorStore(persist_dir=db_dir, embedding_model=emb_model)

    logger.info("Step 1/2 — Building knowledge collection…")
    store.build_knowledge_collection(force=args.force)

    logger.info("Step 2/2 — Building patch collection from numpy arrays…")
    store.build_from_numpy(
        features_path=args.features,
        labels_path=args.labels,
        metadata_path=args.metadata,
        batch_size=args.batch_size,
        force=args.force,
    )

    stats = store.stats()
    logger.success("Build complete.")
    logger.success(f"  Patch documents  : {stats['patch_count']}")
    logger.success(f"  Knowledge docs   : {stats['knowledge_count']}")


if __name__ == "__main__":
    main()
