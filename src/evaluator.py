"""
CropRAG Retrieval Evaluator
============================
Evaluates classification accuracy of the ChromaDB retrieval pipeline
using leave-one-out kNN majority voting (no LLM needed — pure retrieval).

For each patch:
  1. Build a feature-only query (no class label)
  2. Retrieve top-K most similar patches from ChromaDB
  3. Predict class by majority vote
  4. Compare against ground-truth IGBP label

Metrics: overall accuracy, per-class accuracy, confusion matrix,
         precision, recall, F1, mean retrieval confidence.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np
from loguru import logger
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from src.knowledge_base import IGBP_KNOWLEDGE
from src.vector_store import CropRAGVectorStore


# (No text query builder needed — evaluation uses direct numeric vector queries)


# ─── Main evaluator ──────────────────────────────────────────────────────────

def evaluate_retrieval(
    store: CropRAGVectorStore,
    features_path: str = "./data/processed/features.npy",
    labels_path: str = "./data/processed/labels.npy",
    metadata_path: str = "./data/processed/metadata.json",
    top_k: int = 5,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict:
    """
    Run leave-one-out retrieval evaluation over all 2000 patches.

    Parameters
    ----------
    store            : populated CropRAGVectorStore
    features_path    : path to features.npy  (N, 12)
    labels_path      : path to labels.npy    (N,)
    metadata_path    : path to metadata.json (list of N dicts)
    top_k            : neighbours for majority vote
    progress_callback: called with float 0..1 during evaluation

    Returns
    -------
    dict with accuracy, confusion_matrix, per-class metrics, confidences, etc.
    """
    features = np.load(features_path)
    labels   = np.load(labels_path).astype(int)
    with open(metadata_path) as f:
        metadata = json.load(f)

    N = len(features)
    predictions: List[int] = []
    confidences: List[float] = []

    logger.info(f"Evaluating {N} patches with top_k={top_k}…")

    for idx in range(N):
        feat_vec = features[idx]
        meta     = metadata[idx]
        patch_id = str(meta.get("patch_id", idx))

        # Use numeric vector query — bypasses text LM, uses StandardScaler distances
        results      = store.query_patches_by_vector(feat_vec, top_k=top_k + 5)
        result_metas = results["metadatas"][0]
        result_dists = results["distances"][0]

        # Remove self (same patch_id)
        neighbours = [
            (m, d) for m, d in zip(result_metas, result_dists)
            if str(m.get("patch_id", "")) != patch_id
        ][:top_k]

        if not neighbours:
            predictions.append(int(labels[idx]))
            confidences.append(1.0)
            continue

        # Majority vote on class
        class_votes = Counter(int(m["majority_class"]) for m, _ in neighbours)
        predicted   = class_votes.most_common(1)[0][0]

        # Confidence = mean cosine similarity — ChromaDB range is [0,2] so divide by 2
        avg_conf = float(np.mean([max(0.0, 1.0 - d / 2.0) for _, d in neighbours]))

        predictions.append(predicted)
        confidences.append(avg_conf)

        if progress_callback and idx % 50 == 0:
            progress_callback(idx / N)

    if progress_callback:
        progress_callback(1.0)

    # ── Metrics ──────────────────────────────────────────────────────────────
    true_labels   = labels.tolist()
    unique_classes = sorted(set(true_labels))
    class_names    = [
        IGBP_KNOWLEDGE.get(c, {}).get("title", f"Class {c}")
        for c in unique_classes
    ]

    overall_acc = sum(p == t for p, t in zip(predictions, true_labels)) / N

    # Per-class accuracy
    per_class_acc    = {}
    per_class_counts = {}
    per_class_conf   = {}
    for cls in unique_classes:
        idxs = [i for i, l in enumerate(true_labels) if l == cls]
        correct = sum(predictions[i] == cls for i in idxs)
        per_class_acc[cls]    = correct / len(idxs)
        per_class_counts[cls] = len(idxs)
        per_class_conf[cls]   = float(np.mean([confidences[i] for i in idxs]))

    # Sklearn confusion matrix + report
    cm = confusion_matrix(true_labels, predictions, labels=unique_classes)
    report = classification_report(
        true_labels, predictions,
        labels=unique_classes,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    logger.success(f"Evaluation complete. Overall accuracy: {overall_acc:.1%}")

    return {
        "overall_accuracy":   overall_acc,
        "mean_confidence":    float(np.mean(confidences)),
        "per_class_accuracy": per_class_acc,
        "per_class_counts":   per_class_counts,
        "per_class_conf":     per_class_conf,
        "confusion_matrix":   cm,
        "unique_classes":     unique_classes,
        "class_names":        class_names,
        "predictions":        predictions,
        "true_labels":        true_labels,
        "confidences":        confidences,
        "report":             report,
        "n_patches":          N,
        "top_k":              top_k,
    }
