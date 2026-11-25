"""Exact inner-product retrieval for L2-normalised descriptors."""

from collections.abc import Sequence

import faiss
import numpy as np


def build_index(db: np.ndarray) -> faiss.IndexFlatIP:
    vectors = np.ascontiguousarray(db, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def recall_at_k(query: np.ndarray, db: np.ndarray, positives: list[set[int]],
                ks: Sequence[int] = (1, 5, 10)) -> dict[int | str, float | int]:
    """Fraction of labelled queries retrieving any positive among the first k."""
    if len(query) != len(positives):
        raise ValueError("Expected one set of positives per query")
    if any(k < 1 for k in ks):
        raise ValueError("Recall cutoffs must be positive")
    valid = [i for i, labels in enumerate(positives) if labels]
    result: dict[int | str, float | int] = {k: 0.0 for k in ks}
    result["n_valid"] = len(valid)
    if not valid or not len(db) or not len(ks):
        return result
    index = build_index(db)
    _, ranks = index.search(np.ascontiguousarray(query[valid], dtype=np.float32),
                            min(max(ks), len(db)))
    for k in ks:
        hits = sum(not positives[i].isdisjoint(row[:k]) for i, row in zip(valid, ranks))
        result[k] = hits / len(valid)
    return result
