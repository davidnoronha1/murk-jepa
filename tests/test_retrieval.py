import faiss
import numpy as np

from murkjepa.eval.retrieval import build_index, recall_at_k


def embeddings(rng, n):
    x = rng.standard_normal((n, 32), dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_identity_retrieval_and_empty_labels():
    db = embeddings(np.random.default_rng(42), 8)
    assert isinstance(build_index(db), faiss.IndexFlatIP)
    positives = [{i} for i in range(len(db))]
    positives[4] = set()
    assert recall_at_k(db, db, positives) == {1: 1., 5: 1., 10: 1., "n_valid": 7}
    assert recall_at_k(db[:1], db, [set()]) == {1: 0., 5: 0., 10: 0., "n_valid": 0}


def test_random_retrieval_near_chance():
    rng = np.random.default_rng(65)
    q, db = embeddings(rng, 1200), embeddings(rng, 100)
    positives = [{i % len(db)} for i in range(len(q))]
    result = recall_at_k(q, db, positives)
    for k in (1, 5, 10):
        p = k / len(db)
        assert abs(result[k] - p) < 4 * np.sqrt(p * (1 - p) / len(q))
