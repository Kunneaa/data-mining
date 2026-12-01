"""Label-free candidate ordering and child-training-only references for R42."""

import unicodedata

import numpy as np

REF_COUNT = 4


def reference_order(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity descending; ties use ascending global row index (paper ID order)."""
    unit = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    return np.argsort(-(unit @ unit.T), axis=1, stable=True).astype(np.int32)


def title_groups(titles: list[str]) -> np.ndarray:
    """Canonical Unicode, case-folded title keys with consecutive whitespace collapsed."""
    normalized = [
        " ".join(unicodedata.normalize("NFKC", title).casefold().split()) for title in titles
    ]
    _, groups = np.unique(normalized, return_inverse=True)
    return groups


def fold_references(order: np.ndarray, groups: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Select four references for each query using only this child model's training indices."""
    allowed = np.zeros(len(groups), dtype=bool)
    allowed[train] = True
    references = np.empty((len(groups), REF_COUNT), dtype=np.int32)
    for i, ranked in enumerate(order):
        eligible = allowed[ranked] & (groups[ranked] != groups[i])
        closest = ranked[eligible][:REF_COUNT]
        if not closest.size:
            raise ValueError(f"R42: query row {i} has no non-duplicate training reference")
        references[i] = closest[0]
        references[i, : len(closest)] = closest
    return references
