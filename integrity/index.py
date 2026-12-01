"""FAISS vector index with owner-aware search (self-match exclusion)."""

from __future__ import annotations

from collections import Counter

import faiss
import numpy as np


class VectorIndex:
    """Inner-product index over normalised vectors (inner product == cosine).

    Every row has an owner (a document id). ``search`` can exclude rows owned
    by a given document. It over-fetches by the number of rows that owner holds,
    which guarantees ``k`` foreign neighbours whenever that many exist.
    """

    def __init__(self, dim: int, kind: str = "flat", hnsw_m: int = 32, ef_search: int = 128):
        if kind == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = ef_search
        else:
            raise ValueError(f"Unknown index kind '{kind}' (use 'flat' or 'hnsw')")
        self.owners: list[str] = []
        self.payload: list[object] = []
        self._owner_counts: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self.owners)

    def add(self, vectors: np.ndarray, owners: list[str], payload: list[object]) -> None:
        if len(vectors) == 0:
            return
        if not (len(vectors) == len(owners) == len(payload)):
            raise ValueError("vectors, owners and payload must have equal length")
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.owners.extend(owners)
        self.payload.extend(payload)
        self._owner_counts.update(owners)

    def search(self, queries: np.ndarray, k: int,
               exclude_owner: str | None = None) -> list[list[tuple[int, float]]]:
        """Return, for each query row, up to k (row_id, cosine) pairs, best first."""
        if len(self) == 0 or len(queries) == 0:
            return [[] for _ in range(len(queries))]
        extra = self._owner_counts.get(exclude_owner, 0) if exclude_owner else 0
        fetch = min(len(self), k + extra)
        scores, ids = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), fetch)
        results = []
        for row_scores, row_ids in zip(scores, ids):
            hits = [(int(i), float(s)) for i, s in zip(row_ids, row_scores)
                    if i >= 0 and self.owners[i] != exclude_owner]
            results.append(hits[:k])
        return results
