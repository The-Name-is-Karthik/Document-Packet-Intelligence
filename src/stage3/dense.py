from __future__ import annotations

from typing import Any

import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    _HAS_QDRANT = True
except Exception:
    _HAS_QDRANT = False


class DenseIndex:
    """Packet-scale dense store. Prefers Qdrant :memory:, falls back to numpy cosine."""

    def __init__(self, dim: int, use_qdrant: bool = True):
        self.dim = dim
        self.mat: np.ndarray | None = None
        self.client = None
        self.collection = "chunks"
        if use_qdrant and _HAS_QDRANT:
            self.client = QdrantClient(":memory:")
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.clip(norms, 1e-8, None)
        self.mat = vectors
        if self.client is not None:
            points = [
                PointStruct(id=i, vector=vectors[i].tolist())
                for i in range(len(vectors))
            ]
            self.client.upsert(collection_name=self.collection, points=points)

    def scores(self, query: np.ndarray) -> list[float]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        if self.mat is None:
            return []
        if self.client is not None:
            n = len(self.mat)
            hits = self.client.query_points(
                collection_name=self.collection,
                query=q.tolist(),
                limit=n,
            ).points
            out = [0.0] * n
            for h in hits:
                out[int(h.id)] = float(h.score)
            return out
        return (self.mat @ q).tolist()
