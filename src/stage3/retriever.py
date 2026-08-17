from __future__ import annotations

from typing import Any, Callable

import numpy as np

from src.stage3.dense import DenseIndex
from src.stage3.fusion import id_query_weights, looks_like_id_query, ranks_from_scores, rrf_fuse
from src.stage3.rerank import rerank_indices
from src.stage3.sparse import CharNgramBM25

EncodeFn = Callable[[list[str]], np.ndarray]


def _strip_breadcrumb(text: str) -> str:
    if text.startswith("<!--"):
        nl = text.find("\n")
        if nl != -1:
            return text[nl + 1 :]
    return text


class EvidenceRetriever:
    """Hybrid retrieval over Stage 2 chunks. Returns citations, not answers."""

    def __init__(self, encode_fn: EncodeFn | None = None, rrf_k: int = 60, use_qdrant: bool = True):
        self.encode_fn = encode_fn
        self.rrf_k = rrf_k
        self.use_qdrant = use_qdrant
        self.sparse = CharNgramBM25()
        self.chunks: list[dict[str, Any]] = []
        self.dense_index: DenseIndex | None = None

    def index(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = list(chunks)
        bodies = [_strip_breadcrumb(c.get("text") or "") for c in self.chunks]
        self.sparse.fit(bodies)
        self.dense_index = None
        if self.encode_fn is not None and bodies:
            mat = np.asarray(self.encode_fn(bodies), dtype=np.float32)
            self.dense_index = DenseIndex(mat.shape[1], use_qdrant=self.use_qdrant)
            self.dense_index.upsert(mat)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        sw, dw = id_query_weights(query)
        sparse_scores = self.sparse.scores(query)
        sparse_ranks = ranks_from_scores(sparse_scores)

        dense_scores = [0.0] * len(self.chunks)
        dense_ranks = [0] * len(self.chunks)
        if self.dense_index is not None and self.encode_fn is not None:
            qv = np.asarray(self.encode_fn([query]), dtype=np.float32)
            dense_scores = self.dense_index.scores(qv)
            dense_ranks = ranks_from_scores(dense_scores)

        fused = rrf_fuse(
            sparse_ranks,
            dense_ranks,
            k=self.rrf_k,
            sparse_weight=sw,
            dense_weight=dw,
        )
        order = rerank_indices(
            fused,
            dense_scores,
            pool=20,
            skip=looks_like_id_query(query) or self.dense_index is None,
        )
        hits: list[dict[str, Any]] = []
        for i in order[:top_k]:
            if fused[i] <= 0:
                continue
            c = self.chunks[i]
            hits.append(
                {
                    "evidence_text": c.get("text") or "",
                    "doc_id": c.get("doc_id"),
                    "document_type": c.get("document_type"),
                    "page": c.get("page"),
                    "score": round(float(fused[i]), 6),
                }
            )
        return hits
