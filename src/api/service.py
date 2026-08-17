from __future__ import annotations

from typing import Any

import numpy as np

from src.ingestion.pdf import pdf_to_pages
from src.stage1.pass2_slm import Pass2SeamClassifier
from src.stage1.pipeline import Stage1Pipeline
from src.stage2.pipeline import Stage2Pipeline
from src.stage3.retriever import EvidenceRetriever


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays so FastAPI/Pydantic can JSON-serialize."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


class PacketService:
    """Lazy-loaded Stage1–3 for the API. One in-memory packet index at a time."""

    def __init__(self):
        self._s1: Stage1Pipeline | None = None
        self._s2: Stage2Pipeline | None = None
        self._retriever: EvidenceRetriever | None = None
        self.last_meta: dict[str, Any] = {}

    def _ensure(self, regime: str = "SHORT", pass2: bool = False) -> None:
        if self._s1 is None or self._s1.regime != regime.upper() or bool(self._s1.pass2) != pass2:
            self._s1 = Stage1Pipeline(regime=regime, pass2=pass2)
            self._s2 = Stage2Pipeline(self._s1.classifier.extractor)
            encode = self._make_encode()
            self._retriever = EvidenceRetriever(encode_fn=encode, use_qdrant=True)

    def _make_encode(self):
        extractor = self._s1.classifier.extractor

        def encode(texts: list[str]) -> np.ndarray:
            return np.asarray(
                extractor.text_model.encode(
                    texts,
                    batch_size=8,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )

        return encode

    def process_pages(
        self,
        pages: list[dict[str, Any]],
        *,
        regime: str = "SHORT",
        pass2: bool = False,
        stream_id: str = "api",
    ) -> dict[str, Any]:
        self._ensure(regime=regime, pass2=pass2)
        assert self._s1 and self._s2 and self._retriever
        normalized = []
        ordered = sorted(pages, key=lambda x: int(x.get("position") or 0))
        for i, p in enumerate(ordered):
            raw_label = p.get("label")
            if raw_label is None:
                raw_label = 1 if i == 0 else 0
            normalized.append(
                {
                    "stream_id": stream_id,
                    "position": int(p.get("position") or (i + 1)),
                    "text": p.get("text") or "",
                    "label": int(raw_label),
                    "image": p.get("image"),
                }
            )
        raw = self._s1.process_stream(normalized)
        type_slm = None
        if self._s1.pass2:
            if self._s1.pass2_clf is None:
                self._s1.pass2_clf = Pass2SeamClassifier(
                    n_tokens=self._s1.cfg.stage1.tail_tokens,
                    low=self._s1.cfg.stage1.pass2_low,
                    high=self._s1.cfg.stage1.pass2_high,
                )
            type_slm = self._s1.pass2_clf
        structured = self._s2.structure(normalized, raw, type_slm=type_slm)
        self._retriever.index(structured["chunks"])
        docs = []
        for d in structured["documents"]:
            docs.append(
                {
                    "doc_id": d["doc_id"],
                    "page_span": [int(d["page_span"][0]), int(d["page_span"][1])],
                    "positions": [int(x) for x in d["positions"]],
                    "n_pages": int(d["n_pages"]),
                    "document_type": d.get("document_type"),
                    "type_confidence": float(d["type_confidence"])
                    if d.get("type_confidence") is not None
                    else None,
                    "split_confidence": float(d["split_confidence"])
                    if d.get("split_confidence") is not None
                    else None,
                    "merged": bool(d.get("merged")),
                }
            )
        chunks = []
        for c in structured["chunks"]:
            chunks.append(
                {
                    "doc_id": c.get("doc_id"),
                    "document_type": c.get("document_type"),
                    "page": int(c["page"]) if c.get("page") is not None else None,
                    "is_table": bool(c.get("is_table")),
                    "text": c.get("text") or "",
                }
            )
        self.last_meta = {
            "stream_id": stream_id,
            "n_pages": int(len(normalized)),
            "n_docs": int(len(docs)),
            "n_chunks": int(structured["n_chunks"]),
            "n_pass2": int(raw.get("n_pass2", 0) or 0),
            "latency_ms_per_pair": float(raw["latency_ms_per_pair"])
            if raw.get("latency_ms_per_pair") is not None
            else None,
        }
        return _jsonable(
            {
                **self.last_meta,
                "documents": docs,
                "chunks": chunks,
                "boundaries": [int(b) for b in raw["boundaries"]],
                "probs": [round(float(p), 4) for p in raw["probs"]],
            }
        )

    def process_pdf(
        self,
        path: str,
        *,
        regime: str = "SHORT",
        pass2: bool = False,
        stream_id: str | None = None,
    ) -> dict[str, Any]:
        pages = pdf_to_pages(path, stream_id=stream_id)
        return self.process_pages(pages, regime=regime, pass2=pass2, stream_id=pages[0]["stream_id"])

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self._retriever is None or not self._retriever.chunks:
            return []
        return _jsonable(self._retriever.search(query, top_k=top_k))


_service: PacketService | None = None


def get_service() -> PacketService:
    global _service
    if _service is None:
        _service = PacketService()
    return _service
