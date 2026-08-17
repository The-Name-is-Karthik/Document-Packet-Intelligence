from __future__ import annotations

from typing import Any

from src.stage1.doc_classifier import DocTypeClassifier
from src.stage1.feature_extractor import FeatureExtractor
from src.stage1.merge import merge_same_type
from src.stage2.chunker import chunk_pages


class Stage2Pipeline:
    def __init__(self, extractor: FeatureExtractor, merge_max_join_p: float = 0.50):
        self.extractor = extractor
        self.types = DocTypeClassifier(extractor)
        self.merge_max_join_p = merge_max_join_p

    def structure(
        self,
        pages: list[dict[str, Any]],
        stage1: dict[str, Any],
        type_slm: Any | None = None,
    ) -> dict[str, Any]:
        pages = sorted(pages, key=lambda p: p["position"])
        by_pos = {p["position"]: p for p in pages}
        documents = [dict(d) for d in stage1.get("documents", [])]
        for doc in documents:
            root = by_pos[doc["positions"][0]]
            lab, conf = self.types.predict(root, slm=type_slm)
            doc["document_type"] = lab
            doc["type_confidence"] = conf
        documents = merge_same_type(
            documents,
            stage1.get("probs", []),
            pages,
            max_join_p=self.merge_max_join_p,
        )
        chunks: list[dict[str, Any]] = []
        for doc in documents:
            group = [by_pos[p] for p in doc["positions"] if p in by_pos]
            chunks.extend(
                chunk_pages(
                    group,
                    doc_id=doc["doc_id"],
                    doc_type=doc.get("document_type") or "Other",
                )
            )
        return {
            "documents": documents,
            "chunks": chunks,
            "n_chunks": len(chunks),
            "n_tables": sum(1 for c in chunks if c.get("is_table")),
        }
