from __future__ import annotations

from typing import Any


def merge_same_type(
    documents: list[dict[str, Any]],
    probs: list[float],
    pages: list[dict[str, Any]],
    max_join_p: float = 0.50,
) -> list[dict[str, Any]]:
    """Merge adjacent spans with the same type when the join P(split) is weak.

    Over-splitting is the dominant Stage 1 error; this is a cheap grouping bandage
    before chunking. Does not invent gold boundaries.
    """
    if len(documents) <= 1:
        return documents
    pos_to_idx = {p["position"]: i for i, p in enumerate(pages)}
    out: list[dict[str, Any]] = []
    for doc in documents:
        if not out:
            out.append(dict(doc))
            continue
        prev = out[-1]
        join_pos = doc["positions"][0]
        join_i = pos_to_idx.get(join_pos, 0)
        join_p = float(probs[join_i]) if join_i < len(probs) else 1.0
        same = prev.get("document_type") and prev.get("document_type") == doc.get("document_type")
        if same and prev.get("document_type") != "Other" and join_p < max_join_p:
            prev["positions"] = prev["positions"] + doc["positions"]
            prev["page_span"] = [prev["positions"][0], prev["positions"][-1]]
            prev["n_pages"] = len(prev["positions"])
            prev["split_confidence"] = round(max(float(prev.get("split_confidence", 0)), join_p), 4)
            prev["merged"] = True
        else:
            out.append(dict(doc))
    for i, d in enumerate(out):
        d["doc_id"] = f"DOC-{i + 1:03d}"
    return out
