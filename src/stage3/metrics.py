from __future__ import annotations

import math
from typing import Any


def _hit_matches(hit: dict[str, Any], gold: dict[str, Any]) -> bool:
    if "page" in gold and hit.get("page") != gold["page"]:
        return False
    if "doc_id" in gold and hit.get("doc_id") != gold["doc_id"]:
        return False
    return True


def _is_relevant(hit: dict[str, Any], relevant: list[dict[str, Any]]) -> bool:
    return any(_hit_matches(hit, g) for g in relevant)


def recall_at_k(hits: list[dict[str, Any]], relevant: list[dict[str, Any]], k: int) -> float:
    top = hits[:k]
    for g in relevant:
        if any(_hit_matches(h, g) for h in top):
            return 1.0
    return 0.0


def precision_at_k(hits: list[dict[str, Any]], relevant: list[dict[str, Any]], k: int) -> float:
    """Unique relevant pages in top-k / k. Duplicate chunks of the same page count once."""
    top = hits[:k]
    if k <= 0:
        return 0.0
    seen: set[Any] = set()
    n_rel = 0
    for h in top:
        page = h.get("page")
        if page in seen:
            continue
        seen.add(page)
        if _is_relevant(h, relevant):
            n_rel += 1
    return n_rel / float(k)


def ndcg_at_k(hits: list[dict[str, Any]], relevant: list[dict[str, Any]], k: int) -> float:
    """Binary nDCG@k; duplicate pages after the first get 0 gain."""
    top = hits[:k]
    seen: set[Any] = set()
    dcg = 0.0
    for i, h in enumerate(top, start=1):
        page = h.get("page")
        gain = 0.0
        if page not in seen and _is_relevant(h, relevant):
            gain = 1.0
        seen.add(page)
        dcg += gain / math.log2(i + 1)
    n_gold = len({g.get("page") for g in relevant})
    ideal_n = min(k, n_gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def mrr(hits: list[dict[str, Any]], relevant: list[dict[str, Any]]) -> float:
    for i, h in enumerate(hits, start=1):
        if _is_relevant(h, relevant):
            return 1.0 / i
    return 0.0


def evaluate_queries(
    retriever,
    queries: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, Any]:
    rec1 = rec3 = rec5 = mrr_sum = p1 = p5 = ndcg = 0.0
    rows: list[dict[str, Any]] = []
    for q in queries:
        hits = retriever.search(q["query"], top_k=top_k)
        rel = q["relevant"]
        r1 = recall_at_k(hits, rel, 1)
        r3 = recall_at_k(hits, rel, 3)
        r5 = recall_at_k(hits, rel, 5)
        rr = mrr(hits, rel)
        pr1 = precision_at_k(hits, rel, 1)
        pr5 = precision_at_k(hits, rel, 5)
        n5 = ndcg_at_k(hits, rel, 5)
        rec1 += r1
        rec3 += r3
        rec5 += r5
        mrr_sum += rr
        p1 += pr1
        p5 += pr5
        ndcg += n5
        rows.append(
            {
                "id": q.get("id"),
                "query": q["query"],
                "packet": q.get("packet"),
                "recall@1": r1,
                "recall@3": r3,
                "recall@5": r5,
                "precision@1": round(pr1, 4),
                "precision@5": round(pr5, 4),
                "ndcg@5": round(n5, 4),
                "mrr": round(rr, 4),
                "top1": {
                    "doc_id": hits[0]["doc_id"],
                    "page": hits[0]["page"],
                    "score": hits[0]["score"],
                }
                if hits
                else None,
            }
        )
    n = max(len(queries), 1)
    return {
        "n_queries": len(queries),
        "recall@1": round(rec1 / n, 4),
        "recall@3": round(rec3 / n, 4),
        "recall@5": round(rec5 / n, 4),
        "precision@1": round(p1 / n, 4),
        "precision@5": round(p5 / n, 4),
        "ndcg@5": round(ndcg / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "per_query": rows,
    }
