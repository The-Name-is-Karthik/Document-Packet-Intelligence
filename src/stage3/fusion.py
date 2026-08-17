from __future__ import annotations

import re

# Invoice numbers, Dutch kenmerk, KvK, WIA, hyphenated codes, #digits.
_ID_HINT = re.compile(
    r"(?i)(?:"
    r"\b(?:invoice|factuur|kenmerk|kvk|wia)[\s#:._-]*[\w-]+"
    r"|#\d{3,}"
    r"|\b[A-Z]{2,}\s?\d{2,}[-/]\d{2,}[-/]\d{3,}\b"
    r"|\b[A-Z]{2,}_\d{3,}\b"
    r"|\b\d{2,}[-/]\d{2,}[-/]\d{3,}\b"
    r")"
)


def looks_like_id_query(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    if _ID_HINT.search(q):
        return True
    compact = re.sub(r"\s+", "", q)
    return bool(re.fullmatch(r"[\w#./-]{6,32}", compact) and any(c.isdigit() for c in compact))


def rrf_fuse(
    sparse_ranks: list[int],
    dense_ranks: list[int],
    *,
    k: int = 60,
    sparse_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[float]:
    """Reciprocal rank fusion. ranks are 1-based; 0 means not ranked."""
    n = len(sparse_ranks)
    scores = [0.0] * n
    for i in range(n):
        if sparse_ranks[i] > 0:
            scores[i] += sparse_weight / (k + sparse_ranks[i])
        if dense_ranks[i] > 0:
            scores[i] += dense_weight / (k + dense_ranks[i])
    return scores


def ranks_from_scores(scores: list[float]) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = [0] * len(scores)
    for r, i in enumerate(order, start=1):
        if scores[i] <= 0:
            ranks[i] = 0
        else:
            ranks[i] = r
    return ranks


def id_query_weights(query: str) -> tuple[float, float]:
    if looks_like_id_query(query):
        return 2.0, 0.5
    return 1.0, 1.0
