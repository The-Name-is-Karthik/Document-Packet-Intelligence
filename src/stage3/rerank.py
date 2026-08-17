from __future__ import annotations


def rerank_indices(
    fused_scores: list[float],
    dense_scores: list[float],
    *,
    pool: int = 20,
    skip: bool = False,
) -> list[int]:
    """Rerank RRF top-`pool` by dense cosine. Skip for ID queries (keep sparse-heavy RRF)."""
    n = len(fused_scores)
    order = sorted(range(n), key=lambda i: (-fused_scores[i], i))
    if skip or not dense_scores:
        return order
    head = [i for i in order if fused_scores[i] > 0][:pool]
    rest = [i for i in order if i not in head]
    head.sort(key=lambda i: (-dense_scores[i], -fused_scores[i], i))
    return head + rest
