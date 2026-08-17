from __future__ import annotations

from typing import Any

from sklearn.metrics import adjusted_rand_score


def boundary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Page-level boundary precision/recall/F1 (position 0 excluded from scoring)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have same length")
    if len(y_true) <= 1:
        return {
            "boundary_precision": 0.0,
            "boundary_recall": 0.0,
            "boundary_f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "cohen_kappa": 0.0,
        }

    yt = y_true[1:]
    yp = y_pred[1:]
    tp = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(yt, yp) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    n = len(yt)
    po = sum(1 for t, p in zip(yt, yp) if t == p) / n
    p_true = sum(yt) / n
    p_pred = sum(yp) / n
    pe = p_true * p_pred + (1 - p_true) * (1 - p_pred)
    kappa = (po - pe) / (1 - pe) if pe < 1.0 else 0.0

    adj_ok = sum(1 for t, p in zip(yt, yp) if t == p)
    grouping = adj_ok / n if n else 0.0
    gold_ids = _boundary_to_doc_ids(y_true)
    pred_ids = _boundary_to_doc_ids(y_pred)
    ari = float(adjusted_rand_score(gold_ids, pred_ids)) if len(gold_ids) > 1 else 0.0

    return {
        "boundary_precision": round(prec, 4),
        "boundary_recall": round(rec, 4),
        "boundary_f1": round(f1, 4),
        "page_grouping_accuracy": round(grouping, 4),
        "page_grouping_ari": round(ari, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "cohen_kappa": round(kappa, 4),
    }


def _boundary_to_doc_ids(boundaries: list[int]) -> list[int]:
    ids: list[int] = []
    doc = -1
    for b in boundaries:
        if b == 1 or not ids:
            doc += 1
        ids.append(doc)
    return ids


def streams_to_boundary_labels(
    streams: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Build ground-truth boundary vectors from page records with `label` field."""
    truth: dict[str, list[int]] = {}
    for sid, pages in streams.items():
        pages = sorted(pages, key=lambda p: p["position"])
        truth[sid] = [int(p.get("label", p.get("boundary", 0))) for p in pages]
        if truth[sid]:
            truth[sid][0] = 1
    return truth, {}
