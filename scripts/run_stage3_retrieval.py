#!/usr/bin/env python3
"""Stage 3 retrieval metrics on real OpenPSS SHORT streams (not synthetic)."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.openpss import load_openpss_json  # noqa: E402
from src.stage1.pipeline import Stage1Pipeline  # noqa: E402
from src.stage2.pipeline import Stage2Pipeline  # noqa: E402
from src.stage3.metrics import evaluate_queries  # noqa: E402
from src.stage3.retriever import EvidenceRetriever  # noqa: E402
from src.utils.config import ROOT as PROJECT_ROOT  # noqa: E402

STREAM_902217 = "902217__concatenated"
STREAM_963387 = "963387__concatenated"


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _make_encode_fn(extractor):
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


def _sample_hits(hits: list[dict], n: int = 2) -> list[dict]:
    out = []
    for h in hits[:n]:
        text = h["evidence_text"]
        out.append(
            {
                **{k: h[k] for k in ("doc_id", "document_type", "page", "score")},
                "evidence_text": text[:400],
            }
        )
    return out


def _mean_metrics(evals: list[tuple[int, dict]]) -> dict:
    n = sum(k for k, _ in evals) or 1
    keys = ["recall@1", "recall@3", "recall@5", "precision@1", "precision@5", "ndcg@5", "mrr"]
    out = {"n_queries": n}
    for key in keys:
        out[key] = round(sum(e[key] * k for k, e in evals) / n, 4)
    return out


def _index_openpss(s1, s2, encode, pages):
    t0 = time.perf_counter()
    raw = s1.process_stream(pages)
    structured = s2.structure(pages, raw)
    retr = EvidenceRetriever(encode_fn=encode)
    retr.index(structured["chunks"])
    return retr, structured["n_chunks"], time.perf_counter() - t0


def main() -> None:
    queries_path = PROJECT_ROOT / "benchmarks" / "queries" / "stage3_labeled.json"
    labeled = json.loads(queries_path.read_text())
    by_packet: dict[str, list] = {}
    for q in labeled:
        by_packet.setdefault(q["packet"], []).append(q)

    s1 = Stage1Pipeline(regime="SHORT")
    encode = _make_encode_fn(s1.classifier.extractor)
    s2 = Stage2Pipeline(s1.classifier.extractor)

    json_path = PROJECT_ROOT / "data" / "openpss_short" / "test.json"
    streams = load_openpss_json(json_path) if json_path.exists() else {}

    open_specs = [
        ("openpss_902217", STREAM_902217),
        ("openpss_963387", STREAM_963387),
    ]
    per_stream = {}
    samples = {}
    evals = []
    query_s = 0.0
    for packet, sid in open_specs:
        qs = by_packet.get(packet, [])
        if not qs or sid not in streams:
            continue
        retr, n_chunks, idx_s = _index_openpss(s1, s2, encode, streams[sid])
        t_q = time.perf_counter()
        ev = evaluate_queries(retr, qs, top_k=5)
        query_s += time.perf_counter() - t_q
        per_stream[packet] = {
            "stream_id": sid,
            "n_pages": len(streams[sid]),
            "n_chunks": n_chunks,
            "index_s": round(idx_s, 3),
            **{k: ev[k] for k in ("n_queries", "recall@1", "recall@3", "recall@5", "precision@1", "precision@5", "ndcg@5", "mrr")},
            "per_query": ev["per_query"],
        }
        evals.append((len(qs), ev))
        samples[packet] = {q["id"]: _sample_hits(retr.search(q["query"], top_k=3)) for q in qs[:3]}

    real = _mean_metrics(evals)
    nq = real["n_queries"] or 1
    report = {
        "dataset": "OpenPSS SHORT test (real OCR packets, not synthetic)",
        "index": {k: {kk: per_stream[k][kk] for kk in ("stream_id", "n_pages", "n_chunks", "index_s")} for k in per_stream},
        "latency": {
            "openpss_query_s": round(query_s, 4),
            "avg_ms_per_query": round(1000.0 * query_s / nq, 2),
        },
        "rss_mb_peak": round(_rss_mb(), 1),
        "metrics": {"openpss_real": real, "per_stream": per_stream},
        "samples": samples,
        "notes": "P@k and nDCG@5 are binary page-level on hand-labeled OpenPSS queries. Duplicate page hits count once.",
    }

    out_dir = PROJECT_ROOT / "benchmarks" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "stage3_retrieval.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    samp_dir = PROJECT_ROOT / "benchmarks" / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)
    (samp_dir / "stage3_hits.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False))
    print(json.dumps({"openpss_real": real, "rss_mb_peak": report["rss_mb_peak"], "latency": report["latency"]}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
