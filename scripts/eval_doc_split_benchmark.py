#!/usr/bin/env python3
"""Eval Stage 1 on nutrientdocs/doc-split-benchmark (assignment metrics).

Reports boundary P/R/F1, page grouping accuracy + ARI, latency, RSS.
Classification accuracy is N/A (benchmark has no type labels).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import boundary_metrics  # noqa: E402
from src.ingestion.doc_split_benchmark import iter_doc_split_benchmark, list_stream_ids  # noqa: E402
from src.stage1.pipeline import Stage1Pipeline  # noqa: E402
from src.utils.config import ROOT as PROJECT_ROOT  # noqa: E402


def _rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 1)
    return round(rss / 1024, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="our200")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-streams", type=int, default=0, help="0 = all streams")
    ap.add_argument("--text-only", action="store_true", help="Skip page images (less RAM)")
    ap.add_argument("--regime", default="SHORT", choices=["SHORT", "LONG"])
    ap.add_argument(
        "--pass2",
        action="store_true",
        help="Enable Qwen Pass 2 (or set STAGE1_PASS2=1)",
    )
    args = ap.parse_args()

    if os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])

    use_pass2 = args.pass2 or os.environ.get("STAGE1_PASS2", "").lower() in ("1", "true", "yes")

    ids = list_stream_ids(args.subset, args.split)
    if args.max_streams > 0:
        ids = ids[: args.max_streams]
    wanted = set(ids)
    print(f"doc-split-benchmark {args.subset}/{args.split}: {len(wanted)} streams text_only={args.text_only} pass2={use_pass2}")

    pipe = Stage1Pipeline(regime=args.regime, pass2=use_pass2)
    all_true: list[int] = []
    all_pred: list[int] = []
    latencies: list[float] = []
    per_stream: list[dict] = []
    n_pages = 0
    n_pass2_total = 0
    t0 = time.perf_counter()

    for i, (sid, pages) in enumerate(
        iter_doc_split_benchmark(
            args.subset,
            args.split,
            wanted_ids=wanted,
            with_images=not args.text_only,
        ),
        start=1,
    ):
        res = pipe.process_stream(pages)
        y_true = [int(p.get("label", 0)) for p in pages]
        if y_true:
            y_true[0] = 1
        y_pred = res["boundaries"]
        m = boundary_metrics(y_true, y_pred)
        all_true.extend(y_true)
        all_pred.extend(y_pred)
        latencies.append(float(res["latency_ms_per_pair"]))
        n_pages += len(pages)
        n_pass2_total += int(res.get("n_pass2", 0) or 0)
        per_stream.append(
            {
                "stream_id": sid,
                "n_pages": len(pages),
                "n_docs_pred": len(res["documents"]),
                "n_docs_gold": sum(y_true),
                "boundary_f1": m["boundary_f1"],
                "page_grouping_accuracy": m["page_grouping_accuracy"],
            }
        )
        if i % 10 == 0 or i == len(wanted):
            print(
                f"  {i}/{len(wanted)} sid={sid} pages={len(pages)} "
                f"f1={m['boundary_f1']} rss={_rss_mb()}MB"
            )

    elapsed = time.perf_counter() - t0
    overall = boundary_metrics(all_true, all_pred)
    report = {
        "dataset": "nutrientdocs/doc-split-benchmark",
        "subset": args.subset,
        "split": args.split,
        "n_streams": len(wanted),
        "n_pages": n_pages,
        "text_only": args.text_only,
        "regime": args.regime,
        "pass2": use_pass2,
        "n_pass2_queries": n_pass2_total,
        "metrics": {
            "boundary_precision": overall["boundary_precision"],
            "boundary_recall": overall["boundary_recall"],
            "boundary_f1": overall["boundary_f1"],
            "page_grouping_accuracy": overall["page_grouping_accuracy"],
            "page_grouping_ari": overall["page_grouping_ari"],
            "classification_accuracy": None,
            "classification_note": "N/A — doc-split-benchmark has no document-type labels",
            "tp": overall["tp"],
            "fp": overall["fp"],
            "fn": overall["fn"],
            "cohen_kappa": overall["cohen_kappa"],
        },
        "performance": {
            "elapsed_s": round(elapsed, 2),
            "avg_ms_per_pair": round(sum(latencies) / max(len(latencies), 1), 2),
            "peak_rss_mb": _rss_mb(),
        },
        "per_stream_preview": per_stream[:15],
    }

    stem = "stage1_doc_split_benchmark" + ("_pass2" if use_pass2 else "")
    out = PROJECT_ROOT / "benchmarks" / "reports" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"metrics": report["metrics"], "performance": report["performance"]}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
