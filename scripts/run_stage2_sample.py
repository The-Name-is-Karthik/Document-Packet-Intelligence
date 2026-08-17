#!/usr/bin/env python3
"""Stage 2 sample: type + merge + chunks on a synthetic packet and one OpenPSS JSON stream."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.openpss import load_openpss_json  # noqa: E402
from src.stage1.fast_screening import FastScreeningClassifier  # noqa: E402
from src.stage1.pipeline import Stage1Pipeline  # noqa: E402
from src.stage2.pipeline import Stage2Pipeline  # noqa: E402
from src.utils.config import ROOT as PROJECT_ROOT  # noqa: E402


def _synthetic_packet() -> list[dict]:
    return [
        {
            "stream_id": "demo",
            "position": 1,
            "text": "INVOICE #8821\nAmount due: EUR 1200\nVAT 21%\nPlease pay within 14 days.",
            "label": 1,
        },
        {
            "stream_id": "demo",
            "position": 2,
            "text": "Line items\n\n| Item | Qty | Price |\n| --- | --- | --- |\n| Paper | 10 | 20 |\n| Toner | 2 | 40 |\n",
            "label": 0,
        },
        {
            "stream_id": "demo",
            "position": 3,
            "text": "Curriculum Vitae\nJane Doe\nEducation: MSc Computer Science\nWork experience: Software engineer 2019-2024",
            "label": 1,
        },
        {
            "stream_id": "demo",
            "position": 4,
            "text": "Dear committee,\nGeachte heer,\nPlease find my passport copy attached.\nMet vriendelijke groet,",
            "label": 1,
        },
    ]


def _gold_stage1(pages: list[dict]) -> dict:
    pages = sorted(pages, key=lambda p: p["position"])
    probs = [1.0]
    for i in range(1, len(pages)):
        probs.append(1.0 if int(pages[i].get("label", 0)) == 1 else 0.05)
    documents = []
    starts = [i for i, p in enumerate(pages) if i == 0 or int(p.get("label", 0)) == 1]
    starts.append(len(pages))
    for s, e in zip(starts[:-1], starts[1:]):
        group = pages[s:e]
        documents.append(
            {
                "doc_id": f"DOC-{len(documents) + 1:03d}",
                "page_span": [group[0]["position"], group[-1]["position"]],
                "positions": [p["position"] for p in group],
                "split_confidence": round(float(max(probs[s:e])), 4),
                "n_pages": len(group),
            }
        )
    return {"documents": documents, "probs": probs, "boundaries": [1 if p >= 0.5 else 0 for p in probs]}


def _run(pages: list[dict], tag: str, *, use_gold: bool = False) -> dict:
    t0 = time.perf_counter()
    s1 = Stage1Pipeline(regime="SHORT")
    raw = _gold_stage1(pages) if use_gold else s1.process_stream(pages)
    s2 = Stage2Pipeline(s1.classifier.extractor)
    structured = s2.structure(pages, raw)
    elapsed = time.perf_counter() - t0
    docs = []
    for d in structured["documents"]:
        docs.append(
            {
                "doc_id": d["doc_id"],
                "pages": f"{d['page_span'][0]}–{d['page_span'][1]}",
                "type": d.get("document_type"),
                "type_confidence": d.get("type_confidence"),
                "split_confidence": d.get("split_confidence"),
                "n_pages": d["n_pages"],
                "merged": bool(d.get("merged")),
            }
        )
    return {
        "tag": tag,
        "elapsed_s": round(elapsed, 2),
        "n_pages": len(pages),
        "documents": docs,
        "n_chunks": structured["n_chunks"],
        "n_tables": structured["n_tables"],
        "chunk_preview": structured["chunks"][:4],
    }


def main() -> None:
    out_dir = PROJECT_ROOT / "benchmarks" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    demo = _run(_synthetic_packet(), "synthetic_assignment_style", use_gold=True)
    (out_dir / "stage2_synthetic.json").write_text(json.dumps(demo, indent=2, ensure_ascii=False))
    print(json.dumps(demo, indent=2, ensure_ascii=False)[:2500])
    print("...")

    json_path = PROJECT_ROOT / "data" / "openpss_short" / "test.json"
    if json_path.exists():
        streams = load_openpss_json(json_path)
        sid = next((k for k, v in streams.items() if 6 <= len(v) <= 40), next(iter(streams)))
        real = _run(streams[sid], f"openpss_short:{sid}")
        (out_dir / "stage2_openpss.json").write_text(json.dumps(real, indent=2, ensure_ascii=False))
        print(f"OpenPSS sample stream={sid} docs={len(real['documents'])} chunks={real['n_chunks']}")

    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
