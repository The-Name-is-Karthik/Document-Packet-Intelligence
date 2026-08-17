#!/usr/bin/env python3
"""Pass 2 Qwen yes/no vote on 0.40<P<0.70. Default: mock JSON. STAGE1_PASS2=1 loads Qwen."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stage1.pass2_slm import Pass2SeamClassifier  # noqa: E402
from src.stage1.pipeline import Stage1Pipeline  # noqa: E402
from src.utils.config import ROOT as PROJECT_ROOT  # noqa: E402


class _Ext:
    def precompute(self, pages):
        return None


class _BorderlineClf:
    extractor = _Ext()

    def predict_proba(self, prev, curr):
        return 0.50

    def route(self, p):
        if p >= 0.85:
            return "confirmed_split"
        if p <= 0.15:
            return "confirmed_continue"
        return "borderline"


def _pages():
    return [
        {
            "stream_id": "demo",
            "position": 1,
            "text": "INVOICE #8821 Amount due EUR 1200 VAT 21% Bill to Jane Doe street 12 Amsterdam",
        },
        {
            "stream_id": "demo",
            "position": 2,
            "text": "Curriculum Vitae Jane Doe Education MSc Computer Science Experience engineer",
        },
        {
            "stream_id": "demo",
            "position": 3,
            "text": "Dear committee Geachte heer passport copy attached with kind regards",
        },
    ]


def main() -> None:
    real = os.environ.get("STAGE1_PASS2", "").lower() in ("1", "true", "yes")
    if real:
        slm = Pass2SeamClassifier()
        backend = "Qwen/Qwen2.5-0.5B-Instruct"
    else:
        slm = Pass2SeamClassifier(
            generate_fn=lambda p: '{"split": true}'
            if "Curriculum" in p.split("--- PAGE B HEAD ---")[-1]
            else '{"split": false}',
        )
        backend = "mock JSON (set STAGE1_PASS2=1 for real Qwen)"

    pipe = Stage1Pipeline(classifier=_BorderlineClf(), pass2=True, pass2_clf=slm)
    out = pipe.process_stream(_pages())
    report = {
        "backend": backend,
        "n_pass2": out["n_pass2"],
        "probs": [round(p, 4) for p in out["probs"]],
        "routes": out["routes"],
        "n_docs": len(out["documents"]),
        "documents": [
            {"doc_id": d["doc_id"], "pages": d["page_span"]} for d in out["documents"]
        ],
        "note": "Does not retrain OpenPSS. Pass 2 is a yes/no vote on 0.40<P<0.70; no probability blend.",
    }
    path = PROJECT_ROOT / "benchmarks" / "reports" / "stage1_pass2_sample.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {path}")
    if real:
        slm.unload()


if __name__ == "__main__":
    main()
