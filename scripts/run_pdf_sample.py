#!/usr/bin/env python3
"""Build a tiny packet PDF, convert with PyMuPDF4LLM, chunk like Stage 2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.pdf import pdf_to_pages  # noqa: E402
from src.stage2.chunker import chunk_pages  # noqa: E402
from src.utils.config import ROOT as PROJECT_ROOT  # noqa: E402


def _write_demo_pdf(path: Path) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "INVOICE #8821")
    p1.insert_text((72, 100), "Amount due: EUR 1200  VAT 21%")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Line items: Paper x10, Toner x2")
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Curriculum Vitae")
    p3.insert_text((72, 100), "Jane Doe  MSc Computer Science")
    doc.save(path)
    doc.close()


def main() -> None:
    out_dir = PROJECT_ROOT / "benchmarks" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / "stage2_demo_packet.pdf"
    _write_demo_pdf(pdf)
    pages = pdf_to_pages(pdf, stream_id="demo_pdf")
    chunks = []
    chunks.extend(chunk_pages(pages[:2], "DOC-001", "Invoice"))
    chunks.extend(chunk_pages(pages[2:], "DOC-002", "Resume"))
    report = {
        "pdf": str(pdf),
        "n_pages": len(pages),
        "pages": [{"position": p["position"], "text": p["text"][:400]} for p in pages],
        "n_chunks": len(chunks),
        "chunk_preview": chunks[:4],
    }
    out = out_dir / "stage2_pdf.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"pdf": str(pdf), "n_pages": len(pages), "n_chunks": len(chunks)}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
