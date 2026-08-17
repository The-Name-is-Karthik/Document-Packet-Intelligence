from __future__ import annotations

from pathlib import Path

import pymupdf

from src.ingestion.pdf import pdf_to_pages
from src.stage2.chunker import chunk_pages


def test_pdf_to_pages_markdown_tables(tmp_path: Path):
    pdf = tmp_path / "packet.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "INVOICE 8821 Amount due EUR 1200")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Curriculum Vitae Jane Doe")
    doc.save(pdf)
    doc.close()

    pages = pdf_to_pages(pdf, stream_id="demo")
    assert len(pages) == 2
    assert pages[0]["position"] == 1
    assert "8821" in pages[0]["text"]
    assert "Jane" in pages[1]["text"] or "Vitae" in pages[1]["text"] or "Curriculum" in pages[1]["text"]
    chunks = chunk_pages(pages[:1], "DOC-001", "Invoice")
    assert chunks
    assert "DocID: DOC-001" in chunks[0]["text"]
