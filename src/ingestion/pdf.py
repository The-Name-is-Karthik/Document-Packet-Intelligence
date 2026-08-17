from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pymupdf4llm


def pdf_to_pages(path: str | Path, stream_id: str | None = None) -> list[dict[str, Any]]:
    """One packet PDF → ordered pages with PyMuPDF4LLM markdown (tables stay markdown)."""
    path = Path(path)
    sid = stream_id or path.stem
    doc = pymupdf.open(path)
    pages: list[dict[str, Any]] = []
    try:
        n = doc.page_count
        for i in range(n):
            md = pymupdf4llm.to_markdown(doc, pages=[i], page_chunks=False, show_progress=False)
            pages.append(
                {
                    "stream_id": sid,
                    "position": i + 1,
                    "text": (md or "").strip(),
                    "label": 1 if i == 0 else 0,
                    "is_boundary": 1 if i == 0 else 0,
                    "image": None,
                    "source": str(path),
                }
            )
    finally:
        doc.close()
    return pages
