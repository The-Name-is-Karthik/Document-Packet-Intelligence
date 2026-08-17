from __future__ import annotations

import re
from typing import Any

_TABLE_BLOCK = re.compile(r"(?:^[ \t]*\|.+\|[ \t]*$\n?)+", re.MULTILINE)


def _breadcrumb(doc_id: str, doc_type: str, page: int) -> str:
    return f"<!-- [DocID: {doc_id} | Type: {doc_type} | Page: {page}] -->\n"


def _split_text_chunks(text: str, target_chars: int = 1200) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= target_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + target_chars)
        if end < len(text):
            cut = text.rfind("\n", start + target_chars // 2, end)
            if cut == -1:
                cut = text.rfind(" ", start + target_chars // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = end
    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    doc_id: str,
    doc_type: str,
    target_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Semantic-ish chunks by character budget. Markdown tables stay atomic."""
    out: list[dict[str, Any]] = []
    for page in pages:
        pos = int(page["position"])
        body = page.get("text") or ""
        tables = list(_TABLE_BLOCK.finditer(body))
        cursor = 0
        segments: list[tuple[str, bool]] = []
        for m in tables:
            if m.start() > cursor:
                segments.append((body[cursor : m.start()], False))
            segments.append((m.group(0), True))
            cursor = m.end()
        if cursor < len(body):
            segments.append((body[cursor:], False))
        if not segments:
            segments = [(body, False)]
        for text, is_table in segments:
            if is_table:
                block = _breadcrumb(doc_id, doc_type, pos) + text.strip()
                out.append(
                    {
                        "doc_id": doc_id,
                        "document_type": doc_type,
                        "page": pos,
                        "is_table": True,
                        "text": block,
                    }
                )
                continue
            for part in _split_text_chunks(text, target_chars=target_chars):
                out.append(
                    {
                        "doc_id": doc_id,
                        "document_type": doc_type,
                        "page": pos,
                        "is_table": False,
                        "text": _breadcrumb(doc_id, doc_type, pos) + part,
                    }
                )
    return out
