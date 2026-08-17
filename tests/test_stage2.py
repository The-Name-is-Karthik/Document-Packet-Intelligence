from __future__ import annotations

from src.stage1.merge import merge_same_type
from src.stage2.chunker import chunk_pages


def test_table_not_split():
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n"
    pages = [{"position": 1, "text": "Intro\n\n" + table + "\nTail text " * 80}]
    chunks = chunk_pages(pages, "DOC-001", "Invoice", target_chars=80)
    table_chunks = [c for c in chunks if c["is_table"]]
    assert len(table_chunks) == 1
    assert "| 1 | 2 |" in table_chunks[0]["text"]
    assert "| 3 | 4 |" in table_chunks[0]["text"]
    assert "DocID: DOC-001" in table_chunks[0]["text"]


def test_merge_same_type_weak_join():
    pages = [{"position": i, "text": "x"} for i in range(1, 5)]
    docs = [
        {
            "doc_id": "DOC-001",
            "positions": [1, 2],
            "page_span": [1, 2],
            "n_pages": 2,
            "split_confidence": 1.0,
            "document_type": "Invoice",
        },
        {
            "doc_id": "DOC-002",
            "positions": [3, 4],
            "page_span": [3, 4],
            "n_pages": 2,
            "split_confidence": 0.4,
            "document_type": "Invoice",
        },
    ]
    probs = [1.0, 0.1, 0.2, 0.4]
    out = merge_same_type(docs, probs, pages, max_join_p=0.50)
    assert len(out) == 1
    assert out[0]["positions"] == [1, 2, 3, 4]
    assert out[0]["doc_id"] == "DOC-001"


def test_no_merge_other_or_strong_split():
    pages = [{"position": i, "text": "x"} for i in range(1, 4)]
    docs = [
        {
            "doc_id": "DOC-001",
            "positions": [1],
            "page_span": [1, 1],
            "n_pages": 1,
            "split_confidence": 1.0,
            "document_type": "Invoice",
        },
        {
            "doc_id": "DOC-002",
            "positions": [2],
            "page_span": [2, 2],
            "n_pages": 1,
            "split_confidence": 0.9,
            "document_type": "Resume",
        },
    ]
    probs = [1.0, 0.9]
    out = merge_same_type(docs, probs, pages, max_join_p=0.50)
    assert len(out) == 2
