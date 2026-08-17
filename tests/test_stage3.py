from __future__ import annotations

import numpy as np

from src.stage2.chunker import chunk_pages
from src.stage3.fusion import looks_like_id_query, ranks_from_scores, rrf_fuse
from src.stage3.metrics import evaluate_queries, recall_at_k
from src.stage3.retriever import EvidenceRetriever
from src.stage3.sparse import CharNgramBM25, char_ngrams


def _synth_chunks() -> list[dict]:
    pages = [
        {
            "position": 1,
            "text": "INVOICE #8821\nAmount due: EUR 1200\nVAT 21%\nPlease pay within 14 days.",
        },
        {
            "position": 2,
            "text": "Line items\n\n| Item | Qty | Price |\n| --- | --- | --- |\n| Paper | 10 | 20 |\n| Toner | 2 | 40 |\n",
        },
        {
            "position": 3,
            "text": "Curriculum Vitae\nJane Doe\nEducation: MSc Computer Science\nWork experience: Software engineer 2019-2024",
        },
        {
            "position": 4,
            "text": "Dear committee,\nGeachte heer,\nPlease find my passport copy attached.\nMet vriendelijke groet,",
        },
    ]
    chunks = []
    chunks.extend(chunk_pages(pages[:2], "DOC-001", "Invoice"))
    chunks.extend(chunk_pages(pages[2:3], "DOC-002", "Resume"))
    chunks.extend(chunk_pages(pages[3:4], "DOC-003", "Letter / Correspondence"))
    return chunks


def test_char_ngrams_no_whitespace_tokens():
    grams = char_ngrams("BWT 35-18")
    assert "bwt" in grams
    assert "35-" in grams
    assert all(3 <= len(g) <= 5 for g in grams)


def test_sparse_prefers_invoice_id():
    chunks = _synth_chunks()
    r = EvidenceRetriever(encode_fn=None)
    r.index(chunks)
    hits = r.search("INVOICE #8821", top_k=3)
    assert hits[0]["doc_id"] == "DOC-001"
    assert hits[0]["page"] == 1
    assert "evidence_text" in hits[0]
    assert "score" in hits[0]


def test_sparse_dutch_and_table():
    chunks = _synth_chunks()
    r = EvidenceRetriever(encode_fn=None)
    r.index(chunks)
    cv = r.search("Curriculum Vitae Jane Doe", top_k=3)
    assert cv[0]["doc_id"] == "DOC-002"
    table = r.search("Toner Paper Qty", top_k=3)
    assert table[0]["page"] == 2
    letter = r.search("Geachte heer passport", top_k=3)
    assert letter[0]["doc_id"] == "DOC-003"


def test_id_query_weights_sparse_higher():
    assert looks_like_id_query("BWT 35-18-8020")
    assert looks_like_id_query("WIA_39452")
    assert looks_like_id_query("#8821")
    assert not looks_like_id_query("what is the amount due")


def test_rrf_id_boost_changes_order():
    sparse = [3.0, 2.0, 1.0]
    dense = [0.1, 9.0, 1.0]
    sr = ranks_from_scores(sparse)
    dr = ranks_from_scores(dense)
    equal = rrf_fuse(sr, dr, sparse_weight=1.0, dense_weight=1.0)
    boosted = rrf_fuse(sr, dr, sparse_weight=2.0, dense_weight=0.5)
    assert equal[1] > equal[0]
    assert boosted[0] > boosted[1]


def test_dense_cosine_with_fake_encoder():
    chunks = _synth_chunks()

    def encode(texts: list[str]) -> np.ndarray:
        dim = 8
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            if "invoice" in low or "#8821" in low:
                out[i, 0] = 1.0
            if "jane" in low or "vitae" in low:
                out[i, 1] = 1.0
            if "passport" in low or "geachte" in low:
                out[i, 2] = 1.0
            if "toner" in low or "paper" in low:
                out[i, 3] = 1.0
        return out

    r = EvidenceRetriever(encode_fn=encode, use_qdrant=True)
    r.index(chunks)
    hits = r.search("Jane Doe resume", top_k=2)
    assert hits[0]["doc_id"] == "DOC-002"
    assert r.dense_index is not None


def test_rerank_pool_orders_by_dense():
    from src.stage3.rerank import rerank_indices

    fused = [0.03, 0.02, 0.01]
    dense = [0.1, 0.9, 0.2]
    order = rerank_indices(fused, dense, pool=20, skip=False)
    assert order[0] == 1
    assert rerank_indices(fused, dense, skip=True)[0] == 0


def test_recall_and_eval_loop():
    chunks = _synth_chunks()
    r = EvidenceRetriever(encode_fn=None)
    r.index(chunks)
    queries = [
        {"id": "q1", "query": "INVOICE #8821", "relevant": [{"doc_id": "DOC-001", "page": 1}]},
        {"id": "q2", "query": "Jane Doe", "relevant": [{"page": 3}]},
    ]
    report = evaluate_queries(r, queries, top_k=5)
    assert report["recall@1"] == 1.0
    assert report["recall@5"] == 1.0
    assert report["precision@1"] == 1.0
    assert report["ndcg@5"] > 0
    hits = r.search("no such gibberish xyzzy123", top_k=5)
    assert recall_at_k(hits, [{"page": 99}], 5) == 0.0


def test_precision_and_ndcg_binary():
    from src.stage3.metrics import ndcg_at_k, precision_at_k

    hits = [
        {"page": 1, "doc_id": "A"},
        {"page": 9, "doc_id": "B"},
        {"page": 2, "doc_id": "A"},
    ]
    rel = [{"page": 1}, {"page": 2}]
    assert precision_at_k(hits, rel, 1) == 1.0
    assert precision_at_k(hits, rel, 5) == 2 / 5
    assert ndcg_at_k(hits, rel, 3) > 0.5
    assert precision_at_k([], rel, 5) == 0.0
