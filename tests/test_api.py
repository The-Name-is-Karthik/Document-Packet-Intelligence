from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app
from src.api.service import PacketService


class _FakeService(PacketService):
    def process_pages(self, pages, *, regime="SHORT", pass2=False, stream_id="api"):
        self.last_meta = {
            "stream_id": stream_id,
            "n_pages": len(pages),
            "n_docs": 1,
            "n_chunks": 1,
            "n_pass2": 0,
            "latency_ms_per_pair": 1.0,
        }
        self._retriever = type("R", (), {"chunks": [{"text": "x"}]})()
        return {
            **self.last_meta,
            "documents": [
                {
                    "doc_id": "DOC-001",
                    "page_span": [1, len(pages)],
                    "positions": [p.get("position", i + 1) for i, p in enumerate(pages)],
                    "n_pages": len(pages),
                    "document_type": "Invoice",
                    "type_confidence": 0.9,
                    "split_confidence": 1.0,
                    "merged": False,
                }
            ],
            "chunks": [
                {
                    "doc_id": "DOC-001",
                    "document_type": "Invoice",
                    "page": 1,
                    "is_table": False,
                    "text": "INVOICE #8821",
                }
            ],
            "boundaries": [1] + [0] * (len(pages) - 1),
            "probs": [1.0] + [0.1] * (len(pages) - 1),
        }

    def search(self, query: str, top_k: int = 5):
        return [
            {
                "evidence_text": "INVOICE #8821",
                "doc_id": "DOC-001",
                "document_type": "Invoice",
                "page": 1,
                "score": 0.04,
            }
        ]


def test_health_and_process_search(monkeypatch):
    fake = _FakeService()
    monkeypatch.setattr("src.api.app.get_service", lambda: fake)
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post(
        "/v1/process",
        json={
            "stream_id": "demo",
            "pages": [
                {"position": 1, "text": "INVOICE #8821"},
                {"position": 2, "text": "CV Jane"},
            ],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["n_docs"] == 1
    assert body["documents"][0]["document_type"] == "Invoice"
    s = client.post("/v1/search", json={"query": "#8821", "top_k": 3})
    assert s.status_code == 200
    assert s.json()["hits"][0]["doc_id"] == "DOC-001"


def test_process_rejects_empty(monkeypatch):
    monkeypatch.setattr("src.api.app.get_service", lambda: _FakeService())
    client = TestClient(app)
    r = client.post("/v1/process", json={"pages": []})
    assert r.status_code == 400


def test_null_label_defaults():
    pages = [{"position": 1, "text": "a", "label": None}, {"position": 2, "text": "b", "label": None}]
    ordered = sorted(pages, key=lambda x: int(x.get("position") or 0))
    labels = []
    for i, p in enumerate(ordered):
        raw = p.get("label")
        if raw is None:
            raw = 1 if i == 0 else 0
        labels.append(int(raw))
    assert labels == [1, 0]
