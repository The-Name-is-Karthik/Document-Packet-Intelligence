"""Stage 1–3 FastAPI: process packets and retrieve evidence (not a chatbot)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.api.service import get_service

app = FastAPI(
    title="Document Packet Intelligence",
    description="Split → type/chunk → evidence retrieval. Returns citations.",
    version="0.1.0",
)


class PageIn(BaseModel):
    position: int
    text: str = ""
    label: int | None = None


class ProcessRequest(BaseModel):
    pages: list[PageIn]
    stream_id: str = "api"
    regime: str = Field(default="SHORT", pattern="^(SHORT|LONG)$")
    pass2: bool = False


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=50)


@app.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "models_loaded": svc._s1 is not None,
        "indexed_chunks": len(svc._retriever.chunks) if svc._retriever else 0,
        "last": svc.last_meta or None,
    }


@app.post("/v1/process")
def process_packet(body: ProcessRequest) -> dict[str, Any]:
    if not body.pages:
        raise HTTPException(400, "pages must be non-empty")
    svc = get_service()
    pages = [p.model_dump() for p in body.pages]
    return svc.process_pages(
        pages,
        regime=body.regime,
        pass2=body.pass2,
        stream_id=body.stream_id,
    )


@app.post("/v1/process/pdf")
async def process_pdf(
    file: UploadFile = File(...),
    regime: str = "SHORT",
    pass2: bool = False,
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "upload a .pdf file")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        path = Path(tmp.name)
    try:
        svc = get_service()
        return svc.process_pdf(
            str(path),
            regime=regime,
            pass2=pass2,
            stream_id=Path(file.filename).stem,
        )
    finally:
        path.unlink(missing_ok=True)


@app.post("/v1/search")
def search(body: SearchRequest) -> dict[str, Any]:
    svc = get_service()
    if svc._retriever is None or not svc._retriever.chunks:
        raise HTTPException(400, "no packet indexed — call /v1/process first")
    hits = svc.search(body.query, top_k=body.top_k)
    return {"query": body.query, "n_hits": len(hits), "hits": hits}
