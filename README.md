# Document Packet Intelligence

I built a laptop packet pipeline (Stage 1–3 + FastAPI): split a concatenated page stream, type/structure each document, retrieve cited evidence. Not a chatbot. Docker Compose is the reproduction path.

**Hardware:** Apple M2, 8 GB. I treat that as a hard constraint (frozen MiniLM + MobileNet → HGB, not a VLM splitter).

## Architecture

```mermaid
flowchart TB
  subgraph In["Input"]
    P["Page stream or PDF"]
    MD["PyMuPDF4LLM if PDF"]
  end

  subgraph S1["Stage 1 - split"]
    T["MiniLM multilingual"]
    V["MobileNetV3-Small"]
    X["388-d pair features"]
    HGB["HGB + isotonic"]
    P2["Optional Qwen yes/no vote"]
    Vit["Viterbi + anti-orphan"]
  end

  subgraph S2["Stage 2 - structure"]
    Type["Root-page type + merge"]
    Chunks["Atomic tables + breadcrumbs"]
  end

  subgraph S3["Stage 3 - retrieve"]
    Sparse["Char n-gram BM25"]
    Dense["Qdrant memory MiniLM"]
    RRF["RRF fusion"]
    Hits["Cited evidence"]
  end

  API["FastAPI"]

  P --> MD
  MD --> T
  MD --> V
  T --> X
  V --> X
  X --> HGB
  HGB --> P2
  P2 --> Vit
  Vit --> Type
  Type --> Chunks
  Chunks --> Sparse
  Chunks --> Dense
  Sparse --> RRF
  Dense --> RRF
  RRF --> Hits
  API --> P
  API --> Hits
```



HGB is the **boundary** head only (OpenPSS has no type labels). Types are MiniLM prototypes + keywords. I trained on **OpenPSS-mirror** (Dutch FOIA); hidden packets may differ, so I use multilingual MiniLM and character n-gram BM25. Held-out check: `doc-split-benchmark` our200/test(Multilingual benchmark), F1 **0.64** (HGB) / **0.68** (opt-in Pass 2). Detail: `docs/TECHNICAL_REPORT.md`.

## Setup

```bash
cd ~/Desktop/doc-packet-intelligence
uv sync
```

Optional offline cache (MiniLM, MobileNet, Qwen 0.5B):

```bash
uv run python scripts/download_models.py
```

OpenPSS text JSON (no images) is optional:

```bash
uv run python scripts/download_openpss.py
```

I stream images from Hugging Face at train/eval time, encode them, then drop the pixels.

## API (local)

```bash
uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

- `GET /health`
- `POST /v1/process` JSON pages → documents + chunks (indexes for search)
- `POST /v1/process/pdf`  multipart PDF
- `POST /v1/search` `{ "query": "...", "top_k": 5 }` → evidence citations

Example:

```bash
curl -s http://127.0.0.1:8000/v1/process -H 'content-type: application/json' -d '{
  "stream_id": "demo",
  "pages": [
    {"position": 1, "text": "INVOICE #8821 Amount due EUR 1200"},
    {"position": 2, "text": "Curriculum Vitae Jane Doe"}
  ]
}'
curl -s http://127.0.0.1:8000/v1/search -H 'content-type: application/json' -d '{"query":"INVOICE #8821","top_k":3}'
```



## Docker (evaluators / hidden eval)

What I ship over HTTP: split → type/chunk → search. No training and no OpenPSS download at eval time.

**Requirements:** Docker with **>=6 GB** RAM for the container. **Network only for the first** `docker build` (downloads MiniLM + MobileNet into the image).

```bash
docker compose up --build
# wait for "Application startup complete"
open http://127.0.0.1:8000/docs
```

**Smoke test**

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/process -H 'content-type: application/json' -d '{
  "stream_id": "eval_packet",
  "pages": [
    {"position": 1, "text": "INVOICE #8821 Amount due EUR 1200"},
    {"position": 2, "text": "Curriculum Vitae Jane Doe Experience"}
  ]
}'
curl -s http://127.0.0.1:8000/v1/search -H 'content-type: application/json' \
  -d '{"query":"INVOICE #8821","top_k":3}'
```

**PDF packets:** `POST /v1/process/pdf` with multipart file.

I leave **Pass 2 Qwen** off in the default image (HGB-only, held-out F1 **0.64**). Enabling it is **not** just a runtime flag unless Qwen is already in the image/cache.


| Goal                                   | Command                                               |
| -------------------------------------- | ----------------------------------------------------- |
| Default serve (HGB)                    | `docker compose up --build`                           |
| Bake Qwen into the image (~1 GB extra) | `BUILD_PASS2=1 docker compose build`                  |
| Turn Pass 2 on at run                  | `STAGE1_PASS2=1 docker compose up`                    |
| Per-request                            | `POST /v1/process?pass2=true` or JSON `"pass2": true` |


Need **both** `BUILD_PASS2=1` (build) and `STAGE1_PASS2=1` or `?pass2=true` (run). Runtime alone on the default image cannot download Qwen (`HF_HUB_OFFLINE=1`). Pass 2 is a yes/no vote on `0.40 < P < 0.70`; held-out F1 **0.68**, ~6× slower.

**Local dev** (mount host HF cache): `docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build`

 First api call `/v1/process or /v1/pdf` loads models (~10–30 s).

## Train / eval Stage 1

```bash
STAGE1_MAX_STREAMS=20 STAGE1_TRAIN_REGIMES=SHORT STAGE1_EVAL_MAX_STREAMS=20 \
  uv run python scripts/run_stage1_smoke.py
```

Held-out assignment metrics:

```bash
uv run python scripts/eval_doc_split_benchmark.py
```

Reports: `stage1_doc_split_benchmark.json` (HGB F1 **0.64**), `stage1_doc_split_benchmark_pass2.json` (Qwen vote F1 **0.68**). Pass 2 eval: `uv run python scripts/eval_doc_split_benchmark.py --pass2`.

## Stage 2 / 3

```bash
uv run python scripts/run_stage2_sample.py
uv run python scripts/run_stage3_retrieval.py
uv run pytest tests/ -q
```

I scored Stage 3 on **real OpenPSS SHORT** streams (not synthetic): P@1 **0.625**, P@5 **0.25**, nDCG@5 **0.70**. Report: `benchmarks/reports/stage3_retrieval.json`.



## Hardware

I developed on Apple M2, 8 GB. Compose `mem_limit: 6g`. Default image: HGB + MiniLM + MobileNet, Pass 2 off. Qwen: bake with `BUILD_PASS2=1`, then `STAGE1_PASS2=1` or `?pass2=true`.