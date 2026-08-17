# Technical Report  Document Packet Intelligence

**Hardware:** Apple M2, 8 GB memory.

I got Stages 1–3 plus a FastAPI/Docker serve path working on this laptop. On the held-out `doc-split-benchmark` (our200/test) Stage 1 F1 is 0.64 with HGB alone, 0.68 if I turn on the optional Qwen Pass 2.

---

## 1. Problem understanding

A packet is just a pile of pages glued together in order several real documents, one stream. The assignment isn't "chat over PDFs." I needed something that:

1. finds where one document ends and the next starts (page-level)
2. groups those pages into documents
3. classify a type + confidence on each one
4. structures the text so you can retrieve from it
5. returns evidence with citations.

For (1–2) I treated adjacent pages as a sequence labeling problem (split vs continue), not as one giant VLM call. That's what the assignment stages look like anyway.

**Data.** The brief points at DocSplit v2 (`huggingface.co/nutrientdocs/doc-split-v2`). There was no dataset in that url, so I worked on `nutrientdocs/openpss-mirror` instead. SHORT packets have sparse boundaries (hard). LONG packets split a lot and the streams are huge.

A few problems came with that. OpenPSS is mostly Dutch; hidden eval  might be English or mixed. There's no `document_type` field in the dataset , so Classification Accuracy is not possbile to eval. And I can't use DocSplitv1/v2  weights. So: multilingual MiniLM, character n-gram BM25 (not English MS MARCO / whitespace BM25), types as retrieval tags (keywords + prototypes). Later I ran the same HGB, no retrain, on `doc-split-benchmark` our200/test( multi lingual dataset) and got F1 0.64. 

**Paper I actually read.** Serra Ortega et al., CoSMo (arXiv:2507.10053) is a proper PSS write-up. Their SOTA is SigLIP + Qwen2.5-VL-32B OCR + a Transformer. Their *baseline* is frozen features + XGBoost. I took inspiration of that paper and used lightweight alternatives   MiniLM + MobileNet into HGB .  i wanted to run using better SOTA modelsand compare the results with this baseline but due to RAM, time, and the assignment restriction i could not do it. The failures I measured here are data mix and threshold (Exp A–E), 

---



## 2. System architecture (Stage 1)

```mermaid
flowchart TB
  Pages["Packet pages text + image"]

  subgraph Enc["Encode one stream, drop pixels"]
    MiniLM["MiniLM-L12 multilingual t_i 384-d"]
    Mob["MobileNetV3-Small v_i 576-d"]
  end

  Feat["Pair features x_i: cos text, L1 delta, length, cos vision, 388-d"]
  HGB["HistGradientBoosting + isotonic to P split"]
  Qwen["Optional Qwen 0.5B vote - only if P is between 0.40 and 0.70"]
  Seq["Viterbi + anti-orphan + threshold 0.62"]
  Docs["Documents: doc_id, page_span, split_confidence"]

  Pages --> MiniLM
  Pages --> Mob
  MiniLM --> Feat
  Mob --> Feat
  Feat --> HGB
  HGB --> Qwen
  Qwen --> Seq
  Seq --> Docs
```

Memory trick ("Option A"): load one HF stream, encode text + vision, drop the pixels, keep the vectors. Peak RSS on this machine was about 1.6–1.8 GB.

Pass 2 (Qwen 0.5B) is off unless I ask for it. Default is HGB + Viterbi. When it's on, Qwen only gets a yes/no on pairs sitting in `0.40 < P < 0.70` (around the 0.62 threshold). I don't blend probabilities. Garbage OCR pages get skipped. If Qwen says `{"split": true}` and HGB already had `P > 0.35`, I change  P to 0.72; "continue" leaves HGB alone. Prompt has a few example seams. Same SLM can retag a MiniLM `Other` root. If HGB is already sure (`P ≤ 0.40` or `P ≥ 0.70`), Qwen never runs.

---



## 3. Models, algorithms, alternatives

HGB only answers "is this page pair a boundary?" OpenPSS has no type labels, so I couldn't train a tree on document type even if I wanted to. Types are MiniLM prototypes + keywords, optional Qwen on `Other`. CoSMo's XGBoost baseline is the closest cousin; sklearn HistGradientBoosting + isotonic is what actually runs on this laptop (calibrated `P(split)`, CPU once the features exist). I didn't fine-tune a splitter Transformer. Didn't use DocSplit weights. Didn't make SigLIP/DINOv2 the default vision backbone .


| Choice        | Used                                    | Looked at, didn't use                             | Why                                                                 |
| ------------- | --------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------- |
| Text embedder | `paraphrase-multilingual-MiniLM-L12-v2` | bge-m3, English MiniLM                            | ~120M, multilingual, 8 GB; Dutch train set, unknown hidden language |
| Vision        | MobileNetV3-Small (ImageNet)            | SigLIP / DINOv2 (CoSMo uses SigLIP)               | Cheap layout/scan cue; OpenPSS is roughly a third scans             |
| Splitter      | HistGradientBoosting + isotonic         | Linear model, CoSMo Transformer, DocSplit weights | Fast on CPU after features; specialists forbidden                   |
| Sequence      | Viterbi + anti-orphan                   | Independent argmax, full CRF train                | First page is always a root; weak 1-page orphans get killed         |
| Images        | Stream-encode-drop                      | Dump all JPEGs into `data/`                       | `data/*.json` is text-only (~247 MB); pixels stay in the HF cache   |


Pair vector: text cosine, L1 text delta (384-d), length ratio, length delta, vision cosine -> 388-d.

---



## 4. Experimental methodology

Stage 1 metrics from the assignment:

- Boundary P / R / F1 on pages after position 0 (page 0 is always a root)
- Page grouping accuracy = adjacent-pair correctness (mostly "continue," so this looks nicer than it is)
- ARI on the document IDs you get from those boundaries (this one actually punishes a shredded packet)
- Latency ms/pair, peak RSS, HGB size
- Type accuracy: not scored. No labels.

I never load the full image corpus. Filter HF rows by `stream_id`, decode images only for the streams I'm actually using.

### Runs


| Exp              | Train mix                                                                   | Test                                                                    | Boundary F1            | P         | R        | Notes                                 |
| ---------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------- | --------- | -------- | ------------------------------------- |
| A smoke train    | 20 SHORT streams                                                            | 20 SHORT test                                                           | 0.30                   | 0.28      | 0.31     | Too little diversity                  |
| B LONG-heavy     | 50 SHORT (4.9k pp) + 50 LONG (**38k** pp)                                   | **Full SHORT test** 11,462 pp                                           | 0.40                   | 0.34      | 0.48     | LONG pages dominate; 1312 FP / 673 TP |
| C SHORT-heavy    | 50 SHORT (4.9k) + 50 LONG **capped 80 pp** (3.1k)                           | Full SHORT test                                                         | 0.38 best / 0.33 @0.62 | see sweep |          | Balanced pair counts                  |
| **D full SHORT** | **164 SHORT train (36.3k pp)** + 50 LONG capped 80 (3.1k); **40 SHORT val** | Full SHORT test                                                         | **0.45 @0.62**         | **0.38**  | **0.55** | Threshold chosen on val, not test     |
| **E held-out**   | Exp D model (no retrain)                                                    | `nutrientdocs/doc-split-benchmark` **our200/test** 200 streams / 894 pp | **0.64**               | **0.89**  | **0.50** | Assignment metrics; see 4.1           |


**Threshold sweep (Exp C, stay=0.72), full SHORT test**


| threshold         | P        | R    | F1       | grouping | ARI  |
| ----------------- | -------- | ---- | -------- | -------- | ---- |
| 0.50              | 0.27     | 0.56 | 0.36     | 0.76     | 0.11 |
| **0.55**          | 0.31     | 0.49 | **0.38** | 0.80     | 0.21 |
| **0.62 (config)** | **0.37** | 0.30 | 0.33     | **0.85** | 0.30 |
| 0.68+             | 0.61     | 0.12 | 0.21     | 0.88     | 0.52 |


I left `short_threshold` at 0.62. 0.55 wins F1 by recalling more splits, and you pay for that with extra false cuts. For packets I care more about not shredding documents, so grouping / ARI / precision won. It's a choice, not "whatever sklearn defaulted to."

### 4.1 Held-out: `nutrientdocs/doc-split-benchmark`

```bash
uv run python scripts/eval_doc_split_benchmark.py
# Pass 2: add --pass2 or STAGE1_PASS2=1
```

Same Exp D HGB. Trained on OpenPSS, not this benchmark. Images encoded one stream at a time, then dropped.


| Metric (assignment)    | HGB only (default) | + Pass 2 Qwen vote |
| ---------------------- | ------------------ | ------------------ |
| Boundary Precision     | **0.888**          | 0.829              |
| Boundary Recall        | 0.496              | **0.579**          |
| Boundary F1            | 0.637              | **0.682**          |
| Page Grouping Accuracy | 0.555              | **0.576**          |
| Page Grouping ARI      | **0.329**          | 0.277              |
| TP / FP / FN           | 348 / 44 / 353     | 406 / 84 / 295     |
| Pass 2 queries         | —                  | 154                |
| Inference Latency      | **~40 ms/pair**    | ~252 ms/pair       |
| Peak RSS               | **1.22 GB**        | 1.44 GB            |
| Wall time              | **42 s**           | 200 s              |


JSON: `stage1_doc_split_benchmark.json` (HGB), `stage1_doc_split_benchmark_pass2.json` (Qwen).

Pass 2 picked up 58 extra TPs, also 40 extra FPs, FNs down 58. F1 +4.5 pts. Default stay HGB-only because it's ~6× faster; I flip Pass 2 on if I'd rather catch more seams. Still no type labels, so Classification Accuracy is N/A.

Compared to OpenPSS SHORT test (F1 0.45), this packet set is much cleaner on precision without Pass 2  44 FP vs 348 TP. The usual miss is a missed split (353 FN). Pass 2 brings that down to 295.

Exp C timing, for the record: encode 86 s, fit 65 s, eval 352 s, total ~8.5 min, RSS 1.85 GB, HGB 5.3 MB, ~36 ms/pair on M2 MPS.

### Would more / full-data training help?

A wrong split wrecks everything after it bad `doc_id`, mixed types, retrieval citing the wrong document. That still doesn't mean "train on every OpenPSS page." The runs already show which extra data helped and which extra data just taught the model to split too often.

- 20 -> 50 SHORT streams: F1 0.30 -> roughly 0.33–0.40. More sparse-boundary packets helped.
- Uncapped LONG (Exp B): ~38k LONG pages vs 4.9k SHORT. F1 0.40, but it over-split (1312 FP vs 673 TP). LONG packets *do* split a lot; the tree learned that and then did it on SHORT test.
- Cap LONG at 80 pages (Exp C): pair counts look healthier. F1 still didn't beat Exp B. Those extra LONG pages weren't "unused accuracy," they were the wrong regime.

Full OpenPSS (SHORT+LONG train, ~105k pairs, maybe 1.5–2 h on this M2) is the same mistake at a larger scale. Most of the new pairs would be LONG.

**Exp D, which I actually ran:** every unique SHORT train stream except a 20% val holdout (164 train / 40 val — the JSON has 204 SHORT train streams, not 312). Plus 50 LONG streams capped at 80 pages. Encode 490 s, fit 150 s, val 228 s, test 617 s, total ~25 min, RSS 2.0 GB.

- Val F1 peaked at threshold 0.62 (0.45). Same number as the config. I didn't pick the threshold on test.
- SHORT test F1 = 0.45 (P 0.38, R 0.55, grouping 0.83, ARI 0.32). I had guessed 0.45–0.52. It didn't magically become 0.70.
- vs Exp B (0.40): more SHORT data beat uncapped LONG. FPs are still ugly (1273 vs 777 TP).

SHORT train in this dump is 204 streams / 40.7k pages. I held out 40 streams so val wasn't leaking into HGB. That's the "more SHORT data" run. If I want more F1 after this, I'd look at decode / features / Pass 2, not the leftover LONG pages.

Pass 2 doesn't fix the confident mistakes. Qwen never sees `P ≥ 0.70` false splits or `P ≤ 0.40` misses.

---



## 5. Design decisions

Three that actually mattered:

1. **Cascade (HGB → optional SLM → Viterbi) instead of one VLM.** 8 GB. Qwen only sees the borderline pairs.
2. **Encode a stream, drop the images.** Storing every JPEG in-repo would have killed training on this machine. `data/` JSON is gitignored text.
3. **Scale SHORT, cap LONG.** Exp D got test F1 0.45. Dumping the rest of LONG isn't the next step.

---



## 6. Resource / performance


| Item                          | Value                                       |
| ----------------------------- | ------------------------------------------- |
| Device                        | Apple M2, 8 GB                              |
| Peak RSS (Stage 1 train/eval) | 1.6–1.8 GB                                  |
| HGB artifact                  | ~5 MB                                       |
| Embedders (resident)          | MiniLM + MobileNet (~0.5–1 GB with PyTorch) |
| Inference                     | ~32–42 ms per page-pair including encode    |


---



## 7. Trade-offs

- More LONG pages vs a sane prior: uncapped LONG nudged SHORT F1 up a bit and taught the model to over-split.
- F1 vs grouping: 0.55 vs 0.62. I kept 0.62.
- Language-agnostic retrieval vs English IR defaults. MiniLM is multilingual; whitespace BM25 / MS MARCO wouldn't have been. Stage 3 is char n-grams + MiniLM + RRF.
- No DocSplit-v2 weights. That's the assignment. They'd score higher. I didn't use them.

---



## 8. Future  Enhancements

If I had two more weeks I'd start here:

1. A real multilingual cross-encoder for rerank, if it still fits. Right now I just reorder the RRF top-20 with MiniLM cosine (skip that for ID queries).
2. Gold types on some non-OpenPSS packet, so I could actually train an HGB/MLP type head. I don't have those labels today.
3. CoSMo's heavier models SigLIP, sequence Transformer. I skipped it because of 8 GB, not because I think it's a dead idea.
4. Persist the index past one API process. Right now it's one packet, in memory.

---



## 9. Stage 2 structuring

This runs once Stage 1 has spans. Pass 2 is optional; types and chunks don't need it.

```mermaid
flowchart LR
  Spans["Stage 1 spans"] --> Root["Type on root page MiniLM prototypes + keywords"]
  Root --> Merge["Same-type merge if P split under 0.50"]
  Merge --> Chunk["Per-page chunks atomic markdown tables"]
  Chunk --> Out["Text + breadcrumbs no vectors yet"]
```

PDFs go through `src/ingestion/pdf.py` (PyMuPDF4LLM per page) so tables stay markdown before the same chunker. OpenPSS samples are OCR text . Demo: `uv run python scripts/run_pdf_sample.py` -> `benchmarks/samples/stage2_pdf.json`

**Method**

1. **Type** on the root page of each span. MiniLM cosine vs label prototypes, plus keywords (invoice/factuur, CV/werkervaring, …). Confidence is a softmax over the blended scores. Not scored on OpenPSS. If Pass 2 is on and MiniLM said `Other`, Qwen can overwrite the type (same weights, not a second model).
2. **Same-type merge.** Adjacent spans, same type (not `Other`), join `P(split) < 0.50` → merge. That's for Stage 1 over-splitting. It can't un-glue a missed split.
3. **Chunks.** Per page, never across documents. ~1200 characters, snap to newline then space. Markdown tables stay whole. Breadcrumb `<!-- [DocID | Type | Page] -->`. I didn't do "300 words." No vector index here  Stage 3 writes MiniLM into Qdrant `:memory:`. See 10.

Grouping accuracy 0.83 vs ARI 0.32 / F1 0.45: I treat ARI + F1 as the real grouping picture. Adjacent accuracy is easy to inflate. Types sit on whatever spans Stage 1 produced; over-split + merge is less ugly for type than under-split (two docs glued together).

Samples: `benchmarks/samples/stage2_synthetic.json` (gold splits, assignment-style invoice/CV/letter), `stage2_openpss.json` (real HGB spans). Synthetic packet types Invoice / Resume / Letter; table chunk doesn't split. OpenPSS chunk counts are in the JSON. Slow part is loading MiniLM once; after that it's cheap.

---



## 10. Stage 3 evidence retrieval

Query in, cited chunks out. No generated answer `evidence_text`, `doc_id`, `document_type`, `page`, `score`.

```mermaid
flowchart TB
  Chunks["Stage 2 chunks"]

  Sparse["Char n-gram BM25 n=3-5"]
  Dense["MiniLM 384-d Qdrant memory / numpy fallback"]

  RRF["RRF k=60"]
  ID{"ID-like query?"}
  SparseHeavy["Sparse x2 / dense x0.5 keep RRF order"]
  Rerank["MiniLM cosine rerank RRF top-20"]
  Hits["Top-k citations"]

  Chunks --> Sparse
  Chunks --> Dense
  Sparse --> RRF
  Dense --> RRF
  RRF --> ID
  ID -->|yes| SparseHeavy
  ID -->|no| Rerank
  SparseHeavy --> Hits
  Rerank --> Hits
```

**Sparse.** Character n-grams, not whitespace tokens. OpenPSS is Dutch + OCR. Things like `BWT 35-18-8020` and `WIA_39452` fall apart (or disappear) under English analyzers. Index is in-process.

**Dense.** Same MiniLM as Stage 1/2. Vectors go into Qdrant `:memory:`  no separate server. Numpy cosine if the client isn't there. Packet-scale. Not a disk index.

**Rerank.** No English MS MARCO. After RRF I reorder the top-20 by MiniLM cosine, unless the query looks like an ID, in which case I leave the sparse-heavy order alone.

**Fusion.** Reciprocal rank fusion. Identifier-looking queries (`#8821`, `BWT 35-18-8020`, `KvK`, `WIA_…`) get sparse 2.0 / dense 0.5 so MiniLM doesn't bury an exact code in noisy OCR.

**Eval.** 16 queries I labeled on real OpenPSS SHORT OCR. There's also a synthetic invoice/CV/letter set in the JSON; I don't use that as the headline. 8 queries on `902217__concatenated` (38 pages), 8 on `963387__concatenated` (8 pages). Gold is page. P@k counts unique relevant pages in the top k. nDCG@5 is binary. `benchmarks/reports/stage3_retrieval.json`. `uv run python scripts/run_stage3_retrieval.py`.


| Set              | n      | Recall@1  | Recall@5  | P@1       | P@5      | nDCG@5   | MRR      |
| ---------------- | ------ | --------- | --------- | --------- | -------- | -------- | -------- |
| OpenPSS 902217   | 8      | 0.50      | 0.75      | 0.50      | 0.25     | 0.57     | 0.59     |
| OpenPSS 963387   | 8      | 0.75      | 1.00      | 0.75      | 0.25     | 0.83     | 0.81     |
| **OpenPSS real** | **16** | **0.625** | **0.875** | **0.625** | **0.25** | **0.70** | **0.70** |


P@5 looks low because most queries have one gold page (ceiling is 0.20 if only one page is relevant). P@1 equals Recall@1 here. Index: 50 chunks on 902217 in 1.05 s; 13 chunks on 963387 in 0.43 s (includes Stage 1+2). Queries ~18 ms once MiniLM is warm. Peak RSS ~1.15 GB.

**Misses.** Repeated email legal footers, same kenmerk on a bunch of pages. `o4` (11 december 2018 zienswijze) and `o5` (Museum of Amsterdam Illusions) miss even at @5 duplicated request text and later OCR pages steal the rank. ID queries `BWT` / `WIA` still hit @1 because of the sparse boost.

### Design Q&A (chunking, embeddings, storage, rerank)

**Chunking?** Boundary-aware, tables kept whole, per-page (`src/stage2/chunker.py`). Chunks don't cross Stage 1 spans. Markdown tables are atomic (those `|…|` blocks). Prose is ~1200 characters, snap to `\n` then space. Breadcrumb `<!-- [DocID | Type | Page] -->` so both sparse and dense see who the chunk belongs to. Word windows ("300 words") wreck Dutch OCR and tables.

**Embedding?** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d, ~120M). Same checkpoint for Stage 1 pairs, Stage 2 type prototypes, Stage 3 dense. English MiniLM was a non-starter (Dutch). bge-m3 is too fat for 8 GB.

**Where do vectors live?** Not in Stage 2. Stage 2 emits text + metadata. Dense vectors get built when Stage 3 indexes, in Qdrant `:memory:` (cosine). Numpy matrix if Qdrant isn't installed. Tens of chunks. No disk collection, no Qdrant server.

**Why no cross-encoder?** MS MARCO / bge-reranker is another 0.5–1.5 GB, extra latency, and they're English-centric on Dutch OCR. I fuse char n-gram BM25 + MiniLM with RRF, then MiniLM cosine on the RRF top-20. ID-like queries skip that reorder (sparse 2.0 / dense 0.5). we can use a multilingual reranker.

---



## 11. Server  FastAPI + Docker

API in `src/api/`. MiniLM + HGB load once, lazily.

- `POST /v1/process`  page JSON → Stage 1–2 + index chunks
- `POST /v1/process/pdf` PDF via PyMuPDF4LLM
- `POST /v1/search` evidence hits, not answers
- `GET /health`

Hidden eval: `docker compose up --build` → `http://127.0.0.1:8000/docs`. Image is built`models/boundary_hgb.joblib` + MiniLM + MobileNet (`scripts/download_models_serve.py`; needs network once at build). Runtime is `HF_HUB_OFFLINE=1`. Named volume `hf-cache` so an empty host `~/.cache` doesn't wipe the baked weights. `mem_limit: 6g`. Linux image is CPU-only (no MPS).

Pass 2 in Docker is two steps, not a flag on the default image:

1. Build: `BUILD_PASS2=1 docker compose build` (pulls Qwen, ~1 GB)
2. Run: `STAGE1_PASS2=1 docker compose up`, or `?pass2=true` / `"pass2": true` on `/v1/process`

Default image can't fetch Qwen at runtime. Skip (1) and (2) is a no-op. Held-out: HGB F1 0.64 vs Pass 2 0.68, ~6× slower. 