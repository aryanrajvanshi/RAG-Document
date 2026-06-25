# DocsRAG — 7-Day Build Plan (Execution Reference)

This document is the ground truth for every day's scope.  Claude Code reads this
at the start of each session and uses it to know exactly what has been done and
what comes next.  Keep it updated as each day closes.

---

## How to use this file

1. Read the **Status** table to see which day to work on.
2. Read that day's section in full before writing a line of code.
3. When a day finishes, update the Status table and tick the checklist.
4. Commit this file as part of the day's final commit.

---

## Status

| Day | Topic | Status |
|-----|-------|--------|
| 1 | Ingestion: fetch, clean, chunk | ✅ Done (2026-06-24) |
| 2 | Dense embeddings + Qdrant index | ✅ Done (2026-06-25) |
| 3 | Hybrid retrieval + reranking | 🔲 Next |
| 4 | Eval set + harness | 🔲 |
| 5 | Generation: cite-or-refuse | 🔲 |
| 6 | FastAPI service + Langfuse + Docker | 🔲 |
| 7 | CI, README polish, Streamlit demo | 🔲 |

---

## Repo layout (target end state)

```
docsrag/
├── BUILD_PLAN.md              ← this file
├── CLAUDE.md                  ← standing context / engineering rules
├── README.md                  ← user-facing; updated on Day 7
├── pyproject.toml             ← all dep groups: dev, embed, api, eval, demo
├── Makefile                   ← ingest / build-index / eval / serve / demo / lint / test
├── docker-compose.yml         ← app + qdrant + langfuse  (Day 6)
├── Dockerfile                 ← app image  (Day 6)
├── .env.example               ← documented env vars  (Day 6)
├── .github/workflows/ci.yml  ← lint + pytest + mini eval  (Day 7)
├── src/docsrag/
│   ├── __init__.py
│   ├── settings.py            ← all env vars, single source of truth
│   ├── ingest.py              ✅ Day 1
│   ├── embed.py               ← Day 2  BGE-M3 dense (+ sparse on Day 3)
│   ├── index.py               ← Day 2  Qdrant build + dense_search
│   ├── retrieve.py            ← Day 3  RRF fusion + rerank
│   ├── generate.py            ← Day 5  Ollama cite-or-refuse
│   ├── pipeline.py            ← Day 5  query() end-to-end
│   ├── api.py                 ← Day 6  FastAPI /health + /query
│   └── tracing.py             ← Day 6  Langfuse wrapper
├── eval/
│   ├── qa_set.jsonl           ← Day 4  30–50 labeled Q/A pairs
│   ├── run_eval.py            ← Day 4  recall@k, MRR, RAGAS
│   └── reports/               ← generated reports (committed)
├── scripts/
│   └── quick_retrieval_check.py  ← Day 3  10-query smoke test
├── demo/app.py                ← Day 7  Streamlit UI
└── tests/
    ├── fixtures/sample.html   ✅ Day 1
    ├── test_ingest.py         ✅ Day 1  (23 tests)
    ├── test_index.py          ← Day 2
    ├── test_retrieve.py       ← Day 3
    ├── test_eval.py           ← Day 4
    ├── test_generate.py       ← Day 5
    └── test_api.py            ← Day 6
```

---

## Stack (locked — do not substitute)

| Layer | Choice | Notes |
|-------|--------|-------|
| Generation | Ollama `qwen2.5:7b` | OpenAI-compat API at `http://localhost:11434/v1`. `OLLAMA_BASE_URL` + `OLLAMA_MODEL` env vars. Temperature 0. |
| Embeddings | `BAAI/bge-m3` via FlagEmbedding | Dense **and** sparse from one model. Vector dim = **1024**. |
| Reranker | `BAAI/bge-reranker-v2-m3` | Cross-encoder, pairs with BGE-M3. |
| Vector DB | Qdrant (Docker `qdrant/qdrant`) | Native sparse-vector support. Port 6333. `QDRANT_URL` env var. Collection name `fastapi_docs` (`QDRANT_COLLECTION`). |
| Eval | RAGAS + custom recall/MRR | RAGAS uses local Ollama as judge — zero cost. |
| Observability | Langfuse (self-hosted Docker) | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`. |
| API | FastAPI + uvicorn | Port 8000. |
| Demo | Streamlit | `demo/app.py` calls `http://localhost:8000/query`. |
| Packaging | docker-compose | `app + qdrant + langfuse`. Ollama runs on host. |
| CI | GitHub Actions | Free tier, public repo. |

---

## Engineering rules (from CLAUDE.md — duplicated here for quick reference)

- Python 3.11+, type hints everywhere, ruff for lint/format (line length 100).
- Keep orchestration explicit — no LangChain or LlamaIndex.
- Every new module gets pytest tests. Network/model calls are **mocked** in unit tests.
- Config lives in `src/docsrag/settings.py` only — never hardcode URLs or keys.
- Each chunk carries: `chunk_id`, `source_url`, `heading_path`, `text`, `token_count`.
- Conventional commit messages, 4–6 commits per day, one logical change per commit.

---

## Day 1 — Ingestion ✅

### What was built
- `src/docsrag/settings.py` — central env-var config
- `src/docsrag/ingest.py` — full ingestion pipeline:
  - Sitemap discovery → fetch 152 English FastAPI pages → HTML cache at `data/raw_pages/`
  - `extract_segments()` — MkDocs Material HTML → typed segment list (heading/code/text)
  - `_expand_large_code_segments()` — splits big code blocks by line; drops unsplittable binary blobs (base64)
  - `segments_to_chunks()` — 800-token target, 100-token overlap, code blocks atomic
  - `_merge_short_chunks()` — forward + backward pass; drops irreducible fragments < 200 tokens
  - CLI: `python -m docsrag.ingest --out data/chunks.jsonl [--verbose]`
- `tests/test_ingest.py` — 23 tests; uses `tests/fixtures/sample.html`, no network

### Output
`data/chunks.jsonl` — 820 chunks, all fields present, all token counts in [200, 1200].
(File is gitignored; regenerate with `make ingest` from the warm cache.)

### Key design choices
- Published HTML (not Markdown source) is the canonical form — admonition macros in source need MkDocs to resolve.
- `tiktoken cl100k_base` for token counting (matches BGE-M3 tokenizer closely enough for chunk sizing).
- Chunk IDs are `sha256(source_url::idx)[:16]` — stable across re-runs for the same page order.

---

## Day 2 — Dense Embeddings + Qdrant Index 🔲

### Goal
Embed all 820 chunks with BGE-M3 (dense vectors only; sparse comes Day 3).
Load into Qdrant. Prove a keyword query returns topically correct results.

### Files to create
- `docker-compose.yml` — Qdrant service with persistent volume
- `src/docsrag/embed.py` — BGE-M3 wrapper (dense only today)
- `src/docsrag/index.py` — Qdrant collection management + build + dense_search
- `tests/test_index.py` — mocked tests

### Exact spec

#### `docker-compose.yml`
```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage
volumes:
  qdrant_data:
```
(App service + Langfuse added Day 6.)

#### `src/docsrag/embed.py`
```python
# Public interface Day 2 exposes:
def load_model() -> BGEM3FlagModel   # cached singleton, loaded once
def embed_dense(texts: list[str], batch_size: int = 32) -> list[list[float]]
    # Returns list of 1024-dim vectors.
    # Shows tqdm progress bar over batches.
    # Uses model.encode(texts, batch_size=..., return_dense=True)
```
- Model: `BAAI/bge-m3` loaded via `FlagEmbedding.BGEM3FlagModel`
- Vector dimension: **1024** (BGE-M3 dense output)
- DO NOT add sparse yet — that's Day 3

#### `src/docsrag/index.py`
```python
# Public interface:
def build(chunks_path: Path) -> None
    # 1. Load all chunks from chunks_path
    # 2. Embed with embed_dense()
    # 3. Create Qdrant collection if not exists:
    #    - name: settings.qdrant_collection
    #    - vectors config: size=1024, distance=Cosine
    # 4. Upsert points in batches of 64:
    #    - id: use integer index (Qdrant needs int or UUID)
    #    - vector: dense embedding
    #    - payload: full chunk dict (chunk_id, source_url, heading_path, text, token_count)
    # 5. Print progress

def dense_search(query: str, k: int = 5) -> list[tuple[dict, float]]
    # Returns list of (chunk_payload_dict, score) sorted by score desc.

def collection_count() -> int
    # Returns number of points in the collection.

# CLI:
#   python -m docsrag.index build [--chunks data/chunks.jsonl]
#   python -m docsrag.index search "<query>" [--k 5]
```

#### `tests/test_index.py`
Mock the Qdrant client AND the embedder. Tests must not hit network or load models.
```
test_build_creates_collection         — mock client; assert create_collection called
test_build_upserts_correct_count      — mock client + embedder; assert upsert called with len(chunks) points
test_dense_search_returns_k_results   — mock client.search; assert len(result) == k
test_dense_search_sorted_by_score     — scores descending
test_collection_count_returns_int     — mock client.count
```

### Install dependencies
```bash
pip install -e ".[embed]"          # FlagEmbedding, torch
pip install qdrant-client tqdm
```
Add `qdrant-client>=1.9` and `tqdm>=4.0` to `pyproject.toml` `[project.dependencies]`.

### Acceptance test (run this yourself)
```bash
docker compose up -d qdrant
python -m docsrag.index build
python -m docsrag.index search "how do I add a query parameter"
# Top hits should mention query parameters
pytest tests/test_index.py -q

python -c "
from docsrag.index import collection_count
import json
n = sum(1 for _ in open('data/chunks.jsonl'))
assert collection_count() == n, (collection_count(), n)
print(f'OK: index count {collection_count()} == chunk count {n}')
"
```

### Done when
- `pytest tests/test_index.py` passes
- `collection_count() == 820`
- Top 5 results for "how do I add a query parameter" are visibly about query params

---

## Day 3 — Hybrid Retrieval + Reranking 🔲

### Goal
Add sparse retrieval (BGE-M3 sparse vectors), fuse dense+sparse with RRF, rerank
with `bge-reranker-v2-m3`. Prove hybrid ≥ dense-only on a 10-query smoke test.

### Files to create/modify
- `src/docsrag/embed.py` — add `embed_sparse()` and `embed_both()`
- `src/docsrag/index.py` — extend collection to store sparse vectors; add `sparse_search()`
- `src/docsrag/retrieve.py` — RRF fusion + reranker
- `scripts/quick_retrieval_check.py` — 10-query recall@5 comparison
- `tests/test_retrieve.py`

### Exact spec

#### `embed.py` additions
```python
def embed_sparse(texts: list[str], batch_size: int = 32) -> list[dict[str, list]]
    # Returns list of {"indices": [...], "values": [...]} sparse dicts.
    # Uses model.encode(..., return_sparse=True)["lexical_weights"]
    # Convert to {indices: list[int], values: list[float]} for Qdrant.

def embed_both(texts: list[str], batch_size: int = 32) \
    -> tuple[list[list[float]], list[dict]]
    # Single model pass: return (dense_vectors, sparse_dicts)
    # Uses return_dense=True, return_sparse=True
```

#### `index.py` modifications
- `rebuild_with_sparse()` — recreate collection with TWO vector configs:
  - `dense`: size=1024, distance=Cosine (named vector)
  - `sparse`: SparseVectorParams (named sparse vector)
- Update `build()` to call `embed_both()` and upsert both vector types.
- Add `sparse_search(query, k)` → `list[tuple[dict, float]]`

#### `src/docsrag/retrieve.py`
```python
def rrf_fuse(
    dense_hits: list[tuple[dict, float]],
    sparse_hits: list[tuple[dict, float]],
    k_rrf: int = 60,
    top_n: int = 20,
) -> list[tuple[dict, float]]
    # Reciprocal Rank Fusion.
    # score(d) = sum(1 / (k_rrf + rank_i)) across lists.
    # Returns top_n candidates sorted by fused score.

def rerank(query: str, candidates: list[tuple[dict, float]], k_final: int = 5) \
    -> list[tuple[dict, float]]
    # Load BAAI/bge-reranker-v2-m3 via FlagReranker.
    # Score (query, chunk["text"]) pairs.
    # Return top k_final sorted by reranker score desc.

def retrieve(query: str, k_final: int = 5, k_dense: int = 20, k_sparse: int = 20) \
    -> list[tuple[dict, float]]
    # dense_search(query, k_dense) + sparse_search(query, k_sparse)
    # → rrf_fuse → rerank(k_final)
```

#### `scripts/quick_retrieval_check.py`
10 hand-written `(query, expected_source_url)` pairs covering:
- path params, query params, body, authentication, background tasks, middleware, testing, dependencies, response models, error handling.

Prints:
```
Dense-only  recall@5: 0.X
Hybrid+RRF+rerank recall@5: 0.X
```

#### `tests/test_retrieve.py`
```
test_rrf_fuse_correct_math    — crafted example with known ranks, verify scores
test_rrf_fuse_deduplicates    — same doc in both lists counted once
test_retrieve_returns_k_final — mock dense+sparse search; assert len == k_final
test_rerank_sorted_desc       — scores descending
```

### Acceptance test
```bash
python -m docsrag.index build    # rebuild with sparse vectors
python scripts/quick_retrieval_check.py
# hybrid+rerank recall@5 >= dense-only recall@5
pytest tests/test_retrieve.py -q
```

### Done when
- Hybrid recall@5 ≥ dense-only on the 10-query set (record both numbers)
- Tests pass

---

## Day 4 — Eval Set + Harness 🔲

### Goal
A labeled Q/A JSONL (35–50 rows, including ~8 unanswerable questions) and a
harness that outputs retrieval metrics + RAGAS scores to a committed report.

### Files to create
- `eval/qa_set.jsonl`
- `eval/run_eval.py`
- `tests/test_eval.py`

### `eval/qa_set.jsonl` schema
```jsonl
{"question": "...", "answer": "...", "source_url": "https://...", "answerable": true}
{"question": "...", "answer": null, "source_url": null, "answerable": false}
```
- 35–50 rows total
- ~8 rows with `"answerable": false` (plausible but not in docs)
- Cover a spread of topics: path/query params, body, auth, middleware, testing, DI, responses, background tasks
- Claude generates candidates; **user must hand-verify** before running eval

### `eval/run_eval.py`
```python
# CLI: python eval/run_eval.py [--qa-set eval/qa_set.jsonl] [--out-dir eval/reports]

# Retrieval metrics (answerable rows only):
#   recall@5, recall@10, MRR
#   A hit = source_url of the Q appears in top-k retrieved source_urls

# RAGAS metrics (requires generation — stub if Day 5 not yet built):
#   faithfulness, answer_relevancy, context_precision, context_recall
#   Configure RAGAS to use local Ollama: set ragas LLM to langchain_community
#   OllamaLLM wrapper pointing at OLLAMA_BASE_URL with OLLAMA_MODEL.

# Output:
#   eval/reports/report_<YYYYMMDD_HHMMSS>.md  — markdown metrics table
#   eval/reports/report_<YYYYMMDD_HHMMSS>.json — machine-readable

# Keys in JSON: recall_at_5, recall_at_10, mrr, faithfulness,
#               answer_relevancy, context_precision, context_recall
```

### `tests/test_eval.py`
- Use a 3-row fixture QA set (committed in `tests/fixtures/qa_fixture.jsonl`)
- Mock `retrieve()` and `query()` to return canned results
- Assert all metric keys present and numeric in the JSON output

### Acceptance test
```bash
make eval
ls eval/reports/
python -c "
import glob, json
j = sorted(glob.glob('eval/reports/*.json'))[-1]
m = json.load(open(j))
for k in ['recall_at_5','mrr']:
    assert k in m and isinstance(m[k], (int,float)), k
print('OK:', {k: m[k] for k in ['recall_at_5','mrr']})
"
pytest tests/test_eval.py -q
```

### Done when
- Report file generated with numeric metrics
- Tests pass
- You have hand-verified the Q/A pairs

---

## Day 5 — Generation: Cite-or-Refuse 🔲

### Goal
Wire Ollama (`qwen2.5:7b`) as the generator. The model must answer ONLY from
retrieved context (with `[source_url]` citations) and refuse when the answer
isn't there.

### Prerequisite
```bash
ollama pull qwen2.5:7b     # one-time; ollama serve must be running
```

### Files to create/modify
- `src/docsrag/generate.py`
- `src/docsrag/pipeline.py`
- `eval/run_eval.py` — replace Day 4 stub with real generation
- `tests/test_generate.py`

### `src/docsrag/generate.py`
```python
SYSTEM_PROMPT = """
You are a documentation assistant for FastAPI.
Answer ONLY using the provided context passages.
For every claim, cite the source as [source_url].
If the answer is not contained in the context, reply with exactly:
"I don't have that in the documentation."
Do not guess, do not use prior knowledge.
"""

def generate(
    query: str,
    chunks: list[dict],   # retrieved chunks with source_url, text
) -> dict:
    # Build context string: number each chunk, include source_url header
    # Call Ollama at OLLAMA_BASE_URL (openai-compat), model=OLLAMA_MODEL
    # temperature=0, no streaming
    # Parse response to extract citations (source_urls mentioned in answer)
    # Return:
    #   {
    #     "answer": str,
    #     "citations": list[str],      # source_urls mentioned
    #     "used_chunk_ids": list[str], # chunk_ids passed in
    #   }
```

### `src/docsrag/pipeline.py`
```python
def query(question: str, k: int = 5) -> dict:
    chunks_with_scores = retrieve(question, k_final=k)
    chunks = [c for c, _ in chunks_with_scores]
    result = generate(question, chunks)
    return result   # same shape as generate() output
```

### `tests/test_generate.py`
Mock `httpx.Client.post` (or `openai.OpenAI`) — never call the real Ollama in tests.
```
test_generate_answerable_returns_citation    — context has answer; assert citations non-empty
test_generate_unanswerable_returns_refusal  — empty/irrelevant context; assert refusal string in answer
test_generate_no_fabricated_citation        — refusal path; assert citations == []
test_generate_prompt_includes_context       — assert the system prompt and chunk text appear in the HTTP body
```

### Acceptance test
```bash
ollama pull qwen2.5:7b
# Make sure `ollama serve` is running

python -c "
from docsrag.pipeline import query
r = query('How do I declare a path parameter in FastAPI?')
assert r['citations'], 'should cite a source'
print('ANSWERABLE OK:', r['answer'][:120], '| cites:', r['citations'])
r2 = query('What is FastAPI official stance on time travel?')
assert 'don\\'t have' in r2['answer'].lower() or not r2['citations']
print('UNANSWERABLE OK:', r2['answer'][:120])
"
pytest tests/test_generate.py -q
make eval      # now emits RAGAS faithfulness, answer_relevancy
```

### Done when
- Answerable queries cite real source_urls
- Unanswerable queries return the refusal string
- `make eval` now reports RAGAS metrics (even if slow)
- Tests pass

---

## Day 6 — FastAPI Service + Langfuse + Docker 🔲

### Goal
Wrap the pipeline in a served API with tracing. Bring up the full stack with
`docker compose up`.

### Files to create
- `src/docsrag/api.py`
- `src/docsrag/tracing.py`
- `Dockerfile`
- `docker-compose.yml` (extend from Day 2 skeleton)
- `.env.example`
- `tests/test_api.py`

### `src/docsrag/api.py`
```python
# GET  /health  → {"status": "ok"}
# POST /query   body: {"question": str}
#               response: {"answer": str, "citations": list[str],
#                          "used_chunk_ids": list[str], "latency_ms": float}
# Errors: 422 for bad body, 500 with {"detail": str} on pipeline failure
```

### `src/docsrag/tracing.py`
```python
# Wraps query() with Langfuse tracing.
# Records per request:
#   - total_latency_ms
#   - retrieval_latency_ms
#   - generation_latency_ms
#   - input_token_count (from Ollama response usage)
#   - output_token_count
#   - failure: bool (True on exception)
# Use langfuse.trace() context manager pattern.
# If LANGFUSE_PUBLIC_KEY is empty, tracing is a no-op (so local dev works without Langfuse).
```

### `Dockerfile`
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY src/ src/
RUN pip install -e ".[embed,api]"
EXPOSE 8000
CMD ["uvicorn", "docsrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `docker-compose.yml` (final form)
```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
    volumes: [qdrant_data:/qdrant/storage]

  langfuse:
    image: langfuse/langfuse:latest
    ports: ["3000:3000"]
    environment:
      NEXTAUTH_SECRET: changeme
      SALT: changeme
      DATABASE_URL: postgresql://langfuse:langfuse@langfuse-db/langfuse
    depends_on: [langfuse-db]

  langfuse-db:
    image: postgres:15
    environment:
      POSTGRES_USER: langfuse
      POSTGRES_PASSWORD: langfuse
      POSTGRES_DB: langfuse
    volumes: [langfuse_db_data:/var/lib/postgresql/data]

  app:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    environment:
      QDRANT_URL: http://qdrant:6333
      OLLAMA_BASE_URL: http://host.docker.internal:11434/v1
    depends_on: [qdrant]

volumes:
  qdrant_data:
  langfuse_db_data:
```

### `.env.example`
```
OLLAMA_MODEL=qwen2.5:7b
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=http://localhost:3000
```

### `tests/test_api.py`
Use FastAPI `TestClient`. Mock `pipeline.query()`.
```
test_health_returns_ok
test_query_returns_full_schema        — answer, citations, used_chunk_ids, latency_ms present
test_query_latency_ms_is_numeric
test_query_bad_body_returns_422
```

### Acceptance test
```bash
docker compose up -d --build
curl -s localhost:8000/health
curl -s -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"question":"How do I return a JSON response in FastAPI?"}' | python -m json.tool
pytest tests/test_api.py -q
# Open Langfuse at http://localhost:3000 — confirm a trace appeared
```

### Done when
- `/health` and `/query` respond over HTTP via compose
- A trace appears in Langfuse with latency + token counts
- Tests pass

---

## Day 7 — CI, README Polish, Streamlit Demo 🔲

### Goal
Green CI on every push, a README that passes the 5-minute hiring-engineer test,
and a Streamlit demo with a screen-recording GIF.

### Files to create/modify
- `.github/workflows/ci.yml`
- `README.md` (full rewrite)
- `demo/app.py`
- `tests/fixtures/qa_fixture_ci.jsonl` (3-row set for CI eval, no real model needed)

### `.github/workflows/ci.yml`
```yaml
on: [push, pull_request]
jobs:
  ci:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.11"}
      - run: pip install -e ".[dev]"
      - run: ruff check src/ tests/
      - run: pytest tests/ -q
        # Eval job uses mocked models — no Ollama or Qdrant needed in CI
```

### `README.md` sections (in order)
1. **One-paragraph what/why**
2. **Architecture diagram** (ASCII — copy from current README, expand)
3. **Quickstart** (clone → compose up → curl → see answer)
4. **Eval Results table** (real numbers from Days 3–5)
5. **Failure Analysis** (3–4 query types it handles badly + why + what you'd try next)
6. **Design Decisions** (chunking, why hybrid, cite-or-refuse, why Ollama)
7. Demo GIF (embed at top of README with `![demo](docs/demo.gif)`)

### `demo/app.py`
```python
# Streamlit UI:
# - Text input for question
# - "Ask" button → POST to http://localhost:8000/query
# - Show answer in a text box
# - Show citations as clickable links
# - Show latency_ms
# - Error handling if API is down
```

### CI eval strategy
The CI pipeline runs `pytest` only — all tests mock network/model calls.
`make eval` is NOT run in CI (requires running Qdrant + Ollama).
A `tests/fixtures/qa_fixture_ci.jsonl` with 3 rows and mocked retrieve/generate
is used by `test_eval.py` to keep CI fast.

### Acceptance test (manual)
```bash
ruff check . && pytest -q        # local reproduce of CI
# Push a branch, open a PR, confirm Actions run is green
make demo                        # Streamlit opens; ask a question; see answer + citations
```

Then read the README as a hiring engineer:
- Eval table with real before/after numbers? ✓
- Honest failure analysis (not just wins)? ✓
- Clone-and-run quickstart? ✓
- Demo GIF? ✓

### Done when
- CI green on a PR
- Demo answers a live question with citations
- README passes the 5-minute test
- UPDATE the Status table in this file

---

## Commit conventions

```
feat(module): short description of what and why
fix(module): ...
test(module): ...
chore: ...
docs: ...
```

Aim for 4–6 commits per day, one logical change per commit.
Never commit `data/chunks.jsonl`, `data/raw_pages/`, `.env`, or model caches.

---

## Known issues / gotchas

1. **Windows console encoding** — any `print()` with non-ASCII must use ASCII
   alternatives (e.g. `->` not `→`) or `sys.stdout.reconfigure(encoding='utf-8')`.
2. **BGE-M3 first load** — downloads ~2 GB model on first call. Subsequent calls
   use the HuggingFace cache. Allow 5–10 minutes on first `index build`.
3. **Qdrant named vectors** — Day 2 uses unnamed/default vectors; Day 3 switches
   to named vectors (`dense`, `sparse`). The collection must be **recreated**
   (not migrated) when adding sparse. `index build` always recreates.
4. **base64 blobs in docs** — The stream-data page has base64-encoded PNG
   examples that produce 2000+ token single-line code blocks. These are detected
   and skipped by `_expand_large_code_segments()` in `ingest.py`.
5. **RAGAS + local Ollama** — RAGAS expects a LangChain-compatible LLM interface.
   Use `langchain_community.llms.Ollama` or the newer `langchain_ollama` package.
   Pin to a compatible version if RAGAS breaks on import.
6. **Qdrant client API changes** — `recreate_collection` and `client.search` are
   deprecated/removed in `qdrant-client>=1.9`. Use `collection_exists` +
   `delete_collection` + `create_collection`, and `client.query_points(...)` whose
   results are accessed via `.points`. The mock in tests must mock `query_points`
   (not `search`) and return an object with a `.points` attribute.
7. **Ollama inside Docker** — the app container reaches the host's Ollama via
   `host.docker.internal:11434` (works on Docker Desktop for Mac/Windows;
   on Linux use `--add-host host.docker.internal:host-gateway`).
