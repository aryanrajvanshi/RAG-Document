# DocsRAG

A production-grade RAG system answering questions over the FastAPI documentation.
Hybrid retrieval (dense + sparse BGE-M3), reranking (bge-reranker-v2-m3),
local LLM generation (Ollama / qwen2.5:7b), and an objective eval harness.

> **Status:** Day 1 — ingestion pipeline complete.

## Architecture

```
docs HTML  →  ingest  →  chunks.jsonl
                            ↓
                       Qdrant (dense + sparse)
                            ↓
query  →  hybrid RRF  →  rerank  →  Ollama (qwen2.5:7b)  →  answer + citations
                                          ↓
                                    Langfuse tracing
```

## Quickstart

```bash
# 1. Install
pip install -e ".[dev,embed,api,eval,demo]"

# 2. Ingest docs
make ingest          # writes data/chunks.jsonl

# 3. Build index (Day 2+)
make build-index

# 4. Evaluate (Day 4+)
make eval

# 5. Serve API (Day 6+)
make serve

# 6. Run demo (Day 7+)
make demo
```

## Eval Results

*To be filled after Days 3–5.*

| Metric | Dense-only | Hybrid + Rerank |
|--------|-----------|-----------------|
| recall@5 | — | — |
| recall@10 | — | — |
| MRR | — | — |
| RAGAS faithfulness | — | — |
| RAGAS answer relevancy | — | — |

## Design Decisions

**Chunking (Day 1):** Heading-aware chunker that splits on H1/H2/H3 boundaries
and targets ~800 tokens per chunk with ~100 token overlap. Code blocks are kept
atomic (never split mid-fence).

**Why hybrid retrieval (Day 3):** BGE-M3 produces both dense and sparse vectors
from a single model pass. RRF fusion combines semantic similarity (dense) with
keyword precision (sparse). In practice, sparse retrieval rescues exact-match
queries that confuse the dense encoder.

**Why cite-or-refuse (Day 5):** The model is instructed to quote only from
retrieved context and return a fixed refusal string when the answer is not
present. This makes hallucinations detectable at eval time (faithfulness < 1.0).

## Failure Analysis

*To be filled after Day 5 eval.*
