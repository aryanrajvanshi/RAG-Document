# Project: DocsRAG

A production RAG system answering questions over the FastAPI documentation.
(If the corpus differs, it is stated in the daily task.)

## Goals
- Hybrid retrieval (dense + sparse) with reranking.
- An objective eval harness; every retrieval/prompt change is measured.
- Cite-or-refuse generation: answer ONLY from retrieved context, with
  source citations; if the answer isn't in context, say so.
- Deployed FastAPI service with Langfuse tracing and CI.

## Stack (do not substitute without asking)
- Generation: local LLM via Ollama at http://localhost:11434 (OpenAI-compatible
  endpoint), model `qwen2.5:7b`. No API key. Read OLLAMA_BASE_URL and
  OLLAMA_MODEL from env with those defaults.
- Embeddings: BAAI/bge-m3 via FlagEmbedding (dense + sparse), run locally.
- Reranker: BAAI/bge-reranker-v2-m3.
- Vector DB: Qdrant via Docker.
- Eval: ragas (judged by the same local Ollama model) + custom recall@k / MRR.
- Observability: langfuse (self-hosted via Docker).
- API: FastAPI + uvicorn. Demo: Streamlit.
- Packaging: Docker + docker-compose. CI: GitHub Actions.
- Everything must run free and offline; never introduce a paid API.

## Engineering standards
- Python 3.11+, type hints everywhere, ruff for lint/format.
- Keep orchestration explicit and readable — no heavy RAG frameworks.
- Every module gets pytest tests. Network/model calls are mocked in unit tests.
- Config via a single settings module reading env vars; never hardcode secrets.
- Each chunk carries metadata: source_url, heading_path, chunk_id.
- Conventional commit messages. Small, focused commits.

## Working agreement
- Do ONLY the scope described in the current day's task. Do not scaffold
  future days' files.
- After implementing, write/extend tests and tell me the exact command to
  verify, then stop.
