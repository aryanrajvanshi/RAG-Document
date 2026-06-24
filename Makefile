.PHONY: install ingest build-index eval serve demo lint test

install:
	pip install -e ".[dev,embed,api,eval,demo]"

# --- Day 1: Ingestion ---
ingest:
	python -m docsrag.ingest --out data/chunks.jsonl --verbose

# --- Day 2: Index ---
build-index:
	docker compose up -d qdrant
	python -m docsrag.index build

# --- Day 3: Retrieval check ---
retrieval-check:
	python scripts/quick_retrieval_check.py

# --- Day 4/5: Evaluation ---
eval:
	python eval/run_eval.py

# --- Day 6: API ---
serve:
	docker compose up --build

# --- Day 7: Demo ---
demo:
	streamlit run demo/app.py

# --- Development ---
lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

lint-fix:
	ruff check --fix src/ tests/
	ruff format src/ tests/

test:
	pytest tests/ -q

test-cov:
	pytest tests/ --cov=src/docsrag --cov-report=term-missing
