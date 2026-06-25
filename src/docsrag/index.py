"""
Qdrant collection management and dense search (Day 2).

Day 2 uses a single unnamed default vector (dense, dim=1024, cosine).
Day 3 will recreate the collection with named dense + sparse vectors.

Collection is always recreated on `build` — no incremental upsert,
which keeps the code simple and the index always consistent with chunks.jsonl.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from docsrag.embed import DENSE_DIM, embed_dense
from docsrag.settings import settings

logger = logging.getLogger(__name__)

UPSERT_BATCH = 64


def _client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------


def build(chunks_path: Path | None = None) -> None:
    """Embed all chunks and load them into Qdrant, recreating the collection."""
    if chunks_path is None:
        chunks_path = Path(settings.chunks_path)

    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
    logger.info("Loaded %d chunks from %s", len(chunks), chunks_path)
    print(f"Loaded {len(chunks)} chunks")

    texts = [c["text"] for c in chunks]
    vectors = embed_dense(texts)

    client = _client()

    if client.collection_exists(settings.qdrant_collection):
        client.delete_collection(settings.qdrant_collection)
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(size=DENSE_DIM, distance=Distance.COSINE),
    )
    logger.info("Collection '%s' (re)created", settings.qdrant_collection)

    points: list[PointStruct] = [
        PointStruct(id=i, vector=vectors[i], payload=chunks[i])
        for i in range(len(chunks))
    ]

    for start in range(0, len(points), UPSERT_BATCH):
        batch = points[start : start + UPSERT_BATCH]
        client.upsert(collection_name=settings.qdrant_collection, points=batch)

    total = collection_count()
    print(f"Index built: {total} points in '{settings.qdrant_collection}'")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def dense_search(query: str, k: int = 5) -> list[tuple[dict, float]]:
    """Return top-k chunks by dense cosine similarity, sorted by score desc."""
    client = _client()
    query_vec = embed_dense([query])[0]
    result = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vec,
        limit=k,
        with_payload=True,
    )
    return [(hit.payload or {}, hit.score) for hit in result.points]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def collection_count() -> int:
    """Return the number of points in the collection."""
    client = _client()
    result = client.count(collection_name=settings.qdrant_collection)
    return result.count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Qdrant index management")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build_p = sub.add_parser("build", help="Embed chunks and load into Qdrant")
    build_p.add_argument("--chunks", default=None, type=Path)

    search_p = sub.add_parser("search", help="Dense search")
    search_p.add_argument("query", type=str)
    search_p.add_argument("--k", type=int, default=5)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "build":
        build(args.chunks)
    elif args.cmd == "search":
        results = dense_search(args.query, k=args.k)
        for rank, (chunk, score) in enumerate(results, 1):
            print(f"\n[{rank}] score={score:.4f}  {chunk.get('source_url','')}")
            print(f"     heading: {chunk.get('heading_path','')}")
            print(f"     {chunk.get('text','')[:200]}...")


if __name__ == "__main__":
    main()
