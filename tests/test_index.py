"""Tests for index.py — all Qdrant and embedder calls are mocked."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from docsrag.index import build, collection_count, dense_search

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FAKE_CHUNKS = [
    {
        "chunk_id": f"id{i}",
        "source_url": f"https://fastapi.tiangolo.com/page{i}/",
        "heading_path": f"Topic {i}",
        "text": f"This is the text for chunk number {i}.",
        "token_count": 200 + i * 10,
    }
    for i in range(5)
]

FAKE_VECTOR = [0.1] * 1024


@pytest.fixture()
def chunks_file(tmp_path: Path) -> Path:
    p = tmp_path / "chunks.jsonl"
    p.write_text("\n".join(json.dumps(c) for c in FAKE_CHUNKS), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# build()
# ---------------------------------------------------------------------------


def test_build_recreates_collection(chunks_file: Path) -> None:
    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR] * len(FAKE_CHUNKS)),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.count.return_value.count = len(FAKE_CHUNKS)

        build(chunks_file)

        mock_client.create_collection.assert_called_once()
        _, kwargs = mock_client.create_collection.call_args
        assert "collection_name" in kwargs


def test_build_upserts_all_chunks(chunks_file: Path) -> None:
    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR] * len(FAKE_CHUNKS)),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.count.return_value.count = len(FAKE_CHUNKS)

        build(chunks_file)

        all_points = []
        for c in mock_client.upsert.call_args_list:
            all_points.extend(c.kwargs.get("points", []) or c.args[1] if c.args else [])
        # Points are passed as keyword arg
        for upsert_call in mock_client.upsert.call_args_list:
            pts = upsert_call.kwargs.get("points", [])
            all_points.extend(pts)
        # Each chunk gets exactly one point
        upserted_ids = {p.id for pts in
                        [c.kwargs.get("points", []) for c in mock_client.upsert.call_args_list]
                        for p in pts}
        assert len(upserted_ids) == len(FAKE_CHUNKS)


def test_build_upserts_correct_payloads(chunks_file: Path) -> None:
    """Every chunk dict must appear as a point payload."""
    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR] * len(FAKE_CHUNKS)),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.count.return_value.count = len(FAKE_CHUNKS)

        build(chunks_file)

        all_payloads = []
        for upsert_call in mock_client.upsert.call_args_list:
            pts = upsert_call.kwargs.get("points", [])
            all_payloads.extend(p.payload for p in pts)

        chunk_ids_in_payloads = {p["chunk_id"] for p in all_payloads}
        expected_ids = {c["chunk_id"] for c in FAKE_CHUNKS}
        assert chunk_ids_in_payloads == expected_ids


def test_build_vector_dimension(chunks_file: Path) -> None:
    """Every upserted point must carry a 1024-dim vector."""
    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR] * len(FAKE_CHUNKS)),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.count.return_value.count = len(FAKE_CHUNKS)

        build(chunks_file)

        for upsert_call in mock_client.upsert.call_args_list:
            pts = upsert_call.kwargs.get("points", [])
            for p in pts:
                assert len(p.vector) == 1024


# ---------------------------------------------------------------------------
# dense_search()
# ---------------------------------------------------------------------------


def _fake_hit(idx: int, score: float) -> Any:
    hit = MagicMock()
    hit.payload = FAKE_CHUNKS[idx]
    hit.score = score
    return hit


def _mock_query_result(hits: list[Any]) -> MagicMock:
    """Wrap fake hits in a mock that mimics query_points() return value."""
    result = MagicMock()
    result.points = hits
    return result


def test_dense_search_returns_k_results() -> None:
    k = 3
    fake_hits = [_fake_hit(i, 1.0 - i * 0.1) for i in range(k)]

    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR]),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.query_points.return_value = _mock_query_result(fake_hits)

        results = dense_search("how do I declare a query parameter?", k=k)

    assert len(results) == k


def test_dense_search_sorted_by_score_desc() -> None:
    scores = [0.9, 0.7, 0.5]
    fake_hits = [_fake_hit(i, s) for i, s in enumerate(scores)]

    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR]),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.query_points.return_value = _mock_query_result(fake_hits)

        results = dense_search("query", k=3)

    result_scores = [score for _, score in results]
    assert result_scores == sorted(result_scores, reverse=True)


def test_dense_search_returns_chunk_dicts() -> None:
    fake_hits = [_fake_hit(0, 0.95)]

    with (
        patch("docsrag.index.embed_dense", return_value=[FAKE_VECTOR]),
        patch("docsrag.index._client") as mock_client_fn,
    ):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.query_points.return_value = _mock_query_result(fake_hits)

        results = dense_search("path parameter", k=1)

    chunk, score = results[0]
    assert "chunk_id" in chunk
    assert "source_url" in chunk
    assert "text" in chunk
    assert isinstance(score, float)


# ---------------------------------------------------------------------------
# collection_count()
# ---------------------------------------------------------------------------


def test_collection_count_returns_int() -> None:
    with patch("docsrag.index._client") as mock_client_fn:
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.count.return_value.count = 820

        assert collection_count() == 820
        assert isinstance(collection_count(), int)
