"""Tests for the ingest module — all use a local HTML fixture, no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docsrag.ingest import (
    _is_english_url,
    _merge_short_chunks,
    chunk_html,
    count_tokens,
    extract_segments,
)

FIXTURE_HTML = (Path(__file__).parent / "fixtures" / "sample.html").read_text(encoding="utf-8")
FIXTURE_URL = "https://fastapi.tiangolo.com/tutorial/query-params/"

REQUIRED_FIELDS = {"chunk_id", "source_url", "heading_path", "text", "token_count"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chunks() -> list[dict]:
    return chunk_html(FIXTURE_HTML, source_url=FIXTURE_URL)


# ---------------------------------------------------------------------------
# Basic structural tests
# ---------------------------------------------------------------------------


def test_chunks_non_empty(chunks: list[dict]) -> None:
    assert len(chunks) > 0, "Expected at least one chunk from fixture HTML"


def test_all_metadata_fields_present(chunks: list[dict]) -> None:
    for i, chunk in enumerate(chunks):
        missing = REQUIRED_FIELDS - chunk.keys()
        assert not missing, f"Chunk {i} missing fields: {missing}"


def test_token_counts_in_range(chunks: list[dict]) -> None:
    for i, chunk in enumerate(chunks):
        tc = chunk["token_count"]
        assert 200 <= tc <= 1200, (
            f"Chunk {i} token_count={tc} out of [200, 1200]. "
            f"heading_path={chunk['heading_path']!r}"
        )


def test_token_count_matches_text(chunks: list[dict]) -> None:
    """Stored token_count must match the actual text within 5% (tiktoken rounding)."""
    for i, chunk in enumerate(chunks):
        actual = count_tokens(chunk["text"])
        stored = chunk["token_count"]
        assert abs(actual - stored) <= max(5, int(stored * 0.05)), (
            f"Chunk {i}: stored={stored}, computed={actual}"
        )


def test_no_chunk_splits_code_fence(chunks: list[dict]) -> None:
    """Every ``` must have a matching close fence within the same chunk."""
    for i, chunk in enumerate(chunks):
        count = chunk["text"].count("```")
        assert count % 2 == 0, (
            f"Chunk {i} has an odd number of ``` fences ({count}), "
            f"meaning a code block was split. heading_path={chunk['heading_path']!r}"
        )


def test_source_url_preserved(chunks: list[dict]) -> None:
    for chunk in chunks:
        assert chunk["source_url"] == FIXTURE_URL


def test_chunk_ids_unique(chunks: list[dict]) -> None:
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_ids must be unique within a page"


def test_heading_path_non_empty(chunks: list[dict]) -> None:
    """At least some chunks should have a non-empty heading_path."""
    with_path = [c for c in chunks if c["heading_path"]]
    assert len(with_path) > 0, "No chunks have a heading_path"


# ---------------------------------------------------------------------------
# Segment extraction
# ---------------------------------------------------------------------------


def test_extracts_code_segments() -> None:
    segs = extract_segments(FIXTURE_HTML)
    code_segs = [s for s in segs if s.type == "code"]
    assert len(code_segs) >= 3, f"Expected >=3 code blocks in fixture, got {len(code_segs)}"


def test_code_segments_wrapped_in_fences() -> None:
    segs = extract_segments(FIXTURE_HTML)
    for seg in segs:
        if seg.type == "code":
            assert seg.content.startswith("```"), "Code segment must start with ```"
            assert seg.content.endswith("```"), "Code segment must end with ```"


def test_heading_segments_have_hashes() -> None:
    segs = extract_segments(FIXTURE_HTML)
    heading_segs = [s for s in segs if s.type == "heading"]
    assert len(heading_segs) >= 4, "Expected >=4 headings in fixture"
    for seg in heading_segs:
        assert seg.content.startswith("#"), f"Heading missing '#': {seg.content!r}"


def test_sidebar_and_footer_excluded() -> None:
    segs = extract_segments(FIXTURE_HTML)
    all_text = " ".join(s.content for s in segs).lower()
    assert "sidebar content" not in all_text
    assert "footer" not in all_text


# ---------------------------------------------------------------------------
# Merge logic
# ---------------------------------------------------------------------------


def test_merge_short_chunks_combines_small() -> None:
    def _t(cid: str, text: str, tc: int) -> dict:
        return {"chunk_id": cid, "source_url": "u", "heading_path": "",
                "text": text, "token_count": tc}

    tiny = [_t("a", "short", 10), _t("b", "also short piece of text here", 8)]
    merged = _merge_short_chunks(tiny, min_tokens=200, max_tokens=1200)
    # Two tiny chunks should be merged into one
    assert len(merged) == 1
    assert "short" in merged[0]["text"]
    assert "also short" in merged[0]["text"]


def test_merge_does_not_exceed_max() -> None:
    """Chunks that would exceed max_tokens when merged are left separate."""
    big_text = "word " * 300  # ~300 tokens

    def _chunk(cid: str) -> dict:
        return {"chunk_id": cid, "source_url": "u", "heading_path": "", "text": big_text,
                "token_count": 300}

    c1, c2 = _chunk("a"), _chunk("b")
    # min_tokens=350 triggers merge attempt; merged ≈600 <= 1200 so it merges
    merged = _merge_short_chunks([c1, c2], min_tokens=350, max_tokens=1200)
    assert len(merged) == 1

    # Merge is blocked when it would exceed max_tokens
    c3 = _chunk("c")
    merged2 = _merge_short_chunks([c1, c2, c3], min_tokens=350, max_tokens=500)
    # 300 + 300 = 600 > 500, so no merge
    assert len(merged2) == 3


# ---------------------------------------------------------------------------
# URL filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://fastapi.tiangolo.com/", True),
        ("https://fastapi.tiangolo.com/tutorial/", True),
        ("https://fastapi.tiangolo.com/tutorial/query-params/", True),
        ("https://fastapi.tiangolo.com/de/tutorial/", False),
        ("https://fastapi.tiangolo.com/ja/tutorial/query-params/", False),
        ("https://fastapi.tiangolo.com/pt/", False),
        ("https://fastapi.tiangolo.com/advanced/", True),
    ],
)
def test_is_english_url(url: str, expected: bool) -> None:
    assert _is_english_url(url) is expected


# ---------------------------------------------------------------------------
# Serialisability
# ---------------------------------------------------------------------------


def test_chunks_are_json_serialisable(chunks: list[dict]) -> None:
    for chunk in chunks:
        serialised = json.dumps(chunk)
        roundtripped = json.loads(serialised)
        assert roundtripped["chunk_id"] == chunk["chunk_id"]
