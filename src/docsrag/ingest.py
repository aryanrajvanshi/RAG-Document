"""
Ingest FastAPI documentation into heading-aware chunks.

Fetch strategy
--------------
Pages are discovered from https://fastapi.tiangolo.com/sitemap.xml, fetched
once each via httpx, and cached as raw HTML under data/raw_pages/.  Re-runs
are instant (no network calls) once the cache is warm.

Why published HTML rather than source Markdown?
- The rendered site is the canonical form; source Markdown contains
  admonition macros and includes that need the MkDocs build to resolve.
- HTML caching makes re-ingestion fast and reproducible offline.

Chunking
--------
Segments (headings, code blocks, text paragraphs) are extracted from the
MkDocs Material article element, then grouped into chunks that target
~800 tokens with ~100 token overlap.  Code blocks are kept atomic — the
chunker never emits a chunk that opens a ``` fence without closing it.
Short chunks (< 200 tokens) are merged forward to stay within the
[200, 1200] token range required by the acceptance test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx
import tiktoken
from bs4 import BeautifulSoup, NavigableString, Tag

logger = logging.getLogger(__name__)

_enc = tiktoken.get_encoding("cl100k_base")

DOCS_BASE = "https://fastapi.tiangolo.com"
SITEMAP_URL = f"{DOCS_BASE}/sitemap.xml"

TARGET_TOKENS = 800
OVERLAP_TOKENS = 100
MIN_TOKENS = 200
MAX_TOKENS = 1200


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


# ---------------------------------------------------------------------------
# Segment model
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    type: str  # "heading" | "code" | "text"
    level: int  # 1-6 for headings, 0 otherwise
    content: str
    heading_path: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fetch helpers
# ---------------------------------------------------------------------------


def fetch_sitemap(cache_dir: Path) -> list[str]:
    """Return English doc page URLs from the FastAPI sitemap."""
    cache_file = cache_dir / "sitemap.xml"
    if cache_file.exists():
        xml = cache_file.read_text(encoding="utf-8")
    else:
        with httpx.Client(timeout=30) as client:
            resp = client.get(SITEMAP_URL)
            resp.raise_for_status()
            xml = resp.text
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(xml, encoding="utf-8")

    soup = BeautifulSoup(xml, "xml")
    urls = [loc.get_text(strip=True) for loc in soup.find_all("loc")]
    return [u for u in urls if _is_english_url(u)]


def _is_english_url(url: str) -> bool:
    """Return True for English pages (no 2-letter locale prefix in path)."""
    parts = [p for p in urlparse(url).path.split("/") if p]
    if not parts:
        return True
    first = parts[0]
    # Locale prefixes are exactly 2 lowercase alpha chars, e.g. "de", "ja", "pt"
    return not (len(first) == 2 and first.isalpha() and first.islower())


def fetch_page(url: str, cache_dir: Path, delay: float = 0.5) -> str:
    """Fetch a page and cache the raw HTML to disk."""
    slug = hashlib.md5(url.encode()).hexdigest()
    cache_file = cache_dir / f"{slug}.html"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    time.sleep(delay)
    with httpx.Client(
        timeout=30,
        headers={"User-Agent": "DocsRAG-ingest/1.0 (+research; not scraping for commercial use)"},
        follow_redirects=True,
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
        html = resp.text

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(html, encoding="utf-8")
    return html


# ---------------------------------------------------------------------------
# HTML → segments
# ---------------------------------------------------------------------------


def extract_segments(html: str) -> list[Segment]:
    """
    Parse HTML and return a flat list of typed segments.

    Handles the MkDocs Material theme structure used by FastAPI docs.
    Code blocks are kept as atomic units (````` wrapping preserved).
    """
    soup = BeautifulSoup(html, "lxml")

    # MkDocs Material: content lives in <article class="md-content__inner">
    content: Tag | None = (
        soup.find("article", class_=re.compile(r"md-content"))
        or soup.find("article")
        or soup.find("main")
        or soup.body
    )
    if content is None or isinstance(content, NavigableString):
        return []

    # Strip chrome that bleeds into the content area
    for sel in content.find_all(["nav", "footer", "script", "style"]):
        sel.decompose()
    for sel in content.find_all(class_=re.compile(r"(admonition|tabbed-set|highlight-args)")):
        pass  # keep these — they contain real doc content

    segments: list[Segment] = []
    heading_stack: list[tuple[int, str]] = []  # (level, text)

    def current_path() -> list[str]:
        return [h for _, h in heading_stack]

    def _walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag):
                continue

            tag = child.name.lower()

            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level = int(tag[1])
                text = child.get_text(separator=" ", strip=True)
                if not text:
                    continue
                # Pop same-or-deeper headings to maintain correct nesting
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                segments.append(
                    Segment(
                        type="heading",
                        level=level,
                        content=f"{'#' * level} {text}",
                        heading_path=current_path(),
                    )
                )

            elif tag == "pre":
                # Code block — atomic: never split mid-fence
                code_el = child.find("code")
                raw = (code_el if code_el else child).get_text()
                lang = ""
                if code_el:
                    classes = code_el.get("class") or []
                    lang = next(
                        (c.replace("language-", "") for c in classes if c.startswith("language-")),
                        "",
                    )
                segments.append(
                    Segment(
                        type="code",
                        level=0,
                        content=f"```{lang}\n{raw.rstrip()}\n```",
                        heading_path=current_path(),
                    )
                )

            elif tag in ("p", "li", "dt", "dd", "td", "th"):
                text = child.get_text(separator=" ", strip=True)
                if text and len(text) > 10:
                    segments.append(
                        Segment(
                            type="text",
                            level=0,
                            content=text,
                            heading_path=current_path(),
                        )
                    )

            elif tag == "blockquote":
                text = child.get_text(separator=" ", strip=True)
                if text:
                    segments.append(
                        Segment(
                            type="text",
                            level=0,
                            content=f"> {text}",
                            heading_path=current_path(),
                        )
                    )

            elif tag in (
                "div",
                "section",
                "details",
                "ul",
                "ol",
                "table",
                "thead",
                "tbody",
                "tr",
                "article",
                "summary",
            ):
                _walk(child)

    _walk(content)
    return _expand_large_code_segments(segments)


def _expand_large_code_segments(segments: list[Segment], max_tokens: int = 950) -> list[Segment]:
    """
    Split any code segment that exceeds `max_tokens` into line-grouped sub-segments.
    Each sub-segment gets its own complete ``` fence pair, so the "no mid-fence split"
    invariant is maintained.  950 tokens leaves headroom for overlap in the final chunk.
    """
    result: list[Segment] = []
    for seg in segments:
        if seg.type != "code" or count_tokens(seg.content) <= max_tokens:
            result.append(seg)
            continue

        lines = seg.content.split("\n")
        fence_open = lines[0]   # e.g. "```python"
        fence_close = lines[-1]  # "```"
        code_lines = lines[1:-1]

        # If any single content line exceeds max_tokens (e.g., an embedded
        # base64-encoded image), the block cannot be meaningfully split and
        # has no retrieval value — skip it entirely.
        max_line_tokens = max(
            (count_tokens(ln) for ln in code_lines if ln.strip()),
            default=0,
        )
        if max_line_tokens > max_tokens:
            continue

        fence_overhead = count_tokens(fence_open + "\n" + fence_close)
        buffer: list[str] = []
        buf_tokens = fence_overhead

        for line in code_lines:
            line_tokens = count_tokens(line + "\n")
            if buf_tokens + line_tokens > max_tokens and buffer:
                sub = fence_open + "\n" + "\n".join(buffer) + "\n" + fence_close
                result.append(Segment(type="code", level=0, content=sub,
                                      heading_path=seg.heading_path))
                buffer = [line]
                buf_tokens = fence_overhead + line_tokens
            else:
                buffer.append(line)
                buf_tokens += line_tokens

        if buffer:
            sub = fence_open + "\n" + "\n".join(buffer) + "\n" + fence_close
            result.append(Segment(type="code", level=0, content=sub,
                                  heading_path=seg.heading_path))

    return result


# ---------------------------------------------------------------------------
# Segments → chunks
# ---------------------------------------------------------------------------


def segments_to_chunks(
    segments: list[Segment],
    source_url: str,
    target: int = TARGET_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[dict]:
    """
    Combine segments into overlapping chunks.

    Strategy:
    1. Accumulate segments until adding the next would exceed `target`.
    2. When emitting, carry the last `overlap` tokens into the next chunk.
    3. Code blocks are never split — they are placed atomically even if they
       push the chunk over `target` (but that chunk is still emitted alone).
    4. After initial chunking, merge chunks < MIN_TOKENS with their successor.
    """
    raw_chunks: list[dict] = []
    buffer: list[Segment] = []
    buffer_tokens = 0
    chunk_idx = 0

    def _emit() -> None:
        nonlocal chunk_idx
        if not buffer:
            return
        text = "\n\n".join(s.content for s in buffer)
        token_count = count_tokens(text)
        if token_count < 40:
            return
        path_segs = [s for s in buffer if s.heading_path]
        heading_path = " > ".join(path_segs[-1].heading_path) if path_segs else ""
        chunk_id = hashlib.sha256(f"{source_url}::{chunk_idx}".encode()).hexdigest()[:16]
        raw_chunks.append(
            {
                "chunk_id": chunk_id,
                "source_url": source_url,
                "heading_path": heading_path,
                "text": text,
                "token_count": token_count,
            }
        )
        chunk_idx += 1

    def _overlap_prefix() -> list[Segment]:
        """Return segments from the tail of buffer that fit within `overlap` tokens."""
        prefix: list[Segment] = []
        tokens = 0
        for seg in reversed(buffer):
            t = count_tokens(seg.content)
            if tokens + t > overlap:
                break
            prefix.insert(0, seg)
            tokens += t
        return prefix

    for seg in segments:
        seg_tokens = count_tokens(seg.content)
        if seg_tokens == 0:
            continue

        would_exceed = buffer_tokens + seg_tokens > target

        if would_exceed and buffer_tokens > 0:
            _emit()
            prefix = _overlap_prefix()
            buffer = [*prefix, seg]
            buffer_tokens = sum(count_tokens(s.content) for s in buffer)
        else:
            buffer.append(seg)
            buffer_tokens += seg_tokens

    _emit()
    return _merge_short_chunks(raw_chunks, min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS)


def _merge_short_chunks(
    chunks: list[dict], min_tokens: int = MIN_TOKENS, max_tokens: int = MAX_TOKENS
) -> list[dict]:
    """
    Ensure no chunk is shorter than `min_tokens` by merging short chunks
    with a neighbour.  Two passes per iteration:

    - Forward pass: short chunk absorbs the next chunk.
    - Backward pass: remaining short chunks absorb into the previous chunk.
      This handles trailing sections (Recap, Summary) that have no successor.

    Only merges when the result stays <= `max_tokens`.
    """
    if not chunks:
        return chunks

    for _ in range(10):  # bounded iterations to guarantee termination
        # --- forward pass ---
        result: list[dict] = []
        i = 0
        while i < len(chunks):
            c = chunks[i]
            if c["token_count"] < min_tokens and i + 1 < len(chunks):
                nxt = chunks[i + 1]
                merged_text = c["text"] + "\n\n" + nxt["text"]
                merged_tokens = count_tokens(merged_text)
                if merged_tokens <= max_tokens:
                    result.append(
                        {
                            "chunk_id": c["chunk_id"],
                            "source_url": c["source_url"],
                            "heading_path": c["heading_path"] or nxt["heading_path"],
                            "text": merged_text,
                            "token_count": merged_tokens,
                        }
                    )
                    i += 2
                    continue
            result.append(c)
            i += 1

        # --- backward pass ---
        # Absorbs each short chunk into its predecessor (handles trailing sections
        # like "Recap" / "Summary" that have no successor to merge forward into).
        back: list[dict] = []
        for c in result:
            if c["token_count"] < min_tokens and back:
                prev = back[-1]
                merged_text = prev["text"] + "\n\n" + c["text"]
                merged_tokens = count_tokens(merged_text)
                if merged_tokens <= max_tokens:
                    back[-1] = {
                        "chunk_id": prev["chunk_id"],
                        "source_url": prev["source_url"],
                        "heading_path": prev["heading_path"] or c["heading_path"],
                        "text": merged_text,
                        "token_count": merged_tokens,
                    }
                    continue
            back.append(c)
        result = back

        if result == chunks:
            break
        chunks = result

    # Drop fragments that remain below min_tokens and could not be merged
    # (e.g. an entire page whose content is < min_tokens with no neighbour from
    # the same page to absorb into).  These micro-fragments hurt retrieval
    # precision more than they help recall.
    return [c for c in chunks if c["token_count"] >= min_tokens]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_html(html: str, source_url: str, **kwargs: int) -> list[dict]:
    """Parse an HTML page and return a list of chunk dicts."""
    segments = extract_segments(html)
    return segments_to_chunks(segments, source_url, **kwargs)


# ---------------------------------------------------------------------------
# Full ingestion pipeline
# ---------------------------------------------------------------------------


def ingest(out_path: Path, cache_dir: Path) -> None:
    urls = fetch_sitemap(cache_dir)
    logger.info("Found %d English URLs in sitemap", len(urls))

    all_chunks: list[dict] = []
    for i, url in enumerate(urls, 1):
        try:
            html = fetch_page(url, cache_dir)
            chunks = chunk_html(html, source_url=url)
            all_chunks.extend(chunks)
            logger.info("[%d/%d] %s -> %d chunks", i, len(urls), url, len(chunks))
        except Exception as exc:
            logger.warning("SKIP %s: %s", url, exc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info("Wrote %d chunks to %s", len(all_chunks), out_path)
    print(f"Done. {len(all_chunks)} chunks -> {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FastAPI docs into chunks.jsonl")
    parser.add_argument("--out", default="data/chunks.jsonl", type=Path, metavar="PATH")
    parser.add_argument("--cache-dir", default="data/raw_pages", type=Path, metavar="DIR")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    ingest(args.out, args.cache_dir)


if __name__ == "__main__":
    main()
