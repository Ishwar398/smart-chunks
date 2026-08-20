"""Input loading for the extractor's JSON format.

    {"content": "<full markdown, figures inline>",
     "pages":   [{"text": "...", "page_number": 1}, ...]}

The two fields disagree on purpose and both are needed:

  * `content` is authoritative. It is the markdown, and it is the ONLY place
    <figure> blocks appear. Parsing must happen here.
  * `pages` is the only place page numbers exist, and chunks must cite pages
    for traceability.

So the loader aligns pages onto content. Alignment is anchor-based rather than
exact substring matching, because a page's text and the same region of content
are not byte-identical -- content carries figure blocks and markdown syntax that
the page text does not.
"""
from __future__ import annotations

import json
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from .contracts import ExtractedDoc, ExtractedPage, Line
from .figures import FIG_BLOCK_RE

# Anchor lengths are counted in CANONICAL characters (alphanumerics only), not
# raw characters -- see _canon below.
ANCHOR_LENGTHS = (80, 50, 30, 18)
MIN_ANCHOR = 12


class ExtractionFormatError(ValueError):
    """Raised when the input JSON does not match the agreed contract."""


@dataclass
class PageSpan:
    page_number: int
    start: int          # char offset into content
    end: int
    method: str         # anchor | interpolated | single_page


@dataclass
class Alignment:
    spans: list[PageSpan]
    aligned: int
    interpolated: int

    @property
    def quality(self) -> float:
        total = self.aligned + self.interpolated
        return (self.aligned / total) if total else 1.0


def _canon(text: str) -> tuple[str, list[int]]:
    """Reduce to lowercase alphanumerics, with an index map back to the original.

    Whitespace-only normalisation is not enough. The same passage appears as
    "## Questions" in content and "Questions" in the page text, so any anchor
    spanning a heading marker fails to match. Dropping every non-alphanumeric
    character makes matching insensitive to markdown syntax, pipe tables, and
    punctuation differences between the two representations. With anchors of
    18+ characters, false matches are not a practical concern.
    """
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch.isalnum():
            out.append(ch.lower())
            index.append(i)
    return "".join(out), index


def align_pages(content: str, pages: list[ExtractedPage]) -> Alignment:
    """Locate each page's start inside content.

    Only the page START is anchored. Anchoring the end as well would fail
    whenever a figure sits mid-page, since the figure exists in content but not
    in the page text. Page N therefore runs to the start of page N+1.
    """
    if not pages:
        return Alignment([], 0, 0)
    if len(pages) == 1:
        return Alignment(
            [PageSpan(pages[0].page_no, 0, len(content), "single_page")], 1, 0
        )

    flat_content, index_map = _canon(content)
    starts: list[tuple[int, int | None, str]] = []  # (page_number, offset, method)
    cursor = 0

    for page in pages:
        flat_page, _ = _canon(page.text)
        found: int | None = None
        for length in ANCHOR_LENGTHS:
            anchor = flat_page[:length]
            if len(anchor) < MIN_ANCHOR:
                continue
            hit = flat_content.find(anchor, cursor)
            if hit == -1:
                # Tolerate small backward drift from mis-ordered blocks.
                hit = flat_content.find(anchor, max(0, cursor - 400))
            if hit != -1:
                offset = index_map[hit] if hit < len(index_map) else len(content)
                # Snap to the start of the line. A page boundary landing
                # mid-line would orphan its own heading onto the previous page.
                found = content.rfind("\n", 0, offset) + 1
                cursor = hit + max(1, len(anchor) // 2)
                break
        starts.append((page.page_no, found, "anchor" if found is not None else "interpolated"))

    # First page always begins at 0; nothing can precede it.
    if starts and starts[0][1] is None:
        starts[0] = (starts[0][0], 0, "anchor")
    else:
        starts[0] = (starts[0][0], 0, starts[0][2])

    # Fill gaps by even interpolation between known neighbours.
    resolved: list[int] = [s[1] if s[1] is not None else -1 for s in starts]
    for i, value in enumerate(resolved):
        if value != -1:
            continue
        prev_i = i - 1
        while prev_i >= 0 and resolved[prev_i] == -1:
            prev_i -= 1
        next_i = i + 1
        while next_i < len(resolved) and resolved[next_i] == -1:
            next_i += 1
        prev_val = resolved[prev_i] if prev_i >= 0 else 0
        next_val = resolved[next_i] if next_i < len(resolved) else len(content)
        step = (next_val - prev_val) / max(1, (next_i - prev_i))
        resolved[i] = int(prev_val + step * (i - prev_i))

    # Monotonic, then pull each start back over a figure block that sits
    # immediately before it: such a block belongs to the page it introduces,
    # not to the tail of the previous one.
    for i in range(1, len(resolved)):
        resolved[i] = max(resolved[i], resolved[i - 1])
    for i in range(1, len(resolved)):
        head = content[: resolved[i]]
        match = None
        for match in FIG_BLOCK_RE.finditer(head):
            pass
        if match and not content[match.end(): resolved[i]].strip():
            if match.start() > resolved[i - 1]:
                resolved[i] = match.start()

    spans: list[PageSpan] = []
    for i, (page_no, _off, method) in enumerate(starts):
        end = resolved[i + 1] if i + 1 < len(resolved) else len(content)
        spans.append(PageSpan(page_no, resolved[i], end, method))

    aligned = sum(1 for s in spans if s.method in ("anchor", "single_page"))
    return Alignment(spans, aligned, len(spans) - aligned)


def lines_from_content(content: str, alignment: Alignment) -> list[Line]:
    """Split content into lines, tagging each with the page it falls in."""
    if not alignment.spans:
        return [Line(text, 1) for text in content.splitlines()]

    bounds = [span.start for span in alignment.spans]
    numbers = [span.page_number for span in alignment.spans]

    lines: list[Line] = []
    offset = 0
    for text in content.split("\n"):
        idx = bisect_right(bounds, offset) - 1
        page = numbers[max(0, idx)]
        lines.append(Line(text.rstrip(), page))
        offset += len(text) + 1
    return lines


def load_extraction(path: str | Path, doc_id: str | None = None) -> ExtractedDoc:
    """Read and validate the extractor's JSON output."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExtractionFormatError(f"{p.name} is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ExtractionFormatError(
            f"{p.name}: expected a JSON object, got {type(data).__name__}"
        )

    content = data.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ExtractionFormatError(f"{p.name}: 'content' is missing or empty")

    # `or []` would coerce a wrong-typed value (a dict, say) into an empty
    # list and lose every page number without a word.
    raw_pages = data.get("pages", [])
    if raw_pages is None:
        raw_pages = []
    if not isinstance(raw_pages, list):
        raise ExtractionFormatError(f"{p.name}: 'pages' must be a list")

    pages: list[ExtractedPage] = []
    for i, entry in enumerate(raw_pages):
        if not isinstance(entry, dict):
            raise ExtractionFormatError(f"{p.name}: pages[{i}] is not an object")
        text = entry.get("text", "")
        number = entry.get("page_number", i + 1)
        if not isinstance(number, int):
            raise ExtractionFormatError(
                f"{p.name}: pages[{i}].page_number must be an int, got {number!r}"
            )
        pages.append(ExtractedPage(page_no=number, text=text if isinstance(text, str) else ""))

    pages.sort(key=lambda page: page.page_no)

    return ExtractedDoc(
        doc_id=doc_id or p.stem,
        source_path=str(p),
        pages=pages,
        content=content,
        title=_guess_title(content) or (doc_id or p.stem),
    )


ATX = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")


def _guess_title(content: str) -> str | None:
    """First markdown H1, else the first substantial non-figure line."""
    in_figure = False
    for raw in content.splitlines()[:80]:
        line = raw.strip()
        if "<figure" in line.lower():
            in_figure = True
        if in_figure:
            if "</figure" in line.lower():
                in_figure = False
            continue
        match = ATX.match(raw)
        if match and len(match.group(1)) == 1:
            return match.group(2).strip()
    for raw in content.splitlines()[:40]:
        line = raw.strip().lstrip("#").strip()
        if len(line) > 12 and "<" not in line and not line.endswith("."):
            return line
    return None
