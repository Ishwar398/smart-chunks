"""Page joining and boilerplate removal.

Boilerplate is DETECTED on the raw pages (where page structure is still
available) and REMOVED after masking (where figures are already out of reach).
"""
from __future__ import annotations

import re
from collections import Counter

from .contracts import ExtractedDoc, Line

EDGE_LINES = 3          # how many lines at each page edge can be boilerplate
MIN_PAGE_RATIO = 0.6    # a line must recur on this share of pages to qualify
PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d+\s*$", re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def detect_boilerplate(doc: ExtractedDoc) -> set[str]:
    """Find running headers/footers by frequency at the page edges."""
    counts: Counter[str] = Counter()
    for page in doc.pages:
        page_lines = [ln for ln in page.text.splitlines() if ln.strip()]
        edges = page_lines[:EDGE_LINES] + page_lines[-EDGE_LINES:]
        for text in set(_norm(ln) for ln in edges):
            if text:
                counts[text] += 1

    threshold = max(2, int(len(doc.pages) * MIN_PAGE_RATIO))
    boiler = {text for text, n in counts.items() if n >= threshold}

    # Bare page numbers vary per page so they never hit the frequency
    # threshold; catch them structurally instead.
    for page in doc.pages:
        page_lines = [ln for ln in page.text.splitlines() if ln.strip()]
        for ln in page_lines[:EDGE_LINES] + page_lines[-EDGE_LINES:]:
            if PAGE_NUM_RE.match(ln):
                boiler.add(_norm(ln))
    return boiler


def to_lines(doc: ExtractedDoc) -> list[Line]:
    """Flatten pages into one line stream, each line remembering its page."""
    lines: list[Line] = []
    for page in doc.pages:
        for raw in page.text.splitlines():
            lines.append(Line(raw.rstrip(), page.page_no))
    return lines


def strip_boilerplate(lines: list[Line], boiler: set[str]) -> tuple[list[Line], int]:
    """Drop running headers/footers. Sentinel lines are never touched."""
    kept: list[Line] = []
    removed = 0
    for line in lines:
        if line.is_figure:
            kept.append(line)
            continue
        if _norm(line.text) in boiler:
            removed += 1
            continue
        kept.append(line)
    return kept, removed


def collapse_blanks(lines: list[Line]) -> list[Line]:
    """Squeeze runs of blank lines; keep one as a paragraph separator."""
    out: list[Line] = []
    for line in lines:
        if not line.text.strip():
            if out and not out[-1].text.strip():
                continue
        out.append(line)
    while out and not out[0].text.strip():
        out.pop(0)
    while out and not out[-1].text.strip():
        out.pop()
    return out


def join(lines: list[Line]) -> str:
    return "\n".join(line.text for line in lines)


def pages_of(lines: list[Line]) -> list[int]:
    seen = sorted({line.page for line in lines})
    return seen
