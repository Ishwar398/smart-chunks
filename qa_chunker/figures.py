"""Protected-span masking: what makes <figure> blocks (and code fences) atomic.

Every protected span is replaced by an opaque one-line sentinel BEFORE any
other stage runs. From that point on, no splitter in the pipeline -- boilerplate
removal, region segmentation, Q&A parsing, section splitting, truncation -- can
cut one in half, because to those stages it is a single indivisible token.

Correct by construction rather than by vigilance: any stage added later inherits
the guarantee for free.

The extractor's figure shape is:

    <figure>
      <narration>Image narration, if any</narration>
      <bloburl>https://.../image.png</bloburl>
    </figure>

Narration is the retrievable text. The blob URL is a pointer: it belongs in
chunk metadata, not in text handed to an embedding model or an LLM.
"""
from __future__ import annotations

import re

from .contracts import Figure, Line

FIG_OPEN_RE = re.compile(r"<figure\b([^>]*)>", re.IGNORECASE)
FIG_CLOSE_RE = re.compile(r"</figure\s*>", re.IGNORECASE)
FIG_BLOCK_RE = re.compile(r"<figure\b[^>]*>.*?</figure\s*>", re.DOTALL | re.IGNORECASE)
NARRATION_RE = re.compile(r"<narration\b[^>]*>(.*?)</narration\s*>", re.DOTALL | re.IGNORECASE)
BLOBURL_RE = re.compile(r"<bloburl\b[^>]*>(.*?)</bloburl\s*>", re.DOTALL | re.IGNORECASE)
ATTR_RE = re.compile(r"(\w+)\s*=\s*\"([^\"]*)\"")
FENCE_RE = re.compile(r"^\s{0,3}(```+|~~~+)")

# No downstream regex can match inside these: no digit adjacent to a bare Q, no
# '.' ':' or ')' after a number, no newline, no markdown syntax.
SENTINEL_FMT = "⟦FIG-{}⟧"
SENTINEL_RE = re.compile(r"⟦FIG-([0-9a-f]{4})⟧")
FENCE_SENTINEL_FMT = "⟦CODE-{}⟧"
FENCE_SENTINEL_RE = re.compile(r"⟦CODE-([0-9a-f]{4})⟧")

CAPTION_MAX = 140
SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def _caption_from(narration: str, blob_url: str, attrs: dict[str, str]) -> str:
    """Prefer the narration's first sentence; fall back to an attribute, then
    to the image filename. Never return an empty caption."""
    for key in ("caption", "alt", "title", "label"):
        if attrs.get(key, "").strip():
            return attrs[key].strip()[:CAPTION_MAX]

    flat = re.sub(r"\s+", " ", narration).strip()
    if flat:
        first = SENTENCE_END.split(flat)[0]
        return (first[:CAPTION_MAX].rstrip() + "...") if len(first) > CAPTION_MAX else first

    if blob_url.strip():
        tail = blob_url.strip().rstrip("/").split("/")[-1].split("?")[0]
        if tail:
            return f"image {tail}"
    return "figure with no narration"


def _parse_block(block: str, attrs: dict[str, str]) -> tuple[str, str, str, bool]:
    """Return (inner, narration, blob_url, has_narration)."""
    inner = FIG_CLOSE_RE.sub("", FIG_OPEN_RE.sub("", block)).strip()

    narr_match = NARRATION_RE.search(block)
    blob_match = BLOBURL_RE.search(block)

    if narr_match is not None:
        narration = narr_match.group(1).strip()
    else:
        # No <narration> child: treat whatever is inside, minus the blob url,
        # as the narration so older or partial output still carries text.
        narration = BLOBURL_RE.sub("", inner).strip()

    blob_url = blob_match.group(1).strip() if blob_match else ""
    return inner, narration, blob_url, bool(narration)


def mask_figures(lines: list[Line]) -> tuple[list[Line], dict[str, Figure]]:
    """Collapse each <figure> block into one sentinel Line.

    Operates at line level rather than on the joined string so the line -> page
    mapping survives intact, including for figures spanning a page break
    (page_start and page_end then differ).
    """
    out: list[Line] = []
    figures: dict[str, Figure] = {}
    counter = 0

    i = 0
    while i < len(lines):
        line = lines[i]
        open_match = FIG_OPEN_RE.search(line.text)
        if not open_match:
            if FIG_CLOSE_RE.search(line.text):
                # Stray closer with no opener: drop the tag, keep any text.
                stripped = FIG_CLOSE_RE.sub("", line.text).strip()
                if stripped:
                    out.append(Line(stripped, line.page))
                i += 1
                continue
            out.append(line)
            i += 1
            continue

        prefix = line.text[: open_match.start()].strip()
        if prefix:
            out.append(Line(prefix, line.page))

        attrs = dict(ATTR_RE.findall(open_match.group(1) or ""))
        page_start = line.page
        buf = [line.text[open_match.start():]]
        page_end = line.page
        repaired = False

        if not FIG_CLOSE_RE.search(buf[0]):
            j = i + 1
            while j < len(lines):
                buf.append(lines[j].text)
                page_end = lines[j].page
                if FIG_CLOSE_RE.search(lines[j].text):
                    break
                # A second opener before a closer means this block never closed.
                # Repair at that structural boundary rather than swallowing the
                # rest of the document.
                if FIG_OPEN_RE.search(lines[j].text):
                    buf.pop()
                    page_end = lines[j - 1].page
                    repaired = True
                    j -= 1
                    break
                j += 1
            else:
                repaired = True
                j = len(lines) - 1
            i = j

        block = "\n".join(buf)
        if repaired or not FIG_CLOSE_RE.search(block):
            block = block.rstrip() + "\n</figure>"
            repaired = True

        close_match = FIG_CLOSE_RE.search(block)
        suffix = ""
        if close_match and close_match.end() < len(block):
            suffix = block[close_match.end():].strip()
            block = block[: close_match.end()]

        inner, narration, blob_url, has_narration = _parse_block(block, attrs)
        fig_id = f"{counter:04x}"
        figures[fig_id] = Figure(
            fig_id=fig_id,
            raw=block,
            inner=inner,
            narration=narration,
            blob_url=blob_url,
            caption=_caption_from(narration, blob_url, attrs),
            page_start=page_start,
            page_end=page_end,
            attrs=attrs,
            repaired=repaired,
            has_narration=has_narration,
        )
        out.append(Line(SENTINEL_FMT.format(fig_id), page_start, fig_id=fig_id))
        if suffix:
            out.append(Line(suffix, page_end))
        counter += 1
        i += 1

    return out, figures


def mask_code_fences(lines: list[Line]) -> tuple[list[Line], dict[str, str]]:
    """Same treatment for fenced code blocks.

    Markdown content can carry fences whose contents look like anything --
    including a line reading "Question 1." -- so they get the same protection.
    """
    out: list[Line] = []
    blocks: dict[str, str] = {}
    counter = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        match = FENCE_RE.match(line.text) if not line.is_figure else None
        if not match:
            out.append(line)
            i += 1
            continue
        marker = match.group(1)[0] * 3
        buf = [line.text]
        j = i + 1
        while j < len(lines):
            buf.append(lines[j].text)
            if lines[j].text.strip().startswith(marker):
                break
            j += 1
        key = f"{counter:04x}"
        blocks[key] = "\n".join(buf)
        out.append(Line(FENCE_SENTINEL_FMT.format(key), line.page))
        counter += 1
        i = j + 1
    return out, blocks


def clean_figure_bodies(figures: dict[str, Figure], boilerplate: set[str]) -> None:
    """Strip page headers/footers trapped inside a page-spanning figure.

    Masking must happen before boilerplate removal (safety first), so a figure
    straddling a page break keeps that page's header inside it. The body is a
    known, bounded string here, so cleaning it in isolation is safe -- unlike
    running the global line filter across the document.
    """
    for fig in figures.values():
        if fig.page_end == fig.page_start:
            continue
        kept = [ln for ln in fig.raw.splitlines() if ln.strip().lower() not in boilerplate]
        fig.raw = "\n".join(kept)
        inner, narration, blob_url, has_narration = _parse_block(fig.raw, fig.attrs)
        fig.inner, fig.narration, fig.blob_url = inner, narration, blob_url
        fig.has_narration = has_narration


def render(fig: Figure, mode: str) -> str:
    """How a figure appears in a given text field.

    full    -> tags plus narration. The blob URL is deliberately omitted: it is
               a storage pointer, useless to a model, and it survives in the
               chunk's `figures` metadata instead.
    caption -> a one-line stand-in, so a verbose narration cannot swamp the
               question's signal in the embedding vector.
    """
    if mode == "caption":
        return f"[Figure: {fig.caption}]"
    if mode == "drop":
        return ""
    body = fig.narration if fig.narration else "(no narration available)"
    return f"<figure>\n{body}\n</figure>"


def restore(text: str, figures: dict[str, Figure], mode: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        fig = figures.get(match.group(1))
        return render(fig, mode) if fig else ""

    return SENTINEL_RE.sub(_sub, text)


def restore_fences(text: str, blocks: dict[str, str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        return blocks.get(match.group(1), "")

    return FENCE_SENTINEL_RE.sub(_sub, text)


def find_sentinels(text: str) -> list[str]:
    return SENTINEL_RE.findall(text) + FENCE_SENTINEL_RE.findall(text)


def tags_balanced(text: str) -> bool:
    """Emit-time invariant: no chunk may carry an unpaired figure tag."""
    return len(FIG_OPEN_RE.findall(text)) == len(FIG_CLOSE_RE.findall(text))
