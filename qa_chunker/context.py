"""Leading-context handling: sectioning, figure units, and pair linking.

The context strategy is SIZE-ADAPTIVE, which is the main lesson from reviewing
the naive design:

  small context  -> distil once into a shared card, attach to every pair.
                    Cheaper than the machinery needed to decide who needs what.
  large context  -> link selectively, because now duplication actually costs.

Q&A-only documents simply produce an empty unit list and take the same path.
"""
from __future__ import annotations

import re

from .contracts import ContextUnit, Figure, Line, QAPair, estimate_tokens
from .normalize import join

SMALL_CONTEXT_TOKENS = 1500   # below this, one shared card beats selective linking
CARD_TOKEN_BUDGET = 340
EXCERPT_TOKEN_BUDGET = 200

HEADING_MAX_CHARS = 80
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# A flattened table arrives as a run of short, punctuation-free lines -- exactly
# what heading detection would otherwise mistake for a stack of headings.
# Detecting the run FIRST is what keeps a table as one unit.
TABLE_LINE_MAX = 45
TABLE_MIN_RUN = 4
MAX_TITLE_LINES = 3


ATX_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
PIPE_ROW_RE = re.compile(r"^\s{0,3}\|.*\|\s*$")
SETEXT_RE = re.compile(r"^\s{0,3}(=+|-{2,})\s*$")


def markdown_heading(line: Line) -> tuple[int, str] | None:
    """(level, text) for an ATX heading, else None."""
    if line.is_figure:
        return None
    match = ATX_RE.match(line.text)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def has_markdown_headings(lines: list[Line]) -> bool:
    """Whether to trust markdown structure or fall back to shape heuristics."""
    return sum(1 for ln in lines if markdown_heading(ln)) >= 2


def _looks_tabular(line: Line) -> bool:
    text = line.text.strip()
    if not text or line.is_figure or len(text) > TABLE_LINE_MAX:
        return False
    return not text.endswith((".", "!", "?", ":", ";"))


def table_runs(lines: list[Line], markdown: bool = False) -> dict[int, tuple[int, int]]:
    """Map each table-row line index to the (start, end) of its run.

    With real markdown, a pipe table is unambiguous, so the shape heuristic
    (runs of short unpunctuated lines) is only used when the content has no
    markdown tables to find. The heuristic is lossy -- it once shredded a
    flattened table into four sections named after its cells.
    """
    if markdown:
        flags = [PIPE_ROW_RE.match(ln.text) is not None and not ln.is_figure for ln in lines]
        if any(flags):
            # A blank line between two pipe rows should not end the table;
            # some extractors double-space their output.
            for i in range(1, len(flags) - 1):
                if not flags[i] and not lines[i].text.strip() and flags[i - 1]:
                    if any(flags[j] for j in range(i + 1, min(i + 3, len(flags)))):
                        flags[i] = True
            return _runs(flags, minimum=2)
    flags = [_looks_tabular(ln) for ln in lines]
    return _runs(flags, minimum=TABLE_MIN_RUN)


def _runs(flags: list[bool], minimum: int) -> dict[int, tuple[int, int]]:
    spans: dict[int, tuple[int, int]] = {}
    i = 0
    while i < len(flags):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < len(flags) and flags[j]:
            j += 1
        if j - i >= minimum:
            for k in range(i, j):
                spans[k] = (i, j)
        i = j
    return spans


def _is_heading(line: Line, nxt: Line | None) -> bool:
    text = line.text.strip()
    if not text or line.is_figure or len(text) > HEADING_MAX_CHARS:
        return False
    if text.endswith((".", ",", ";", ":")):
        return False
    if text.count(" ") > 10:
        return False
    if not any(c.isalpha() for c in text):
        return False
    words = text.split()
    capitalised = sum(1 for w in words if w[:1].isupper()) / max(1, len(words))
    if capitalised < 0.5:
        return False
    return nxt is not None


def split_context_units(
    lines: list[Line], figures: dict[str, Figure], doc_id: str
) -> list[ContextUnit]:
    """Cut the context region into prose sections; figures become their own units."""
    units: list[ContextUnit] = []
    state = {"title": "Introduction", "seq": 0}
    cur_lines: list[Line] = []

    def flush() -> None:
        nonlocal cur_lines
        body = join(cur_lines).strip()
        if not body:
            cur_lines = []
            return
        state["seq"] += 1
        units.append(
            ContextUnit(
                unit_id=f"{doc_id}::ctx::{state['seq']:02d}",
                kind="prose",
                title=state["title"],
                text=body,
                pages=sorted({l.page for l in cur_lines}),
                fig_ids=[l.fig_id for l in cur_lines if l.fig_id],
            )
        )
        cur_lines = []

    markdown = has_markdown_headings(lines)
    spans = table_runs(lines, markdown=markdown)
    i = 0
    while i < len(lines):
        line = lines[i]

        if line.is_figure:
            fig = figures[line.fig_id]
            flush()
            state["seq"] += 1
            units.append(
                ContextUnit(
                    unit_id=f"{doc_id}::ctx::{state['seq']:02d}",
                    kind="figure",
                    title=fig.caption,
                    text=line.text,  # stays a sentinel; restored at emit time
                    pages=sorted({fig.page_start, fig.page_end}),
                    fig_ids=[fig.fig_id],
                )
            )
            i += 1
            continue

        # A detected table becomes exactly one unit, never a stack of headings.
        if i in spans:
            start, end = spans[i]
            flush()
            rows = lines[start:end]
            state["seq"] += 1
            units.append(
                ContextUnit(
                    unit_id=f"{doc_id}::ctx::{state['seq']:02d}",
                    kind="table",
                    title=f"{state['title']} (table)",
                    text=join(rows).strip(),
                    pages=sorted({l.page for l in rows}),
                )
            )
            i = end
            continue

        # Real markdown headings are unambiguous, so when the document has them
        # the shape heuristic is not consulted at all.
        if markdown:
            heading = markdown_heading(line)
            if heading:
                if cur_lines:
                    flush()
                state["title"] = heading[1]
                i += 1
                continue
            cur_lines.append(line)
            i += 1
            continue

        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if _is_heading(line, nxt):
            # A wrapped heading arrives as consecutive heading-like lines
            # ("India: General Reference and Q&A" / "Workbook"). Merge them
            # rather than letting the tail become a section of its own.
            parts = [line.text.strip()]
            j = i + 1
            while (
                j < len(lines)
                and len(parts) < MAX_TITLE_LINES
                and j not in spans
                and not lines[j].is_figure
                and _is_heading(lines[j], lines[j + 1] if j + 1 < len(lines) else None)
                and len(" ".join(parts)) + len(lines[j].text) <= HEADING_MAX_CHARS
            ):
                parts.append(lines[j].text.strip())
                j += 1
            if cur_lines:
                flush()
            state["title"] = " ".join(parts)
            i = j
            continue

        cur_lines.append(line)
        i += 1

    flush()
    return [u for u in units if u.text.strip()]


def summarise_units(units: list[ContextUnit]) -> None:
    """One-line summary per unit. Deterministic; the LLM upgrade slots in here."""
    for unit in units:
        if unit.kind == "figure":
            unit.summary = f"Figure: {unit.title}"
            continue
        flat = re.sub(r"\s+", " ", unit.text).strip()
        first = SENTENCE_END.split(flat)[0] if flat else ""
        unit.summary = (first[:110].rstrip() + "...") if len(first) > 110 else first


def build_context_card(units: list[ContextUnit], doc_title: str) -> str:
    """The compact shared preamble used when the context region is small."""
    parts = [f"Document: {doc_title}"]
    for unit in units:
        label = unit.title.strip()
        summary = unit.summary.strip()
        if not summary:
            continue
        if label and label.lower() not in summary.lower():
            parts.append(f"- {label}: {summary}")
        else:
            parts.append(f"- {summary}")
    card = "\n".join(parts)
    # Never drop trailing sections to fit. The last section is often exactly the
    # one a later question depends on -- dropping the tail silently removed the
    # GDP note that every chart question needs. Shorten each line instead.
    limit = 110
    while estimate_tokens(card) > CARD_TOKEN_BUDGET and limit > 40:
        limit -= 15
        squeezed = [parts[0]]
        for line in parts[1:]:
            squeezed.append(line if len(line) <= limit else line[:limit].rstrip() + "...")
        card = "\n".join(squeezed)
    return card


# --- dependency classification ------------------------------------------------

PAGE_REF_RE = re.compile(
    r"\bpages?\s+(\d+)(?:\s*(?:-|to|through)\s*(\d+))?", re.IGNORECASE
)

# Questions about the ARTIFACT: page order, contents listing, the document's
# own purpose. These are only true of this document, so they must carry its
# identity or they mis-answer queries aimed at other documents in the index.
STRUCTURE_CUES = [
    "table of contents", "which page", "listed first", "listed after",
    "the first five pages", "source pages", "a chunker", "chunking",
    "q&a section", "purpose of the", "practice set",
]
# Questions that need actual content from the leading section.
CONTENT_CUES = [
    "the overview", "the map", "the chart", "the graph", "the figure",
    "the table", "the glossary", "the introduction", "the context section",
    "according to the", "as stated", "the economy section", "illustrative",
    "regional table", "gdp chart", "sample gdp",
]
# Weaker self-referential cues, checked only after content cues.
DOC_CUES = ["this document", "this sample", "this workbook", "in this sample"]

FIGURE_CUES = {
    "map": ("map", "schematic", "locator"),
    "chart": ("chart", "graph", "bar", "gdp trend", "plot"),
    "table": ("table", "regional table"),
}


def classify_pair(pair: QAPair) -> tuple[str, str]:
    """Return (dependency, reason).

    Precedence matters and is not obvious. A page reference is NOT by itself a
    meta signal: "what limitation does the map on page 1 have?" points at
    content, while "which page contains the contents?" points at structure.
    Structure cues are therefore checked first, content cues before the bare
    page-reference rule, and the page reference falls through to content.
    """
    blob = f"{pair.question} {pair.answer}".lower()

    for cue in STRUCTURE_CUES:
        if cue in blob:
            return "document_meta", f"structure cue: {cue!r}"
    for cue in CONTENT_CUES:
        if cue in blob:
            return "content_dependent", f"content cue: {cue!r}"
    for cue in DOC_CUES:
        if cue in blob:
            return "document_meta", f"self-reference cue: {cue!r}"
    page_hit = PAGE_REF_RE.search(blob)
    if page_hit:
        return "content_dependent", f"page reference: {page_hit.group(0)!r}"
    return "self_sufficient", "no referential cue found"


def link_units(
    pair: QAPair, units: list[ContextUnit], figures: dict[str, Figure]
) -> list[str]:
    """Selective linking, used when the context region is large."""
    blob = f"{pair.question} {pair.answer}".lower()
    linked: list[str] = []

    # 1. Explicit page references map deterministically.
    for match in PAGE_REF_RE.finditer(blob):
        start = int(match.group(1))
        wanted = {start}
        if match.group(2):
            wanted |= set(range(start, int(match.group(2)) + 1))
        for unit in units:
            if wanted & set(unit.pages) and unit.unit_id not in linked:
                linked.append(unit.unit_id)

    # 2. Figure / table cues map to figure and table units.
    for cues in FIGURE_CUES.values():
        if not any(cue in blob for cue in cues):
            continue
        for unit in units:
            if unit.kind not in ("figure", "table"):
                continue
            haystack = f"{unit.title} {unit.summary}".lower()
            if any(cue in haystack for cue in cues) and unit.unit_id not in linked:
                linked.append(unit.unit_id)

    # 3. Lexical overlap against unit text. Deliberately strict and capped at
    #    one: this is the weakest signal, and a loose threshold drags in whole
    #    sections that merely share vocabulary.
    q_terms = set(re.findall(r"[a-z]{4,}", blob))
    scored: list[tuple[float, str]] = []
    for unit in units:
        u_terms = set(re.findall(r"[a-z]{4,}", f"{unit.title} {unit.text}".lower()))
        if not u_terms:
            continue
        overlap = len(q_terms & u_terms) / max(1, len(q_terms))
        if overlap >= 0.25:
            scored.append((overlap, unit.unit_id))
    for _score, uid in sorted(scored, reverse=True)[:1]:
        if uid not in linked:
            linked.append(uid)

    # Figures and tables lead. Downstream, titles[0] becomes the human-readable
    # hint on the resolved question, and the excerpt is built in this order --
    # both are worthless if an incidental prose section sorts first.
    by_id = {u.unit_id: u for u in units}
    linked.sort(key=lambda uid: 0 if by_id[uid].kind in ("figure", "table") else 1)
    return linked


def excerpt(
    units: list[ContextUnit], unit_ids: list[str], budget: int = EXCERPT_TOKEN_BUDGET
) -> str:
    """Budgeted excerpt of linked units.

    Truncation happens at SENTENCE boundaries and never inside a figure -- the
    sentinel is one indivisible token here, exactly as everywhere else.
    """
    by_id = {u.unit_id: u for u in units}
    ordered = sorted(
        (uid for uid in unit_ids if uid in by_id),
        key=lambda uid: 0 if by_id[uid].kind in ("figure", "table") else 1,
    )
    out: list[str] = []
    spent = 0
    for uid in ordered:
        unit = by_id.get(uid)
        if unit is None:
            continue
        if unit.kind == "figure":
            piece = unit.text  # whole figure or nothing; never a partial block
        else:
            flat = re.sub(r"\s+", " ", unit.text).strip()
            kept: list[str] = []
            for sentence in SENTENCE_END.split(flat):
                if spent + estimate_tokens(sentence) > budget and kept:
                    break
                kept.append(sentence)
                spent += estimate_tokens(sentence)
            piece = " ".join(kept)
        if not piece.strip():
            continue
        out.append(f"[{unit.title}] {piece}".strip())
        if spent >= budget:
            break
    return "\n".join(out)
