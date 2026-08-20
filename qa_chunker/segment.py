"""Region segmentation and Q&A pair parsing.

Two traps in real documents drive this design:

1. A heading like "Q&A Practice Set Begins on the Next Page" looks like a Q&A
   anchor but is not. Defence: a run of anchors is required, not a single hit.
2. A table of contents ("6. India Q&A practice set .... page 6") matches a bare
   numbered-list pattern on EVERY line, producing a long, convincing run.
   Defence: dialect detection -- a pattern family only qualifies if answers are
   interleaved between its questions.
"""
from __future__ import annotations

import re

from .contracts import Line, QAPair

# The input is markdown, so a marker can arrive dressed as a heading, a list
# item, a blockquote, or bold text: "### Question 1", "**Question 1.**",
# "- Q1:". This prefix absorbs all of those before the marker itself matches.
MD_PREFIX = r"^\s{0,3}(?:#{1,6}\s+)?(?:>\s*)?(?:[-*+]\s+)?(?:\*{1,3}|_{1,3})?\s*"
EMPHASIS = re.compile(r"^(?:\*{1,3}|_{1,3})|(?:\*{1,3}|_{1,3})$")

# Ordered by specificity. Bare numbering is last and weakest on purpose.
Q_DIALECTS: list[tuple[str, re.Pattern[str]]] = [
    ("question_word", re.compile(MD_PREFIX + r"Question\s*(\d+)\s*[.:)\-\u2013]\s*", re.IGNORECASE)),
    ("q_number", re.compile(MD_PREFIX + r"Q\s*(\d+)\s*[.:)\-\u2013]\s*", re.IGNORECASE)),
    ("q_colon", re.compile(MD_PREFIX + r"Q\s*[.:)\-\u2013]\s+", re.IGNORECASE)),
    ("bare_number", re.compile(MD_PREFIX + r"(\d+)\s*[.)]\s+\S")),
]

A_PATTERNS = [
    re.compile(MD_PREFIX + r"Answer\s*[.:)\-\u2013]\s*", re.IGNORECASE),
    re.compile(MD_PREFIX + r"Ans\s*[.:)\-\u2013]\s*", re.IGNORECASE),
    re.compile(MD_PREFIX + r"A\s*[.:)\-\u2013]\s+", re.IGNORECASE),
]


def strip_md(text: str) -> str:
    """Remove leftover emphasis markers from a captured marker remainder,
    e.g. the trailing '**' in '**Question 1.** What is X?'."""
    out = text.strip()
    for _ in range(3):
        new = EMPHASIS.sub("", out).strip()
        if new == out:
            break
        out = new
    return out

MIN_RUN = 3        # anchors needed before we believe a Q&A region has started
MAX_GAP = 40       # max lines between consecutive anchors inside that run


def _match_answer(text: str) -> re.Match[str] | None:
    for pattern in A_PATTERNS:
        m = pattern.match(text)
        if m:
            return m
    return None


def detect_dialect(lines: list[Line]) -> tuple[str, re.Pattern[str]] | None:
    """Pick the question marker family this document actually uses.

    A family qualifies only if an answer marker appears between consecutive
    question markers -- which is exactly what a table of contents lacks.
    """
    best: tuple[int, str, re.Pattern[str]] | None = None
    for name, pattern in Q_DIALECTS:
        hits = [i for i, ln in enumerate(lines) if not ln.is_figure and pattern.match(ln.text)]
        if len(hits) < MIN_RUN:
            continue
        interleaved = 0
        for a, b in zip(hits, hits[1:]):
            if any(_match_answer(lines[k].text) for k in range(a + 1, b)):
                interleaved += 1
        # Require answers between most pairs, not just one lucky hit.
        if interleaved < max(2, int(0.6 * (len(hits) - 1))):
            continue
        score = len(hits)
        if best is None or score > best[0]:
            best = (score, name, pattern)
        # Specific dialects win outright; don't let bare numbering outvote them.
        if name != "bare_number":
            break
    if best is None:
        return None
    return best[1], best[2]


def find_qa_start(lines: list[Line], q_pattern: re.Pattern[str]) -> int | None:
    """First line index of the Q&A region, or None if the doc has no Q&A."""
    hits = [i for i, ln in enumerate(lines) if not ln.is_figure and q_pattern.match(ln.text)]
    if len(hits) < MIN_RUN:
        return None
    for pos in range(len(hits) - MIN_RUN + 1):
        window = hits[pos: pos + MIN_RUN]
        if all(b - a <= MAX_GAP for a, b in zip(window, window[1:])):
            # Confirm at least one answer marker inside the run.
            if any(_match_answer(lines[k].text) for k in range(window[0], window[-1])):
                return window[0]
    return None


def parse_pairs(lines: list[Line], q_pattern: re.Pattern[str]) -> list[QAPair]:
    """Line-oriented state machine. Figure sentinels ride along as ordinary
    lines, so a figure inside an answer stays inside that answer."""
    pairs: list[QAPair] = []
    cur_q: list[Line] = []
    cur_a: list[Line] = []
    cur_num: int | None = None
    mode = "idle"

    def flush() -> None:
        nonlocal cur_q, cur_a, cur_num, mode
        if not cur_q:
            return
        q_text = " ".join(l.text.strip() for l in cur_q if l.text.strip())
        a_text = "\n".join(l.text.strip() for l in cur_a if l.text.strip())
        page_set = sorted({l.page for l in cur_q + cur_a})
        figs = [l.fig_id for l in cur_q + cur_a if l.fig_id]
        warnings: list[str] = []
        if not a_text:
            warnings.append("empty_answer")
        pairs.append(QAPair(
            index=len(pairs) + 1,
            number=cur_num,
            question=q_text,
            answer=a_text,
            pages=page_set,
            fig_ids=figs,
            parse_warnings=warnings,
        ))
        cur_q, cur_a, cur_num, mode = [], [], None, "idle"

    for line in lines:
        if not line.is_figure:
            q_match = q_pattern.match(line.text)
            if q_match:
                flush()
                groups = q_match.groups()
                cur_num = int(groups[0]) if groups and groups[0] else None
                remainder = strip_md(line.text[q_match.end():])
                cur_q = [Line(remainder, line.page)] if remainder else []
                mode = "question"
                continue
            a_match = _match_answer(line.text) if mode in ("question", "answer") else None
            if a_match and mode == "question":
                remainder = strip_md(line.text[a_match.end():])
                cur_a = [Line(remainder, line.page)] if remainder else []
                mode = "answer"
                continue

        if mode == "question":
            cur_q.append(line)
        elif mode == "answer":
            cur_a.append(line)

    flush()
    return pairs


def validate_pairs(pairs: list[QAPair]) -> list[str]:
    """Structural checks. These catch missed anchors, not mis-parses --
    a sampled LLM audit is what catches the quiet failures."""
    problems: list[str] = []
    if not pairs:
        return ["no pairs parsed"]

    numbers = [p.number for p in pairs if p.number is not None]
    if numbers:
        expected = list(range(numbers[0], numbers[0] + len(numbers)))
        if numbers != expected:
            missing = sorted(set(expected) - set(numbers))
            problems.append(f"non-contiguous numbering; gaps at {missing[:10]}")
    for pair in pairs:
        if not pair.answer.strip():
            problems.append(f"pair {pair.index} has an empty answer")
        if not pair.question.strip():
            problems.append(f"pair {pair.index} has an empty question")
    return problems


FOREIGN_Q_RE = re.compile(
    r"(?:^|\n)\s{0,3}(?:#{1,6}\s+)?(?:\*{1,3}|_{1,3})?(?:Question|Q)\s*\d+\s*[.:)]",
    re.IGNORECASE,
)


def has_foreign_marker(text: str) -> bool:
    """Boundary-bleed check: a chunk must not contain another pair's marker."""
    return bool(FOREIGN_Q_RE.search(text))
