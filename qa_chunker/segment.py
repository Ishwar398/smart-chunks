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
from dataclasses import dataclass

from .contracts import Line, QAPair

# The input is markdown, so a marker can arrive dressed as a heading, a list
# item, a blockquote, or bold text: "### Question 1", "**Question 1.**",
# "- Q1:". This prefix absorbs all of those before the marker itself matches.
MD_PREFIX = r"^\s{0,3}(?:#{1,6}\s+)?(?:>\s*)?(?:[-*+]\s+)?(?:\*{1,3}|_{1,3})?\s*"
EMPHASIS = re.compile(r"^(?:\*{1,3}|_{1,3})|(?:\*{1,3}|_{1,3})$")

MIN_RUN = 3        # anchors that make a Q&A region unambiguous
MAX_GAP = 40       # max lines between consecutive anchors inside that run

# A dialect is a question-marker family plus how its answers are delimited.
#
# `needs_answer_marker` is the important field. Most dialects are validated by
# checking that an answer marker sits between consecutive questions -- that is
# what a table of contents lacks, and it is the main defence against parsing one
# as a Q&A region. But some real documents mark the question and let the
# following prose be the answer, with no marker at all. Those are validated by
# checking that content exists between questions instead.
@dataclass(frozen=True)
class Dialect:
    name: str
    pattern: re.Pattern[str]
    marker_answers: bool = True      # answers may be introduced by "Answer."
    allow_markerless: bool = True    # prose alone may serve as the answer
    min_hits: int = 1                # anchors needed before this dialect is believed


# Ordered by specificity. Bare numbering is last and weakest on purpose.
#
# `allow_markerless` is what keeps the relaxed validation safe. An explicit
# question marker ("Question 3.", "Q:") is strong enough evidence on its own,
# so those dialects may be validated by content alone. A bare numbered list is
# not -- a glossary of "1. Term - definition" entries would otherwise parse as
# a Q&A set -- so it still requires real answer markers.
Q_DIALECTS: list[Dialect] = [
    Dialect("question_word",
            re.compile(MD_PREFIX + r"Question\s*(\d+)\s*[.:)\-\u2013]\s*", re.IGNORECASE)),
    Dialect("q_number",
            re.compile(MD_PREFIX + r"Q\s*(\d+)\s*[.:)\-\u2013]\s*", re.IGNORECASE)),
    Dialect("q_colon",
            re.compile(MD_PREFIX + r"Q\s*[.:)\-\u2013]\s+", re.IGNORECASE)),
    # "### What is the capital of India?" -- the heading IS the question and the
    # prose beneath it is the answer. Common, and unparseable without this.
    #
    # min_hits=2 because a single heading ending in '?' is genuinely ambiguous:
    # an ordinary report with one rhetorical section heading looks identical to
    # a one-pair Q&A document, and nothing in the text separates them.
    Dialect("heading_question",
            re.compile(r"^\s{0,3}#{1,6}\s+(?=.*\?\s*$)", re.IGNORECASE),
            marker_answers=False,
            min_hits=2),
    # A bare numbered list is the weakest signal by far -- a table of contents
    # matches it on every line -- so it needs a full run before it is believed.
    Dialect("bare_number",
            re.compile(MD_PREFIX + r"(\d+)\s*[.)]\s+\S"),
            allow_markerless=False,
            min_hits=MIN_RUN),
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



def _match_answer(text: str) -> re.Match[str] | None:
    for pattern in A_PATTERNS:
        m = pattern.match(text)
        if m:
            return m
    return None


def _has_content_between(lines: list[Line], a: int, b: int) -> bool:
    return any(lines[k].text.strip() for k in range(a + 1, b))


def _marker_after(lines: list[Line], a: int, b: int) -> bool:
    return any(_match_answer(lines[k].text) for k in range(a + 1, b))


def _content_after(lines: list[Line], a: int, b: int) -> bool:
    return _has_content_between(lines, a, b)


def _validated_by(lines: list[Line], hits: list[int], probe) -> bool:
    """Does `probe` find an answer after most of these questions?

    The final question has no successor, so its window runs to end of document.
    """
    windows = list(zip(hits, hits[1:])) + [(hits[-1], len(lines))]
    satisfied = sum(1 for a, b in windows if probe(lines, a, b))
    return satisfied >= max(1, int(0.6 * len(windows)))


def detect_dialect(lines: list[Line]) -> Dialect | None:
    """Pick the question-marker family this document actually uses.

    A family qualifies only if its questions are followed by something that
    looks like an answer -- an answer marker for most dialects, or simply
    content for the marker-less ones. A table of contents has neither, which is
    what keeps it from being parsed as a Q&A region.

    How many anchors are required is a property of the DIALECT, not of the
    document. An explicit "Question 1." marker is strong evidence on its own; a
    bare numbered line is not. Gating on document length instead was a bug: a
    long document holding a single Q&A pair failed detection outright, and the
    whole thing fell through to context sectioning with no pair emitted at all.
    """
    best: tuple[int, Dialect] | None = None

    for dialect in Q_DIALECTS:
        hits = [
            i for i, ln in enumerate(lines)
            if not ln.is_figure and dialect.pattern.match(ln.text)
        ]
        if len(hits) < dialect.min_hits:
            continue

        # Answer markers are the strongest evidence, but their absence is not
        # disqualifying: plenty of documents mark only their questions. Fall
        # back to "is there content after each question", which a table of
        # contents still fails because its entries have nothing between them.
        ok = False
        if dialect.marker_answers:
            ok = _validated_by(lines, hits, _marker_after)
        if not ok and dialect.allow_markerless:
            ok = _validated_by(lines, hits, _content_after)

        if not ok:
            continue

        if best is None or len(hits) > best[0]:
            best = (len(hits), dialect)
        # Specific dialects win outright; don't let bare numbering outvote them.
        if dialect.name != "bare_number":
            break

    return best[1] if best else None


def find_qa_start(lines: list[Line], dialect: Dialect) -> int | None:
    """First line index of the Q&A region, or None if the doc has no Q&A."""
    hits = [
        i for i, ln in enumerate(lines)
        if not ln.is_figure and dialect.pattern.match(ln.text)
    ]
    if not hits:
        return None

    def _answered(start: int, end: int) -> bool:
        if dialect.marker_answers and _marker_after(lines, start - 1, end):
            return True
        return dialect.allow_markerless and _has_content_between(lines, start, end)

    # Prefer an unambiguous run of anchors: in a document that also has a
    # context section, this is what keeps a stray early match from cutting the
    # region short.
    if len(hits) >= MIN_RUN:
        for pos in range(len(hits) - MIN_RUN + 1):
            window = hits[pos: pos + MIN_RUN]
            if all(b - a <= MAX_GAP for a, b in zip(window, window[1:])):
                if _answered(window[0], window[-1]):
                    return window[0]

    # Otherwise fall back to the first anchor that is actually answered. The
    # dialect has already been validated by this point, so anchors are trusted;
    # returning None here would discard every pair in the document.
    for pos, hit in enumerate(hits):
        end = hits[pos + 1] if pos + 1 < len(hits) else len(lines)
        if _answered(hit, end):
            return hit
    return None


def parse_pairs(lines: list[Line], dialect: Dialect) -> list[QAPair]:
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

        warnings: list[str] = []
        q_lines, a_lines = cur_q, cur_a

        if not a_lines and len(cur_q) > 1:
            # No answer marker was found. The question is the marked line (and
            # any continuation up to the first line ending in '?'); everything
            # after it is the answer. Without this, a document that marks only
            # its questions parses as N questions and zero answers.
            split_at = 1
            for idx, line in enumerate(cur_q):
                if line.text.strip().endswith("?"):
                    split_at = idx + 1
                    break
            q_lines, a_lines = cur_q[:split_at], cur_q[split_at:]
            warnings.append("answer_inferred_no_marker")

        q_text = " ".join(l.text.strip() for l in q_lines if l.text.strip())
        a_text = "\n".join(l.text.strip() for l in a_lines if l.text.strip())
        page_set = sorted({l.page for l in q_lines + a_lines})
        figs = [l.fig_id for l in q_lines + a_lines if l.fig_id]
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
            q_match = dialect.pattern.match(line.text)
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
