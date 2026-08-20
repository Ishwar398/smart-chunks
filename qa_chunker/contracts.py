"""Data contracts shared across the chunking pipeline.

The pipeline consumes ExtractedDoc, which is the contract your existing text
extraction strategy must satisfy. Everything else is produced internally.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class ExtractedPage:
    """One page of extractor output. `text` may contain <figure>...</figure>."""
    page_no: int
    text: str


@dataclass
class ExtractedDoc:
    """The input contract, mirroring the extractor's JSON.

    `content` is authoritative: it is the full markdown and it is the only place
    figures appear. `pages` is what carries page numbers. The loader aligns the
    two so chunks can cite pages while parsing the markdown.
    """
    doc_id: str
    source_path: str
    pages: list[ExtractedPage]
    content: str = ""
    title: str | None = None


@dataclass
class Line:
    """A single logical line, carrying the page it came from.

    Figures are collapsed into exactly one Line whose `fig_id` is set, which is
    what makes them atomic: downstream stages that split on lines physically
    cannot cut one in half.
    """
    text: str
    page: int
    fig_id: str | None = None

    @property
    def is_figure(self) -> bool:
        return self.fig_id is not None


@dataclass
class Figure:
    """A masked figure block, parked out of the pipeline's reach.

    The extractor emits <figure><narration>..</narration><bloburl>..</bloburl></figure>.
    Narration is the retrievable text; the blob URL is a pointer that belongs in
    metadata, not in text handed to a model.
    """
    fig_id: str
    raw: str                 # full original block, boilerplate-cleaned
    inner: str               # everything between the figure tags
    narration: str           # <narration> contents; may be empty
    blob_url: str            # <bloburl> contents; may be empty
    caption: str             # short label used in embedding text
    page_start: int
    page_end: int
    attrs: dict[str, str] = field(default_factory=dict)
    repaired: bool = False   # True if we had to close an unbalanced tag
    has_narration: bool = True

    def as_metadata(self) -> dict[str, Any]:
        return {
            "fig_id": self.fig_id,
            "caption": self.caption,
            "blob_url": self.blob_url,
            "has_narration": self.has_narration,
            "pages": sorted({self.page_start, self.page_end}),
        }


@dataclass
class ContextUnit:
    """A retrievable piece of the leading context section."""
    unit_id: str
    kind: str                # prose | figure | table
    title: str
    text: str                # may contain figure sentinels
    pages: list[int]
    summary: str = ""
    fig_ids: list[str] = field(default_factory=list)

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class DocumentContext:
    """The complete pre-question section, kept once at document level.

    The per-unit context chunks and the distilled card are both lossy: units are
    fragments, and the card is one summary line per section. Neither can answer
    a question that needs a sentence the linker did not select. So the whole
    region is retained verbatim here, and any Q&A chunk can be joined to it on
    demand via `document_context_id`.

    Stored once rather than copied into all N pairs: inlining ~1k tokens into
    50 chunks costs ~50k tokens to say the same thing 50 times. Use
    `materialise()` when a chunk genuinely needs it inlined.
    """
    context_id: str
    doc_id: str
    doc_title: str
    full_text: str                   # verbatim, figures restored
    card: str                        # distilled, one line per section
    unit_ids: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    fig_ids: list[str] = field(default_factory=list)
    figures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.full_text)

    @property
    def card_token_estimate(self) -> int:
        return estimate_tokens(self.card)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["token_estimate"] = self.token_estimate
        data["card_token_estimate"] = self.card_token_estimate
        return data


@dataclass
class QAPair:
    """One parsed question/answer pair, pre-enrichment."""
    index: int               # 1-based position in document order
    number: int | None       # number asserted by the document, if any
    question: str
    answer: str
    pages: list[int]
    fig_ids: list[str] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """The emitted unit. One per Q&A pair, or one per standalone context unit."""
    chunk_id: str
    doc_id: str
    type: str                        # qa_pair | context_unit
    embedding_text: str
    payload_text: str
    question: str = ""
    question_resolved: str = ""
    answer: str = ""
    situating_context: str = ""
    dependency: str = ""             # self_sufficient | content_dependent | document_meta
    dependency_reason: str = ""
    linked_context_ids: list[str] = field(default_factory=list)
    # Join key back to the document-level context. Present on every chunk so a
    # retriever can always recover the full pre-question section, whether or not
    # the linker picked the right units.
    document_context_id: str = ""
    requires_document_context: bool = False
    context_mode: str = "reference"      # reference | inlined
    fig_ids: list[str] = field(default_factory=list)
    figures: list[dict[str, Any]] = field(default_factory=list)
    group_id: str = ""
    source_pages: list[int] = field(default_factory=list)
    qa_index: int | None = None
    qa_total: int | None = None
    doc_title: str = ""
    oversized: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate. Good enough for budget decisions.

    Deliberately not tiktoken: the exact number never gates correctness here,
    only which branch of the context strategy we take.
    """
    return max(1, round(len(text) / 4))
