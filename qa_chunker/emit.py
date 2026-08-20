"""Chunk assembly and emit-time invariants.

Two text fields per chunk, on purpose:

  embedding_text -- tight. Question-dominant, figures reduced to captions.
                    What you index.
  payload_text   -- rich. Document header, linked context, full figure
                    narration. What you hand the generating model.

Keeping them separate is what stops a shared context preamble and a verbose
figure narration from swamping the question's signal in the vector.
"""
from __future__ import annotations

from .contracts import (
    Chunk,
    ContextUnit,
    DocumentContext,
    Figure,
    QAPair,
    estimate_tokens,
)
from .enrich import Enrichment, tidy
from .figures import find_sentinels, restore, tags_balanced
from .segment import has_foreign_marker

MAX_CHUNK_TOKENS = 1024


def build_group_ids(pairs: list[QAPair], links: dict[int, list[str]], doc_id: str) -> dict[int, str]:
    """Consecutive pairs sharing a linked context unit form a sibling group.

    Nearly free, and it lets a retriever return the pair but surface its
    neighbours -- Q11-Q15 are all GDP, Q16-Q18 are all table-of-contents.
    """
    groups: dict[int, str] = {}
    seq = 0
    prev: set[str] | None = None
    for pair in pairs:
        current = set(links.get(pair.index, []))
        if prev is None or not (current & prev) or not current:
            seq += 1
        groups[pair.index] = f"{doc_id}::grp::{seq:02d}"
        prev = current
    return groups


def make_qa_chunk(
    pair: QAPair,
    doc_id: str,
    doc_title: str,
    dependency: tuple[str, str],
    enrichment: Enrichment,
    linked_ids: list[str],
    context_block: str,
    group_id: str,
    figures: dict[str, Figure],
    qa_total: int,
) -> Chunk:
    dep, reason = dependency
    warnings: list[str] = list(pair.parse_warnings)

    # --- embedding text: question-dominant, figures as captions only ---
    embed_parts = []
    if enrichment.situating_context:
        embed_parts.append(enrichment.situating_context)
    embed_parts.append(f"Q: {enrichment.question_resolved or pair.question}")
    embed_parts.append(f"A: {pair.answer}")
    embedding_text = restore("\n".join(embed_parts), figures, mode="caption")

    # --- payload text: everything the answering model needs ---
    payload_parts = [f"# {doc_title}"]
    if context_block.strip():
        payload_parts.append("## Context\n" + context_block)
    label = f"Question {pair.number}" if pair.number is not None else "Question"
    payload_parts.append(f"## {label}\n{pair.question}")
    payload_parts.append(f"## Answer\n{pair.answer}")
    payload_text = restore("\n\n".join(payload_parts), figures, mode="full")

    # --- invariants ---
    if not tags_balanced(payload_text):
        warnings.append("UNBALANCED_FIGURE_TAGS")
    if find_sentinels(payload_text) or find_sentinels(embedding_text):
        warnings.append("LEAKED_SENTINEL")
    body_only = f"{pair.question}\n{pair.answer}"
    if has_foreign_marker(body_only):
        warnings.append("FOREIGN_QUESTION_MARKER")

    oversized = estimate_tokens(payload_text) > MAX_CHUNK_TOKENS
    if oversized:
        # Atomicity beats the size cap. A half-narrated figure reads as
        # complete and is not, which is worse than an oversized chunk.
        warnings.append("OVERSIZED_KEPT_WHOLE")

    chunk_no = pair.number if pair.number is not None else pair.index
    return Chunk(
        chunk_id=f"{doc_id}::qa::{chunk_no:03d}",
        doc_id=doc_id,
        type="qa_pair",
        embedding_text=embedding_text,
        payload_text=payload_text,
        question=tidy(pair.question),
        question_resolved=enrichment.question_resolved,
        answer=tidy(pair.answer),
        situating_context=enrichment.situating_context,
        dependency=dep,
        dependency_reason=reason,
        linked_context_ids=linked_ids,
        fig_ids=sorted(set(pair.fig_ids)),
        group_id=group_id,
        source_pages=pair.pages,
        qa_index=chunk_no,
        qa_total=qa_total,
        doc_title=doc_title,
        oversized=oversized,
        warnings=warnings,
    )


def make_context_chunk(
    unit: ContextUnit, doc_id: str, doc_title: str, figures: dict[str, Figure]
) -> Chunk:
    """The context section is indexed independently.

    Not optional: the states table lists Assam -> Dispur, and no Q&A pair
    covers it. Emitting only Q&A chunks silently drops that from the index.
    """
    embedding_text = restore(
        f"{doc_title} - {unit.title}\n{unit.text}", figures, mode="caption"
    )
    payload_text = restore(
        f"# {doc_title}\n## {unit.title}\n{unit.text}", figures, mode="full"
    )
    warnings: list[str] = []
    if not tags_balanced(payload_text):
        warnings.append("UNBALANCED_FIGURE_TAGS")
    if find_sentinels(payload_text) or find_sentinels(embedding_text):
        warnings.append("LEAKED_SENTINEL")

    return Chunk(
        chunk_id=unit.unit_id,
        doc_id=doc_id,
        type="context_unit",
        embedding_text=embedding_text,
        payload_text=payload_text,
        situating_context=unit.summary,
        dependency="n/a",
        fig_ids=unit.fig_ids,
        source_pages=unit.pages,
        doc_title=doc_title,
        oversized=estimate_tokens(payload_text) > MAX_CHUNK_TOKENS,
        warnings=warnings,
    )


def build_document_context(
    doc_id: str,
    doc_title: str,
    units: list[ContextUnit],
    card: str,
    context_text: str,
    figures: dict[str, Figure],
) -> DocumentContext:
    """Retain the whole pre-question section, verbatim, once per document."""
    fig_ids = sorted({f for u in units for f in u.fig_ids})
    return DocumentContext(
        context_id=f"{doc_id}::doc_context",
        doc_id=doc_id,
        doc_title=doc_title,
        full_text=restore(context_text, figures, mode="full").strip(),
        card=card,
        unit_ids=[u.unit_id for u in units],
        pages=sorted({p for u in units for p in u.pages}),
        fig_ids=fig_ids,
        figures=[figures[f].as_metadata() for f in fig_ids if f in figures],
    )


def materialise(chunk: Chunk, context: DocumentContext | None, mode: str) -> Chunk:
    """Inline the document context into a chunk's payload.

    mode:
      reference -- leave the payload alone; join via document_context_id at
                   retrieval time. The default, and the cheap one.
      auto      -- inline only where the chunk was classified as needing it.
      all       -- inline everywhere, including self-sufficient pairs.

    Only `payload_text` is touched. Inlining into `embedding_text` would stamp
    the same ~1k tokens onto every vector, which is exactly the dilution the
    two-field split exists to prevent.
    """
    if context is None or mode == "reference" or chunk.type != "qa_pair":
        return chunk
    if mode == "auto" and not chunk.requires_document_context:
        return chunk

    header, _, rest = chunk.payload_text.partition("\n\n")
    chunk.payload_text = (
        f"{header}\n\n## Document context (full)\n{context.full_text}\n\n{rest}"
    )
    chunk.context_mode = "inlined"
    if estimate_tokens(chunk.payload_text) > MAX_CHUNK_TOKENS and not chunk.oversized:
        chunk.oversized = True
        chunk.warnings.append("OVERSIZED_AFTER_CONTEXT_INLINE")
    return chunk


def validate_corpus(chunks: list[Chunk], figures: dict[str, Figure]) -> list[str]:
    """Corpus-level invariants, checked after everything is assembled."""
    problems: list[str] = []

    for chunk in chunks:
        for warning in chunk.warnings:
            if warning.isupper():
                problems.append(f"{chunk.chunk_id}: {warning}")

    # Every extracted figure must survive into at least one chunk.
    seen: set[str] = set()
    for chunk in chunks:
        seen.update(chunk.fig_ids)
    lost = set(figures) - seen
    if lost:
        problems.append(f"figures dropped entirely: {sorted(lost)}")

    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        problems.append("duplicate chunk ids emitted")

    for fig in figures.values():
        if fig.repaired:
            problems.append(f"figure {fig.fig_id} had an unbalanced tag and was repaired")

    return problems
