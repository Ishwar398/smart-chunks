"""Orchestration. Stage order here is load-bearing -- see the comments."""
from __future__ import annotations

from dataclasses import dataclass, field


from . import context as ctx
from .contracts import Chunk, ContextUnit, DocumentContext, ExtractedDoc, QAPair
from .emit import (
    build_document_context,
    build_group_ids,
    make_context_chunk,
    make_qa_chunk,
    materialise,
    validate_corpus,
)
from .enrich import audit_sample, enrich_pairs, get_client
from .figures import clean_figure_bodies, mask_code_fences, mask_figures, restore_fences
from .normalize import (
    collapse_blanks,
    detect_boilerplate,
    join,
    strip_boilerplate,
    to_lines,
)
from .loader import Alignment, align_pages, lines_from_content
from .segment import detect_dialect, find_qa_start, parse_pairs, validate_pairs


@dataclass
class ChunkingReport:
    doc_id: str
    doc_title: str
    page_count: int
    figures_found: int
    boilerplate_lines_removed: int
    dialect: str | None
    has_context_region: bool
    context_tokens: int
    context_strategy: str
    context_units: list[ContextUnit]
    pairs: list[QAPair]
    chunks: list[Chunk]
    dependency_counts: dict[str, int] = field(default_factory=dict)
    parse_problems: list[str] = field(default_factory=list)
    corpus_problems: list[str] = field(default_factory=list)
    audit_notes: list[str] = field(default_factory=list)
    enrichment_source: str = "fallback"
    document_context: DocumentContext | None = None
    inline_context: str = "reference"
    line_source: str = "pages"
    page_alignment: float = 1.0
    figures: dict = field(default_factory=dict)


def chunk_document(
    doc: ExtractedDoc,
    *,
    use_llm: bool = True,
    emit_context_chunks: bool = True,
    inline_context: str = "reference",
) -> ChunkingReport:
    """`inline_context` controls how the document-level context reaches a chunk.

    reference (default) -- every chunk carries document_context_id; join at
                           retrieval. One copy of the context in the corpus.
    auto                -- inline the full context into the payload of chunks
                           classified as needing it.
    all                 -- inline everywhere.
    """
    doc_title = doc.title or doc.doc_id

    # 1. Build the line stream.
    #    `content` is authoritative -- it is the markdown and the only place
    #    figures appear -- but `pages` is the only place page numbers exist.
    #    So parse content and align pages onto it. Fall back to the page texts
    #    only when there is no content field at all.
    if doc.content.strip():
        alignment = align_pages(doc.content, doc.pages)
        lines = lines_from_content(doc.content, alignment)
        source = "content"
    else:
        alignment = Alignment([], 0, 0)
        lines = to_lines(doc)
        source = "pages"

    # 2. Detect boilerplate on the RAW pages, while page structure still exists.
    boiler = detect_boilerplate(doc)

    # 3. Mask figures BEFORE anything else can split them. From here on a figure
    #    is one indivisible line and no downstream stage can cut it.
    lines, figures = mask_figures(lines)
    lines, fences = mask_code_fences(lines)

    # 4. A page-spanning figure trapped that page's header inside it. Clean the
    #    parked bodies in isolation -- safe, because they are bounded strings.
    clean_figure_bodies(figures, boiler)

    # 5. Now remove boilerplate from the masked stream.
    lines, removed = strip_boilerplate(lines, boiler)
    lines = collapse_blanks(lines)

    # 6. Work out which question-marker dialect this document uses. This is what
    #    stops a table of contents from being mistaken for the Q&A region.
    dialect = detect_dialect(lines)
    dialect_name = dialect[0] if dialect else None

    qa_start = find_qa_start(lines, dialect[1]) if dialect else None
    if qa_start is None:
        context_lines, qa_lines = lines, []
    else:
        context_lines, qa_lines = lines[:qa_start], lines[qa_start:]

    # 7. Parse pairs.
    pairs = parse_pairs(qa_lines, dialect[1]) if dialect and qa_lines else []
    parse_problems = validate_pairs(pairs) if pairs else ["no Q&A region detected"]

    # 8. Context units. An empty context region (Q&A-only document) is not a
    #    special case -- it just yields an empty list and the rest is identical.
    units = ctx.split_context_units(context_lines, figures, doc.doc_id) if context_lines else []
    ctx.summarise_units(units)
    context_tokens = sum(u.token_estimate for u in units)
    has_context = bool(units)

    # 9. Size-adaptive context strategy.
    if not has_context:
        strategy = "none"
    elif context_tokens <= ctx.SMALL_CONTEXT_TOKENS:
        strategy = "shared_card"
    else:
        strategy = "selective_link"

    context_card = ctx.build_context_card(units, doc_title) if has_context else ""

    # The whole pre-question section, kept verbatim once at document level.
    # The card and the per-unit chunks are both lossy; this is the fallback that
    # can answer a question needing a sentence the linker did not select.
    document_context = (
        build_document_context(
            doc.doc_id, doc_title, units, context_card, join(context_lines), figures
        )
        if has_context
        else None
    )

    # 10. Classify and link.
    dependencies: dict[int, tuple[str, str]] = {}
    links: dict[int, list[str]] = {}
    for pair in pairs:
        dependencies[pair.index] = ctx.classify_pair(pair)
        if strategy == "selective_link":
            links[pair.index] = ctx.link_units(pair, units, figures)
        elif strategy == "shared_card":
            # Still link explicitly-referenced units so provenance survives,
            # even though the card is what actually gets attached.
            links[pair.index] = ctx.link_units(pair, units, figures)
        else:
            links[pair.index] = []

    # 11. Enrich (the one genuinely LLM-shaped step).
    client = get_client() if use_llm else None
    unit_titles = {u.unit_id: u.title for u in units}
    link_titles = {
        idx: [unit_titles.get(uid, "") for uid in uids]
        for idx, uids in links.items()
    }
    enrichments = enrich_pairs(
        pairs,
        {i: dep for i, (dep, _r) in dependencies.items()},
        doc_title,
        context_card,
        client,
        link_titles,
    )
    enrichment_source = "llm" if client else "fallback"

    # 12. Assemble.
    groups = build_group_ids(pairs, links, doc.doc_id)
    unit_figs = {u.unit_id: u.fig_ids for u in units}
    chunks: list[Chunk] = []

    for pair in pairs:
        dep = dependencies[pair.index]
        linked_ids = links[pair.index]

        if strategy == "none":
            block = ""
        elif dep[0] == "self_sufficient":
            # Document identity only: enough to scope the chunk, cheap enough
            # to repeat across every pair without bloating the corpus.
            block = context_card.splitlines()[0] if context_card else ""
        else:
            detail = ctx.excerpt(units, linked_ids)
            if strategy == "shared_card":
                # Card grounds the pair in the document as a whole; the excerpt
                # carries the specific passage it depends on. The card alone is
                # not enough -- one-line summaries drop exactly the limitation
                # notes ("schematic, not a boundary reference") that the
                # figure questions are asking about.
                block = context_card + (f"\n\n{detail}" if detail else "")
            else:
                block = detail or context_card

        chunk = make_qa_chunk(
            pair=pair,
            doc_id=doc.doc_id,
            doc_title=doc_title,
            dependency=dep,
            enrichment=enrichments[pair.index],
            linked_ids=linked_ids,
            context_block=block,
            group_id=groups[pair.index],
            figures=figures,
            qa_total=len(pairs),
        )
        extra = set()
        for uid in linked_ids:
            extra.update(unit_figs.get(uid, []))
        chunk.fig_ids = sorted(set(chunk.fig_ids) | extra)
        # Blob URLs are pointers, not prose: they ride in metadata so a viewer
        # can render the image, while the text fields stay clean for the model.
        chunk.figures = [figures[f].as_metadata() for f in chunk.fig_ids if f in figures]
        # Every pair can reach the full context, whether or not the linker
        # picked the right units for it.
        if document_context is not None:
            chunk.document_context_id = document_context.context_id
            chunk.requires_document_context = dep[0] != "self_sufficient"
        chunk.embedding_text = restore_fences(chunk.embedding_text, fences)
        chunk.payload_text = restore_fences(chunk.payload_text, fences)
        materialise(chunk, document_context, inline_context)
        chunks.append(chunk)

    if emit_context_chunks:
        for unit in units:
            chunk = make_context_chunk(unit, doc.doc_id, doc_title, figures)
            chunk.figures = [figures[f].as_metadata() for f in chunk.fig_ids if f in figures]
            if document_context is not None:
                chunk.document_context_id = document_context.context_id
            chunk.embedding_text = restore_fences(chunk.embedding_text, fences)
            chunk.payload_text = restore_fences(chunk.payload_text, fences)
            chunks.append(chunk)

    corpus_problems = validate_corpus(chunks, figures)
    region_text = join(qa_lines)
    audit_notes = audit_sample(pairs, region_text, client)

    counts: dict[str, int] = {}
    for dep, _reason in dependencies.values():
        counts[dep] = counts.get(dep, 0) + 1

    return ChunkingReport(
        doc_id=doc.doc_id,
        doc_title=doc_title,
        page_count=len(doc.pages),
        figures_found=len(figures),
        boilerplate_lines_removed=removed,
        dialect=dialect_name,
        has_context_region=has_context,
        context_tokens=context_tokens,
        context_strategy=strategy,
        context_units=units,
        pairs=pairs,
        chunks=chunks,
        dependency_counts=counts,
        parse_problems=parse_problems,
        corpus_problems=corpus_problems,
        audit_notes=audit_notes,
        enrichment_source=enrichment_source,
        document_context=document_context,
        inline_context=inline_context,
        line_source=source,
        page_alignment=alignment.quality,
        figures={fid: fig.as_metadata() for fid, fig in figures.items()},
    )


def to_jsonl(chunks: list[Chunk]) -> str:
    """Newline-delimited JSON: one object per line, trailing newline included.

    NOT loadable with json.load() -- that is what the .json document below is
    for. A missing trailing newline also breaks some streaming readers, so it
    is always written.
    """
    import json

    body = "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in chunks)
    return body + "\n" if body else ""


def to_json(report: "ChunkingReport") -> str:
    """A single well-formed JSON document, safe for json.load()."""
    import json

    payload = {
        "doc_id": report.doc_id,
        "doc_title": report.doc_title,
        "page_count": report.page_count,
        "figures_found": report.figures_found,
        "context_strategy": report.context_strategy,
        "has_context_region": report.has_context_region,
        "dialect": report.dialect,
        "enrichment_source": report.enrichment_source,
        "counts": {
            "qa_pairs": sum(1 for c in report.chunks if c.type == "qa_pair"),
            "context_units": sum(1 for c in report.chunks if c.type == "context_unit"),
            "total_chunks": len(report.chunks),
            "dependency": report.dependency_counts,
        },
        "document_context": (
            report.document_context.to_dict() if report.document_context else None
        ),
        "inline_context": report.inline_context,
        "validation": {
            "parse_problems": report.parse_problems,
            "corpus_problems": report.corpus_problems,
            "audit_notes": report.audit_notes,
        },
        "chunks": [c.to_dict() for c in report.chunks],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
