"""Job handling for the queue-triggered worker.

Deliberately free of any Azure import. Storage access is injected as two
callables, which keeps this module unit-testable without the Functions host,
without a storage account, and without network access. `function_app.py` is a
thin binding layer over it.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from .contracts import ExtractedDoc, ExtractedPage
from .pipeline import ChunkingReport, chunk_document, to_json, to_jsonl

log = logging.getLogger(__name__)

BlobReader = Callable[[str, str], str]           # (container, name) -> text
BlobWriter = Callable[[str, str, str], str]      # (container, name, text) -> uri


class JobError(ValueError):
    """A message that cannot be processed as sent. Not retryable."""


@dataclass
class JobRequest:
    """One unit of work off the queue.

    Two shapes are accepted. A blob pointer is the realistic one -- queue
    messages are capped at 64 KB and extractions routinely exceed that -- but
    inline payloads are supported for small documents and for testing.
    """
    doc_id: str
    container: str | None = None
    blob_name: str | None = None
    inline: dict[str, Any] | None = None
    output_container: str | None = None
    output_prefix: str = ""
    inline_context: str | None = None
    use_llm: bool | None = None

    @property
    def is_inline(self) -> bool:
        return self.inline is not None


@dataclass
class JobResult:
    doc_id: str
    ok: bool
    chunk_count: int = 0
    qa_count: int = 0
    context_count: int = 0
    pages: int = 0
    figures: int = 0
    dialect: str | None = None
    has_context_region: bool = False
    document_context_tokens: int = 0
    enrichment_source: str = "fallback"
    outputs: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def parse_message(body: str | bytes | dict) -> JobRequest:
    """Validate a queue message into a JobRequest.

    Anything wrong here is a bad message, not a transient failure, so it raises
    JobError and the caller lets it go to the poison queue rather than retrying
    five times against the same broken payload.
    """
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8", errors="replace")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError as exc:
            raise JobError(f"queue message is not valid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise JobError(f"queue message must be a JSON object, got {type(body).__name__}")

    doc_id = str(body.get("doc_id") or body.get("documentId") or "").strip()
    if not doc_id:
        raise JobError("queue message is missing 'doc_id'")

    source = body.get("source") or {}
    container = source.get("container") or body.get("container")
    blob_name = source.get("name") or source.get("blob") or body.get("blob")

    inline: dict[str, Any] | None = None
    if "content" in body:
        inline = {"content": body.get("content"), "pages": body.get("pages") or []}
    elif isinstance(source, dict) and "content" in source:
        inline = {"content": source.get("content"), "pages": source.get("pages") or []}

    if inline is None and not blob_name:
        raise JobError(
            f"{doc_id}: message must carry either 'content' or a blob pointer "
            "({'source': {'container': ..., 'name': ...}})"
        )

    inline_context = body.get("inline_context")
    if inline_context is not None and inline_context not in ("reference", "auto", "all"):
        raise JobError(
            f"{doc_id}: inline_context must be reference|auto|all, got {inline_context!r}"
        )

    return JobRequest(
        doc_id=doc_id,
        container=container,
        blob_name=blob_name,
        inline=inline,
        output_container=body.get("output_container"),
        output_prefix=str(body.get("output_prefix") or ""),
        inline_context=inline_context,
        use_llm=body.get("use_llm"),
    )


def build_document(doc_id: str, payload: dict[str, Any]) -> ExtractedDoc:
    """Turn extractor JSON into the pipeline's input contract."""
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise JobError(f"{doc_id}: extraction payload has no usable 'content'")

    # `or []` would coerce a wrong-typed value (a dict, say) into an empty
    # list and lose every page number without a word.
    raw_pages = payload.get("pages", [])
    if raw_pages is None:
        raw_pages = []
    if not isinstance(raw_pages, list):
        raise JobError(f"{doc_id}: 'pages' must be a list")

    pages: list[ExtractedPage] = []
    for i, entry in enumerate(raw_pages):
        if not isinstance(entry, dict):
            raise JobError(f"{doc_id}: pages[{i}] is not an object")
        number = entry.get("page_number", i + 1)
        if not isinstance(number, int):
            raise JobError(f"{doc_id}: pages[{i}].page_number must be an int")
        text = entry.get("text")
        pages.append(ExtractedPage(page_no=number, text=text if isinstance(text, str) else ""))
    pages.sort(key=lambda p: p.page_no)

    from .loader import _guess_title

    return ExtractedDoc(
        doc_id=doc_id,
        source_path=payload.get("source_path", ""),
        pages=pages,
        content=content,
        title=payload.get("title") or _guess_title(content) or doc_id,
    )


def run_job(
    job: JobRequest,
    config,
    read_blob: BlobReader | None = None,
    write_blob: BlobWriter | None = None,
) -> JobResult:
    """Chunk one document and persist the result."""
    try:
        if job.is_inline:
            payload = job.inline or {}
        else:
            if read_blob is None:
                raise JobError(f"{job.doc_id}: blob pointer given but no reader configured")
            container = job.container or config.storage.input_container
            raw = read_blob(container, job.blob_name or "")
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise JobError(
                    f"{job.doc_id}: blob {container}/{job.blob_name} is not valid JSON: {exc}"
                ) from exc

        doc = build_document(job.doc_id, payload)

        report: ChunkingReport = chunk_document(
            doc,
            use_llm=config.chunking.use_llm if job.use_llm is None else bool(job.use_llm),
            emit_context_chunks=config.chunking.emit_context_chunks,
            inline_context=job.inline_context or config.chunking.inline_context,
            config=config,
        )

        outputs: list[str] = []
        if write_blob is not None:
            out_container = job.output_container or config.storage.output_container
            prefix = job.output_prefix.strip("/")
            stem = f"{prefix}/{job.doc_id}" if prefix else job.doc_id
            outputs.append(write_blob(out_container, f"{stem}.chunks.json", to_json(report)))
            if config.storage.write_jsonl:
                outputs.append(
                    write_blob(out_container, f"{stem}.chunks.jsonl", to_jsonl(report.chunks))
                )

        return JobResult(
            doc_id=job.doc_id,
            ok=True,
            chunk_count=len(report.chunks),
            qa_count=sum(1 for c in report.chunks if c.type == "qa_pair"),
            context_count=sum(1 for c in report.chunks if c.type == "context_unit"),
            pages=report.page_count,
            figures=report.figures_found,
            dialect=report.dialect,
            has_context_region=report.has_context_region,
            document_context_tokens=(
                report.document_context.token_estimate if report.document_context else 0
            ),
            enrichment_source=report.enrichment_source,
            outputs=outputs,
            problems=list(report.parse_problems) + list(report.corpus_problems),
        )

    except JobError as exc:
        # Bad input. Surfaced, never retried into the same wall.
        log.error("job %s rejected: %s", job.doc_id, exc)
        return JobResult(doc_id=job.doc_id, ok=False, error=str(exc))
