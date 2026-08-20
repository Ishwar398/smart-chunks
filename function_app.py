"""Azure Functions queue-triggered chunking worker.

Thin binding layer. All logic lives in `qa_chunker.service`, which has no Azure
dependency and is unit-tested without the Functions host.

Message contract (queue: see config queue.name):

    {"doc_id": "india_ref",
     "source": {"container": "extractions", "name": "india_ref.json"}}

or, for small documents, inline:

    {"doc_id": "india_ref", "content": "# ...", "pages": [{"text": "...", "page_number": 1}]}

Optional per-message overrides: "output_container", "output_prefix",
"inline_context" (reference|auto|all), "use_llm".

Failure policy:
  * JobError (malformed message, unreadable payload) -> logged and swallowed,
    so the message is NOT retried five times against the same broken input.
  * Anything else (storage outage, transient API failure) -> re-raised, so the
    host retries and eventually poisons the message.
"""
from __future__ import annotations

import json
import logging

import azure.functions as func

from config import load_config
from qa_chunker.service import JobError, parse_message, run_job

CONFIG = load_config()

logging.getLogger().setLevel(getattr(logging, CONFIG.logging.level, logging.INFO))
log = logging.getLogger("chunker")

_PROBLEMS = CONFIG.validate()
if _PROBLEMS:
    # Not fatal: the pipeline degrades to its deterministic path without a
    # model. Loud, though -- silently shipping un-enriched chunks is worse.
    log.warning("configuration problems: %s", "; ".join(_PROBLEMS))
log.info("chunker config: %s", json.dumps(CONFIG.redacted()))

app = func.FunctionApp()

_blob_service = None


def _service_client():
    """BlobServiceClient built from config, created once per worker."""
    global _blob_service
    if _blob_service is not None:
        return _blob_service

    from azure.storage.blob import BlobServiceClient

    if CONFIG.storage.account_url:
        from azure.identity import DefaultAzureCredential

        _blob_service = BlobServiceClient(
            account_url=CONFIG.storage.account_url,
            credential=DefaultAzureCredential(),
        )
    elif CONFIG.storage.connection_string:
        _blob_service = BlobServiceClient.from_connection_string(
            CONFIG.storage.connection_string
        )
    else:
        raise RuntimeError(
            "no storage configured: set STORAGE_ACCOUNT_URL or AzureWebJobsStorage"
        )
    return _blob_service


def read_blob(container: str, name: str) -> str:
    client = _service_client().get_blob_client(container=container, blob=name)
    return client.download_blob(encoding="utf-8").readall()


def write_blob(container: str, name: str, text: str) -> str:
    client = _service_client().get_blob_client(container=container, blob=name)
    client.upload_blob(text.encode("utf-8"), overwrite=True)
    return f"{container}/{name}"


@app.function_name(name="chunk_document")
@app.queue_trigger(
    arg_name="msg",
    queue_name=CONFIG.queue.name,
    connection=CONFIG.queue.connection,
)
def chunk_document_trigger(msg: func.QueueMessage) -> None:
    raw = msg.get_body().decode("utf-8", errors="replace")
    log.info("dequeued id=%s attempt=%s", msg.id, msg.dequeue_count)

    try:
        job = parse_message(raw)
    except JobError as exc:
        # Retrying a malformed message just burns the dequeue count.
        log.error("rejected message id=%s: %s", msg.id, exc)
        return

    result = run_job(job, CONFIG, read_blob=read_blob, write_blob=write_blob)

    if result.ok:
        log.info(
            "chunked doc=%s chunks=%d (qa=%d ctx=%d) pages=%d figures=%d "
            "dialect=%s enrichment=%s outputs=%s",
            result.doc_id, result.chunk_count, result.qa_count, result.context_count,
            result.pages, result.figures, result.dialect, result.enrichment_source,
            result.outputs,
        )
        if result.problems:
            log.warning("doc=%s validation: %s", result.doc_id, "; ".join(result.problems))
    else:
        log.error("failed doc=%s: %s", result.doc_id, result.error)
