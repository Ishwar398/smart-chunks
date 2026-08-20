"""Tests for the config layer and the queue-job handler.

Runs without azure-functions, without a storage account, and without network
access -- storage is injected, which is the reason `qa_chunker.service` holds
the logic and `function_app.py` is only a binding shim.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from config import ConfigError, load_config
from qa_chunker.service import JobError, build_document, parse_message, run_job

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append((PASS if condition else FAIL, name, detail))


def expect_error(name: str, fn, error=JobError) -> None:
    try:
        fn()
        check(name, False, "no error raised")
    except error:
        check(name, True)
    except Exception as exc:  # noqa: BLE001
        check(name, False, f"wrong error: {type(exc).__name__}: {exc}")


BASE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/",
    "AZURE_OPENAI_API_KEY": "test-key",
    "AzureWebJobsStorage": "UseDevelopmentStorage=true",
}

# --- configuration -------------------------------------------------------------

cfg = load_config(environ=BASE_ENV)
check("config: loads default.json", "default.json" in cfg.sources, str(cfg.sources))
check("config: ${VAR} resolved from environment",
      cfg.azure_openai.endpoint == "https://example.openai.azure.com",
      cfg.azure_openai.endpoint)
check("config: trailing slash trimmed from endpoint",
      not cfg.azure_openai.endpoint.endswith("/"))
check("config: ${VAR:-fallback} applied when unset",
      cfg.azure_openai.deployment == "gpt-5.4-mini", cfg.azure_openai.deployment)
check("config: env var beats the fallback",
      load_config(environ={**BASE_ENV, "AZURE_OPENAI_DEPLOYMENT": "my-deploy"})
      .azure_openai.deployment == "my-deploy")
check("config: validates clean with endpoint + key", cfg.validate() == [], str(cfg.validate()))
check("config: reports itself configured", cfg.azure_openai.configured)

# Secrets must never appear in anything loggable.
red = json.dumps(cfg.redacted())
check("config: redacted view hides the api key",
      "test-key" not in red and "***set***" in red)

# Missing pieces are reported, not guessed at.
bare = load_config(environ={"AzureWebJobsStorage": "UseDevelopmentStorage=true"})
check("config: missing endpoint is reported",
      any("endpoint" in p for p in bare.validate()), str(bare.validate()))
check("config: missing endpoint means not configured", not bare.azure_openai.configured)
check("config: unresolved env vars are listed",
      "AZURE_OPENAI_ENDPOINT" in bare.missing_env, str(bare.missing_env))

# Managed identity needs no key.
mi = load_config(environ={**BASE_ENV, "AZURE_OPENAI_AUTH_MODE": "managed_identity",
                          "AZURE_OPENAI_API_KEY": ""})
check("config: managed_identity is configured without a key",
      mi.azure_openai.configured and mi.validate() == [], str(mi.validate()))

bad_mode = load_config(environ={**BASE_ENV, "AZURE_OPENAI_AUTH_MODE": "sorcery"})
check("config: unknown auth mode is rejected",
      any("auth.mode" in p for p in bad_mode.validate()), str(bad_mode.validate()))

# Environment overlays.
env_cfg = load_config(env_name="production", environ=BASE_ENV)
check("config: production overlay merged",
      "production.json" in env_cfg.sources and env_cfg.azure_openai.max_retries == 5,
      f"{env_cfg.sources} retries={env_cfg.azure_openai.max_retries}")
check("config: overlay does not clobber unrelated keys",
      env_cfg.azure_openai.endpoint == cfg.azure_openai.endpoint)

local_cfg = load_config(env_name="local", environ=BASE_ENV)
check("config: local overlay merged",
      local_cfg.logging.level == "DEBUG", local_cfg.logging.level)
check("config: APP_ENV selects the overlay",
      load_config(environ={**BASE_ENV, "APP_ENV": "production"}).azure_openai.max_retries == 5)

bad_inline = load_config(environ=BASE_ENV)
bad_inline.chunking.inline_context = "sideways"
check("config: invalid inline_context rejected",
      any("inline_context" in p for p in bad_inline.validate()))

with tempfile.TemporaryDirectory() as tmp:
    expect_error("config: missing default.json raises",
                 lambda: load_config(config_dir=tmp), ConfigError)
    Path(tmp, "default.json").write_text("{oops", encoding="utf-8")
    expect_error("config: malformed default.json raises",
                 lambda: load_config(config_dir=tmp), ConfigError)

# --- message parsing -----------------------------------------------------------

blob_msg = parse_message('{"doc_id":"d1","source":{"container":"c","name":"d1.json"}}')
check("message: blob pointer parsed",
      blob_msg.doc_id == "d1" and blob_msg.container == "c"
      and blob_msg.blob_name == "d1.json" and not blob_msg.is_inline)

inline_msg = parse_message({"doc_id": "d2", "content": "# x", "pages": []})
check("message: inline payload parsed", inline_msg.is_inline and inline_msg.doc_id == "d2")

check("message: bytes body accepted",
      parse_message(b'{"doc_id":"d3","blob":"d3.json"}').doc_id == "d3")
check("message: per-message overrides carried",
      parse_message('{"doc_id":"d4","blob":"x","inline_context":"auto",'
                    '"output_container":"o","output_prefix":"p/"}').inline_context == "auto")

expect_error("message: rejects non-JSON", lambda: parse_message("not json"))
expect_error("message: rejects a JSON array", lambda: parse_message("[1,2]"))
expect_error("message: rejects a missing doc_id", lambda: parse_message('{"blob":"x"}'))
expect_error("message: rejects no source and no content",
             lambda: parse_message('{"doc_id":"d"}'))
expect_error("message: rejects an unknown inline_context",
             lambda: parse_message('{"doc_id":"d","blob":"x","inline_context":"sideways"}'))

expect_error("document: rejects an empty content field",
             lambda: build_document("d", {"content": "   ", "pages": []}))
expect_error("document: rejects a non-list pages field",
             lambda: build_document("d", {"content": "x", "pages": {}}))
expect_error("document: rejects a non-integer page_number",
             lambda: build_document("d", {"content": "x",
                                          "pages": [{"text": "a", "page_number": "one"}]}))

# --- job execution -------------------------------------------------------------

QA_ONLY = {
    "content": "Question 1. What is the capital of Chile?\n\nAnswer. Santiago.\n\n"
               "Question 2. And of Peru?\n\nAnswer. Lima.\n\n"
               "Question 3. And of Brazil?\n\nAnswer. Brasilia.\n",
    "pages": [{"text": "Question 1. What is the capital of Chile?\nAnswer. Santiago.\n"
                       "Question 2. And of Peru?\nAnswer. Lima.\n"
                       "Question 3. And of Brazil?\nAnswer. Brasilia.",
               "page_number": 1}],
}
WITH_CONTEXT = {
    "content": "# Manual\n\n## Overview\n\nCalibration repeats every ninety days.\n\n"
               "## Questions\n\nQuestion 1. How often is calibration repeated?\n\n"
               "Answer. Every ninety days.\n\nQuestion 2. What is the capital of Chile?\n\n"
               "Answer. Santiago.\n\nQuestion 3. And of Peru?\n\nAnswer. Lima.\n",
    "pages": [{"text": "Manual Overview Calibration repeats every ninety days.",
               "page_number": 1},
              {"text": "Questions Question 1. How often is calibration repeated? "
                       "Answer. Every ninety days. Question 2. What is the capital of Chile? "
                       "Answer. Santiago. Question 3. And of Peru? Answer. Lima.",
               "page_number": 2}],
}

cfg_nollm = load_config(environ=BASE_ENV)
cfg_nollm.chunking.use_llm = False

written: dict[str, str] = {}
store = {"extractions/qa_only.json": json.dumps(QA_ONLY),
         "extractions/with_ctx.json": json.dumps(WITH_CONTEXT)}


def fake_read(container: str, name: str) -> str:
    key = f"{container}/{name}"
    if key not in store:
        raise FileNotFoundError(key)
    return store[key]


def fake_write(container: str, name: str, text: str) -> str:
    written[f"{container}/{name}"] = text
    return f"{container}/{name}"


res = run_job(parse_message('{"doc_id":"qa_only","source":{"container":"extractions",'
                            '"name":"qa_only.json"}}'),
              cfg_nollm, read_blob=fake_read, write_blob=fake_write)
check("job: blob-sourced job succeeds", res.ok, res.error)
check("job: Q&A-only document yields one chunk per pair",
      res.qa_count == 3 and res.context_count == 0 and res.chunk_count == 3,
      f"qa={res.qa_count} ctx={res.context_count} total={res.chunk_count}")
check("job: Q&A-only reports no context region", not res.has_context_region)
check("job: writes both output formats",
      set(written) == {"chunks/qa_only.chunks.json", "chunks/qa_only.chunks.jsonl"},
      str(sorted(written)))
check("job: output json is loadable",
      json.loads(written["chunks/qa_only.chunks.json"])["counts"]["qa_pairs"] == 3)
check("job: output jsonl is one object per line",
      all(json.loads(l) for l in written["chunks/qa_only.chunks.jsonl"].splitlines() if l.strip()))
check("job: falls back without a live model",
      res.enrichment_source == "fallback", res.enrichment_source)

written.clear()
res2 = run_job(parse_message('{"doc_id":"with_ctx","source":{"container":"extractions",'
                             '"name":"with_ctx.json"},"output_prefix":"batch1"}'),
               cfg_nollm, read_blob=fake_read, write_blob=fake_write)
check("job: context document keeps its document context",
      res2.ok and res2.has_context_region and res2.document_context_tokens > 0,
      f"ok={res2.ok} ctx={res2.has_context_region} tok={res2.document_context_tokens}")
check("job: output_prefix honoured",
      "chunks/batch1/with_ctx.chunks.json" in written, str(sorted(written)))

written.clear()
res3 = run_job(parse_message(json.dumps({"doc_id": "inline1", **QA_ONLY})),
               cfg_nollm, read_blob=None, write_blob=fake_write)
check("job: inline payload needs no blob reader", res3.ok and res3.qa_count == 3, res3.error)

# A storage miss must PROPAGATE, not be converted into a clean failure. The
# message may simply have been enqueued before the blob write committed, so the
# host should retry and only poison it after maxDequeueCount. Swallowing it here
# would silently drop a document that was about to become readable.
expect_error(
    "job: a storage miss propagates so the host can retry",
    lambda: run_job(
        parse_message('{"doc_id":"missing","source":{"container":"extractions",'
                      '"name":"nope.json"}}'),
        cfg_nollm, read_blob=fake_read, write_blob=fake_write,
    ),
    FileNotFoundError,
)

store["extractions/bad.json"] = "{not json"
res5 = run_job(parse_message('{"doc_id":"bad","source":{"container":"extractions",'
                             '"name":"bad.json"}}'),
               cfg_nollm, read_blob=fake_read, write_blob=fake_write)
check("job: malformed blob is a clean failure, not a crash",
      not res5.ok and "not valid JSON" in res5.error, res5.error)

res6 = run_job(parse_message('{"doc_id":"noreader","source":{"container":"c","name":"x.json"}}'),
               cfg_nollm, read_blob=None, write_blob=fake_write)
check("job: blob pointer without a reader fails cleanly",
      not res6.ok and "no reader" in res6.error, res6.error)

written.clear()
res7 = run_job(parse_message(json.dumps({"doc_id": "inline_ctx", "inline_context": "all",
                                         **WITH_CONTEXT})),
               cfg_nollm, read_blob=None, write_blob=fake_write)
_doc = json.loads(written["chunks/inline_ctx.chunks.json"])
check("job: per-message inline_context override applied",
      _doc["inline_context"] == "all"
      and all(c["context_mode"] == "inlined"
              for c in _doc["chunks"] if c["type"] == "qa_pair"),
      _doc["inline_context"])

# --- report --------------------------------------------------------------------

width = max(len(n) for _s, n, _d in results)
print("=" * (width + 26))
print("CONFIG + QUEUE SERVICE")
print("=" * (width + 26))
for status, name, detail in results:
    suffix = f"   [{detail}]" if detail and status == FAIL else ""
    print(f"  {status}  {name:<{width}}{suffix}")
failed = sum(1 for s, _n, _d in results if s == FAIL)
print(f"\n  {len(results) - failed}/{len(results)} passed")
sys.exit(1 if failed else 0)
