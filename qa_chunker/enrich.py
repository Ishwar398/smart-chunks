"""Question decontextualisation and situating context.

This is where an LLM (gpt-5.4-mini) is genuinely load-bearing, and the only
place it is. Retrieval over a Q&A corpus is question-to-question, so the
question text is the dominant signal -- "Which subject is listed after GDP?"
is close to unretrievable as written. Rewriting it self-contained does more for
recall than any amount of context attachment.

Everything here degrades to a deterministic fallback when no API key is
configured, so the pipeline always runs end to end. The fallback is honest
about being weaker: it templates rather than understands.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

from .contracts import QAPair

MODEL = os.environ.get("QA_CHUNKER_MODEL", "gpt-5.4-mini")
BATCH_SIZE = 20


@dataclass
class Enrichment:
    question_resolved: str
    situating_context: str
    source: str  # "llm" | "fallback"


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str) -> dict: ...


class OpenAIClient:
    """Thin wrapper. Only constructed when a key is actually present."""

    def __init__(self, model: str = MODEL) -> None:
        from openai import OpenAI  # imported lazily so the dep stays optional

        self._client = OpenAI()
        self._model = model

    def complete_json(self, system: str, user: str) -> dict:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return json.loads(response.choices[0].message.content or "{}")


class AzureOpenAIClient:
    """Azure OpenAI. `model` is the DEPLOYMENT name, not the model name."""

    def __init__(self, cfg) -> None:
        from openai import AzureOpenAI  # lazy so the dep stays optional

        kwargs = {
            "azure_endpoint": cfg.endpoint,
            "api_version": cfg.api_version,
            "timeout": cfg.timeout_seconds,
            "max_retries": cfg.max_retries,
        }
        if cfg.auth_mode == "managed_identity":
            # No key exists to leak, and nothing to rotate.
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            credential = DefaultAzureCredential(
                managed_identity_client_id=cfg.managed_identity_client_id or None
            )
            kwargs["azure_ad_token_provider"] = get_bearer_token_provider(
                credential, cfg.scope
            )
        else:
            kwargs["api_key"] = cfg.api_key

        self._client = AzureOpenAI(**kwargs)
        self._model = cfg.deployment

    def complete_json(self, system: str, user: str) -> dict:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return json.loads(response.choices[0].message.content or "{}")


def get_client(config=None) -> LLMClient | None:
    """Return a client, or None if nothing is configured.

    With an AppConfig, Azure OpenAI is used. Without one, falls back to plain
    OPENAI_API_KEY so the CLI keeps working unchanged. Returning None is a
    supported outcome, not an error: the pipeline degrades to its deterministic
    path rather than failing the job.
    """
    if config is not None:
        cfg = getattr(config, "azure_openai", config)
        if not getattr(cfg, "configured", False):
            return None
        try:
            return AzureOpenAIClient(cfg)
        except Exception:
            return None

    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        return OpenAIClient()
    except Exception:
        return None


SYSTEM_PROMPT = """You rewrite questions from a Q&A document so they can be \
retrieved on their own.

For each item you receive, return:
  - "resolved": the question rewritten to be self-contained. Resolve pronouns \
and vague references ("the map", "the overview", "this document") into concrete \
nouns using the document context provided. Keep it a question. Do not answer it. \
Do not invent facts that are not in the context or the original pair.
  - "situating": one short sentence stating where this pair sits in the document \
and what it depends on.

Return strict JSON: {"items": [{"id": <int>, "resolved": "...", "situating": "..."}]}"""


def _fallback(
    pair: QAPair, doc_title: str, dependency: str, link_titles: list[str]
) -> Enrichment:
    """Template-based degradation. Weaker than the LLM path and deliberately
    conservative: it adds scope, it never rewrites meaning.

    It must not stamp the same boilerplate onto all 50 chunks -- a constant
    prefix on every embedding is the dilution problem this design exists to
    avoid. So self-sufficient pairs get nothing added, and the rest get text
    that varies with what they actually depend on.
    """
    question = pair.question.strip()
    titles = [t for t in link_titles if t][:2]

    if dependency == "document_meta":
        # Document identity here is a correctness requirement, not a nicety:
        # "which page contains the contents?" is only true of this document.
        resolved = f"In {doc_title}: {question}"
        situating = f"Structural question about {doc_title}."
    elif dependency == "content_dependent":
        hint = f" (re: {titles[0]})" if titles else ""
        resolved = f"{question}{hint}"
        situating = (
            f"From {doc_title}; depends on: {', '.join(titles)}."
            if titles
            else f"From {doc_title}."
        )
    else:
        resolved = question
        situating = ""

    return Enrichment(resolved, situating, "fallback")


def enrich_pairs(
    pairs: list[QAPair],
    dependencies: dict[int, str],
    doc_title: str,
    context_card: str,
    client: LLMClient | None,
    link_titles: dict[int, list[str]] | None = None,
) -> dict[int, Enrichment]:
    """Batch-enrich every pair. Falls back per-batch, not per-document, so one
    bad API call does not discard the rest."""
    link_titles = link_titles or {}
    results: dict[int, Enrichment] = {}
    if client is None:
        for pair in pairs:
            results[pair.index] = _fallback(
                pair, doc_title, dependencies[pair.index], link_titles.get(pair.index, [])
            )
        return results

    for start in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[start : start + BATCH_SIZE]
        payload = {
            "document_title": doc_title,
            "document_context": context_card,
            "items": [
                {
                    "id": p.index,
                    "question": p.question,
                    "answer": p.answer[:400],
                    "dependency": dependencies[p.index],
                }
                for p in batch
            ],
        }
        try:
            data = client.complete_json(SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False))
            by_id = {int(item["id"]): item for item in data.get("items", [])}
        except Exception:
            by_id = {}

        for pair in batch:
            item = by_id.get(pair.index)
            if item and item.get("resolved"):
                results[pair.index] = Enrichment(
                    question_resolved=str(item["resolved"]).strip(),
                    situating_context=str(item.get("situating", "")).strip(),
                    source="llm",
                )
            else:
                results[pair.index] = _fallback(
                    pair, doc_title, dependencies[pair.index],
                    link_titles.get(pair.index, []),
                )

    return results


# --- sampled parse audit -------------------------------------------------------

AUDIT_SYSTEM = """You audit a Q&A parser. Given the raw source text and the \
parsed question/answer, say whether the split is correct.
Return strict JSON: {"items": [{"id": <int>, "ok": true|false, "issue": "..."}]}"""


def audit_sample(
    pairs: list[QAPair], raw_region: str, client: LLMClient | None, sample: int = 5
) -> list[str]:
    """Structural checks prove markers were found, not that they were found in
    the right places. This catches the quiet mis-parses those checks miss."""
    if client is None or not pairs:
        return ["audit skipped: no LLM client configured"]

    step = max(1, len(pairs) // sample)
    chosen = pairs[::step][:sample]
    payload = {
        "items": [
            {"id": p.index, "question": p.question, "answer": p.answer[:600]}
            for p in chosen
        ],
        "source_excerpt": raw_region[:6000],
    }
    try:
        data = client.complete_json(AUDIT_SYSTEM, json.dumps(payload, ensure_ascii=False))
    except Exception as exc:  # pragma: no cover - network dependent
        return [f"audit failed: {exc}"]

    problems = []
    for item in data.get("items", []):
        if not item.get("ok", True):
            problems.append(f"pair {item.get('id')}: {item.get('issue', 'unspecified')}")
    return problems or ["audit passed on sampled pairs"]


WHITESPACE = re.compile(r"\s+")


def tidy(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()
