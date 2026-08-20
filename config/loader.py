"""Configuration loading with environment-variable resolution.

Layering: config/default.json, then config/<APP_ENV>.json merged over it, then
${VAR} placeholders resolved from the environment. In Azure Functions those are
Application Settings, which is how secrets stay out of the repo.

Deliberately dependency-free so it imports cleanly in tests, in the CLI, and
inside the Function host alike.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).parent
# ${VAR} or ${VAR:-fallback}. The ':-' form is used rather than ':' so that a
# fallback containing a colon (a URL, say) is never mis-split.
PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed, or internally invalid."""


# --- resolution ----------------------------------------------------------------

def _resolve_str(value: str, env: dict[str, str], missing: list[str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        name, fallback = match.group(1), match.group(2)
        if name in env and env[name] != "":
            return env[name]
        if fallback is not None:
            return fallback
        missing.append(name)
        return ""

    return PLACEHOLDER.sub(_sub, value)


def _resolve(node: Any, env: dict[str, str], missing: list[str]) -> Any:
    if isinstance(node, str):
        return _resolve_str(node, env, missing)
    if isinstance(node, dict):
        return {k: _resolve(v, env, missing) for k, v in node.items() if k != "_comment"}
    if isinstance(node, list):
        return [_resolve(v, env, missing) for v in node]
    return node


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


# --- typed sections ------------------------------------------------------------

@dataclass
class AzureOpenAIConfig:
    enabled: bool = True
    endpoint: str = ""
    deployment: str = ""
    api_version: str = ""
    auth_mode: str = "api_key"          # api_key | managed_identity
    api_key: str = ""
    managed_identity_client_id: str = ""
    scope: str = "https://cognitiveservices.azure.com/.default"
    timeout_seconds: int = 60
    max_retries: int = 3
    batch_size: int = 20

    @property
    def configured(self) -> bool:
        """Whether there is enough here to actually construct a client."""
        if not self.enabled or not self.endpoint or not self.deployment:
            return False
        if self.auth_mode == "api_key":
            return bool(self.api_key)
        return self.auth_mode == "managed_identity"

    def problems(self) -> list[str]:
        """Why a client could not be built. Empty when disabled on purpose."""
        if not self.enabled:
            return []
        issues = []
        if not self.endpoint:
            issues.append("azure_openai.endpoint is empty (set AZURE_OPENAI_ENDPOINT)")
        if not self.deployment:
            issues.append("azure_openai.deployment is empty (set AZURE_OPENAI_DEPLOYMENT)")
        if self.auth_mode not in ("api_key", "managed_identity"):
            issues.append(f"azure_openai.auth.mode must be api_key or managed_identity, got {self.auth_mode!r}")
        elif self.auth_mode == "api_key" and not self.api_key:
            issues.append("azure_openai.auth.api_key is empty (set AZURE_OPENAI_API_KEY)")
        return issues


@dataclass
class StorageConfig:
    connection_string: str = ""
    account_url: str = ""
    input_container: str = "extractions"
    output_container: str = "chunks"
    write_jsonl: bool = True


@dataclass
class QueueConfig:
    name: str = "chunking-jobs"
    connection: str = "AzureWebJobsStorage"
    max_dequeue_count: int = 5


@dataclass
class ChunkingConfig:
    inline_context: str = "reference"
    emit_context_chunks: bool = True
    use_llm: bool = True
    small_context_tokens: int = 1500
    max_chunk_tokens: int = 1024


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_chunk_preview: bool = False


@dataclass
class AppConfig:
    azure_openai: AzureOpenAIConfig = field(default_factory=AzureOpenAIConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    missing_env: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def validate(self) -> list[str]:
        problems = list(self.azure_openai.problems())
        if self.chunking.inline_context not in ("reference", "auto", "all"):
            problems.append(
                f"chunking.inline_context must be reference|auto|all, "
                f"got {self.chunking.inline_context!r}"
            )
        if not self.storage.connection_string and not self.storage.account_url:
            problems.append(
                "storage needs either connection_string (AzureWebJobsStorage) "
                "or account_url for managed-identity access"
            )
        return problems

    def redacted(self) -> dict:
        """Safe to log: never includes the API key."""
        return {
            "azure_openai": {
                "enabled": self.azure_openai.enabled,
                "endpoint": self.azure_openai.endpoint,
                "deployment": self.azure_openai.deployment,
                "api_version": self.azure_openai.api_version,
                "auth_mode": self.azure_openai.auth_mode,
                "api_key": "***set***" if self.azure_openai.api_key else "***unset***",
            },
            "storage": {
                "input_container": self.storage.input_container,
                "output_container": self.storage.output_container,
                "connection_string": "***set***" if self.storage.connection_string else "***unset***",
                "account_url": self.storage.account_url,
            },
            "queue": {"name": self.queue.name, "connection": self.queue.connection},
            "chunking": self.chunking.__dict__,
            "missing_env": self.missing_env,
            "sources": self.sources,
        }


def _build(raw: dict, missing: list[str], sources: list[str]) -> AppConfig:
    aoai = raw.get("azure_openai", {})
    auth = aoai.get("auth", {})
    storage = raw.get("storage", {})
    queue = raw.get("queue", {})
    chunking = raw.get("chunking", {})
    logging_cfg = raw.get("logging", {})

    def _int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _bool(value: Any, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return default

    return AppConfig(
        azure_openai=AzureOpenAIConfig(
            enabled=_bool(aoai.get("enabled"), True),
            endpoint=(aoai.get("endpoint") or "").rstrip("/"),
            deployment=aoai.get("deployment") or "",
            api_version=aoai.get("api_version") or "",
            auth_mode=(auth.get("mode") or "api_key").strip().lower(),
            api_key=auth.get("api_key") or "",
            managed_identity_client_id=auth.get("managed_identity_client_id") or "",
            scope=auth.get("scope") or AzureOpenAIConfig.scope,
            timeout_seconds=_int(aoai.get("timeout_seconds"), 60),
            max_retries=_int(aoai.get("max_retries"), 3),
            batch_size=_int(aoai.get("batch_size"), 20),
        ),
        storage=StorageConfig(
            connection_string=storage.get("connection_string") or "",
            account_url=(storage.get("account_url") or "").rstrip("/"),
            input_container=storage.get("input_container") or "extractions",
            output_container=storage.get("output_container") or "chunks",
            write_jsonl=_bool(storage.get("write_jsonl"), True),
        ),
        queue=QueueConfig(
            name=queue.get("name") or "chunking-jobs",
            connection=queue.get("connection") or "AzureWebJobsStorage",
            max_dequeue_count=_int(queue.get("max_dequeue_count"), 5),
        ),
        chunking=ChunkingConfig(
            inline_context=chunking.get("inline_context") or "reference",
            emit_context_chunks=_bool(chunking.get("emit_context_chunks"), True),
            use_llm=_bool(chunking.get("use_llm"), True),
            small_context_tokens=_int(chunking.get("small_context_tokens"), 1500),
            max_chunk_tokens=_int(chunking.get("max_chunk_tokens"), 1024),
        ),
        logging=LoggingConfig(
            level=(logging_cfg.get("level") or "INFO").upper(),
            log_chunk_preview=_bool(logging_cfg.get("log_chunk_preview"), False),
        ),
        missing_env=sorted(set(missing)),
        sources=sources,
    )


def load_config(
    env_name: str | None = None,
    config_dir: Path | str | None = None,
    environ: dict[str, str] | None = None,
) -> AppConfig:
    """Load default.json, merge config/<env>.json, resolve ${VAR} placeholders."""
    directory = Path(config_dir) if config_dir else CONFIG_DIR
    environ = dict(os.environ if environ is None else environ)
    env_name = env_name or environ.get("APP_ENV", "")

    base_path = directory / "default.json"
    if not base_path.exists():
        raise ConfigError(f"missing base config: {base_path}")

    sources: list[str] = []
    try:
        raw = json.loads(base_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{base_path.name} is not valid JSON: {exc}") from exc
    sources.append(base_path.name)

    if env_name:
        override_path = directory / f"{env_name}.json"
        if override_path.exists():
            try:
                raw = _merge(raw, json.loads(override_path.read_text(encoding="utf-8")))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{override_path.name} is not valid JSON: {exc}") from exc
            sources.append(override_path.name)

    missing: list[str] = []
    resolved = _resolve(raw, environ, missing)
    return _build(resolved, missing, sources)
