# Configuration

## Layering

1. `config/default.json` — the base, always loaded.
2. `config/<APP_ENV>.json` — merged over it (`local.json`, `production.json` ship here).
3. `${VAR}` / `${VAR:-fallback}` placeholders resolved from environment variables.

In Azure Functions those environment variables are **Application Settings**.

`${VAR:-fallback}` uses `:-` rather than `:` so a fallback containing a colon —
a URL, for instance — is never mis-split.

## No secrets in these files

`default.json` *references* `${AZURE_OPENAI_API_KEY}`; it never contains it.
That is what makes the folder safe to commit. Two ways to supply the real value:

**Key Vault reference** (app setting value):

```
@Microsoft.KeyVault(SecretUri=https://<vault>.vault.azure.net/secrets/aoai-key/)
```

**Managed identity** — preferred, because no key exists to leak or rotate:

```
AZURE_OPENAI_AUTH_MODE=managed_identity
```

Then grant the Function App's identity the **Cognitive Services OpenAI User**
role on the Azure OpenAI resource, and **Storage Blob Data Contributor** plus
**Storage Queue Data Contributor** on the storage account. Set
`STORAGE_ACCOUNT_URL` and you can drop the storage connection string too.

`AppConfig.redacted()` is what gets logged — it prints `***set***` / `***unset***`
in place of the key, and a test asserts the real value never appears in it.

## Settings

### `azure_openai`

| key | env var | notes |
|---|---|---|
| `endpoint` | `AZURE_OPENAI_ENDPOINT` | `https://<resource>.openai.azure.com` |
| `deployment` | `AZURE_OPENAI_DEPLOYMENT` | the **deployment** name, not the model name |
| `api_version` | `AZURE_OPENAI_API_VERSION` | defaults to `2024-10-21` |
| `auth.mode` | `AZURE_OPENAI_AUTH_MODE` | `api_key` or `managed_identity` |
| `auth.api_key` | `AZURE_OPENAI_API_KEY` | api_key mode only |
| `auth.managed_identity_client_id` | `AZURE_CLIENT_ID` | user-assigned identity only |
| `enabled` | — | set false to force the deterministic path |

A missing or unusable model config is **not fatal**. `get_client()` returns
`None` and the pipeline degrades to its deterministic fallback; the worker logs
a warning at startup. Failing a whole batch because one credential is stale is
worse than producing un-enriched chunks and saying so — `enrichment_source` on
every run records which path ran.

### `storage`

| key | env var |
|---|---|
| `connection_string` | `AzureWebJobsStorage` |
| `account_url` | `STORAGE_ACCOUNT_URL` (managed identity) |
| `input_container` | `INPUT_CONTAINER` (default `extractions`) |
| `output_container` | `OUTPUT_CONTAINER` (default `chunks`) |

### `queue`

| key | env var |
|---|---|
| `name` | `CHUNKING_QUEUE_NAME` (default `chunking-jobs`) |
| `connection` | app-setting name holding the storage connection |

`max_dequeue_count` here is informational — the host reads the real value from
`host.json` under `extensions.queues`. Keep the two in step.

### `chunking`

| key | values |
|---|---|
| `inline_context` | `reference` (default), `auto`, `all` |
| `emit_context_chunks` | index the context section independently |
| `use_llm` | master switch for question rewriting |

## Local development

```bash
cp local.settings.json.example local.settings.json
```

Fill in `AZURE_OPENAI_*`, set `APP_ENV=local`, then:

```bash
func start
```

`local.settings.json` is gitignored. The `.example` file is the one that ships.
