# python-llm-center

Provider-neutral LLM access center: a small typed chat contract, a model catalog, cost
accounting, an OpenAI-compatible adapter, and an [agentplane](../python-agentplane) domain
application exposing REST (including SSE streaming), MCP (non-streaming) and a standalone
lightweight CLI.

This repository is an independent project. It is **not** part of `python-agentplane` core
and **not** part of `agentplane-console`.

## Status

Provider-neutral core, OpenAI-compatible provider, agentplane application skeleton,
lightweight CLI and the PostgreSQL operational-state slice: catalog, provider key
references, request metadata, usage ledger, idempotency claims, per-principal quota
reservation/settlement and administration actions (REST/MCP/CLI), plus versioned
migrations and a `llm-center-db` CLI. Governed content retention and response replay for
idempotent retries remain deliberately out of scope (see Roadmap).

## Layout

```
src/rhosocial/llm_center/
├── contracts/          provider-neutral request/response/stream models, errors, catalog,
│                       cost (Decimal), token estimation and deadline
├── providers/          provider boundary; openai/ holds the shared codec/SSE decoder and
│                       sync + async httpx clients
├── services/           ChatService / AsyncChatService: selection, deadline, usage fallback,
│                       cost and stream event assembly
├── app/                agentplane AsyncApplication, manifest, config, REST/SSE/MCP/CLI mounting
└── cli/                standalone lightweight chat CLI (no database, no center auth path)
```

Dependency direction: `app` → `services` → `contracts` / `providers`; `cli` uses the sync
track of `contracts` / `providers` / `services`. The sync and async tracks never import each
other.

## Install for development

```powershell
py -3.14 -m venv .venv3.14
$env:HTTP_PROXY='http://127.0.0.1:7897'; $env:HTTPS_PROXY=$env:HTTP_PROXY
$env:NO_PROXY='127.0.0.1,localhost,::1'
.\.venv3.14\Scripts\python.exe -m pip install -e "..\python-agentplane[mcp,pydantic,web]" -i https://mirrors.aliyun.com/pypi/simple/
.\.venv3.14\Scripts\python.exe -m pip install -e ".[dev,server]" -i https://mirrors.aliyun.com/pypi/simple/
```

`python-agentplane` is installed from the local sibling checkout. The project supports
Python 3.10+ and is developed on Python 3.14.

## Lightweight CLI

Standalone sync CLI for quick verification and capability demos. It calls the provider
directly through the same contracts and OpenAI-compatible adapter, **does not use the center
database, does not execute center auth/quota/audit**, and never persists or prints
credentials. Provider settings come from CLI options and environment variables.

```powershell
$env:LLM_CENTER_PROVIDER_BASE_URL = 'https://api.openai.com/v1'
$env:LLM_CENTER_UPSTREAM_MODEL = 'gpt-4o-mini'
$env:LLM_CENTER_PROVIDER_API_KEY = 'sk-...'

# single request (human, streaming, JSON)
python -m rhosocial.llm_center "Explain the CAP theorem in one sentence"
python -m rhosocial.llm_center --stream "Explain the CAP theorem in one sentence"
python -m rhosocial.llm_center --json "Explain the CAP theorem in one sentence"

# interactive multi-turn chat (no prompt argument)
python -m rhosocial.llm_center
```

Console script: `llm-center-demo`. Interactive commands: `/help`, `/clear`, `/exit`, `/quit`.
Use `--api-key-env NAME` to read the key from a differently named environment variable;
keys are never passed as command-line values and are never printed.

## Agentplane application

```python
from rhosocial.llm_center.app.application import LlmCenterApp

center = LlmCenterApp.build()
fastapi_app = center.fastapi()          # REST + SSE + probes + manifest
server = center.mcp_server()            # MCP tools: llm_models_list, llm_chat
shell = center.cli_shell()              # agentplane CLI shell for catalog inspection
```

Deployment configuration is read from `LLM_CENTER_*` environment variables (see
`app/config.py`). Without `LLM_CENTER_KEYCLOAK_ISSUER`, the resolver is a deny-all in-memory
directory, so every credential is rejected. With it configured, `LlmCenterApp` verifies
bearer JWTs locally through `AsyncKeycloakResolver` using the configured issuer, audience
(default `llm-center`) and optional JWKS URI.

### Surfaces

| Surface | Endpoint / tool | Notes |
|---|---|---|
| REST | `GET /v1/models` | scope `llm.models:read` |
| REST | `POST /v1/chat` | scope `llm.chat:invoke`; non-streaming (`stream` must be false) |
| REST SSE | `POST /v1/chat/stream` | scope `llm.chat:invoke`; `stream: true`; normalized SSE events |
| MCP | `llm_models_list` | non-streaming catalog |
| MCP | `llm_chat` | non-streaming completion; the center never executes tools |
| REST admin | `POST /v1/admin/provider-accounts` | scope `llm.providers:admin`; key reference only |
| REST admin | `POST /v1/admin/models` | scope `llm.models:admin`; model version + price |
| REST admin | `POST /v1/admin/prices` | scope `llm.models:admin`; immutable price version |
| REST admin | `GET /v1/admin/usage` | scope `llm.usage:read`; filtered usage/cost summary |
| MCP admin | `llm_providers_upsert`, `llm_models_upsert`, `llm_prices_upsert`, `llm_usage_summary` | same actions over MCP |
| Manifest | `GET /.well-known/agent-app.json` | `app_id="llm"`, permissions, capabilities |
| Probes | `/livez`, `/readyz` | mounted by agentplane REST surface |

App identity: `app_id="llm"`, scopes `llm.chat:invoke`, `llm.models:read`,
`llm.providers:admin`, `llm.models:admin`, `llm.usage:read`.

### Chat contract (P0)

- `messages` (roles `system | user | assistant | tool`, text content parts only),
  `tools` (caller-supplied JSON Schema definitions), `tool_choice`
  (`auto | none | required | {name}`), `max_output_tokens`, `stream`, `deadline_ms`
  (end-to-end budget), optional `model` pin, `needs` (`tool_calling`), and
  `idempotency_key`.
- Unknown fields are rejected. Non-empty `extensions` are explicitly rejected in this
  slice instead of being ignored. Non-text content parts are rejected.
- Responses include the normalized assistant message, `finish_reason`, `usage`
  (`source: provider | estimated`), `cost` (Decimal string, captured price version),
  `binding` and `trace_id`.
- Stream events: `response_started`, `text_delta`, `tool_call_started`,
  `tool_call_arguments_delta`, `tool_call_finished`, `usage`, `response_completed`, `error`.
- Normalized error codes: `invalid_request`, `context_length_exceeded`, `rate_limited`,
  `upstream_timeout`, `upstream_unavailable`, `content_filtered`, `deadline_exceeded`,
  `cancelled`, `quota_exceeded`, `not_entitled`.
- Once any output has been produced, failures are terminal (no silent retry or model
  switch). `content_filtered` is never rerouted or retried.

## Operational state

`storage/` is the PostgreSQL operational state behind `AsyncStorageModule`. Tables live in
the independent schema `llm`; the deployment pins `search_path=llm,public` on the
connection, so unqualified DDL lands in the application schema. Local tests run the same
models on SQLite.

```python
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.app.application import LlmCenterApp

storage = await LlmStorageModule.create(lambda: AsyncPostgresBackend(connection_config))
await storage.provision(create_schema=True)   # deployment step
center = LlmCenterApp.build(storage=storage)
```

| Table | Holds |
|---|---|
| `llm_provider_accounts` | provider, base URL, key *reference*, fingerprint, version, region |
| `llm_model_versions` | catalog model versions, capability snapshot, price version |
| `llm_price_versions` | immutable captured prices (`numeric`, never float) |
| `llm_requests` | request metadata: trace id, principal key, binding, usage, cost, latency |
| `llm_usage_ledger` | append-only accounting entries tied to request and idempotency key |
| `llm_quota_windows` | fixed-window counters: limit, reserved and used tokens |
| `llm_idempotency_keys` | one key per principal, `in_progress` / `completed`, TTL |
| `llm_schema_migrations` | applied migration versions (the migrator's history) |

Guarantees and boundaries:

- Provider API keys never enter the database, logs or the catalog: only the KMS/secret-store
  reference, a fingerprint and a version.
- Prompt and response content are never persisted; the idempotency fingerprint is a SHA-256
  of the canonical request, not the request itself.
- Idempotency: a duplicate completed or in-flight key is `conflict` (409), reusing a key with
  a different request is `invalid_request` (422), an expired claim is recycled. The stored
  request id is the replay marker; the response itself is not stored.
- Storage failures are fail-closed: repositories raise `service_unavailable` (503) instead of
  silently skipping accounting.
- Quota: a fixed UTC window per principal (`minute` / `hour` / `day`). A request reserves its
  estimated input plus `max_output_tokens`; over-limit is `quota_exceeded` (429 with
  `Retry-After`), and an impossible reservation (storage failure) is `service_unavailable`
  (503). Settling charges the real usage; releasing returns the reservation untouched.
- Idempotent retries return `conflict` (409) with the stored request id, because the response
  body is not stored. Response replay would require retaining model output, which the
  no-content default forbids; it is only meaningful together with the governed retention
  feature.
- Schema changes go through `LlmMigrator` (`llm-center-db migrate`), never ad-hoc DDL in a
  request path. `provision()` remains a test/bootstrap helper.
- The storage seam is async-only (the app dispatch and PostgreSQL pool are async; the
  lightweight CLI has no database), so it declares no sync twin.

### Configuration variables

`LLM_CENTER_NAME`, `LLM_CENTER_PROVIDER_NAME`, `LLM_CENTER_PROVIDER_BASE_URL`,
`LLM_CENTER_PROVIDER_API_KEY` (kept as `SecretStr`), `LLM_CENTER_MODEL_ID`,
`LLM_CENTER_UPSTREAM_MODEL`, `LLM_CENTER_MODEL_REVISION`,
`LLM_CENTER_MODEL_DISPLAY_NAME`, `LLM_CENTER_CONTEXT_WINDOW`,
`LLM_CENTER_MODEL_MAX_OUTPUT_TOKENS`, `LLM_CENTER_TOOL_CALLING`,
`LLM_CENTER_PRICE_VERSION`, `LLM_CENTER_CURRENCY`, `LLM_CENTER_INPUT_PRICE_PER_MILLION`,
`LLM_CENTER_OUTPUT_PRICE_PER_MILLION`, `LLM_CENTER_CACHED_INPUT_PRICE_PER_MILLION`,
`LLM_CENTER_KEYCLOAK_ISSUER`, `LLM_CENTER_KEYCLOAK_AUDIENCE`,
`LLM_CENTER_KEYCLOAK_JWKS_URI`, `LLM_CENTER_PUBLIC_BASE_URL`,
`LLM_CENTER_QUOTA_WINDOW_KIND` (`minute` | `hour` | `day`),
`LLM_CENTER_QUOTA_WINDOW_TOKENS` (0 disables quota enforcement).

The database CLI reads `LLM_CENTER_DB_HOST`, `LLM_CENTER_DB_PORT`,
`LLM_CENTER_DB_USERNAME`, `LLM_CENTER_DB_PASSWORD`, `LLM_CENTER_DB_NAME`,
`LLM_CENTER_DB_SSLMODE`, `LLM_CENTER_DB_SSLROOTCERT`, `LLM_CENTER_DB_SCHEMA`,
`LLM_CENTER_DB_POOL_MIN` and `LLM_CENTER_DB_POOL_MAX`.

```powershell
llm-center-db migrate --create-schema
llm-center-db inspect
llm-center-db drop
```

## Development checks

```powershell
.\.venv3.14\Scripts\ruff.exe check src tests
.\.venv3.14\Scripts\black.exe --check src tests
.\.venv3.14\Scripts\isort.exe --check-only src tests
.\.venv3.14\Scripts\mypy.exe src
.\.venv3.14\Scripts\python.exe -m pytest tests -q
```

Tests use fake providers and `httpx.MockTransport`; they never call real provider endpoints.

## Roadmap

- **P0 remaining**: PostgreSQL operational state in independent schema `llm` (provider
  accounts + key references/fingerprints/versions — plaintext keys stay in KMS/secret store;
  model catalog/versions; price versions; request metadata without content; usage/cost
  ledger; idempotency keys), quota reservation/settlement with 429 + `Retry-After` and
  fail-closed 503 when reservation is impossible, real cancel handling, scope-protected admin
  surfaces.
- **P1**: affinity routing, pre-first-output retry/fallback, capability-gated sampling
  parameters (`temperature`, `top_p`, `seed`, ...), structured output (`json_object` /
  `json_schema` strict), observability (TTFT, fallback count, cache hits), optional
  embeddings/rerank when a real consumer exists.
- **P2**: optional governed content retention (off by default), BYOK and key rotation,
  evaluation scores/quality feedback, richer principal/client quota policies, future
  multi-tenant schema isolation if the platform adopts it.

## License

Apache-2.0
