# python-llm-center

Provider-neutral LLM access center: a small typed chat contract, a model catalog, cost
accounting, an OpenAI-compatible adapter, and an [agentplane](../python-agentplane) domain
application exposing REST (including SSE streaming), MCP (non-streaming) and a standalone
lightweight CLI.

This repository is an independent project. It is **not** part of `python-agentplane` core
and **not** part of `agentplane-console`.

## Status

Provider-neutral core, OpenAI-compatible provider, agentplane application skeleton,
lightweight CLI and the persistent operational state: catalog, provider key references,
request metadata, usage ledger, idempotency, per-principal quota reservation/settlement,
administration actions (REST/MCP/CLI), versioned migrations and a `llm-center-db` CLI.
Governed content retention (off by default) and exact idempotent replay are implemented on
top of the same storage; the default deployment keeps no content. The embeddings operation
family (contracts, OpenAI-compatible adapter, service and REST/MCP action), the declared
rerank contract with its documented refusal, and evaluation-score storage with its admin
actions are included as well; rerank ships no wire adapter yet.

## Layout

```
src/rhosocial/llm_center/
├── contracts/          provider-neutral request/response/stream models (chat, embeddings,
│                       rerank, evaluation), errors, catalog, cost (Decimal), tokens,
│                       deadline, quota, content policy, principal
├── providers/          provider boundary; openai/ holds the shared chat codec/SSE decoder,
│                       the embeddings codec and sync + async httpx clients
├── services/           ChatService / AsyncChatService and EmbeddingsService /
│                       AsyncEmbeddingsService: selection, deadline, usage fallback, cost,
│                       stream assembly, accounting ports; rerank services (no wire adapter)
├── app/                agentplane AsyncApplication, manifest, config, REST/SSE/MCP/CLI mounting
├── storage/            PostgreSQL operational state: records, schema, migrations, repositories,
│                       governed content retention (cipher, keyrings, redaction)
└── cli/                standalone lightweight chat CLI and the llm-center-db CLI
```

Dependency direction: `app` → `services` → `contracts` / `providers`; `storage` implements
the accounting ports and depends on `contracts` (and ActiveRecord); `app` wires the two.
`cli` is the edge: it uses the sync track for the demo and the storage layer for database
commands. The sync and async tracks never import each other.

## Install for development

```powershell
py -3.14 -m venv .venv3.14
$env:HTTP_PROXY='http://127.0.0.1:7897'; $env:HTTPS_PROXY=$env:HTTP_PROXY
$env:NO_PROXY='127.0.0.1,localhost,::1'
.\.venv3.14\Scripts\python.exe -m pip install -e "..\python-agentplane[mcp,pydantic,web]" -i https://mirrors.aliyun.com/pypi/simple/
.\.venv3.14\Scripts\python.exe -m pip install -e ".[dev,server]" -i https://mirrors.aliyun.com/pypi/simple/
```

`python-agentplane`, `python-activerecord` and the PostgreSQL backend are installed from
local sibling checkouts during development. The project supports Python 3.10+ and is
developed on Python 3.14.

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
from rhosocial.llm_center.storage import LlmStorageModule

storage = await LlmStorageModule.create(
    lambda: AsyncPostgresBackend(connection_config=connection_config)
)
center = LlmCenterApp.build(storage=storage)
fastapi_app = center.fastapi()          # REST + SSE + probes + manifest
server = center.mcp_server()            # MCP tools
shell = center.cli_shell()              # agentplane CLI shell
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
| REST | `POST /v1/embeddings` | scope `llm.embeddings:invoke`; batch of texts, no streaming |
| MCP | `llm_models_list` | non-streaming catalog |
| MCP | `llm_chat` | non-streaming completion; the center never executes tools |
| MCP | `llm_embeddings` | non-streaming embeddings batch |
| REST admin | `POST /v1/admin/provider-accounts` | scope `llm.providers:admin`; key reference only |
| REST admin | `POST /v1/admin/models` | scope `llm.models:admin`; model version + price |
| REST admin | `POST /v1/admin/prices` | scope `llm.models:admin`; immutable price version |
| REST admin | `GET /v1/admin/usage` | scope `llm.usage:read`; filtered usage/cost summary |
| REST admin | `POST /v1/admin/eval-scores` | scope `llm.evals:admin`; record one Decimal score |
| REST admin | `GET /v1/admin/eval-scores` | scope `llm.evals:read`; per-metric/source summary |
| REST admin | `GET /v1/admin/content/{request_id}` | scope `llm.content:read`; own content, `llm.content:admin` crosses principals |
| MCP admin | `llm_providers_upsert`, `llm_models_upsert`, `llm_prices_upsert`, `llm_usage_summary`, `llm_evals_record`, `llm_evals_summary` | same actions over MCP |
| Manifest | `GET /.well-known/agent-app.json` | `app_id="llm"`, permissions, capabilities |
| Probes | `/livez`, `/readyz` | mounted by the agentplane REST surface |

App identity: `app_id="llm"`, scopes `llm.chat:invoke`, `llm.embeddings:invoke`,
`llm.models:read`, `llm.providers:admin`, `llm.models:admin`, `llm.usage:read`,
`llm.content:read`, `llm.content:admin`, `llm.evals:admin`, `llm.evals:read`.

### Chat contract (P0)

- `messages` (roles `system | user | assistant | tool`, text content parts only),
  `tools` (caller-supplied JSON Schema definitions), `tool_choice`
  (`auto | none | required | {name}`), `max_output_tokens`, `stream`, `deadline_ms`
  (end-to-end budget), optional `model` pin, `needs` (`tool_calling`), and
  `idempotency_key`.
- Capability-gated P1 parameters: `temperature`, `top_p`, `seed`, `stop` and
  `response_format` (`text | json_object | json_schema`). A model descriptor declares what it
  accepts; anything it does not accept is refused with `invalid_request`, never dropped.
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
  switch). `content_filtered` is never rerouted or retried. A completed idempotency key
  replays the stored response when retention allows it, otherwise it answers `conflict`.

## Embeddings, rerank and evaluation scores

### Embeddings

`POST /v1/embeddings` (MCP `llm_embeddings`) takes `EmbeddingsRequest`: optional pinned
`model`, `input` (1..2048 non-empty texts), optional `dimensions`, `deadline_ms`,
`idempotency_key` and the rejected `extensions` escape hatch. It answers
`EmbeddingsResponse` with one vector per input in input order, `usage`, `cost`, `binding`
and `trace_id`.

- Usage is `InputUsage` (input tokens + `source`), a dedicated shape: embeddings have no
  output side, so the contract never fabricates output tokens.
- Cost bills input tokens at the model's input price; the price version is captured at
  selection.
- The OpenAI-compatible adapter (`/embeddings`) reuses the shared settings, bearer header,
  HTTP error normalization and upstream error vocabulary. `dimensions` is forwarded, never
  dropped.
- The model version must declare the `embeddings` capability (`LLM_CENTER_EMBEDDINGS=true`
  in the single-model configuration); otherwise selection fails with `invalid_request`.
- No streaming: one batch in, one batch out.
- With storage, the idempotency key is claimed, quota is reserved for the estimated input
  tokens and settled with the real usage, and the request row plus ledger entry are
  recorded (`output_tokens=0` is the absence of an output side, not a count).

### Rerank

`RerankRequest` (`query`, `documents`, optional `top_n`, optional `model`, `deadline_ms`)
and `RerankResponse` (`results` in rank order with `index` + `score`, `usage`, `binding`)
plus `RerankProvider` / `AsyncRerankProvider` protocols are defined, with sync and async
services. **No concrete wire adapter ships**: there is no standard OpenAI-compatible
rerank endpoint, and this project does not invent one. A deployment that injects a
provider confirmed against a real specification gets the same path unchanged. Without a
provider the service refuses with `not_entitled` (details `reason=no_rerank_provider`):
it never invents scores. Rerank has no REST/MCP action yet.

### Evaluation scores

`llm_eval_scores` (migration 4) stores quality feedback about a served request: the
request id, a metric name, a Decimal score, a free-form source and `created_at`. It never
stores prompt or response content. `evals.record` (`POST /v1/admin/eval-scores`, scope
`llm.evals:admin`) appends one score; `evals.summary` (`GET /v1/admin/eval-scores`, scope
`llm.evals:read`) aggregates count, Decimal mean, minimum and maximum per
`(metric, source)` group, filterable by request, metric, source and time window.

## Operational state

`storage/` is the PostgreSQL operational state behind `AsyncStorageModule`. Tables live in
the independent schema `llm`; the deployment pins `search_path=llm,public` on the
connection, so unqualified DDL lands in the application schema. Local tests run the same
models on SQLite.

| Table | Holds |
|---|---|
| `llm_provider_accounts` | provider, base URL, key *reference*, fingerprint, version, region |
| `llm_model_versions` | catalog model versions, capability snapshot, price version |
| `llm_price_versions` | immutable captured prices (`numeric`, never float) |
| `llm_requests` | request metadata: trace id, principal key/client, binding, usage, cost, latency |
| `llm_usage_ledger` | append-only accounting entries tied to request and idempotency key |
| `llm_quota_windows` | fixed-window counters: limit, reserved and used tokens |
| `llm_idempotency_keys` | one key per principal, `in_progress` / `completed`, TTL |
| `llm_content_records` | optional encrypted request/response content with TTL |
| `llm_content_audit` | content reads and purges (never content) |
| `llm_eval_scores` | evaluation metric name, Decimal score, source and request id |
| `llm_schema_migrations` | applied migration versions (the migrator's history) |

Guarantees and boundaries:

- Provider API keys never enter the database, logs or the catalog: only the KMS/secret-store
  reference, a fingerprint and a version.
- Request/response content is not persisted by default. It is stored only when a deployment
  enables governed retention (below); the idempotency fingerprint is always a SHA-256 of the
  canonical request, never the request itself.
- Idempotency: one key per principal. A duplicate in-flight key is `conflict` (409); reusing
  a key with a different request is `invalid_request` (422); an expired claim is recycled.
  A completed key replays the stored response when retention is enabled, otherwise it is
  `conflict` with the stored request id.
- Storage failures are fail-closed: repositories raise `service_unavailable` (503) instead of
  silently skipping accounting. A retention write is the one auxiliary exception: it is
  logged and the served response is not lost.
- Quota: a fixed UTC window per principal (`minute` / `hour` / `day`). A request reserves its
  estimated input plus `max_output_tokens`; over-limit is `quota_exceeded` (429 with
  `Retry-After`), and an impossible reservation (storage failure) is `service_unavailable`
  (503). Settling charges the real usage; releasing returns the reservation untouched.
- Schema changes go through `LlmMigrator` (`llm-center-db migrate`), never ad-hoc DDL in a
  request path. `provision()` remains a test/bootstrap helper.
- The storage seam is async-only (the app dispatch and PostgreSQL pool are async; the
  lightweight CLI has no database), so it declares no sync twin.

## Governed content retention

Off by default. When enabled, kept payloads are redacted (optional), encrypted with
AES-256-GCM under a versioned keyring and stored with a TTL in their own table. Content
never enters the metadata tables, logs or error details, and key material never enters the
database.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_CENTER_CONTENT_RETENTION` | `off` | `off` / `response` (replay only) / `both` (request + response) |
| `LLM_CENTER_CONTENT_TTL_SECONDS` | `604800` | Per-record expiry |
| `LLM_CENTER_CONTENT_MAX_BYTES` | `1048576` | Larger payloads are refused and logged |
| `LLM_CENTER_CONTENT_KEYS` | empty | `version:base64key[,version:base64key]` (`SecretStr`) |
| `LLM_CENTER_CONTENT_ACTIVE_KEY` | empty | Version used for new writes |
| `LLM_CENTER_CONTENT_REDACT_PATTERNS` | empty | Comma-separated regexes applied before encryption |

Semantics:

- Every content row carries the requester key `(issuer, subject, type)` plus the presenting
  `client_id` and trace id as audit metadata. Reads are principal-scoped; cross-principal
  reads need `llm.content:admin` and are audited. No usernames, emails or roles are stored.
- Replay: a completed idempotency key returns the stored response without calling the
  provider, recording a second request or billing again. Missing/expired content falls back
  to `conflict`; a storage or decryption failure is `service_unavailable`, never a silent
  re-execution.
- The cipher binds ciphertext to `(request_id, kind, issuer, subject)`; a tampered row or a
  wrong key version is refused.
- Keyring: environment keys today, a KMS client behind the same `ContentKeyProvider`
  protocol tomorrow. Rotation adds a version; old versions decrypt until their rows expire.
- Partitions: on PostgreSQL the content table is `PARTITION BY RANGE (created_at)` with a
  composite `(id, created_at)` primary key and an application-generated UUID `id`; monthly
  partitions plus a `DEFAULT` one are created around today. Business uniqueness
  `(request_id, content_kind)` is enforced by the repository upsert because PostgreSQL
  requires the partition key in every unique index. SQLite keeps the same model as a plain
  table.
- Purge: `llm-center-db purge-content` drops month partitions older than the TTL and
  deletes remaining expired rows, writing a count-only audit entry.
  `llm-center-db partitions --months-ahead N` pre-creates future months.

### Configuration variables

`LLM_CENTER_NAME`, `LLM_CENTER_PROVIDER_NAME`, `LLM_CENTER_PROVIDER_BASE_URL`,
`LLM_CENTER_PROVIDER_API_KEY` (kept as `SecretStr`), `LLM_CENTER_MODEL_ID`,
`LLM_CENTER_UPSTREAM_MODEL`, `LLM_CENTER_MODEL_REVISION`,
`LLM_CENTER_MODEL_DISPLAY_NAME`, `LLM_CENTER_CONTEXT_WINDOW`,
`LLM_CENTER_MODEL_MAX_OUTPUT_TOKENS`, `LLM_CENTER_TOOL_CALLING`,
`LLM_CENTER_EMBEDDINGS`, `LLM_CENTER_RERANK`,
`LLM_CENTER_PRICE_VERSION`, `LLM_CENTER_CURRENCY`, `LLM_CENTER_INPUT_PRICE_PER_MILLION`,
`LLM_CENTER_OUTPUT_PRICE_PER_MILLION`, `LLM_CENTER_CACHED_INPUT_PRICE_PER_MILLION`,
`LLM_CENTER_KEYCLOAK_ISSUER`, `LLM_CENTER_KEYCLOAK_AUDIENCE`,
`LLM_CENTER_KEYCLOAK_JWKS_URI`, `LLM_CENTER_PUBLIC_BASE_URL`,
`LLM_CENTER_QUOTA_WINDOW_KIND` (`minute` | `hour` | `day`),
`LLM_CENTER_QUOTA_WINDOW_TOKENS` (0 disables quota enforcement),
`LLM_CENTER_SAMPLING` and `LLM_CENTER_STRUCTURED_OUTPUT` (comma-separated capability
declarations for the configured model), and the `LLM_CENTER_CONTENT_*` variables above.

The database CLI reads `LLM_CENTER_DB_HOST`, `LLM_CENTER_DB_PORT`,
`LLM_CENTER_DB_USERNAME`, `LLM_CENTER_DB_PASSWORD`, `LLM_CENTER_DB_NAME`,
`LLM_CENTER_DB_SSLMODE`, `LLM_CENTER_DB_SSLROOTCERT`, `LLM_CENTER_DB_SCHEMA`,
`LLM_CENTER_DB_POOL_MIN` and `LLM_CENTER_DB_POOL_MAX`.

```powershell
llm-center-db migrate --create-schema
llm-center-db inspect
llm-center-db partitions --months-ahead 2
llm-center-db purge-content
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
Storage and content tests run the real repositories on an in-process SQLite database.
The PostgreSQL round trip is opt-in and creates (then drops) a scratch schema:

```powershell
$env:LLM_CENTER_TEST_POSTGRES_HOST = 'postgres-19.private-test.invalid'
$env:LLM_CENTER_TEST_POSTGRES_PASSWORD = '...'
$env:LLM_CENTER_TEST_POSTGRES_SSLROOTCERT = '...\postgres_root.pem'
$env:LLM_CENTER_TEST_POSTGRES_SSLMODE = 'verify-full'
.\venv3.14\Scripts\python.exe -m pytest tests/test_postgres_integration.py -q
```

## Roadmap

- **Next**: background reclaim of quota reservations leaked by a hard disconnect, ledger
  and content partitioning at production volume, a Web management surface if operators
  need one, and BYOK/multi-key rotation.
- **P1**: affinity routing, pre-first-output retry/fallback, capability-gated sampling
  parameters (`temperature`, `top_p`, `seed`, ...), structured output (`json_object` /
  `json_schema` strict), observability (TTFT, fallback count, cache hits).
- **P2**: richer principal/client quota policies, a concrete rerank adapter once a provider
  specification is confirmed, richer evaluation workflows, and future multi-tenant schema
  isolation if the platform adopts it.

## License

Apache-2.0
