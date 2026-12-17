# python-llm-center

Provider-neutral LLM access center: a small typed chat contract, a model catalog, cost
accounting, an OpenAI-compatible adapter, and an [agentplane](../python-agentplane) domain
application exposing REST (including SSE streaming), MCP (non-streaming) and a standalone
lightweight CLI.

This repository is an independent project. It is **not** part of `python-agentplane` core
and **not** part of `agentplane-console`.

## Status

First slice only: provider-neutral core, OpenAI-compatible provider, agentplane application
skeleton and lightweight CLI, with **no database yet**. PostgreSQL operational state
(independent schema `llm`), KMS secret references, quota reservation/settlement, usage
ledger and idempotency persistence are planned for the next feature slices.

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
| Manifest | `GET /.well-known/agent-app.json` | `app_id="llm"`, permissions, capabilities |
| Probes | `/livez`, `/readyz` | mounted by agentplane REST surface |

App identity: `app_id="llm"`, scopes `llm.chat:invoke` and `llm.models:read`.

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

### Configuration variables

`LLM_CENTER_NAME`, `LLM_CENTER_PROVIDER_NAME`, `LLM_CENTER_PROVIDER_BASE_URL`,
`LLM_CENTER_PROVIDER_API_KEY` (kept as `SecretStr`), `LLM_CENTER_MODEL_ID`,
`LLM_CENTER_UPSTREAM_MODEL`, `LLM_CENTER_MODEL_REVISION`,
`LLM_CENTER_MODEL_DISPLAY_NAME`, `LLM_CENTER_CONTEXT_WINDOW`,
`LLM_CENTER_MODEL_MAX_OUTPUT_TOKENS`, `LLM_CENTER_TOOL_CALLING`,
`LLM_CENTER_PRICE_VERSION`, `LLM_CENTER_CURRENCY`, `LLM_CENTER_INPUT_PRICE_PER_MILLION`,
`LLM_CENTER_OUTPUT_PRICE_PER_MILLION`, `LLM_CENTER_CACHED_INPUT_PRICE_PER_MILLION`,
`LLM_CENTER_KEYCLOAK_ISSUER`, `LLM_CENTER_KEYCLOAK_AUDIENCE`,
`LLM_CENTER_KEYCLOAK_JWKS_URI`, `LLM_CENTER_PUBLIC_BASE_URL`.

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
