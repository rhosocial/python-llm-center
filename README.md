# python-llm-center

Provider-neutral LLM access center: a small typed chat contract, a model catalog, cost
accounting, an OpenAI-compatible adapter, and an [agentplane](../python-agentplane) domain
application exposing REST (including SSE streaming), MCP (non-streaming) and a standalone
lightweight CLI.

This repository is an independent project. It is **not** part of `python-agentplane` core
and **not** part of `agentplane-console`.

## Status

Provider-neutral core, OpenAI-compatible provider, agentplane application skeleton,
lightweight CLI and the persistent operational state: catalog, provider key references
and key versions (BYOK rotation), request metadata, usage ledger, idempotency, quota
windows with principal/client policy resolution, administration actions
(REST/MCP/CLI), a named-query schema and a `llm-center-db` CLI. Governed content
retention (off by default) and exact idempotent replay are implemented on top of the
same storage; the default deployment keeps no content. Chat routing supports an
affinity hint, a bounded pre-output fallback across the catalog, and optional
Prometheus metrics. Every provider attempt is persisted as a fact row (binding,
latency, outcome, normalized error code, retryable flag, whether output had
started) and terminal pre-output failures keep a failed request row, so failure
rates and provider health are derived from history instead of guessed. The
embeddings operation family (contracts, OpenAI-compatible
adapter, service and REST/MCP action), the declared rerank contract with its
documented refusal, and evaluation-score storage with its admin actions are included
as well; rerank ships no wire adapter yet. Chat input accepts image parts (https URL or
strict base64) when the model descriptor declares image input; file sources and
audio/video/document parts are refused. The assistant message carries provider
reasoning/thinking parts (text, an opaque signature and an opaque provider round-trip
slot), the stream vocabulary includes `reasoning_delta`, and assistant history may echo
reasoning back so multi-turn thinking requests stay valid. An optional server-rendered Web
surface (Jinja, behind `RHOSOCIAL_LLM_CENTER_WEB_ENABLED`) adds a developer portal and an
administration console with OIDC login, CSRF-checked forms, step-up content reads and
six-language catalogs. One-time delegated access links let a user read their own usage on
Web, REST or MCP without an account in the center; the token is stored only as its SHA-256
hash. Each authenticated caller is also provisioned just in time into a local user row
(an opaque principal key, never a profile) and every request propagates W3C trace context
so a call chain stays correlatable across applications. Deployment settings can be
persisted in the database (secrets encrypted with a master key) and edited from a Web
configuration page that is only reachable after the CLI starts a session and prints a
rotating code.

## Layout

```
src/rhosocial/llm_center/
├── contracts/          provider-neutral request/response/stream models (chat, embeddings,
│                       rerank, evaluation), errors, catalog, cost (Decimal), tokens,
│                       deadline, quota, content policy, principal, tracing
├── providers/          provider boundary; openai/ (chat completions and embeddings),
│                       openai_responses/, anthropic/ codecs, sync + async httpx clients,
│                       and registry.py for the stable protocol names (openai_chat default)
├── services/           ChatService / AsyncChatService and EmbeddingsService /
│                       AsyncEmbeddingsService: selection, deadline, usage fallback, cost,
│                       stream assembly, accounting ports; rerank services (no wire adapter)
├── app/                agentplane AsyncApplication, manifest, config, REST/SSE/MCP/CLI mounting
├── web/                optional server-rendered Web surface (Jinja): signed session,
│                       OIDC login, CSRF, i18n catalogs, developer portal and admin pages
├── storage/            PostgreSQL operational state: records, named-query schema definitions
│                       (dialect-bound typed DDL), repositories, governed content retention
│                       (cipher, keyrings, redaction), stored settings (AES-GCM cipher) and
│                       configuration sessions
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
.\.venv3.14\Scripts\python.exe -m pip install -e "..\agentplane-webui" -i https://mirrors.aliyun.com/pypi/simple/
.\.venv3.14\Scripts\python.exe -m pip install -e ".[dev,server,web]" -i https://mirrors.aliyun.com/pypi/simple/
```

`python-agentplane`, `python-activerecord` and the PostgreSQL backend are installed from
local sibling checkouts during development. The project supports Python 3.10+ and is
developed on Python 3.14. The shared Web styles come from the `rhosocial-webui`
distribution (`agentplane-webui` checkout, installed from a local path as well).

## Lightweight CLI

Standalone sync CLI for quick verification and capability demos. It calls the provider
directly through the same contracts and OpenAI-compatible adapter, **does not use the center
database, does not execute center auth/quota/audit**, and never persists or prints
credentials. Provider settings come from CLI options and environment variables.

```powershell
$env:RHOSOCIAL_LLM_CENTER_PROVIDER_BASE_URL = 'https://api.openai.com/v1'
$env:RHOSOCIAL_LLM_CENTER_UPSTREAM_MODEL = 'gpt-4o-mini'
$env:RHOSOCIAL_LLM_CENTER_PROVIDER_API_KEY = 'sk-...'

# single request (human, streaming, JSON)
python -m rhosocial.llm_center "Explain the CAP theorem in one sentence"
python -m rhosocial.llm_center --stream "Explain the CAP theorem in one sentence"
python -m rhosocial.llm_center --json "Explain the CAP theorem in one sentence"

# interactive multi-turn chat (no prompt argument)
python -m rhosocial.llm_center
```

Console script: `llm-center-demo`. Interactive commands: `/help`, `/clear`, `/exit`, `/quit`.

Diagnostics (no provider call): `--manifest` prints the published manifest and `--doctor`
cross-checks it against the mounted actions and configuration (exit code 2 on a mismatch;
`--json` for a machine-readable report). The manifest is the exposure contract: its
surfaces come from the actions actually mounted plus the optional Web shell.
Use `--api-key-env NAME` to read the key from a differently named environment variable;
keys are never passed as command-line values and are never printed.

### Configuration bootstrap

The chat path above needs no database. Configuration, when persisted, is changed through
a CLI-started Web session instead of command-line flags:

```powershell
$env:RHOSOCIAL_LLM_CENTER_MASTER_KEY = '<32+ character master key, kept outside the database>'
$env:RHOSOCIAL_LLM_CENTER_PUBLIC_URL = 'http://127.0.0.1:8000'
llm-center-demo --configure                  # prints the Web URL and a rotating 6-digit code
llm-center-demo --configure --allow-ip 10.0.0.0/8
llm-center-demo --configure --configure-once # one code, then exit (scripts/tests)
```

`--configure` creates a row in `llm_config_sessions` (10-minute TTL by default) and prints
a code that rotates every 30 seconds; the current and previous window are accepted for
clock skew. It keeps printing until the session is completed from the Web page, expires,
or is interrupted. `--allow-ip` is repeatable and defaults to loopback only. The Web page
`/config?session=<id>` verifies the code (constant time, source address checked against
the allowlist), sets a short-lived signed cookie and shows the grouped settings form.
`--configure` is the one explicit operator path of the lightweight CLI that touches the
center database; the chat behavior is unchanged.

## Provider protocols

Three wire protocols sit behind the same normalized `ProviderCall` / `ProviderReply` /
`ProviderDelta` types and the same error vocabulary:

| Stable name | Wire protocol | Endpoint |
|---|---|---|
| `openai_chat` (default) | OpenAI-compatible chat completions | `POST {base_url}/chat/completions` |
| `openai_responses` | OpenAI Responses API | `POST {base_url}/responses` |
| `anthropic_messages` | Anthropic Messages API | `POST {base_url}/messages` |

Select one with `RHOSOCIAL_LLM_CENTER_PROVIDER_PROTOCOL`; `openai_chat` is the default, so existing
deployments and the lightweight CLI are unchanged. `anthropic_messages` sends `x-api-key`
and `anthropic-version` (configurable with `RHOSOCIAL_LLM_CENTER_ANTHROPIC_VERSION`) instead of a
bearer token.

### Known providers

A provider account names one id from the built-in catalog (`GET /v1/admin/providers`);
the `custom` entry covers operator-defined gateways and is always listed last.

| Provider id | Display name | Default base URL | Protocols |
|---|---|---|---|
| `openai` | OpenAI | `https://api.openai.com/v1` | `openai_chat`, `openai_responses` |
| `azure_openai` | Azure OpenAI | operator supplies one | `openai_chat` |
| `anthropic` | Anthropic | `https://api.anthropic.com/v1` | `anthropic_messages` |
| `google` | Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `openai_chat` |
| `deepseek` | DeepSeek | `https://api.deepseek.com/v1` | `openai_chat` |
| `zhipu` | Zhipu GLM | `https://open.bigmodel.cn/api/paas/v4` | `openai_chat` |
| `moonshot` | Moonshot Kimi | `https://api.moonshot.cn/v1` | `openai_chat` |
| `nvidia` | NVIDIA NIM | `https://integrate.api.nvidia.com/v1` | `openai_chat` |
| `openrouter` | OpenRouter | `https://openrouter.ai/api/v1` | `openai_chat` |
| `custom` | Custom provider | operator supplies one | all three |

`nvidia` is the NVIDIA API Catalog ([build.nvidia.com](https://build.nvidia.com))
endpoint. It is the documented default, not a requirement: a deployment may override the
base URL (for example a self-hosted NIM microservice). NIM exposes OpenAI-compatible
`chat/completions` and embeddings, so an NVIDIA account uses the `openai_chat` protocol.

`google` is the Gemini OpenAI-compatible layer (still labelled beta by Google); the
native `generateContent` protocol is not implemented. `openrouter` is an aggregation
gateway that silently ignores parameters the routed model does not support, so
capability gating must happen on the center's side; its optional `X-Title` /
`HTTP-Referer` attribution headers come from the app attribution settings.

`azure_openai` has no fixed endpoint: the operator's base URL carries the resource and
deployment (`https://{resource}.openai.azure.com/openai/deployments/{deployment}`), the
credential is sent as the `api-key` header (`RHOSOCIAL_LLM_CENTER_PROVIDER_AUTH_STYLE=api_key_header`)
and `RHOSOCIAL_LLM_CENTER_PROVIDER_API_VERSION` is appended to every endpoint as `api-version`.

```powershell
$env:RHOSOCIAL_LLM_CENTER_PROVIDER_BASE_URL = 'https://integrate.api.nvidia.com/v1'
$env:RHOSOCIAL_LLM_CENTER_PROVIDER_PROTOCOL = 'openai_chat'
$env:RHOSOCIAL_LLM_CENTER_UPSTREAM_MODEL = 'meta/llama-...'   # a model id from the catalog
# The key stays in RHOSOCIAL_LLM_CENTER_PROVIDER_API_KEY (environment only), never in a file.
```

Each protocol has a pure codec (payload building, reply parsing, SSE stream decoding,
error mapping) plus independent sync and async httpx clients. `providers/registry.py`
maps the stable names to settings and client factories; the factories load only the
requested track. Non-streaming and streaming calls both support text, reasoning,
tool calls, usage and error normalization (rate limit with `Retry-After`, context length,
content filter, invalid request, timeout, unavailable, malformed replies).

Reasoning is carried across protocols: Responses reasoning items (summary text plus
`encrypted_content` as the signature), Anthropic `thinking` / `redacted_thinking` blocks
(signature and opaque redacted payload), and the `reasoning_content` extension some
OpenAI-compatible deployments (DeepSeek, Qwen, GLM, Kimi) return on the message and the
stream. A codec either maps a reasoning shape or fails with `upstream_unavailable`; it
never drops it. Reasoning history is echoed back where the protocol documents it
(Responses `reasoning` input items, Anthropic `thinking` blocks) and refused with
`invalid_request` where it does not (OpenAI Chat Completions).

### Request parameter fidelity

A protocol adapter either maps a contract parameter onto its documented wire field or
rejects the request with `invalid_request` whose `details.field` names the parameter;
nothing is silently dropped.

| Contract parameter | `openai_chat` | `openai_responses` | `anthropic_messages` |
|---|---|---|---|
| `temperature`, `top_p` | `temperature`, `top_p` | `temperature`, `top_p` | rejected: the current Messages reference does not list them |
| `seed` | `seed` (documented but deprecated by OpenAI) | rejected: no Responses parameter | rejected: no Messages parameter |
| `stop` | `stop` | rejected: no Responses parameter | `stop_sequences` |
| `response_format: json_object` | `response_format` | `text.format` | rejected: no `json_object` mode |
| `response_format: json_schema` | `response_format.json_schema` | `text.format` | `output_config.format` (strict schemas only) |
| `tool_choice` | `tool_choice` | `tool_choice` | `tool_choice` (`required` → `any`, named → `tool`) |
| `max_output_tokens` | `max_completion_tokens` (default) or `max_tokens` | `max_output_tokens` | `max_tokens` |

`RHOSOCIAL_LLM_CENTER_MAX_TOKENS_FIELD` selects the OpenAI Chat Completions output-budget field:
`max_completion_tokens` (default; the current OpenAI name, required by o-series models)
or `max_tokens` for legacy OpenAI-compatible gateways that only accept the old name.
`response_format`'s `name` and `description` are labels: each is sent only where the
protocol documents a slot for it (Chat Completions sends both, Responses sends `name`,
Messages sends neither) and the schema itself is always transmitted.

A future protocol plugs in at the registry: add a codec package under
`providers/<protocol>/`, extend the protocol name type, and register the name with its
settings/client branches. Protocols are only added from a confirmed public specification;
nothing is inferred or invented.

## Agentplane application

```python
from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.storage import LlmStorageModule

storage = await LlmStorageModule.create(
    lambda: AsyncPostgresBackend(connection_config=connection_config)
)
center = LlmCenterApp.build(storage=storage)
fastapi_app = center.fastapi()          # REST + SSE + probes + manifest
mcp_app = center.self_service_mcp_asgi_app()  # fourth surface (served at the origin root)
shell = center.cli_shell()              # agentplane CLI shell
```

Deployment configuration is read from `RHOSOCIAL_LLM_CENTER_*` environment variables (see
`app/config.py`). The pre-brand `LLM_CENTER_*` names are accepted as aliases for one
release: the branded name wins when both are set, and a read alias is logged. The identity
block selects exactly one system:
`RHOSOCIAL_LLM_CENTER_IDENTITY_SYSTEM=agentplane` verifies centrally issued Keycloak JWTs locally
through `AsyncJwksCache` + `JwtTokenVerifier` (issuer, audience default `llm-center`, JWKS
URI defaulting to `<issuer>/protocol/openid-connect/certs`).
`RHOSOCIAL_LLM_CENTER_IDENTITY_SYSTEM=local` (the default) is the standalone system: the
account row, its profile, the password credential and the opaque API token live in this
deployment's own database (`users` / `user_infos` / `password_auths` / `local_tokens`, created
by `ProvisionLlmSchema` in the `llm` schema and qualified with it explicitly), browsers sign
in through the `rhosocial.user` login surface at `/auth/login` with the profile's `username`,
and REST plus both MCP surfaces verify one opaque token through one
`AsyncLocalTokenVerifier` over that account table. There is no authorization server to
discover, so `/.well-known/oauth-protected-resource` answers 404 — a fact a client can act
on. One verifier object serves both REST and MCP; the MCP transport is
assembled by `build_mcp_app`, so the RFC 9728 document is served at
the origin root (when there is one) and each tool returns 403 `insufficient_scope` for its
own scope.
`RHOSOCIAL_LLM_CENTER_IDENTITY_RESOURCE` defaults to `<RHOSOCIAL_LLM_CENTER_PUBLIC_URL>/mcp`. The legacy
`LLM_CENTER_KEYCLOAK_ISSUER` / `_AUDIENCE` / `_JWKS_URI` and `LLM_CENTER_PUBLIC_BASE_URL`
names remain documented aliases, read only when the canonical name is absent.

### The self-service MCP surface

`llm-center-mcp` is a fourth surface with one narrow purpose: a signed-in caller asks
about **itself**. It exposes exactly three read-only tools and nothing else:

| tool | answer | scope |
|---|---|---|
| `llm_models_list` | the model catalog the caller may use | `llm.models:read` |
| `llm_usage_summary` | the caller's own requests, tokens and cost (optional time window) | `llm.usage:read` |
| `llm_limits_status` | the caller's fixed-window request limit and effective token quota, with this window's usage | `llm.usage:read` |

The surface is a filter over the application's own `ActionSpec`s
(`LlmCenterApp.SELF_SERVICE_ACTION_IDS`): no chat, embeddings, provider or key management
is mounted, and no write action at all. Its `ServiceConfig` therefore advertises only
`llm.models:read` and `llm.usage:read`. The tools take no principal argument — the identity
is the verified token's `sub` — so one caller cannot ask about another.

`serve.py:create_mcp_asgi()` is the zero-argument factory for this surface (run it with
`uvicorn rhosocial.llm_center.serve:create_mcp_asgi --factory`). A connection pool can only
be opened inside an event loop, and the application needs the pool, so the factory returns a
lifespan wrapper: on startup it opens the storage module, builds the application from it and
starts the application's own lifespan; on shutdown it stops that lifespan and closes the
pool. `create_app()` (REST/SSE/Web) uses the same wrapper, so both surfaces are
storage-backed instead of answering 503.

### Catalog modes

`RHOSOCIAL_LLM_CENTER_CATALOG_MODE` decides where the runtime provider and model catalog come from:

- `env` (default, development): one provider account and one model from the
  `RHOSOCIAL_LLM_CENTER_PROVIDER_*` / `RHOSOCIAL_LLM_CENTER_MODEL_*` variables, exactly as before.
- `db` (deployments): the active provider account, its active key version and the enabled
  model versions are read from operational storage through `CatalogResolver`. The account
  row supplies the protocol, base URL and key *reference*; the secret material is resolved
  by a `ProviderSecretResolver` (`env:NAME` references by default, a KMS in production), and
  the model catalog is built from `llm_model_versions` plus their price versions. A short
  TTL caches the resolved snapshot (5 s by default) and `invalidate()` drops it immediately
  after a management operation -- no polling loop. Missing account, key or model is an
  explicit `service_unavailable` (503); `db` mode never falls back to the environment.

Bootstrap a database-managed deployment by creating the schema with the backend's own
CLI, then importing the environment once:

```powershell
python -m rhosocial.activerecord.backend.impl.postgres named-procedure `
    rhosocial.llm_center.storage.ddl.ProvisionLlmSchema --database llm
llm-center-db config import-env
```

`ProvisionLlmSchema` (and `AsyncProvisionLlmSchema`) applies the application's whole schema
-- code in schema `llm`, tables, column upgrades and indexes -- from the named-query
definitions in `storage/ddl.py`, in declaration order. It is idempotent where the backend
supports `IF NOT EXISTS` (`CREATE SCHEMA`/`CREATE TABLE`/`CREATE INDEX`) and emits
`ALTER TABLE ... ADD COLUMN IF NOT EXISTS` on PostgreSQL, so an existing deployment
upgrades by rerunning it. `named-expression <definition> --dry-run [--force]` inspects a
single definition. The same definitions are the only source of the schema: nothing in the
application builds DDL. `config import-env` idempotently upserts the provider account, its
key version and the
catalog model with its price. It stores only the key reference, fingerprint and version --
never the key. Then set `RHOSOCIAL_LLM_CENTER_CATALOG_MODE=db` and keep the secret itself available
to the configured `ProviderSecretResolver`.

### Surfaces

| Surface | Endpoint / tool | Notes |
|---|---|---|
| REST | `GET /v1/models` | scope `llm.models:read` |
| REST | `POST /v1/chat` | scope `llm.chat:invoke`; non-streaming (`stream` must be false) |
| REST SSE | `POST /v1/chat/stream` | scope `llm.chat:invoke`; `stream: true`; normalized SSE events |
| REST | `GET /metrics` | optional (off by default); `llm.metrics:read` unless made public |
| REST | `POST /v1/embeddings` | scope `llm.embeddings:invoke`; batch of texts, no streaming |
| MCP | `llm_models_list` | non-streaming catalog |
| MCP | `llm_chat` | non-streaming completion; the center never executes tools |
| MCP | `llm_embeddings` | non-streaming embeddings batch |
| REST admin | `POST /v1/admin/provider-accounts` | scope `llm.providers:admin`; key reference only |
| REST admin | `GET /v1/admin/provider-accounts` | scope `llm.providers:read`; registered accounts |
| REST admin | `GET /v1/admin/provider-accounts/{account_id}` | scope `llm.providers:read`; one account |
| REST admin | `GET /v1/admin/providers` | scope `llm.providers:read`; known catalog incl. `custom` |
| REST admin | `POST /v1/admin/provider-accounts/{account_id}/disable` | scope `llm.providers:admin`; state change only |
| REST admin | `DELETE /v1/admin/provider-accounts/{account_id}` | scope `llm.providers:admin`; state change only |
| REST admin | `GET /v1/admin/provider-accounts/{account_id}/keys` | scope `llm.providers:admin`; versions without references |
| REST admin | `POST /v1/admin/provider-accounts/{account_id}/keys` | scope `llm.providers:admin`; add a version, rotate when active |
| REST admin | `POST /v1/admin/provider-accounts/{account_id}/keys/{key_version}/activate` | scope `llm.providers:admin` |
| REST admin | `POST /v1/admin/provider-accounts/{account_id}/keys/{key_version}/retire` | scope `llm.providers:admin` |
| REST admin | `POST /v1/admin/models` | scope `llm.models:admin`; model version + price |
| REST admin | `POST /v1/admin/prices` | scope `llm.models:admin`; immutable price version |
| REST admin | `GET /v1/admin/usage` | scope `llm.usage:read`; filtered usage/cost summary |
| REST admin | `GET /v1/admin/quota-policies` | scope `llm.usage:read`; stored policies |
| REST admin | `POST /v1/admin/quota-policies` | scope `llm.quota:admin`; upsert one scope |
| REST admin | `POST /v1/admin/quota-policies/disable` | scope `llm.quota:admin`; deactivate one scope |
| REST admin | `POST /v1/admin/eval-scores` | scope `llm.evals:admin`; record one Decimal score |
| REST admin | `GET /v1/admin/eval-scores` | scope `llm.evals:read`; per-metric/source summary |
| REST admin | `GET /v1/admin/content/{request_id}` | scope `llm.content:read`; own content, `llm.content:admin` crosses principals |
| REST admin | `POST /v1/admin/delegated-links` | scope `llm.delegated:create`; returns the one-time token and Web URL |
| REST admin | `GET /v1/admin/delegated-links` | scope `llm.delegated:create`; metadata only, never a token |
| REST admin | `POST /v1/admin/delegated-links/{link_id}/revoke` | scope `llm.delegated:create`; idempotent |
| REST | `POST /v1/delegated/usage` | no bearer: the delegated token in the body is the credential |
| MCP | `llm_delegated_usage` | same token-in-arguments semantics; one-time delegated credential |
| MCP admin | `llm_providers_upsert`, `llm_providers_list`, `llm_providers_get`, `llm_providers_known`, `llm_models_upsert`, `llm_prices_upsert`, `llm_usage_summary`, `llm_evals_record`, `llm_evals_summary` | same actions over MCP |
| Manifest | `GET /.well-known/agent-app.json` | `app_id="llm"`, permissions, capabilities |
| Probes | `/livez`, `/readyz` | mounted by the agentplane REST surface |
| Web | `/`, `/models`, `/docs`, `/playground`, `/requests`, `/requests/{request_id}` | optional (`RHOSOCIAL_LLM_CENTER_WEB_ENABLED`); signed session cookie from OIDC login; the request log is metadata only |
| Web | `/config` | CLI-started configuration session: rotating code -> grouped settings form; no OIDC login required |
| Web | `/delegated/{token}` | one-time, login-free read-only usage page; consumes one use, `Referrer-Policy: no-referrer` |
| Web admin | `/admin`, `/admin/usage`, `/admin/providers`, `/admin/content/{request_id}` | admin scopes; usage aggregation needs `llm.usage:read`; content read needs step-up and is audited |

App identity: `app_id="llm"`, scopes `llm.chat:invoke`, `llm.embeddings:invoke`,
`llm.models:read`, `llm.providers:read`, `llm.providers:admin`, `llm.models:admin`,
`llm.usage:read`, `llm.quota:admin`, `llm.content:read`, `llm.content:admin`,
`llm.evals:admin`, `llm.evals:read`, `llm.metrics:read`, `llm.delegated:create`.

REST conventions: list endpoints paginate with bounded `limit`/`offset` and return `total`;
`Idempotency-Key` may replace the body `idempotency_key` (a mismatch is 422); SSE emits
keep-alive comments while the provider is idle; fixed-window rate limiting applies per
principal when `RHOSOCIAL_LLM_CENTER_RATE_LIMIT` is set (in-memory, per process); FastAPI docs can be
disabled with `RHOSOCIAL_LLM_CENTER_DOCS_ENABLED=false`. The key-version, quota-policy
and eval admin actions are REST-only; the older admin actions are also mounted on MCP
and the agentplane CLI.

### Web surface (optional)

`RHOSOCIAL_LLM_CENTER_WEB_ENABLED=true` mounts a server-rendered developer portal and administration
console on the same FastAPI application (`rhosocial.llm_center.web`, Jinja templates, no SPA).
It reads the application's own services and repositories in-process; a page never calls the
REST surface over HTTP. It needs the `web` extra (Jinja2, Babel) and a session key
(`RHOSOCIAL_LLM_CENTER_WEB_SESSION_KEY`, a `SecretStr`; an empty key refuses to start the surface).

- **Styles**: the pages load the shared `rhosocial-webui` design system (`tokens.css`
  then `base.css`) from the `/static/webui` mount before the application stylesheet;
  `app.css` keeps only llm-center layout and components. `RHOSOCIAL_LLM_CENTER_WEB_ASSET_BASE_URL`
  points the shared styles at a CDN instead (the CSP `style-src` follows the configured
  origin); empty keeps the local mount, so the default stays offline-first.

- **Login**: `agentplane` mode starts the OIDC authorization-code flow with PKCE against
  Keycloak at `/login`; `/callback` exchanges the code and verifies the ID token locally
  against the issuer's JWKS (PyJWT); `/logout` clears the session. `local` mode mounts the
  `rhosocial.user` sign-in form at `/auth/login` (the library's own page, extending this
  application's base shell), which asks for the account's profile `username` and checks it
  against `password_auths`; `/login` redirects there, and `max_age=0` (the step-up path)
  also drops the current cookie so the form appears. No access token is kept or forwarded
  in either mode.
- **Standalone session**: a local browser session is the same host-only
  `RHOSOCIAL_LLM_CENTER_WEB_SESSION` cookie, signed by `LocalSessionCodec` and verified
  against the account row on every request (signature, expiry, `session_epoch`, the profile's
  `status`). A password change bumps the epoch, and either an epoch bump or a
  `user_infos.status` of `disabled` revokes every outstanding cookie and the account's API
  tokens. The signed-in account owns the deployment, so its Web session carries the whole
  `llm.*` scope vocabulary; API tokens are narrow (issued per scope with `rar-user token
  issue --user <id> --scope llm.models:read,...`, stored only as SHA-256, revocable).
  The sign-in name is `user_infos.username` -- never the numeric account id, which is an
  internal key; a `disabled` profile may not sign in at all. Accounts are created out of
  band, with the identity library's own CLI against this deployment's database
  (`rar-user user create --username <name> --password <secret>`), and
  `rar-user user deactivate --id <id>` is the switch that revokes its cookies and tokens;
  the center ships no account administration of its own. An account created before the
  profile was adopted needs its `user_infos` row (a `username`, an `email`) before it can
  sign in again; its existing tokens keep verifying, because a missing profile row reads as
  `active`.
- **Session**: one compact HMAC-SHA256-signed cookie carrying the principal key, scopes,
  issue/authentication times, a CSRF token and the language. `HttpOnly`, `SameSite=Lax`,
  `Secure` when the public base URL is https, bounded `Max-Age`. Its name, and the names of
  the two short-lived envelopes (pending login and CLI configuration session), are
  deployment values: `RHOSOCIAL_LLM_CENTER_WEB_SESSION_COOKIE`, `RHOSOCIAL_LLM_CENTER_WEB_LOGIN_COOKIE` and
  `RHOSOCIAL_LLM_CENTER_WEB_CONFIG_SESSION_COOKIE` default to the shipped
  `RHOSOCIAL_LLM_CENTER_WEB_SESSION`, `RHOSOCIAL_LLM_CENTER_WEB_LOGIN` and `RHOSOCIAL_LLM_CENTER_CONFIG_SESSION`.
- **CSRF**: every POST must echo the session-bound token in the form field (or
  `X-CSRF-Token`); a mismatch is a 403 page.
- **Authorization**: page-level scope checks on the server. The developer portal shows only
  the caller's own usage; `/admin/*` needs the administration scopes. Retained content
  (`/admin/content/{request_id}`) additionally needs an `auth_time` younger than
  `RHOSOCIAL_LLM_CENTER_WEB_STEP_UP_SECONDS` (default 300) and is read through the same audited
  `content.read` action as REST.
- **Request log**: `/requests` lists the caller's own request metadata, newest first, with
  filters (time window, model, status) and offset pagination; `/requests/{request_id}`
  shows one request's full metadata (principal, binding, token counts, cost, latency,
  time to first token, fallback count). A caller with `llm.usage:read` may filter across
  principals; a caller without it that passes a principal filter gets a 403 page instead
  of a silently rewritten query. The log pages never show content: only a session that
  also has `llm.content:read` gets the link to the step-up content page.
- **Usage**: `/admin/usage` (scope `llm.usage:read`) aggregates the request rows into UTC
  hour or day buckets over a bounded window (last 7 days by default, at most 90), with
  totals, per-model and per-status tables, a provider-health table (attempts, failures,
  failure rate, average and p95 latency per `(provider, protocol)` derived from the
  attempt rows) and server-rendered SVG charts for requests, tokens, cost and average
  latency. No JavaScript chart library is involved; bucketing and aggregation are done
  in Python so PostgreSQL and SQLite behave alike.
- **Playground**: `/playground/chat` posts one message through the async chat service with
  the session principal (`llm.chat:invoke`); errors keep their normalized code. Stored
  sessions (`/playground/sessions`) add per-turn parameters: the composer can switch the
  model for one turn (the answer row records the model that actually served it) and pick a
  reasoning effort, which is recorded on the answer row together with the serving
  provider, the upstream model behind the catalog route, the cached input tokens and the
  computed cost. The model dropdown is a provider → model tree (native `<optgroup>`, no
  JavaScript) with a parameter card per model: capabilities, context window, output limit,
  per-million prices with currency and price version, and revision. An assistant message
  shows requested → served only when the upstream model is known, and just the requested
  model otherwise. The effort is not forwarded to
  the provider: this build's `ChatRequest` has no reasoning-effort field (reasoning is an
  output channel), so the center records the choice instead of inventing a vendor
  parameter. Reasoning parts of an answer are shown collapsed under the message.
- **i18n**: the six UN working languages, `en` as source. Chinese is only simplified
  (`zh_CN`, every `zh` variant normalizes there), close languages map explicitly
  (`pt`/`gl`/`ca` → `es`, `uk`/`be` → `ru`, `fa`/`ur` → `ar`) and everything else falls
  back to `en`. Babel catalogs live under `web/locales/<code>/LC_MESSAGES/messages.po`;
  Arabic pages render `dir="rtl"`.
- **Docs**: when the Web surface is enabled, FastAPI's interactive docs move to
  `/api/docs` (`/api/redoc`, `/api/openapi.json`) so the portal owns `/docs`.
- **Security**: Jinja autoescaping for every page, a Content-Security-Policy header,
  `Cache-Control: no-store`, no secrets or content in logs.
- **Delegated page**: `/delegated/{token}` is the login-free, read-only page of a
  delegated link. It consumes one use, renders that principal's usage summary and recent
  request metadata, sends `Referrer-Policy: no-referrer` (the token is in the path, so the
  page neither offers the language switcher nor a login link carrying it), and answers the
  same 410 terminal page for unknown, expired, revoked and exhausted links so it is not an
  existence oracle. It is our own route, not agentplane's delegated confirmation pages:
  those model an approve/deny/execute lifecycle with subject binding and CSRF, while this
  page is a one-shot read whose only transition is "consume a use".
- **Configuration page**: `/config?session=<id>` is the Web end of the CLI bootstrap. It
  renders the code form until the rotating code is verified, then the grouped settings
  form (`provider_base_url`, `provider_api_key` as a write-only secret, `provider_protocol`,
  `model_id`, `upstream_model`, `quota_window_kind`, `quota_window_tokens`,
  `content_retention`, `metrics_enabled`) with the remaining session time. It needs no
  OIDC login -- the CLI-started session is the authority -- but checks the request source
  against the session's IP allowlist before anything else. The settings and finish forms
  are CSRF-protected by a token inside the signed configuration cookie; saving writes
  `llm_system_settings` and `llm_config_audit`, and finishing marks the session completed so
  the CLI loop exits.

### Stored configuration

Settings may live in the database and win over the environment for the keys they carry
(`LlmCenterConfig.with_overrides`); the environment stays the fallback. `llm_system_settings`
holds one row per registry key: ordinary values as text, secrets as AES-256-GCM envelopes
produced from `RHOSOCIAL_LLM_CENTER_MASTER_KEY` (a `SecretStr` that never enters the database, in a
key namespace separate from content retention). Without a valid master key a secret is
neither stored nor read -- the operation fails closed. The typed registry refuses unknown
keys and validates every value; `llm_config_audit` records each `set`/`unset` plus the
session start/completion events, and never a secret value. `llm_config_sessions` stores the
session's encrypted HOTP secret, IP allowlist and expiry; the plaintext code secret exists
only in the CLI process that created the session.

### Chat contract (P0)

- `messages` (roles `system | user | assistant | tool`; user content may mix `text` parts
  with `image` parts when the selected model declares image input; only assistant
  messages may carry `reasoning` parts for history replay),
  `tools` (caller-supplied JSON Schema definitions), `tool_choice`
  (`auto | none | required | {name}`), `max_output_tokens`, `stream`, `deadline_ms`
  (end-to-end budget), optional `model` pin, `affinity`, `needs` (`tool_calling`), and
  `idempotency_key`.
- Image input: an `image` part carries `source: {type: "url", url}` (absolute `https` only,
  host required, no userinfo) or `source: {type: "base64", media_type, data}` (strict
  standard base64; `image/jpeg`, `image/png`, `image/gif` or `image/webp`; 20 MiB per image,
  50 MiB per request, 20 media parts per message and 100 per request; the header signature
  must match the declared MIME type). `file` sources are modeled but refused in this
  slice. The selected model descriptor must declare `image` in `modalities`, the source
  kind in `image_sources`, and `image_detail` for a non-default `detail` hint; otherwise
  the request is `invalid_request` with the part path in `details.field`. Audio, video and
  document parts are modeled but refused, and only user messages may carry media.
- `model` is a hard pin. `affinity` is a soft preference for a catalog model id: it is
  tried first when it satisfies the request, otherwise normal capability selection runs.
  An unknown or unsuitable affinity is not an error; the response `binding` echoes it, so
  `binding.affinity != binding.model` shows the preference was not honored.
- Capability-gated P1 parameters: `temperature`, `top_p`, `seed`, `stop` and
  `response_format` (`text | json_object | json_schema`). A model descriptor declares what it
  accepts; anything it does not accept is refused with `invalid_request`, never dropped.
  The selected wire protocol then maps or explicitly refuses each parameter it receives
  (see "Request parameter fidelity" above), also with `invalid_request`.
- Unknown fields are rejected. Non-empty `extensions` are explicitly rejected in this
  slice instead of being ignored, as are audio/video/document content parts and `file`
  sources.
- Responses include the normalized assistant message (`content`, `tool_calls` and
  `reasoning`), `finish_reason`, `usage`
  (`source: provider | estimated`; cached, reasoning and cache-write counts when the
  provider reports them), `cost` (Decimal string, captured price version), `binding`,
  `fallback`, `trace_id`, and the measured `latency_ms` / `ttft_ms`.
- Reasoning parts carry `text` (possibly empty for an opaque-only segment), an optional
  opaque `signature` that is echoed back verbatim, and an opaque `provider_data` slot
  the center never interprets. Reasoning text is content for retention/redaction;
  signatures and provider data are kept verbatim.
- `fallback` lists the attempted bindings that did not serve, in attempt order (at most two).
  It is empty when the first attempt succeeded.
- Stream events: `response_started`, `reasoning_delta`, `text_delta`, `tool_call_started`,
  `tool_call_arguments_delta`, `tool_call_finished`, `usage`, `response_completed`, `error`.
  The vocabulary is extended additively; `reasoning_delta` precedes the answer text of the
  same turn. The `response_completed` payload is the same `ChatResponse`, so it carries
  `fallback` too.
- Normalized error codes: `invalid_request`, `context_length_exceeded`, `rate_limited`,
  `upstream_timeout`, `upstream_unavailable`, `content_filtered`, `deadline_exceeded`,
  `cancelled`, `quota_exceeded`, `not_entitled`.
- Before the first output event, a failed attempt may fall back to the next eligible catalog
  candidate: one initial attempt plus at most two fallbacks. `rate_limited`,
  `upstream_timeout` and `upstream_unavailable` may reroute while the deadline budget
  remains; `context_length_exceeded` only to a candidate whose context window fits the
  request estimate (input estimate plus `max_output_tokens`). `content_filtered`,
  `quota_exceeded`, `deadline_exceeded`, `not_entitled`, `invalid_request` and `cancelled`
  never reroute. A pinned `model` stays exclusive, so a pin never switches models.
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
- The model version must declare the `embeddings` capability (`RHOSOCIAL_LLM_CENTER_EMBEDDINGS=true`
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
connection, so unqualified DDL lands in the application schema. The `local` identity tables
are the exception: the `rhosocial.user` named queries are called with the deployment schema,
so their statements name `llm` explicitly, foreign-key references included. Local tests run
the same models on SQLite, where a qualified name is impossible and the database is the
namespace.

| Table | Holds |
|---|---|
| `llm_provider_accounts` | provider, protocol, display name, base URL, key *reference*, fingerprint, version, region |
| `llm_provider_key_versions` | per-account key versions: reference, fingerprint, status, weight |
| `llm_model_versions` | catalog model versions, capability snapshot, price version |
| `llm_price_versions` | immutable captured prices (`numeric`, never float) |
| `llm_requests` | request metadata: trace id, principal key/client, local user, caller app and parent request ids, binding, usage, cost, latency, TTFT, fallback count |
| `llm_request_attempts` | one row per provider attempt: request id, attempt index, provider, protocol, upstream model, revision, latency, TTFT, outcome, error code, retryable, produced output |
| `llm_usage_ledger` | append-only accounting entries tied to request and idempotency key |
| `llm_quota_windows` | fixed-window counters: limit, reserved and used tokens |
| `llm_quota_policies` | per-scope limits: issuer, subject/client wildcards, window, priority |
| `llm_idempotency_keys` | one key per principal, `in_progress` / `completed`, TTL |
| `llm_content_records` | optional encrypted request/response content with TTL |
| `llm_content_audit` | content reads and purges (never content) |
| `llm_eval_scores` | evaluation metric name, Decimal score, source and request id |
| `llm_delegated_links` | delegated links: SHA-256 token hash, principal key, scopes, purpose, state, uses, expiry |
| `llm_delegated_uses` | append-only redemption audit: link, channel, outcome, actor key and time (never a token) |
| `llm_users` | local user identity: opaque `(issuer, subject, principal_type)` key, client id, status, first/last seen |
| `llm_user_audit` | local-user lifecycle audit: provisioned, seen or disabled, with the actor key |
| `users` | `local` mode: the standalone account row (id, `session_epoch`), from `rhosocial.user` |
| `user_infos` | `local` mode: the account profile -- unique `username`, unique `email`, display name, `active`/`disabled` status |
| `password_auths` | `local` mode: versioned scrypt password credentials, one active row per account |
| `local_tokens` | `local` mode: SHA-256 token digest, scopes, expiry and revocation (never the raw token) |
| `llm_system_settings` | stored deployment settings, one row per registry key; secret values are AES-GCM envelopes |
| `llm_config_audit` | configuration events (`set`/`unset`/`session_started`/`session_completed`), never a secret value |
| `llm_config_sessions` | CLI-started Web configuration sessions: encrypted code secret, IP allowlist, expiry, completion |
| `llm_playground_sessions` | Web playground conversations: owner principal, title, model, context summary, revision, archive time (migration 11) |
| `llm_playground_messages` | one row per playground turn: session, sequence, role, assist parts, model, trace id, token count |
| `llm_schema_migrations` | applied migration versions (the migrator's history) |

Guarantees and boundaries:

- Provider API keys never enter the database, logs or the catalog: only the KMS/secret-store
  reference, a fingerprint and a version.
- Key versions are the BYOK rotation unit. At most one version per account is `active`
  (`active` / `retired` / `revoked`); the repository enforces it by retiring the previous
  version in the same transaction, and the account row mirrors the active version. Adding an
  active version is rotation; key listings never return the reference at all.
- Request/response content is not persisted by default. It is stored only when a deployment
  enables governed retention (below); the idempotency fingerprint is always a SHA-256 of the
  canonical request, never the request itself.
- Stored configuration is layered over the environment, not instead of it: a stored key wins,
  every other value keeps the environment's. Secret settings are AES-256-GCM encrypted with
  the deployment master key (its own namespace, separate from content retention) and the key
  never enters the database; without a valid key a secret is refused, never stored in clear.
  The Web configuration page is gated by a CLI-started session (rotating HOTP code, IP
  allowlist, short-lived signed cookie, CSRF on every write) and every change is audited
  without its value.
- Idempotency: one key per principal. A duplicate in-flight key is `conflict` (409); reusing
  a key with a different request is `invalid_request` (422); an expired claim is recycled.
  A completed key replays the stored response when retention is enabled, otherwise it is
  `conflict` with the stored request id. A replay writes no request row, no ledger entry
  and no attempt row.
- Attempt facts: each provider attempt of a chat request is one `llm_request_attempts` row,
  written in the same transaction as its request row. A terminal failure before any output
  keeps a failed request row (normalized reason, zero usage marked `estimated`, zero cost
  against the captured price) so failure rates have a denominator; the quota reservation
  is released and the idempotency claim abandoned, so the caller may retry. Attempts from
  a fallback chain are all kept, in attempt order.
- Storage failures are fail-closed: repositories raise `service_unavailable` (503) instead of
  silently skipping accounting. A retention write is the one auxiliary exception: it is
  logged and the served response is not lost.
- Quota: a fixed UTC window per principal (`minute` / `hour` / `day`). The effective policy
  is resolved per request: exact `(issuer, subject, client_id)` > subject
  `(issuer, subject, *)` > client `(issuer, *, client_id)` > issuer-wide `(issuer, *, *)` >
  the configured global default (documented precedence, tested level by level). A request
  reserves its estimated input plus `max_output_tokens`; over-limit is `quota_exceeded`
  (429 with `Retry-After`), and an impossible reservation (storage failure) is
  `service_unavailable` (503). Settling charges the real usage; releasing returns the
  reservation untouched.
- Schema changes are named queries in `storage/ddl.py` (dialect-bound typed DDL), applied
  with the backend's own CLI (`named-procedure ... ProvisionLlmSchema`); the application
  never builds DDL in a request path. Tests apply the same definitions programmatically
  (`tests/ddl_support.py`), so the schema has exactly one definition.
- The storage seam is async-only (the app dispatch and PostgreSQL pool are async; the
  lightweight CLI has no database), so it declares no sync twin.

## Governed content retention

Off by default. When enabled, kept payloads are redacted (optional), encrypted with
AES-256-GCM under a versioned keyring and stored with a TTL in their own table. Content
never enters the metadata tables, logs or error details, and key material never enters the
database.

| Variable | Default | Meaning |
|---|---|---|
| `RHOSOCIAL_LLM_CENTER_CONTENT_RETENTION` | `off` | `off` / `response` (replay only) / `both` (request + response) |
| `RHOSOCIAL_LLM_CENTER_CONTENT_TTL_SECONDS` | `604800` | Per-record expiry |
| `RHOSOCIAL_LLM_CENTER_CONTENT_MAX_BYTES` | `1048576` | Larger payloads are refused and logged |
| `RHOSOCIAL_LLM_CENTER_CONTENT_KEYS` | empty | `version:base64key[,version:base64key]` (`SecretStr`) |
| `RHOSOCIAL_LLM_CENTER_CONTENT_ACTIVE_KEY` | empty | Version used for new writes |
| `RHOSOCIAL_LLM_CENTER_CONTENT_REDACT_PATTERNS` | empty | Comma-separated regexes applied before encryption |

Semantics:

- Every content row carries the requester key `(issuer, subject, type)` plus the presenting
  `client_id` and trace id as audit metadata. Reads are principal-scoped; cross-principal
  reads need `llm.content:admin` and are audited. No usernames, emails or roles are stored.
  A read may carry an exact principal filter (`principal_issuer` / `principal_subject`,
  equality only, no wildcard); naming another principal requires `llm.content:admin`, and
  a caller without it is refused instead of having the filter ignored.
- Playground sessions are not content records: `llm_playground_sessions` and
  `llm_playground_messages` hold the owner's editable conversation (revision-checked
  appends, archive/delete by the owner) while this retention policy governs immutable
  per-call copies. The two lifecycles are independent and neither table is read by the
  other's code.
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
  table. The monthly children come from the PostgreSQL backend's own named expression
  (`...impl.postgres.named_expressions.partition.create_range_partition_for_month`); the
  catch-all `DEFAULT` partition has **no** typed or named counterpart on the current
  backend surface (a reported gap -- see `storage/schema.py`
  `content_default_partition_statement`).
- Purge: `llm-center-db purge-content` drops month partitions older than the TTL and
  deletes remaining expired rows, writing a count-only audit entry.
  `llm-center-db partitions --months-ahead N` pre-creates future months.

## Delegated access

A delegated link is a one-time (or bounded-use), short-lived, scope-limited credential
issued for one principal: the user opens it on Web, REST or MCP and sees their own usage
information without an account in the center. It is the console-to-application handoff of
the surfaces design, not a second login system.

- **Issue**: `POST /v1/admin/delegated-links` (scope `llm.delegated:create`) takes the
  principal key, a scope subset, a purpose, `ttl_seconds` (60..3600, default 600) and
  `max_uses` (1..10, default 1). The answer carries the plaintext token and the ready Web
  URL exactly once. `GET /v1/admin/delegated-links` lists links (metadata only) and
  `POST /v1/admin/delegated-links/{link_id}/revoke` revokes one.
- **Token**: `secrets.token_urlsafe(32)` (256 bits), stored only as its SHA-256 hex digest
  (unique). No listing, error or log ever carries it; acceptance compares the digest in
  constant time as well as by index lookup.
- **Scopes**: delegated links may carry only `llm.usage:read` and `llm.models:read`.
  Every `llm.content:*` scope is refused at creation, and so is `llm.delegated:create`:
  a delegated credential can neither read retained content nor mint another link.
- **Redeem**: one transaction checks state, expiry and `used_count < max_uses`, increments
  the count, marks the link `exhausted` at its last use and appends an audit row. A spent
  token never works twice.
- **Surfaces**: `POST /v1/delegated/usage` and MCP `llm_delegated_usage` take the token in
  the body/arguments -- it is the credential, so the action declares `credential="none"`
  and no scopes (like a password-reset link), and no end-user token is required or
  forwarded. The Web page `/delegated/{token}` consumes one use per open.
- **Errors**: an unknown token is `invalid_request` (422); a known link that is expired,
  revoked or exhausted is `not_entitled` (403) with `details.reason`. The Web page
  collapses all four into one 410 page so it is not an existence oracle.
- **Audit**: every attempt is a row in `llm_delegated_uses` (link or none, channel
  `web`/`rest`/`mcp`, outcome, actor key when the channel had an identity, time) -- never
  the token.

## Local users and trace propagation

Every authenticated caller of the chat action or the SSE route is provisioned just in
time into `llm_users`: one row per opaque key `(issuer, subject, principal_type)` under a
unique index (service principals included, subject = client id). The row is an identifier
only -- the presenting client id, an `active`/`disabled` status and first/last-seen
timestamps; no name, email, role or group is stored. Provisioning is idempotent and
race-safe (unique constraint plus `find_one_or_create`), touches `last_seen_at` and
appends one `llm_user_audit` row (`provisioned` / `seen`). A disabled user is refused with
`not_entitled` (details `reason=user_disabled`) and is never re-enabled by a request;
`AsyncUserRepository.disable()` is the operator transition. The request row keeps the
resolved `local_user_id`.

Tracing follows W3C Trace Context: a valid inbound `traceparent` is continued (its trace
id is kept, our hop is a new span whose parent is the inbound span), an invalid one is
ignored rather than rejected, and `X-Request-Id` (or a generated id) fills the request id.
The response echoes `X-Request-Id` and our own `traceparent` on REST and SSE. Each
request row records `caller_app_id` (the presenting OAuth client) and
`parent_request_id` (the inbound `X-Request-Id`), so `trace_id` -> request -> parent
request forms the call chain. The response `trace_id` keeps its earlier meaning: the W3C
trace id when a traceparent arrived, otherwise the inbound request id.

## Operational metrics

`RHOSOCIAL_LLM_CENTER_METRICS_ENABLED=true` mounts `GET /metrics`, a Prometheus text snapshot
(`text/plain; version=0.0.4`) served by a custom FastAPI route. It is **off by default**:
nothing is collected and the route does not exist unless a deployment asks for it.

Recorded series: `llm_requests_total`, `llm_successes_total`, `llm_errors_total{code}`
(normalized error code), `llm_fallbacks_total{from,to}` (catalog model ids),
`llm_attempts_total{provider,protocol,outcome,code}` (one per provider attempt, the same
facts the attempt rows persist) and the summary observations
`llm_time_to_first_output_seconds`, `llm_request_latency_seconds` and
`llm_attempt_latency_seconds` (`_sum` / `_count`).

Access: when enabled, the route requires the `llm.metrics:read` scope unless
`RHOSOCIAL_LLM_CENTER_METRICS_PUBLIC=true` makes it unauthenticated. Only make it public behind
network-level protection (private ingress, firewall); the snapshot contains counters only,
never prompts, responses or credentials.

### Configuration variables

`RHOSOCIAL_LLM_CENTER_NAME`, `RHOSOCIAL_LLM_CENTER_APP_NAME`, `RHOSOCIAL_LLM_CENTER_APP_URL`,
`RHOSOCIAL_LLM_CENTER_PROVIDER_NAME`, `RHOSOCIAL_LLM_CENTER_PROVIDER_PROTOCOL`
(`openai_chat` | `openai_responses` | `anthropic_messages`), `RHOSOCIAL_LLM_CENTER_PROVIDER_BASE_URL`,
`RHOSOCIAL_LLM_CENTER_PROVIDER_API_KEY` (kept as `SecretStr`),
`RHOSOCIAL_LLM_CENTER_PROVIDER_AUTH_STYLE` (`bearer` | `api_key_header`),
`RHOSOCIAL_LLM_CENTER_PROVIDER_API_VERSION` (appended as the `api-version` query parameter),
`RHOSOCIAL_LLM_CENTER_CATALOG_MODE` (`env` | `db`; development default `env`, deployments set `db`),
`RHOSOCIAL_LLM_CENTER_PROVIDER_ID` (known-provider id for `config import-env`; empty derives it from
the provider name, falling back to `custom`), `RHOSOCIAL_LLM_CENTER_PROVIDER_KEY_REFERENCE` (where the
secret lives; default `env:LLM_CENTER_PROVIDER_API_KEY`) and
`RHOSOCIAL_LLM_CENTER_PROVIDER_KEY_VERSION` (key version label, default `1`),
`RHOSOCIAL_LLM_CENTER_MAX_TOKENS_FIELD` (`max_completion_tokens` | `max_tokens`),
`RHOSOCIAL_LLM_CENTER_ANTHROPIC_VERSION`, `RHOSOCIAL_LLM_CENTER_MODEL_ID`,
`RHOSOCIAL_LLM_CENTER_UPSTREAM_MODEL`, `RHOSOCIAL_LLM_CENTER_MODEL_REVISION`,
`RHOSOCIAL_LLM_CENTER_MODEL_DISPLAY_NAME`, `RHOSOCIAL_LLM_CENTER_CONTEXT_WINDOW`,
`RHOSOCIAL_LLM_CENTER_MODEL_MAX_OUTPUT_TOKENS`, `RHOSOCIAL_LLM_CENTER_TOOL_CALLING`,
`RHOSOCIAL_LLM_CENTER_EMBEDDINGS`, `RHOSOCIAL_LLM_CENTER_RERANK`,
`RHOSOCIAL_LLM_CENTER_PRICE_VERSION`, `RHOSOCIAL_LLM_CENTER_CURRENCY`, `RHOSOCIAL_LLM_CENTER_INPUT_PRICE_PER_MILLION`,
`RHOSOCIAL_LLM_CENTER_OUTPUT_PRICE_PER_MILLION`, `RHOSOCIAL_LLM_CENTER_CACHED_INPUT_PRICE_PER_MILLION`,
`RHOSOCIAL_LLM_CENTER_IDENTITY_SYSTEM` (`agentplane` | `local`), `RHOSOCIAL_LLM_CENTER_IDENTITY_OAUTH_ISSUER`,
`RHOSOCIAL_LLM_CENTER_IDENTITY_OAUTH_AUDIENCE`, `RHOSOCIAL_LLM_CENTER_IDENTITY_OAUTH_JWKS_URI`,
`RHOSOCIAL_LLM_CENTER_IDENTITY_RESOURCE`, `RHOSOCIAL_LLM_CENTER_PUBLIC_URL` (the canonical identity block;
`LLM_CENTER_KEYCLOAK_ISSUER` / `_AUDIENCE` / `_JWKS_URI` and `LLM_CENTER_PUBLIC_BASE_URL`
are aliases read only when the canonical name is absent),
`RHOSOCIAL_LLM_CENTER_QUOTA_WINDOW_KIND` (`minute` | `hour` | `day`),
`RHOSOCIAL_LLM_CENTER_QUOTA_WINDOW_TOKENS` (the global default policy; 0 disables enforcement
unless a stored policy matches the principal),
`RHOSOCIAL_LLM_CENTER_SAMPLING` and `RHOSOCIAL_LLM_CENTER_STRUCTURED_OUTPUT` (comma-separated capability
declarations for the configured model), `RHOSOCIAL_LLM_CENTER_MODALITIES` (input modalities,
default `text`; add `image` for image input), `RHOSOCIAL_LLM_CENTER_IMAGE_SOURCES` (`url`, `base64`)
and `RHOSOCIAL_LLM_CENTER_IMAGE_DETAIL` (whether a non-default image detail hint is forwarded),
`RHOSOCIAL_LLM_CENTER_METRICS_ENABLED` and
`RHOSOCIAL_LLM_CENTER_METRICS_PUBLIC` (the optional metrics route), `RHOSOCIAL_LLM_CENTER_RATE_LIMIT`
(fixed-window per-principal rate, e.g. `60/minute`; empty disables),
`RHOSOCIAL_LLM_CENTER_SSE_HEARTBEAT_SECONDS` (keep-alive comment interval; 0 disables),
`RHOSOCIAL_LLM_CENTER_DOCS_ENABLED` (FastAPI docs/openapi), the `RHOSOCIAL_LLM_CENTER_WEB_*` variables
(`WEB_ENABLED`, `WEB_SESSION_KEY`, `WEB_SESSION_MAX_AGE_SECONDS`, `WEB_STEP_UP_SECONDS`,
`WEB_CLIENT_ID`, `WEB_CLIENT_SECRET`, `WEB_REDIRECT_URI`, `WEB_ASSET_BASE_URL`) for the
optional Web surface,
`RHOSOCIAL_LLM_CENTER_MASTER_KEY` (the `SecretStr` that encrypts stored settings; 32+ characters,
never persisted) and `RHOSOCIAL_LLM_CENTER_CONFIG_SESSION_TTL_SECONDS` (lifetime of a CLI-started
configuration session, default 600), and the `RHOSOCIAL_LLM_CENTER_CONTENT_*` variables above.

The database CLI reads `RHOSOCIAL_LLM_CENTER_DB_HOST`, `RHOSOCIAL_LLM_CENTER_DB_PORT`,
`RHOSOCIAL_LLM_CENTER_DB_USERNAME`, `RHOSOCIAL_LLM_CENTER_DB_PASSWORD`, `RHOSOCIAL_LLM_CENTER_DB_NAME`,
`RHOSOCIAL_LLM_CENTER_DB_SSLMODE`, `RHOSOCIAL_LLM_CENTER_DB_SSLROOTCERT`, `RHOSOCIAL_LLM_CENTER_DB_SCHEMA`,
`RHOSOCIAL_LLM_CENTER_DB_POOL_MIN` and `RHOSOCIAL_LLM_CENTER_DB_POOL_MAX`.

```powershell
python -m rhosocial.activerecord.backend.impl.postgres named-procedure `
    rhosocial.llm_center.storage.ddl.ProvisionLlmSchema --database llm
llm-center-db inspect
llm-center-db partitions --months-ahead 2
llm-center-db purge-content
llm-center-db config import-env
```

Provisioning and teardown are the named procedures
(`storage.ddl.ProvisionLlmSchema` / `storage.ddl.DropLlmSchema`); everything else in
`llm-center-db` inspects or maintains the state a provisioned database holds.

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
  and content partitioning at production volume, Web write actions (provider/model forms)
  and a streaming playground on top of the first Web slice.
- **P1**: affinity routing, bounded pre-first-output fallback, metrics (TTFT, fallback
  count), capability-gated sampling parameters and structured output are implemented;
  embeddings has an adapter and rerank a declared contract (no wire adapter yet).
- **P2**: governed content retention, BYOK/multi-key rotation, evaluation scores and
  principal/client quota policies are implemented; multi-tenant schema isolation
  remains conditional on the platform adopting it.

## License

Apache-2.0
