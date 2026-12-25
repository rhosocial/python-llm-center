# python-llm-center — Agent Guide

Independent private project: provider-neutral LLM access center. It is **not** part of
`python-agentplane` framework core and **not** part of `agentplane-console`.

- Package: `rhosocial.llm_center` (PEP 420 namespace under `rhosocial/`), version
  `1.0.0.dev1`, `requires-python >= 3.10`, developed on Python 3.14.
- App identity: `app_id="llm"`, permissions `llm.chat:invoke`, `llm.embeddings:invoke`,
  `llm.models:read`, `llm.providers:read`, `llm.providers:admin`, `llm.models:admin`,
  `llm.usage:read`, `llm.quota:admin`, `llm.content:read`, `llm.content:admin`,
  `llm.evals:admin`, `llm.evals:read`, `llm.metrics:read`, `llm.delegated:create`;
  Keycloak client/audience default `llm-center`.
- CLI entry points: `python -m rhosocial.llm_center` and console script
  `llm-center-demo` (both map to `cli/__main__.py:main`).
- Knowledge base: `.claude/rules/`, `.claude/commands/`, `.claude/skills/`,
  `.claude/plan/` (plan is local-only, ignored by git).

## Architecture boundaries

- Four layers, one direction: `app` → `services` → `contracts` / `providers`.
  `cli` uses the sync track (`ChatService` plus the registry's sync client, `openai_chat`
  by default). No module in `contracts` / `providers` / `services` may import `app` or `cli`.
- `web/` is the optional Web adapter (developer portal + administration console) over the
  same services and repositories: server-rendered Jinja pages mounted on the FastAPI app
  when `LLM_CENTER_WEB_ENABLED` is set. It never calls the center's own REST surface over
  HTTP, and it changes nothing for REST/MCP when disabled. Its login follows the identity
  switch: an OIDC code flow against Keycloak in `agentplane` mode, the `rhosocial.user`
  standalone sign-in form at `/auth/login` in `local` mode (with `/login` redirecting
  there); in `local` mode the name typed into that form is the account's profile
  `username`, never the numeric account id. Its session is one HMAC-signed HttpOnly cookie
  in both modes -- the local format is a different versioned codec, verified against the
  account row on every request (signature, expiry, `session_epoch`, profile `status`) --
  every POST is CSRF-checked, and retained-content reads need step-up and reuse
  `ReadContentAction`.
  The request log pages show metadata only (the caller's own principal unless
  `llm.usage:read`, and a principal filter without that scope is refused, not ignored).
  `/admin/usage` aggregates the same rows into UTC buckets with server-rendered SVG
  charts and a provider-health table derived from the attempt rows. `/delegated/{token}`
  is the login-free read-only page of a delegated link: it consumes one use and renders
  that principal's usage, using our own route (agentplane's delegated pages model an
  approve/deny/execute flow, not a one-shot read). `/config` is the Web end of the CLI bootstrap: a rotating code gate, the session's
  IP allowlist, a short-lived signed cookie and CSRF-checked settings forms that write
  `llm_system_settings` with an audit row. Styles come from the shared `rhosocial-webui`
  design system, mounted at `/static/webui` (or a CDN base from
  `LLM_CENTER_WEB_ASSET_BASE_URL`); `app.css` keeps only llm-center layout and components.
- Sync/async tracks never import each other: `ChatService` lives in `services/chat.py`,
  `AsyncChatService` in `services/async_.py`; each protocol package keeps its codec shared
  and its clients separate (`providers/openai/{codec,sync,async_}.py`,
  `providers/openai_responses/`, `providers/anthropic/`). Shared wire translation lives in
  `providers/wire.py` and the protocol-neutral `codec.py` modules.
- `providers/registry.py` maps stable protocol names (`openai_chat` default,
  `openai_responses`, `anthropic_messages`) to settings and client factories. A new wire
  protocol plugs in there and is only added from a confirmed public specification.
- Protocol adapters are thin: agentplane `ActionSpec`s (`app/application.py`) parse typed
  inputs through `ContractInput.from_protocol_data` and call the async service. Validation
  stays in Pydantic models, never in shells/controllers.
- `POST /v1/chat/stream` is a custom FastAPI SSE route because agentplane's REST action
  shell always returns `JSONResponse`. It performs the same bearer/scope check, typed
  request parse and service call; it is not a separate business path.
- The chat action and the SSE route admit the caller through its local user row before
  calling the service: JIT provisioning keyed by `(issuer, subject, principal_type)`, and a
  disabled user is refused (`not_entitled`, details `reason=user_disabled`). The same path
  resolves W3C trace context from `traceparent` / `X-Request-Id` (an invalid traceparent is
  ignored, never a 400) and records `caller_app_id` / `parent_request_id` on the request
  row; REST and SSE responses echo `X-Request-Id` and our `traceparent`.
- The center is the only counter owner for usage/quota/rate: never add a second RBAC, never
  store user profile/roles/groups, never query console or another service's identity
  schema. Console consumes typed interfaces, never `llm` tables directly. The one
  exception is the `local` identity system: it hosts the `rhosocial.user` identity tables
  *in this application's own schema* (the account row, its login profile
  `user_infos` -- username, email, display name, status -- the password credentials and the
  opaque tokens; never roles or groups), so it never reads a peer's database.
- Single-tenant premise: no `tenant_id` fields, no tenant claim. Principal keys are opaque:
  users `(issuer, subject)`, services `(issuer, client_id)`; principal types `user | service`.
- Local users are identifiers, not profiles: `llm_users` stores the opaque key, the
  presenting client id, a status and timestamps; `llm_user_audit` records provisioned /
  seen / disabled with the actor key. JIT provisioning is idempotent and race-safe under
  the unique key; a disabled user is never re-enabled by a request.
- The identity switch selects exactly one system per deployment
  (`LLM_CENTER_IDENTITY_SYSTEM`). `agentplane` mode has one JWKS verifier serving REST
  and both MCP surfaces and never constructs a local verifier. `local` mode (the
  default) is the standalone system: `app/local_identity.py` builds one
  `LocalTokenCredentialSource` over `rhosocial.user.identity.token.AsyncLocalTokenVerifier`
  and the pooled connection, and that one object answers REST (`resolve`), the full MCP
  surface and the self-service one (`verify` / `verify_token`). Its tokens are opaque,
  SHA-256-stored, scoped, expireable and revocable; a revoked or expired token is a
  401, and a token's unknown scopes are dropped. There is no authorization server, so
  `metadata()` is `None` and the RFC 9728 document is a 404. The verifier is constructed
  with the deployment's `resource`, stamps it on its own principal and SDK answers (the
  MCP transport compares that, and no wrapper rewrites it), and re-reads the account's
  profile `status`, so a disabled account refuses a sign-in, a browser session and a token
  alike. Browser sessions are `AsyncLocalSessionVerifier` over the same account table.
  An account is nameable only through its profile row, so a `users` row without a
  `user_infos` row can still present a token but cannot sign a browser in.
  The identity tables (`users`, `user_infos`, `password_auths`, `local_tokens`) are
  provisioned by `ProvisionLlmSchema` from the library's own named queries, which are
  called with the deployment schema: every statement names the table *and* the tables its
  foreign keys reference (`"llm"."user_infos"` -> `"llm"."users"`), so a deployment does
  not depend on `search_path` and a reference cannot bind to another schema. A backend
  without a schema namespace (SQLite, the local test backend) keeps the unqualified name.
- Trace context is W3C Trace Context: continue a valid `traceparent` (new span, inbound
  span as parent), ignore an invalid one, fill the request id from `X-Request-Id` or
  generate it. The response `trace_id` keeps the earlier semantics (W3C trace id >
  inbound request id > generated).
- Production storage: PostgreSQL in independent schema `llm` (`storage/`), behind
  `AsyncStorageModule`. Provider secrets live in KMS/secret store; the DB stores only
  references/fingerprints/versions. Request/response content is not persisted by default;
  governed retention can store encrypted payloads with a TTL when enabled. The default
  deployment (and the lightweight CLI) still runs with no database at all.
- The storage seam is async-only on purpose: it is consumed only by async dispatch and
  the async PostgreSQL pool, and the CLI has no DB. Do not add a sync twin just for
  symmetry; document any new asymmetry in the class docstring.
- Catalog modes: `LLM_CENTER_CATALOG_MODE=env` (default) builds the catalog from the
  `LLM_CENTER_*` configuration; `db` resolves the active provider account, its active key
  version and the enabled model versions through `CatalogResolver` (short TTL plus explicit
  invalidation, never an environment fallback). Storage keeps only the provider secret's
  reference/fingerprint/version; a `ProviderSecretResolver` reads the material from the
  secret store. `llm-center-db config import-env` is the idempotent env-to-db bootstrap.
  Development runs with `env`; deployments set `db`.
- Playground sessions are the Web playground's own conversational state, not request
  copies: `llm_playground_sessions` / `llm_playground_messages` (migration 11) belong to
  one owner principal, advance under a `revision` optimistic lock, and are archived or
  deleted by that owner. The per-call copies stay separate: `llm_requests` (+ attempts,
  ledger) and retained content in `llm_content_records` are immutable call records with
  their own TTL, while a playground session is a user-editable transcript over model
  calls. Neither side reads the other's tables and their retention policies never
  interact.

## Contract rules

- Provider-neutral core + explicit `extensions` escape hatch. Core fields must either be
  implemented by contract or explicitly rejected — never silently ignored. In this slice,
  non-empty `extensions` are rejected with `invalid_request`, as are unknown fields,
  `file` media sources and audio/video/document content parts. `image` parts are accepted
  in user messages when the selected descriptor declares them.
- P0 capability: `chat` (text + tool calling + tool results) and model catalog.
  REST streams via SSE; MCP is non-streaming. The center never executes tools and does not
  read MCP tool lists.
- The **self-service MCP surface** (`llm-center-mcp`, `serve.py:create_mcp_asgi()`) is a
  narrow fourth surface: a caller asks about itself, never about the deployment or another
  principal. It exposes exactly `models.list`, `usage.self` and `limits.status`
  (`LlmCenterApp.SELF_SERVICE_ACTION_IDS`) as `llm_models_list`, `llm_usage_summary` and
  `llm_limits_status`, under `llm.models:read` and `llm.usage:read` only, and the
  `ServiceConfig.tool_scopes` / discovery vocabulary are derived from that filtered set. No
  chat, embeddings, provider/key administration or write action may be mounted there; the
  self-only inputs carry no principal field (identity is the token's `sub`). Both
  deployment factories open storage in their ASGI lifespan, because the pool can only exist
  inside an event loop while the application needs the pool.
- Operation families beyond chat: `embeddings` (batch of texts, `InputUsage` with input
  tokens only -- never fabricated output tokens, OpenAI-compatible adapter, REST + MCP
  action, no streaming), `rerank` (contracts, provider protocols and services only; no wire
  adapter ships because no specification is standardized, and a deployment without a
  provider refuses with `not_entitled` instead of inventing scores) and evaluation scores
  (`llm_eval_scores`, `evals.record` under `llm.evals:admin`, `evals.summary` under
  `llm.evals:read`).
- Normalized error vocabulary: `invalid_request`, `context_length_exceeded`, `rate_limited`,
  `upstream_timeout`, `upstream_unavailable`, `content_filtered`, `deadline_exceeded`,
  `cancelled`, `quota_exceeded`, `not_entitled`. Errors inherit agentplane semantic bases so
  REST/MCP/CLI shells map them without LLM-specific tables. Do not rename these classes
  away from their wire codes.
- Reasoning is a contract channel, not a provider detail: `ReasoningPart` (`text`, an
  opaque `signature` that must be echoed back, and an opaque `provider_data` round-trip
  slot the center never interprets) hangs off `AssistantMessage`, and input `Message`
  accepts it for the assistant role only so history can be replayed. `reasoning_delta`
  streams it before the answer text. A codec maps a provider reasoning shape or fails
  `upstream_unavailable`; it never drops one. Reasoning text is content for
  retention/redaction; signatures and provider data are kept verbatim.
- Stream event vocabulary is fixed and extended only additively: `response_started`,
  `reasoning_delta`, `text_delta`, `tool_call_started`,
  `tool_call_arguments_delta`, `tool_call_finished`, `usage`, `response_completed`, `error`.
  After the first output event, failures become a terminal `error` event; never retry or
  switch provider/model after output. `content_filtered` never reroutes. Before first
  output, errors are raised as protocol errors (REST JSON error / MCP `ToolError` / CLI
  exit code).
- Pre-output fallback is bounded: one attempt plus at most two fallbacks across eligible
  catalog candidates. Only `rate_limited`, `upstream_timeout`, `upstream_unavailable`
  (while the deadline budget remains) and `context_length_exceeded` (only to a candidate
  whose context window fits the estimate: input estimate + `max_output_tokens`) may
  reroute; `content_filtered`, `quota_exceeded`, `deadline_exceeded`, `not_entitled`,
  `invalid_request` and `cancelled` never do. `ChatResponse.fallback` (also inside the
  `response_completed` payload) lists the attempted bindings that did not serve.
- `affinity` is a soft model preference: the named catalog model is tried first when it
  satisfies the request, otherwise normal capability selection runs. An unknown affinity is
  not fatal and stays visible in `binding.affinity` (a miss is `affinity != model`). A
  `model` pin remains hard and exclusive, so a pinned request never falls back to another
  model.
- Metrics are optional: `MetricsPort` (counters + observations) with a no-op default and an
  in-memory Prometheus-text implementation; the services always record, so there are no
  branches for "metrics absent". `GET /metrics` exists only with
  `LLM_CENTER_METRICS_ENABLED`, and requires `llm.metrics:read` unless
  `LLM_CENTER_METRICS_PUBLIC` deliberately makes it unauthenticated.
- Attempt facts are persisted, not guessed: every provider attempt of a chat request
  becomes one `llm_request_attempts` row (request id, attempt index, provider, protocol,
  upstream model, revision, latency, TTFT, outcome, normalized error code, retryable,
  produced output) in the same transaction as its request row. A terminal failure before
  any output keeps a failed `llm_requests` row (normalized reason, zero usage marked
  `estimated`, zero cost against the captured price) instead of only releasing the claim;
  the quota reservation is released and the idempotency claim abandoned. Post-output
  failures keep their partial-usage settlement. Provider health (attempts, failures,
  failure rate, average and p95 latency per `(provider, protocol)`) is aggregated from
  these rows over a bounded window, never counted separately.
- `deadline_ms` is an end-to-end budget: remaining time is passed to the provider call,
  checked after non-streaming completion and after every stream delta; async streaming reads
  each chunk under the remaining budget. Sync streaming relies on httpx timeouts plus the
  per-delta check (no preemptive thread kill of a blocked sync read).
- Capability gating: image input (`image` in `modalities`, the source kind in
  `image_sources`, `image_detail` for a non-default hint), sampling parameters
  (`temperature`, `top_p`, `seed`, `stop`) and structured output (`json_object`,
  `json_schema`) are only accepted when the selected model descriptor declares them;
  otherwise `invalid_request`, never a silent drop. After gating, each protocol codec
  maps a parameter onto its documented wire field or raises `invalid_request` naming it:
  Anthropic Messages refuses `temperature`/`top_p`/`seed` and `json_object`, and maps
  `stop` to `stop_sequences`; OpenAI Responses refuses `seed`/`stop`; OpenAI Chat names
  the output budget `max_completion_tokens` by default
  (`LLM_CENTER_MAX_TOKENS_FIELD=max_tokens` for legacy gateways).
- Usage: provider-reported counts are `source=provider`; when absent, estimate and mark
  `source=estimated`. Cost: `Decimal` only, computed against the price version captured at
  selection, serialized as a string. Never use float for money. Usage carries cached,
  reasoning and cache-write token counts when the provider reports them; the service
  measures latency and time-to-first-output and stores them with the request.
- Quota rules: quota exceeded → 429 + `Retry-After`; inability to reserve quota (DB
  failure) → 503 fail-closed. Idempotency keys prevent double billing on retry.

## Security and secrecy

- Provider API keys are `SecretStr`; never print, log, serialize into catalog/manifest,
  persist in the repo, or pass as CLI flag values. The lightweight CLI reads the key only
  from an environment variable named by `--api-key-env` (default
  `LLM_CENTER_PROVIDER_API_KEY`).
- Lightweight CLI boundary: standalone sync demo for capability display and smoke checks;
  it does **not** touch center database, auth, quota or audit paths; conversation state is
  in memory only; it is not a production call path. Reuse the same contracts/service/provider
  adapter so behavior does not drift. The one exception is the explicit `--configure`
  bootstrap path: it needs storage and the master key to create a configuration session and
  print its code, and it never touches the chat/accounting paths.
- The deployment master key (`LLM_CENTER_MASTER_KEY`) is a `SecretStr`: it encrypts stored
  settings secrets (AES-256-GCM, its own namespace, separate from content retention) and
  never enters the database. A secret setting is refused, not stored in clear, when no
  valid key is configured. The configuration code is derived (HOTP over 30-second windows)
  from a random secret; the database keeps only that secret's ciphertext and no code is
  ever logged.
- Keycloak JWT verification is local via JWKS (`AsyncKeycloakResolver`). No credential or
  user token is forwarded to downstream services; no app-to-app token forwarding design.
- Tests must never call real provider endpoints or require real Keycloak; use fakes and
  `httpx.MockTransport`.
- Content, when retained, is the most sensitive data this service holds: only the owning
  principal or an `llm.content:admin` caller may read it, every read is audited, and the
  lightweight CLI never touches it. Usernames, emails, roles and groups are never stored --
  only the opaque principal key `(issuer, subject, type)` plus `client_id` audit metadata.
- The Web session key (`LLM_CENTER_WEB_SESSION_KEY`) is a `SecretStr`. The session cookie
  is HttpOnly, `SameSite=Lax`, `Secure` under an https public base URL, and carries no
  access token, provider secret or content. The ID token is verified locally and then
  dropped; no token is forwarded to any service.
- Delegated access tokens are high-entropy, short-lived and stored only as SHA-256; a
  listing, error, log or template never carries one. Delegated scopes exclude every
  `llm.content:*` scope and `llm.delegated:create`, and every redemption is audited in
  `llm_delegated_uses` without the token.

## Code style (project-specific summary; full rules in `.claude/rules/`)

- Every `.py` file starts with `# src/...` or `# tests/...` path comment; line width 100;
  LF ending; `from __future__ import annotations`; Python 3.10-compatible syntax/typing.
- Typed I/O: Pydantic models on protocol boundaries; no raw dict plumbing in handlers.
- Fully object-oriented, no module-level free functions, no global mutable state, no
  `global`. Logic lives on classes (`@classmethod`/`@staticmethod`/instance methods) or small
  value objects. Module-level `__all__`, constants and entry points (`main` in
  `__main__.py`) are the allowed exceptions.
- Sync/async parity for I/O classes with identical public method names; tracks do not
  import each other.
- Tooling lives in the project `.venv3.14`: `ruff` (lint only — never `ruff format`),
  `black`, `isort` (profile black), `mypy --strict` on `src`.

## Storage discipline

- Tables live in schema `llm`; a deployment pins `search_path=llm,public`. Never store
  plaintext credentials, prompt/response content or user profile data -- except the
  `local` identity profile (`user_infos`), which *is* this deployment's account record and
  exists only so browsers have a login name and an account can be disabled.
- Repositories own their unit of work: one pooled connection, a transaction when they write
  more than one row, and `FOR UPDATE` only where the dialect supports it (PostgreSQL locks;
  SQLite serializes differently).
- Backend failures map to `service_unavailable` (fail-closed) instead of being swallowed.
  Domain errors (`invalid_request`, `conflict`) keep their own codes.
- Idempotency is one key per principal: duplicates are `conflict` (409), payload reuse is
  `invalid_request` (422), expired claims are recycled. The stored request id is the replay
  marker because responses are not stored.
- Quota: fixed UTC window per principal; the effective policy is resolved per request
  (exact `(issuer, subject, client_id)` > subject > client > issuer-wide > configured
  default), then reserve before the provider call, settle real usage after, release
  untouched on failure. Over-limit is `quota_exceeded` (429 + `Retry-After`); an
  impossible reservation is `service_unavailable` (503, fail-closed).
- Key versions: `llm_provider_key_versions` holds references/fingerprints/labels
  only, at most one `active` per account (enforced by the repository, which retires
  the previous version in the same transaction). The account row mirrors the active
  version.
- The manifest is the exposure contract: surfaces are derived from the mounted
  actions (plus the optional Web shell) and permissions are `Scopes.ALL`. `ManifestDoctor`
  checks both directions; `llm-center-demo --manifest` / `--doctor` expose it.
- Administration is an ActionSpec surface (`providers.upsert`, `providers.list`,
  `providers.get`, `providers.known`, `providers.disable`, `providers.delete`,
  `providers.keys.list/add/activate/retire`, `models.upsert`, `prices.upsert`,
  `usage.summary`, `quota.policies.list/upsert/disable`, `evals.record`,
  `evals.summary`, `content.read`, `delegated.create/list/revoke`, `delegated.usage`)
  guarded by `llm.providers:read`, `llm.providers:admin`, `llm.models:admin`,
  `llm.usage:read`, `llm.quota:admin`, `llm.evals:admin`, `llm.evals:read`,
  `llm.content:read` (plus `llm.content:admin` for cross-principal reads) and
  `llm.delegated:create`; `delegated.usage` is deliberately anonymous
  (`credential="none"`, no scopes) because its body token is the credential. Without
  storage the actions answer 503; never let them pass.
- Read-only administration queries take an exact, bounded principal filter
  (`principal_issuer` / `principal_subject`: equality against the stored opaque key, at
  most 200 characters, no wildcard) on usage summaries, the request log and content
  reads. The filter narrows rows; it grants nothing. Usage and request-log filters
  require `llm.usage:read`, and a content filter naming another principal requires
  `llm.content:admin`; a caller without the scope is refused (403), never silently
  narrowed. User profiles are still never read: the filter matches only the opaque key
  in `llm` tables.
- Schema changes are named queries in `storage/ddl.py` (dialect-bound typed DDL: per-table
  create/drop, per-index create, per-column upgrade), applied by the backend's own CLI
  (`named-procedure ... ProvisionLlmSchema`) and by tests through `tests/ddl_support.py`.
  Never ad-hoc DDL in a request path; the application authors no DDL at all.
- Content retention is governed and off by default (`LLM_CENTER_CONTENT_RETENTION=off`;
  `response` or `both` when enabled). Payloads are AES-256-GCM encrypted with a versioned
  keyring, bound by AAD to `(request_id, kind, issuer, subject)`, TTL-limited and stored in
  `llm_content_records`; reads/purges are audited in `llm_content_audit`. Key material never
  enters the database; only `key_version` does. Never log plaintext, keys or ciphertext.
- Stored settings are a typed registry, not a string bag: unknown keys and invalid values
  are refused before a write. `llm_system_settings` keeps ordinary values as text and
  secrets as AES-256-GCM envelopes (AAD binds each to its key); `llm_config_audit` records
  `set`/`unset`/session events without a secret value; `llm_config_sessions` keeps a
  session's encrypted HOTP secret, IP allowlist, expiry and completion. A configuration
  change from the Web page requires a CLI-started session, a verified rotating code, an
  allowed source address and the CSRF token of the signed configuration cookie.
- Replay: a completed idempotency key returns the stored response only when retention is
  enabled and the content is present and unexpired; otherwise it is `conflict` with the
  request id. Storage or decryption failure is `service_unavailable`, never a silent
  re-execution. Replays create no request row, no ledger entry and no attempt row.
- REST conventions: list endpoints paginate with bounded `limit`/`offset` and return
  `total`; `Idempotency-Key` is merged into the chat request (a conflicting body value is
  422); SSE emits keep-alive comments while the provider is idle; rate limiting is a fixed
  window per principal from `LLM_CENTER_RATE_LIMIT` (in-memory and per process); FastAPI
  docs are mounted unless `LLM_CENTER_DOCS_ENABLED=false`.

## Commands

```powershell
# targeted tests (never call real providers; keep each command <= 180 s)
.\.venv3.14\Scripts\python.exe -m pytest tests -q

# static checks
.\.venv3.14\Scripts\ruff.exe check src tests
.\.venv3.14\Scripts\black.exe --check src tests
.\.venv3.14\Scripts\isort.exe --check-only src tests
.\.venv3.14\Scripts\mypy.exe src
```

Local test discipline: run targeted tests only, single command must finish within 180
seconds, never depend on real network/provider/Keycloak. Storage tests run the real
repositories on an in-process SQLite database (PostgreSQL is the deployment backend, not a
local test requirement). Full CI-scale runs belong to remote CI, not local sessions.

## Branching and local plan notes

- Long-lived branches in the project root; `feature/*` and `fix/*` work happens in
  `.worktree/<branch>` with its own `.venv3.14` (never develop feature branches directly in
  the project root). Each worktree venv must reinstall the worktree package in editable
  mode and point at local sibling `python-agentplane`.
- Local plans live under `.claude/plan/YYYY-MM-DD/` and are git-ignored. Do not touch other
  repositories' uncommitted changes.
