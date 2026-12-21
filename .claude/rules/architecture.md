# Architecture rules

## Scope

`python-llm-center` is an independent agentplane domain application. It is not part of
`python-agentplane` core and not part of `agentplane-console`. Do not add LLM routing,
provider keys or model catalog concepts to the framework.

## Layers and dependency direction

```
app/        (agentplane AsyncApplication, actions, manifest, config, REST/SSE/MCP/CLI)
  └── services/   (ChatService and EmbeddingsService sync; AsyncChatService and
                   AsyncEmbeddingsService async; rerank services; select, deadline, stream)
        └── contracts/   (Pydantic models, errors, catalog, cost, tokens, deadline,
                          embeddings/rerank models, evaluation contracts, quota,
                          content, principal)
        └── providers/   (base protocols; per-protocol codecs and sync/async httpx
                           clients; registry.py maps stable protocol names)
web/        (optional Web adapter, mounted by app/ behind LLM_CENTER_WEB_ENABLED:
             OIDC login, HMAC-signed session cookie, CSRF, gettext catalogs and
             Jinja templates for the developer portal and administration console)
cli/        (standalone lightweight CLI; sync track only)
```

- No `contracts` / `providers` / `services` module may import `app` or `cli`.
- Sync and async tracks are independent: `services/chat.py` never imports
  `services/async_.py` (or vice versa); provider sync/async clients are separate modules
  sharing only the protocol-neutral `codec.py`.
- Protocol adapters stay thin. Request validation lives in Pydantic contract models
  (`ContractInput.from_protocol_data` converts Pydantic failures into `invalid_request`
  with JSON-safe details). Handlers call the service and map results/errors only.
- `POST /v1/chat/stream` is a custom FastAPI route because agentplane's REST action shell
  returns `JSONResponse`. It reuses the same contracts, service and bearer/scope rules as
  the ActionSpec path; do not fork business logic into it.
- `POST /v1/chat` and MCP `llm_chat` go through `ChatCompleteAction`; `GET /v1/models` and
  MCP `llm_models_list` go through `ListModelsAction`; `POST /v1/embeddings` and MCP
  `llm_embeddings` go through `EmbeddingsInvokeAction`; the eval admin routes go through
  `EvalRecordAction` / `EvalSummaryAction`.
- Provider protocols are selected by stable name through `providers/registry.py`
  (`openai_chat` default, `openai_responses`, `anthropic_messages`). Adding a protocol
  means adding a codec package plus sync/async clients and registering the name; it must
  not change services or contracts.

## Web surface (optional adapter)

- `web/` is mounted by `app/application.py:mount_web` only when
  `LLM_CENTER_WEB_ENABLED=true`; disabled is the default and leaves REST/MCP untouched.
- It is an adapter over the same services and repositories: pages read in-process, never
  through an HTTP round trip to the center's own REST surface. No core module imports it
  except the lazy import in `mount_web`.
- Identity is the deployment's one system (`LLM_CENTER_IDENTITY_SYSTEM`, immutable per
  deployment): in `agentplane` mode the Web login is OIDC authorization code + PKCE
  against Keycloak, and the ID token is verified locally against JWKS and reduced to a
  `WebIdentity`; in `local` mode there is no second login flow, the `RHOSOCIAL_SESSION`
  cookie of the rhosocial-user application is validated through its public helper, and
  the page session is projected from that session (step-up from `elevated_until`, CSRF
  from its `csrf_token` cookie). In `agentplane` mode the session is one compact
  HMAC-SHA256-signed cookie (`SecretStr` key, HttpOnly, SameSite=Lax, Secure under https,
  bounded max age) holding the principal key, scopes, `issued_at`, `auth_time`, CSRF token
  and language. No access token is stored or forwarded.
- Every POST is CSRF-checked against the session-bound token (hidden form field or
  `X-CSRF-Token`), and page authorization is a server-side scope check: developers see
  their own data only; `/admin/*` requires the administration scopes.
- Retained content (`/admin/content/{request_id}`) needs `llm.content:read` **and** an
  `auth_time` no older than `LLM_CENTER_WEB_STEP_UP_SECONDS` (default 300); stale sessions
  get a 403 step-up page. The read reuses `ReadContentAction`/`AsyncContentRepository`, so
  principal scoping and the audit row are the REST ones.
- Request log pages are metadata only: `/requests` and `/requests/{request_id}` read
  `AsyncUsageRepository` for the caller's own principal, and a caller with
  `llm.usage:read` may filter across principals. Content is never rendered there; the
  step-up content link appears only with `llm.content:read`.
- `/delegated/{token}` is the one page that needs no session: a delegated link is the
  credential, one use is consumed per open, and it renders that principal's usage
  summary and recent request metadata through `AsyncDelegatedAccessService` (the same
  service REST and MCP use). It sends `Referrer-Policy: no-referrer`, never echoes the
  token, and renders one 410 terminal page for unknown, expired, revoked and exhausted
  links. It is our own route: agentplane's delegated pages model approve/deny/execute
  with subject binding and CSRF, which a one-shot read does not have.
- `/admin/usage` (scope `llm.usage:read`) aggregates the request rows into bounded UTC
  hour/day buckets (7 days by default, 90 at most) with totals, per-model/per-status
  tables, a provider-health table (attempts, failures, failure rate, average and p95
  latency per `(provider, protocol)`) and server-rendered SVG charts -- no JavaScript and
  no dialect date functions (the floor is computed in Python).
- `/config` is the Web end of the CLI bootstrap and does not need OIDC login: the CLI
  creates a session and prints a rotating HOTP code, the page verifies it (constant time,
  current and previous 30 s window), checks the request source against the session's IP
  allowlist and then sets a short-lived signed configuration cookie. The settings and
  finish forms are CSRF-checked against the token in that cookie; saves go through
  `AsyncSettingsRepository` (encrypted secrets, audit), and finishing marks the session
  completed so the CLI loop exits.
- Interface languages are the six UN working languages through Babel catalogs
  (`locales/<code>/LC_MESSAGES/messages.po`); Chinese is simplified only and Arabic renders
  `dir="rtl"`. Templates autoescape, pages send a CSP and `Cache-Control: no-store`.
- When Web is enabled, FastAPI's own docs move to `/api/docs` so `/docs` is the portal page.

## Operation families

- Chat: the P0 completion contract, streaming and tools. User messages accept image
  parts (https URL or strict base64) when the model descriptor declares image input;
  file sources and audio/video/document parts are refused. Assistant messages carry
  reasoning parts (text plus opaque signature/provider data) and assistant input
  messages may echo them back as history; `reasoning_delta` streams them before text.
- Embeddings: a batch of texts in, one vector per input out. Usage is `InputUsage`
  (input tokens only): the operation has no output side, so the contract never fabricates
  output tokens. The OpenAI-compatible adapter forwards `dimensions` and reuses the shared
  settings, bearer header and error normalization. The model version must declare the
  `embeddings` capability. No streaming.
- Rerank: contracts, provider protocols and sync/async services only. No rerank wire
  specification is standardized, so **no concrete adapter ships**; a deployment may inject
  a provider, otherwise the service refuses with `not_entitled` and never invents scores.
  There is no REST/MCP action yet.
- Evaluation scores: `llm_eval_scores` stores request id, metric, Decimal score, source and
  created_at. `evals.record` writes under `llm.evals:admin`; `evals.summary` aggregates
  under `llm.evals:read`.

## Domain boundaries

- `app_id="llm"`; scopes `llm.chat:invoke`, `llm.embeddings:invoke`, `llm.models:read`,
  `llm.providers:read`, `llm.providers:admin`, `llm.models:admin`, `llm.usage:read`,
  `llm.quota:admin`, `llm.content:read`, `llm.content:admin`, `llm.evals:admin`,
  `llm.evals:read`, `llm.metrics:read`, `llm.delegated:create`.
- Auth: exactly one identity system per deployment, chosen at startup and never per
  request. `agentplane` (default) verifies Keycloak-issued short-lived JWTs locally via
  JWKS (`AsyncKeycloakResolver`); without issuer config, an empty in-memory directory
  rejects every token. `local` verifies opaque rhosocial-user access tokens via
  `authenticate_access_token_async` (scopes from the token row) and browser sessions via
  `authenticate_session_async`, over a dedicated identity connection. Both yield the same
  agentplane `Principal`; the canonical local subject is `str(local user id)` under the
  fixed issuer `local:llm`.
- A delegated link token is a capability token, not an end-user session credential. It
  is bound to exactly the action it was issued for and is never accepted as a user
  identity for other tools. Mounting such an action on MCP requires all three of: the
  action carries a scope requirement, the token is single-use or expiring, and the output
  is bounded. `delegated.usage` is the one action of that shape (`credential="none"`, the
  body token is the capability); every other MCP tool keeps the normal principal check.
- The center owns model catalog/versions, price versions, usage/cost accounting and (later)
  quota/rate policies. It never implements its own RBAC or stores user profiles; console
  manages roles/scopes and reads center data only through typed interfaces, never `llm`
  tables. In `local` mode `llm.*` scopes are the ones carried by the identity system's
  access tokens (the browser session projects the user's live token scopes); no role
  model is added here.
- Single-tenant: no `tenant_id` fields or tenant claims. Principal keys are opaque:
  user `(issuer, subject)`, service `(issuer, client_id)`; types `user | service`.
- No cross-project imports of internal modules; no shared table writes.

## Storage (`storage/`)

- PostgreSQL, independent schema `llm`; the deployment pins `search_path=llm,public`.
  Local tests run the same records on in-process SQLite through `AsyncSQLiteBackend`.
- `LlmStorageModule` implements agentplane's `AsyncStorageModule` over an
  `AsyncBackendPool`; `provision()`/`drop()` are deployment or test steps, never request
  paths; `inspect_schema()` runs once at startup and feeds readiness.
- Tables: `llm_provider_accounts` (key reference/fingerprint/version only),
  `llm_provider_accounts`, `llm_provider_key_versions`, `llm_model_versions`,
  `llm_price_versions`, `llm_requests`, `llm_usage_ledger`, `llm_quota_windows`,
  `llm_quota_policies`, `llm_idempotency_keys`, `llm_eval_scores`,
  `llm_content_records`, `llm_content_audit`, `llm_delegated_links`,
  `llm_delegated_uses`, `llm_request_attempts`, `llm_users`, `llm_user_audit`,
  `llm_system_settings`, `llm_config_audit`, `llm_config_sessions`,
  `llm_schema_migrations`. Never store
  plaintext credentials, prompt/response content or user profile data.
- Stored settings (`llm_system_settings`) are typed by the registry in
  `contracts/config.py`: unknown keys are refused, secrets are AES-256-GCM envelopes under
  `LLM_CENTER_MASTER_KEY` (a `SecretStr`, never stored; separate namespace from content
  keys) and every write appends an audit row without the value. `llm_config_sessions`
  holds the encrypted HOTP secret, the IP allowlist, expiry and completion of a
  CLI-started Web configuration session; the plaintext secret never leaves the CLI.
- Key versions are the BYOK rotation unit: at most one `active` per account, enforced by
  the repository (retire the previous one in the same transaction); the account row keeps
  mirroring the active version. Listings expose fingerprint/label/status, never the
  reference.
- Repositories own one unit of work: pooled connection, transaction for multi-row writes,
  dialect-aware `FOR UPDATE`. Backend failures map to `service_unavailable` (fail-closed);
  domain errors keep `invalid_request` / `conflict`. A request row, its ledger entry and
  its attempt rows share one transaction.
- Idempotency is one key per principal with a TTL: duplicates are `conflict` (409),
  payload reuse `invalid_request` (422), expired claims recycled; the stored request id is
  the replay marker because responses are not stored. Response replay needs content
  retention and is not implemented.
- Quota windows are fixed UTC windows per principal: reserve (429 + `Retry-After` when
  over limit, 503 fail-closed when storage is down), settle real usage, release on
  failure. Counter rows are locked with `FOR UPDATE` on PostgreSQL.
- The quota policy is resolved per request before reserving: exact
  `(issuer, subject, client_id)` > subject `(issuer, subject, *)` > client
  `(issuer, *, client_id)` > issuer-wide `(issuer, *, *)` > configured default. Equal
  specificity breaks by `priority`, then newest row; inactive rows never match.
- Schema changes run through `LlmMigrator`; the `llm-center-db` CLI is the deployment entry
  (`migrate --create-schema`, `inspect`, `drop`). No ad-hoc DDL in request paths.
- Administration is ActionSpec surfaces (`providers.upsert`, `providers.keys.*`,
  `providers.list/get/known/disable/delete`, `models.upsert`, `prices.upsert`,
  `usage.summary`, `quota.policies.*`, `evals.record`, `evals.summary`,
  `delegated.create/list/revoke`) with explicit admin/read scopes; without storage they
  answer 503 rather than silently succeeding. The key-version, quota-policy, eval and
  delegated-management actions are REST-only. `delegated.usage` is the deliberate
  exception: anonymous (`credential="none"`, no scopes), mounted on REST and MCP, because
  the delegated token in the request body/arguments is its whole authority.
- The storage seam is async-only (async dispatch + async pool; the CLI has no DB). Do not
  add a sync twin for symmetry.

## Local users and trace context

- `llm_users` is one row per opaque principal key `(issuer, subject, principal_type)`
  under a unique index; `llm_user_audit` records `provisioned` / `seen` / `disabled` with
  the actor key. A local user is an identifier: client id, status and timestamps only, no
  name/email/role/group. `AsyncUserRepository.provision()` is idempotent and race-safe
  (unique constraint + `find_one_or_create`), touches `last_seen_at` and never re-enables
  a disabled row.
- The chat action and the SSE route admit the caller through `LocalUserGate` before the
  service: a disabled user is `not_entitled` with `details.reason=user_disabled`. The
  resolved `local_user_id` is stored on `llm_requests`.
- `contracts/tracing.py` owns `TraceContext`: a valid inbound W3C `traceparent` is
  continued as a new span (inbound span is the parent), an invalid one is ignored, and
  `X-Request-Id` or a generated id fills `request_id`. REST and SSE responses echo
  `X-Request-Id` and our `traceparent`; request rows keep `caller_app_id` and
  `parent_request_id`. The response `trace_id` keeps its earlier semantics (W3C trace id >
  inbound request id > generated request id).

## Content retention (governed, off by default)

- `LLM_CENTER_CONTENT_RETENTION=off` by default; `response` keeps only what replay needs,
  `both` keeps request and response. `LLM_CENTER_CONTENT_KEYS` is a `version:base64key`
  keyring (`SecretStr`), `LLM_CENTER_CONTENT_ACTIVE_KEY` selects the write version.
- Payloads are redacted (optional regexes) before AES-256-GCM encryption; AAD binds
  `(request_id, kind, issuer, subject)`. `llm_content_records` stores nonce, ciphertext,
  hash, size, `key_version`, principal key/client and TTL; key material never enters the DB.
- Reads are principal-scoped; `llm.content:admin` crosses principals. `llm_content_audit`
  records read/purge outcomes (never content), and content reads go through REST only.
- Replay: a completed idempotency key returns the stored response when content exists and
  is unexpired; otherwise `conflict`. Storage/decryption failure is `service_unavailable`,
  never re-execution. Replay writes no request row and no ledger entry.
- Retention write failure is logged and does not fail a served response; the claim is
  completed without replayable content.
- Keyring: `EnvContentKeyProvider` today, `KmsContentKeyProvider` (eager fetch through a
  `ContentKeyClient`) for real KMS adapters. Rotation adds a version; old versions decrypt.
- Partitioning: on PostgreSQL the content table is RANGE-partitioned by `created_at` with
  PK `(id, created_at)` and a UUID `id`; unique indexes must include the partition key, so
  `(request_id, content_kind)` uniqueness is the repository's upsert. `LlmSchema` creates
  monthly partitions plus a DEFAULT one, and purge drops expired month partitions. SQLite
  keeps a plain table.

## Invariants

- Core contract fields are either implemented or explicitly rejected; never silently
  ignored. Non-empty `extensions` are rejected in the first slice. Each protocol codec
  maps a requested parameter onto its documented wire field or raises `invalid_request`
  naming it; a protocol that cannot carry a parameter refuses it instead of dropping it.
- Provider reasoning is mapped or fails: a codec turns a reasoning shape into
  `ReasoningPart` (text, opaque signature, opaque provider data) or raises
  `upstream_unavailable` with a clear message. Signatures/provider data are opaque
  state, never interpreted by the center; reasoning text is content for redaction.
  Reasoning history is echoed only where the protocol documents it, otherwise refused.
- After first output (text or tool-call delta), no silent retry/model switch; failure becomes
  a terminal `error` stream event. `content_filtered` never reroutes. Before first output the
  bounded fallback policy (`services/routing.py`, at most two fallbacks) may try the next
  eligible candidate; `ChatResponse.fallback` lists the bindings that did not serve.
- Affinity is a soft preference, never an override: a capable affinity model goes first,
  otherwise normal selection runs, and the binding echoes the requested affinity. A `model`
  pin is hard and exclusive.
- `deadline_ms` is end-to-end; remaining budget is handed to provider calls and re-checked
  after completion and per stream delta.
- Usage reports `source: provider | estimated`; cost is `Decimal`, computed with the price
  version captured at selection, serialized as string.
- Metrics go through `MetricsPort` only (no-op default, in-memory Prometheus text behind the
  opt-in `GET /metrics` route protected by `llm.metrics:read` unless made public).
- Every provider attempt is one stored fact row; provider health is aggregated from them,
  never counted separately. A terminal pre-output failure still keeps a failed request row
  (normalized reason, zero usage marked `estimated`, zero cost against the captured price)
  so failure rates have a denominator; the reservation is released and the idempotency
  claim abandoned. A replay writes neither a request nor an attempt row.
- The lightweight CLI never uses the center database/auth/quota/audit paths and is a demo,
  not a production call path.
