# Testing rules

- Local tests are targeted and bounded: each command must finish within 180 seconds.
  Never call real provider endpoints or real Keycloak; use fake providers and
  `httpx.MockTransport`.
- The suite is fast (well under a minute): `pytest tests -q`. Use file/node ids for
  focused iterations, e.g. `pytest tests/test_app.py -q`.
- Test layers:
  - `tests/test_contracts.py`: request/response model validation, explicit rejection of
    extensions/unknown fields/file sources/audio-video-document parts, image part rules
    (https URL, strict base64, MIME allowlist and signature, size/count ceilings, user
    role only), tool/role rules, error vocabulary, catalog selection and capability
    guards (including image modality/source/detail), affinity preference/echo/miss,
    Decimal cost/cached price, token estimation, deadline expiry, reasoning part
    validation (assistant-only history, event union member).
  - `tests/test_codec.py`: OpenAI-compatible payload building (text and image parts),
    reply parsing, SSE decoder (text/tool calls/usage/DONE/errors), HTTP error mapping,
    the `reasoning_content` extension (reply + stream) and the refusal to replay
    reasoning history.
  - `tests/test_providers.py`: sync/async providers over `httpx.MockTransport` (headers,
    text and image payloads, SSE, timeout/HTTP errors, secret redaction).
  - `tests/test_provider_protocols.py`: Responses and Anthropic codecs (payloads including
    image blocks, reasoning items/thinking blocks in replies, streams and replayed
    history, SSE decoding, error mapping, explicit refusal of unrepresentable parts),
    their sync/async clients over `httpx.MockTransport`, and the protocol
    registry/configuration defaults (`openai_chat` remains the default).
  - `tests/test_embeddings.py`: embeddings request/response validation, codec payload and
    reply (ordering, malformed vectors, usage), sync/async `/embeddings` clients over
    `httpx.MockTransport` (no real network), service usage/cost/estimate/deadline and
    capability selection, and the documented rerank refusal plus a fake-provider path.
  - `tests/test_services.py`: sync and async service selection/deadline/usage fallback/
    cost/stream event sequence/failure policy (no retry or reroute after output, single
    provider call on `content_filtered`), bounded pre-output fallback (non-retryable codes,
    context-length rule, three-attempt cap, `fallback` field content), metrics counters and
    TTFT observations, terminal error events after output vs raised errors before output,
    reasoning event ordering (reasoning deltas precede text and count as output for
    fallback), replay of a stored response with reasoning, image requests end-to-end
    through a fake provider (accepted by a capable model, refused by a text-only one).
  - `tests/test_app.py`: REST models/chat/stream auth and scope matrix, normalized JSON
    errors, SSE sequence and terminal error event, the optional `/metrics` route (absent by
    default, scoped vs public), manifest/probes, MCP tools via auth contextvar + `ToolError`
    mapping, agentplane CLI shell.
  - `tests/test_lightweight_cli.py`: single prompt human/JSON/stream/NDJSON, interactive
    multi-turn history and commands, exit-code mapping, bad env, secret non-disclosure,
    settings from named env var and CLI overrides.
  - `tests/test_storage.py`: provisioning/inspection/ping on a real in-process SQLite DB,
    catalog upserts and immutable price versions, provider key reference only, usage
    request + ledger rows, idempotency lifecycle (duplicate, payload reuse, completion,
    abandonment), fail-closed `service_unavailable` on a missing schema, and service
    accounting for complete, successful stream and partial failed stream, quota
    reserve/settle/release and rollover, cancellation settlement, migration history and
    the `llm-center-db` CLI on SQLite, usage summaries and admin actions/scopes.
  - `tests/test_attempts.py`: `RequestAttempt` / provider-health contract validation,
    attempt rows written in the request transaction, a terminal pre-output failure
    keeping a failed request row (normalized reason, zero estimated usage, zero cost,
    released reservation, abandoned claim), a fallback chain recording every attempt's
    outcome/error/retryable/output flag, post-output stream failure keeping its partial
    settlement, sync attempt metrics, provider-health aggregation (failure rate, average,
    nearest-rank p95, window exclusion), the failed row in the request log, replay
    adding no request or attempt row, and the provider-health table on `/admin/usage`.
  - `tests/test_byok_quota.py`: key-version lifecycle and the single-active rotation
    invariant, no reference/secret in any key output, revoked keys are terminal, quota
    policy precedence at every level (exact > subject > client > issuer > default),
    priority tie-break for legacy wildcard duplicates, per-principal/client enforcement
    with 429 `Retry-After`, the accounting path using the resolved policy, and admin
    action scope checks (REST-only key/quota specs, 503 without storage).
  - `tests/test_content.py`: keyring parsing/secrecy, AES-GCM round trip and AAD binding,
    key rotation, KMS eager fetch, redaction of text, reasoning text and tool arguments,
    content store/load
    with principal scoping, retention modes and size limit, expiry/purge/audit,
    non-streaming and streaming replay (provider not called, one request row), conflict on
    expired content, 503 on tampered ciphertext, content-read action scoping/audit, and
    503 without storage.
  - `tests/test_web.py`: session codec round trip/tamper/expiry/empty key and cookie
    flags, the language-negotiation table (zh variants, nearest languages, English
    fallback, q-values, cookie precedence), static template rendering in English, zh_CN
    and Arabic (RTL, autoescaping), the Web-off default and `/docs` relocation, the OIDC
    login/callback flow with a fake provider, the page authorization matrix, CSRF
    rejection on every POST, the playground through a fake chat provider, provider-account
    listing, and the step-up content read (fresh vs stale `auth_time`) with its audit row
    plus principal scoping. Keycloak itself is exercised only over `httpx.MockTransport`
    with a locally generated RSA key -- never a real issuer.
  - `tests/test_delegation.py`: delegated-link contracts (scope allowlist refusal of
    every `llm.content:*` scope, TTL/use bounds, token minimum length, no token fields on
    the views), storage (only the SHA-256 hash stored, one-time redemption, expiry,
    revocation, `max_uses`, unknown-token audit, metadata-only listing), the REST
    create/list/revoke scope matrix with the one-time token answer, unauthenticated
    delegated usage over REST and MCP (spent, expired, unknown, missing usage scope, no
    storage), and the one-time Web page (valid render, consumed second view, 410
    terminal page, `Referrer-Policy: no-referrer`, no token leak).
  - `tests/test_identity_trace.py`: `TraceContext` parsing (valid/invalid W3C
    traceparent), generated ids, child contexts and legacy trace-id semantics; on SQLite
    the local-user repository's idempotent provisioning, concurrent-safe unique key,
    audit rows, `last_seen_at` updates and disable-never-re-enable; over HTTP the JIT
    provisioning and `local_user_id` / `caller_app_id` / `parent_request_id` request
    columns, the disabled principal refusal on REST and SSE, and the
    `X-Request-Id` / `traceparent` echo.
  - `tests/test_identity_system.py`: identity-system selection (agentplane by default,
    local with its own database block or the app database, Keycloak/local exclusivity in
    both directions, mixed connection styles refused, unknown names refused, immutable
    deployment state), the local access-token resolver and the one REST/MCP/SSE seam,
    the canonical local subject with JIT provisioning, the local Web session (trusted
    identity cookie, no second login flow, CSRF from the identity cookie, step-up from
    `elevated_until`) and the mode-dependent manifest identity descriptor. The local
    system is a fake provider; no real rhosocial-user or Keycloak is required.
  - `tests/test_config_session.py`: the rotating code (current and previous window
    accepted, outside refused, malformed refused), the IP allowlist (loopback default,
    CIDR, invalid entries), the typed settings registry (unknown keys and invalid values
    refused), the AES-GCM settings cipher (round trip, AAD binding, missing/invalid master
    key), secrets encrypted at rest (plaintext absent from the row and the audit), set/unset
    audit, the configuration overlay (`with_overrides`, `build(settings_overrides=...)`),
    session expiry/completion, the Web gate (code form -> settings form), source-address
    denial, CSRF rejection, save + audit rows, finish completing the session, and the CLI
    `--configure-once` output plus its loop exit.
- `tests/test_postgres_operational_state_round_trip` (in `tests/test_postgres_integration.py`)
  is opt-in: it runs the real migrations and repositories against a scratch schema on a
  real PostgreSQL server when `LLM_CENTER_TEST_POSTGRES_HOST` is set, and is skipped
  otherwise. It always drops its throwaway schema.
- Storage tests use the real repositories against SQLite; PostgreSQL is the deployment
  backend and is not required locally. Keep each run bounded and never call remote DBs.
- Do not duplicate business-core assertions in protocol tests beyond what is needed to
  verify the adapter mapping.
- When adding a new protocol surface, core services must not change; otherwise the layering
  is broken.
