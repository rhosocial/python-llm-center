# Architecture rules

## Scope

`python-llm-center` is an independent agentplane domain application. It is not part of
`python-agentplane` core and not part of `agentplane-console`. Do not add LLM routing,
provider keys or model catalog concepts to the framework.

## Layers and dependency direction

```
app/        (agentplane AsyncApplication, actions, manifest, config, REST/SSE/MCP/CLI)
  └── services/   (ChatService sync, AsyncChatService async: select, deadline, stream)
        └── contracts/   (Pydantic models, errors, catalog, cost, tokens, deadline)
        └── providers/   (base protocols; openai/ codec + sync/async httpx clients)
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
  MCP `llm_models_list` go through `ListModelsAction`.

## Domain boundaries

- `app_id="llm"`; scopes `llm.chat:invoke`, `llm.models:read`.
- Auth: Keycloak-issued short-lived JWTs verified locally via JWKS
  (`AsyncKeycloakResolver`). Without issuer config, an empty in-memory directory rejects
  every token.
- The center owns model catalog/versions, price versions, usage/cost accounting and (later)
  quota/rate policies. It never implements its own RBAC or stores user profiles; console
  manages roles/scopes and reads center data only through typed interfaces, never `llm`
  tables.
- Single-tenant: no `tenant_id` fields or tenant claims. Principal keys are opaque:
  user `(issuer, subject)`, service `(issuer, client_id)`; types `user | service`.
- No cross-project imports of internal modules; no shared table writes.

## Storage roadmap (not in first slice)

- PostgreSQL, independent schema `llm`.
- Provider secrets stay in KMS/secret store; DB holds only references, fingerprints, key
  versions. Request/response content is not persisted by default.
- Data-plane tables: provider accounts, models/versions, price versions (effective windows),
  route policies, quota limits/windows, usage ledger, request metadata (no content),
  idempotency keys; control-plane tests must not need the data plane and vice versa.
- Quota exceeded → 429 + `Retry-After`; cannot reserve quota (DB down) → 503 fail-closed.
- Never store plaintext credentials in config dumps, logs, catalog or manifest.

## Invariants

- Core contract fields are either implemented or explicitly rejected; never silently
  ignored. Non-empty `extensions` are rejected in the first slice.
- After first output (text or tool-call delta), no silent retry/model switch; failure becomes
  a terminal `error` stream event. `content_filtered` never reroutes.
- `deadline_ms` is end-to-end; remaining budget is handed to provider calls and re-checked
  after completion and per stream delta.
- Usage reports `source: provider | estimated`; cost is `Decimal`, computed with the price
  version captured at selection, serialized as string.
- The lightweight CLI never uses the center database/auth/quota/audit paths and is a demo,
  not a production call path.
