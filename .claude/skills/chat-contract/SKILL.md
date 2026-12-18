---
description: Chat contract, error codes, stream events and lightweight CLI reference
---

## Request fields (P0)

`messages` (required, roles `system | user | assistant | tool`, text parts only; only
assistant messages may carry `reasoning` parts to replay a prior thinking turn),
`tools` (max 128, unique names, `input_schema` with `type: "object"`), `tool_choice`
(`auto | none | required | {name}`), `max_output_tokens` (1..1_000_000),
`model` (optional hard catalog pin), `affinity` (soft catalog preference, tried first when
capable), `needs` (`tool_calling`), `stream` (bool),
`deadline_ms` (1..3_600_000, default 30_000), `idempotency_key`, `extensions` (must be
empty in this slice — non-empty is rejected with `invalid_request`).

Unknown fields and non-text content parts are rejected with `invalid_request`. Tool
declarations are caller-supplied; the center never executes tools.

Protocol fidelity: each codec maps a parameter onto its documented wire field or rejects
it with `invalid_request` (`details.field` names it). Anthropic Messages refuses
`temperature`/`top_p`/`seed` and `json_object`, maps `stop` to `stop_sequences` and
`json_schema` to `output_config.format`; OpenAI Responses refuses `seed`/`stop` and maps
`response_format` to `text.format`; OpenAI Chat sends `max_completion_tokens` by default
(`LLM_CENTER_MAX_TOKENS_FIELD=max_tokens` for legacy gateways).

## Response

`message` (`content`, `tool_calls`, `reasoning`), `finish_reason`
(`stop | length | tool_calls | content_filter | cancelled | error`), `usage`
(`input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `source: provider |
estimated`), `cost` (`currency`, `amount` Decimal string, `price_version`), `binding`
(`provider`, `model`, `upstream_model`, `revision`, `price_version`, `affinity` echo),
`fallback` (attempted bindings that did not serve, at most two), `trace_id`.

Reasoning parts: `text` (may be empty for an opaque-only segment), `signature` (opaque
provider token echoed back verbatim) and `provider_data` (opaque provider round-trip slot,
never interpreted by the center). Reasoning text is redacted like text content on
retention; signature and provider data are kept verbatim.

## Routing and fallback

Before any output, a failed attempt may try the next eligible catalog candidate: one
attempt plus at most two fallbacks. Retryable: `rate_limited`, `upstream_timeout`,
`upstream_unavailable` while budget remains; `context_length_exceeded` only to a candidate
whose context window fits the estimate. Never retried: `content_filtered`,
`quota_exceeded`, `deadline_exceeded`, `not_entitled`, `invalid_request`, `cancelled`.
After output there is no retry: the stream ends with a terminal `error` event.

## Metrics

`MetricsPort` (no-op default) counts requests, successes, errors by code and fallbacks, and
observes TTFT and total latency. `GET /metrics` (Prometheus text) exists only when
`LLM_CENTER_METRICS_ENABLED=true`; it requires `llm.metrics:read` unless
`LLM_CENTER_METRICS_PUBLIC=true`.

## Stream events (SSE `event:` name = JSON `type`)

`response_started`, `reasoning_delta` (`delta` text and/or opaque `signature`; precedes
the answer text of the same turn), `text_delta`, `tool_call_started`,
`tool_call_arguments_delta`, `tool_call_finished`, `usage`, `response_completed`, `error`
(terminal). The vocabulary is extended additively.

SSE endpoint: `POST /v1/chat/stream` with `stream: true`. Non-streaming action
`POST /v1/chat` rejects `stream: true`; MCP `llm_chat` is non-streaming only.

## Error codes

`invalid_request`, `context_length_exceeded`, `content_filtered` (422);
`rate_limited`, `quota_exceeded` (429, may carry `Retry-After` via `retry_after`);
`upstream_timeout`, `deadline_exceeded`, `cancelled` (408); `not_entitled` (403);
`upstream_unavailable` (503).

## Lightweight CLI

Entry: `python -m rhosocial.llm_center` or `llm-center-demo`. Single prompt args →
one request; no prompt args → interactive mode (`/help`, `/clear`, `/exit`, `/quit`).
Options: `--base-url`, `--model`, `--api-key-env`, `--system`, `--stream`, `--json`,
`--deadline-ms`, `--max-output-tokens`.

Env: `LLM_CENTER_PROVIDER_BASE_URL`, `LLM_CENTER_UPSTREAM_MODEL`,
`LLM_CENTER_PROVIDER_API_KEY` (defer to `--api-key-env` name for another variable),
`LLM_CENTER_INPUT_PRICE_PER_MILLION`, `LLM_CENTER_OUTPUT_PRICE_PER_MILLION`, etc.
The key is read from env only, never printed, never written to disk. The CLI has no DB and
bypasses center auth/quota/audit; it is a demo, not production.
