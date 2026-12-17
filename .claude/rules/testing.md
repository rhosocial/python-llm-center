# Testing rules

- Local tests are targeted and bounded: each command must finish within 180 seconds.
  Never call real provider endpoints or real Keycloak; use fake providers and
  `httpx.MockTransport`.
- Current suite is fast (~3 s, 68 tests): `pytest tests -q`. Use file/node ids for focused
  iterations, e.g. `pytest tests/test_app.py -q`.
- Test layers:
  - `tests/test_contracts.py`: request/response model validation, explicit rejection of
    extensions/unknown fields/non-text parts, tool/role rules, error vocabulary, catalog
    selection and capability guards, Decimal cost/cached price, token estimation,
    deadline expiry.
  - `tests/test_codec.py`: OpenAI-compatible payload building, reply parsing, SSE decoder
    (text/tool calls/usage/DONE/errors), HTTP error mapping.
  - `tests/test_providers.py`: sync/async providers over `httpx.MockTransport` (headers,
    payload, SSE, timeout/HTTP errors, secret redaction).
  - `tests/test_services.py`: sync and async service selection/deadline/usage fallback/
    cost/stream event sequence/failure policy (no retry or reroute after output, single
    provider call on `content_filtered`), terminal error events after output vs raised
    errors before output.
  - `tests/test_app.py`: REST models/chat/stream auth and scope matrix, normalized JSON
    errors, SSE sequence and terminal error event, manifest/probes, MCP tools via
    auth contextvar + `ToolError` mapping, agentplane CLI shell.
  - `tests/test_lightweight_cli.py`: single prompt human/JSON/stream/NDJSON, interactive
    multi-turn history and commands, exit-code mapping, bad env, secret non-disclosure,
    settings from named env var and CLI overrides.
- Do not duplicate business-core assertions in protocol tests beyond what is needed to
  verify the adapter mapping.
- When adding a new protocol surface, core services must not change; otherwise the layering
  is broken.
