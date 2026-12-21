# tests/test_app.py

"""Agentplane application tests: REST, SSE, MCP, CLI shell, manifest and probes."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatResponse,
    EmbeddingsResponse,
    InputUsage,
    ModelCatalogResponse,
    TextPart,
    Usage,
)
from rhosocial.llm_center.providers.base import (
    EmbeddingsProviderCall,
    EmbeddingsProviderReply,
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)

CHAT_BODY: dict[str, Any] = {
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
}

PRINCIPALS = {
    "full": Principal("user-1", frozenset({"llm.chat:invoke", "llm.models:read"})),
    "models": Principal("user-2", frozenset({"llm.models:read"})),
    "chat": Principal("user-3", frozenset({"llm.chat:invoke"})),
    "none": Principal("user-4", frozenset()),
    "metrics": Principal("metrics-1", frozenset({"llm.metrics:read"})),
    "embeddings": Principal("user-5", frozenset({"llm.embeddings:invoke"})),
    "admin": Principal(
        "admin-1",
        frozenset(
            {
                "llm.providers:read",
                "llm.providers:admin",
                "llm.models:admin",
                "llm.usage:read",
                "llm.quota:admin",
                "llm.content:read",
                "llm.content:admin",
                "llm.evals:admin",
                "llm.evals:read",
            }
        ),
    ),
}


class FakeProvider:
    def __init__(
        self,
        *,
        reply: ProviderReply | None = None,
        deltas: tuple[ProviderDelta, ...] | None = None,
        error: Exception | None = None,
        error_after: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.reply = reply or ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )
        self.deltas = deltas
        self.error = error
        self.error_after = error_after
        self.delay = delay
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        if self.deltas is not None:
            for delta in self.deltas:
                yield delta
        if self.error_after is not None:
            raise self.error_after


class FakeEmbeddingsProvider:
    def __init__(
        self,
        *,
        reply: EmbeddingsProviderReply | None = None,
        error: Exception | None = None,
    ) -> None:
        self.reply = reply or EmbeddingsProviderReply(
            embeddings=((0.1, 0.2), (0.3, 0.4)),
            usage=InputUsage(input_tokens=6, source="provider"),
        )
        self.error = error
        self.calls: list[EmbeddingsProviderCall] = []

    async def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return self.reply


DEFAULT_DELTAS: tuple[ProviderDelta, ...] = (
    ProviderTextDelta(text="he"),
    ProviderTextDelta(text="llo"),
    ProviderFinished(
        finish_reason="stop",
        usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
    ),
)


def build_app(
    provider: FakeProvider | None = None,
    embeddings: FakeEmbeddingsProvider | None = None,
) -> LlmCenterApp:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
            "LLM_CENTER_EMBEDDINGS": "true",
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test/",
        }
    )
    return LlmCenterApp.build(
        config=config,
        provider=provider or FakeProvider(deltas=DEFAULT_DELTAS),
        embeddings_provider=embeddings or FakeEmbeddingsProvider(),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def build_metrics_app(*, public: bool) -> LlmCenterApp:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
            "LLM_CENTER_METRICS_ENABLED": "true",
            "LLM_CENTER_METRICS_PUBLIC": "true" if public else "false",
        }
    )
    return LlmCenterApp.build(
        config=config,
        provider=FakeProvider(deltas=DEFAULT_DELTAS),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        event_name = lines[0].split(": ", 1)[1]
        data = json.loads(lines[1].split(": ", 1)[1])
        events.append((event_name, data))
    return events


def test_rest_models_auth_and_scope() -> None:
    client = TestClient(build_app().fastapi())

    missing = client.get("/v1/models")
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"

    invalid = client.get("/v1/models", headers=auth("unknown-token"))
    assert invalid.status_code == 401

    forbidden = client.get("/v1/models", headers=auth("chat"))
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"

    allowed = client.get("/v1/models", headers=auth("models"))
    assert allowed.status_code == 200
    payload = ModelCatalogResponse.model_validate(allowed.json())
    assert payload.models[0].id == "default"
    assert payload.models[0].price.version == "v1"


def test_rest_chat_completion_and_cost() -> None:
    provider = FakeProvider()
    client = TestClient(build_app(provider).fastapi())
    response = client.post(
        "/v1/chat",
        headers={**auth("chat"), "x-request-id": "req-123"},
        json=CHAT_BODY,
    )
    assert response.status_code == 200
    parsed = ChatResponse.model_validate(response.json())
    assert parsed.message.content[0].text == "hello"
    assert parsed.usage.source == "provider"
    assert str(parsed.cost.amount) == "0.000007"
    assert parsed.cost.price_version == "v1"
    assert parsed.binding.model == "default"
    assert len(provider.calls) == 1


def test_rest_chat_scope_and_validation_errors() -> None:
    client = TestClient(build_app().fastapi())
    forbidden = client.post("/v1/chat", headers=auth("models"), json=CHAT_BODY)
    assert forbidden.status_code == 403

    extended = client.post(
        "/v1/chat",
        headers=auth("chat"),
        json={**CHAT_BODY, "extensions": {"vendor": {"x": 1}}},
    )
    assert extended.status_code == 422
    error = extended.json()["error"]
    assert error["code"] == "invalid_request"
    assert error["details"]["errors"][0]["type"] == "value_error"

    unknown = client.post("/v1/chat", headers=auth("chat"), json={**CHAT_BODY, "unexpected": True})
    assert unknown.status_code == 422
    assert unknown.json()["error"]["code"] == "invalid_request"

    stream_flag = client.post("/v1/chat", headers=auth("chat"), json={**CHAT_BODY, "stream": True})
    assert stream_flag.status_code == 422
    assert stream_flag.json()["error"]["code"] == "invalid_request"


def test_rest_embeddings_auth_scope_and_result() -> None:
    provider = FakeEmbeddingsProvider()
    client = TestClient(build_app(embeddings=provider).fastapi())
    body: dict[str, Any] = {"input": ["alpha", "beta"], "dimensions": 2}

    missing = client.post("/v1/embeddings", json=body)
    assert missing.status_code == 401

    forbidden = client.post("/v1/embeddings", headers=auth("chat"), json=body)
    assert forbidden.status_code == 403

    response = client.post(
        "/v1/embeddings",
        headers={**auth("embeddings"), "x-request-id": "emb-123"},
        json=body,
    )
    assert response.status_code == 200
    parsed = EmbeddingsResponse.model_validate(response.json())
    assert parsed.embeddings == ((0.1, 0.2), (0.3, 0.4))
    assert parsed.usage.input_tokens == 6
    assert parsed.cost.amount == Decimal("0.000006")
    assert parsed.binding.model == "default"
    assert parsed.trace_id == "emb-123"
    assert len(provider.calls) == 1

    invalid = client.post("/v1/embeddings", headers=auth("embeddings"), json={"input": []})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "invalid_request"


def test_rest_chat_deadline_and_upstream_failure() -> None:
    slow = TestClient(build_app(FakeProvider(delay=0.02)).fastapi())
    deadline = slow.post(
        "/v1/chat",
        headers=auth("chat"),
        json={**CHAT_BODY, "deadline_ms": 5},
    )
    assert deadline.status_code == 408
    assert deadline.json()["error"]["code"] == "deadline_exceeded"

    from rhosocial.llm_center.contracts.errors import UpstreamUnavailable

    down = TestClient(build_app(FakeProvider(error=UpstreamUnavailable("down"))).fastapi())
    failed = down.post("/v1/chat", headers=auth("chat"), json=CHAT_BODY)
    assert failed.status_code == 503
    assert failed.json()["error"]["code"] == "upstream_unavailable"


def test_stream_endpoint_sse_sequence() -> None:
    provider = FakeProvider(deltas=DEFAULT_DELTAS)
    client = TestClient(build_app(provider).fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers={**auth("full"), "x-request-id": "req-stream"},
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "response_started",
        "text_delta",
        "text_delta",
        "usage",
        "response_completed",
    ]
    assert events[0][1]["binding"]["model"] == "default"
    assert events[0][1]["trace_id"] == "req-stream"
    assert events[1][1]["delta"] == "he"
    assert events[3][1]["usage"]["source"] == "provider"
    completed = events[4][1]["response"]
    assert completed["message"]["content"][0]["text"] == "hello"
    assert completed["cost"]["amount"] == "0.000007"
    assert len(provider.calls) == 1


def test_stream_endpoint_auth_and_validation_errors_are_json() -> None:
    client = TestClient(build_app().fastapi())
    body = {**CHAT_BODY, "stream": True}

    missing = client.post("/v1/chat/stream", json=body)
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"

    forbidden = client.post("/v1/chat/stream", headers=auth("models"), json=body)
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"

    invalid_json = client.post(
        "/v1/chat/stream",
        headers={**auth("chat"), "content-type": "application/json"},
        content=b"{not-json",
    )
    assert invalid_json.status_code == 422
    assert invalid_json.json()["error"]["code"] == "invalid_request"

    not_object = client.post(
        "/v1/chat/stream",
        headers={**auth("chat"), "content-type": "application/json"},
        content=b"[]",
    )
    assert not_object.status_code == 422

    extended = client.post(
        "/v1/chat/stream",
        headers=auth("chat"),
        json={**body, "extensions": {"x": 1}},
    )
    assert extended.status_code == 422
    assert extended.json()["error"]["code"] == "invalid_request"

    non_stream = client.post(
        "/v1/chat/stream",
        headers=auth("chat"),
        json={**CHAT_BODY, "stream": False},
    )
    assert non_stream.status_code == 422
    assert non_stream.json()["error"]["code"] == "invalid_request"


def test_stream_endpoint_pre_output_error_is_json() -> None:
    from rhosocial.llm_center.contracts.errors import UpstreamUnavailable

    client = TestClient(build_app(FakeProvider(error=UpstreamUnavailable("down"))).fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers=auth("chat"),
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "upstream_unavailable"


def test_stream_endpoint_filtered_finish_is_terminal_error_event() -> None:
    provider = FakeProvider(
        deltas=(
            ProviderTextDelta(text="partial"),
            ProviderFinished(finish_reason="content_filter", usage=None),
        )
    )
    client = TestClient(build_app(provider).fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers=auth("chat"),
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["error"]["code"] == "content_filtered"
    assert all(name != "response_completed" for name, _ in events)
    assert len(provider.calls) == 1


def test_metrics_route_is_absent_by_default() -> None:
    client = TestClient(build_app().fastapi())
    assert client.get("/metrics").status_code == 404


def test_metrics_route_public_snapshot() -> None:
    app = build_metrics_app(public=True)
    client = TestClient(app.fastapi())
    chat = client.post("/v1/chat", headers=auth("chat"), json=CHAT_BODY)
    assert chat.status_code == 200
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "llm_requests_total 1" in response.text
    assert "llm_successes_total 1" in response.text
    assert "llm_request_latency_seconds_count 1" in response.text


def test_metrics_route_requires_scope_when_not_public() -> None:
    client = TestClient(build_metrics_app(public=False).fastapi())
    assert client.get("/metrics").status_code == 401
    forbidden = client.get("/metrics", headers=auth("chat"))
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"
    allowed = client.get("/metrics", headers=auth("metrics"))
    assert allowed.status_code == 200


def test_manifest_and_probes() -> None:
    app = build_app()
    client = TestClient(app.fastapi())
    manifest = client.get("/.well-known/agent-app.json")
    assert manifest.status_code == 200
    payload = manifest.json()
    assert payload["app_id"] == "llm"
    assert payload["version"] == "1.0.0-dev1"
    assert payload["entry_points"]["rest"] == "https://llm.example.test/v1"
    assert payload["health"] == {
        "live": "https://llm.example.test/livez",
        "ready": "https://llm.example.test/readyz",
    }
    permissions = {item["name"] for item in payload["permissions"]}
    assert permissions == {
        "llm.chat:invoke",
        "llm.embeddings:invoke",
        "llm.models:read",
        "llm.providers:read",
        "llm.providers:admin",
        "llm.models:admin",
        "llm.usage:read",
        "llm.quota:admin",
        "llm.content:read",
        "llm.content:admin",
        "llm.metrics:read",
        "llm.evals:admin",
        "llm.evals:read",
        "llm.delegated:create",
    }
    assert payload["capabilities"]["embeddings"]["wire"] == "openai-compatible"
    assert payload["capabilities"]["rerank"]["wire"] is None
    assert payload["capabilities"]["evaluation_scores"]["storage"] == "llm_eval_scores"
    assert payload["identity"] == {
        "system": "agentplane",
        "audience": "llm-center",
        "principal_types": ["user", "service"],
    }

    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 200


async def test_mcp_tools_and_invocation() -> None:
    app = build_app()
    server = app.mcp_server()
    tools = server._tool_manager._tools
    assert set(tools) == {
        "llm_models_list",
        "llm_chat",
        "llm_embeddings",
        "llm_providers_upsert",
        "llm_providers_list",
        "llm_providers_get",
        "llm_providers_known",
        "llm_models_upsert",
        "llm_prices_upsert",
        "llm_usage_summary",
        "llm_evals_record",
        "llm_evals_summary",
        "llm_delegated_usage",
    }
    chat_tool = tools["llm_chat"]
    assert chat_tool.annotations is not None
    assert chat_tool.annotations.open_world_hint is True
    models_tool = tools["llm_models_list"]
    assert models_tool.annotations is not None
    assert models_tool.annotations.read_only_hint is True

    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="c", scopes=["llm.models:read"]))
    )
    try:
        listed = await models_tool.fn()
    finally:
        auth_context_var.reset(token)
    assert listed["models"][0]["id"] == "default"

    known_tool = tools["llm_providers_known"]
    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="c", scopes=["llm.providers:read"]))
    )
    try:
        known = await known_tool.fn()
    finally:
        auth_context_var.reset(token)
    assert known["providers"][-1]["id"] == "custom"
    assert known["providers"][-1]["protocols"] == [
        "openai_chat",
        "openai_responses",
        "anthropic_messages",
    ]

    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="c", scopes=["llm.chat:invoke"]))
    )
    try:
        result = await chat_tool.fn(**CHAT_BODY)
        assert result["message"]["content"][0]["text"] == "hello"
        with pytest.raises(ToolError) as caught:
            await chat_tool.fn(**{**CHAT_BODY, "extensions": {"x": 1}})
        assert "invalid_request" in str(caught.value)
        with pytest.raises(ToolError):
            await chat_tool.fn(**{**CHAT_BODY, "stream": True})
    finally:
        auth_context_var.reset(token)

    embeddings_tool = tools["llm_embeddings"]
    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="c", scopes=["llm.embeddings:invoke"]))
    )
    try:
        embedded = await embeddings_tool.fn(input=["alpha", "beta"])
        assert embedded["embeddings"] == [[0.1, 0.2], [0.3, 0.4]]
        assert embedded["usage"]["input_tokens"] == 6
    finally:
        auth_context_var.reset(token)

    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="c", scopes=["llm.chat:invoke"]))
    )
    try:
        with pytest.raises(ToolError) as caught:
            await embeddings_tool.fn(input=["alpha"])
        assert "forbidden" in str(caught.value)
    finally:
        auth_context_var.reset(token)

    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="c", scopes=[]))
    )
    try:
        with pytest.raises(ToolError) as caught:
            await models_tool.fn()
        assert "forbidden" in str(caught.value)
    finally:
        auth_context_var.reset(token)


def test_agentplane_cli_shell_models_list() -> None:
    app = build_app()
    out, err = io.StringIO(), io.StringIO()
    shell = app.cli_shell(out=out, err=err)
    code = shell.execute(["--token", "models", "models", "list", "--json"])
    assert code == 0, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["models"][0]["id"] == "default"

    denied_out, denied_err = io.StringIO(), io.StringIO()
    denied = app.cli_shell(out=denied_out, err=denied_err)
    assert denied.execute(["models", "list", "--json"]) == 3
    assert json.loads(denied_err.getvalue())["error"]["code"] == "unauthorized"

    scope_out, scope_err = io.StringIO(), io.StringIO()
    scoped = app.cli_shell(out=scope_out, err=scope_err)
    assert scoped.execute(["--token", "chat", "models", "list", "--json"]) == 3
    assert json.loads(scope_err.getvalue())["error"]["code"] == "forbidden"


def test_admin_routes_require_scope_and_storage() -> None:
    client = TestClient(build_app().fastapi())

    forbidden = client.get("/v1/admin/usage", headers=auth("models"))
    assert forbidden.status_code == 403

    unavailable = client.get("/v1/admin/usage", headers=auth("admin"))
    assert unavailable.status_code == 503
    assert unavailable.json()["error"]["code"] == "service_unavailable"

    content_forbidden = client.get("/v1/admin/content/1", headers=auth("models"))
    assert content_forbidden.status_code == 403
    content_unavailable = client.get("/v1/admin/content/1", headers=auth("admin"))
    assert content_unavailable.status_code == 503

    providers_forbidden = client.get("/v1/admin/provider-accounts", headers=auth("models"))
    assert providers_forbidden.status_code == 403
    providers_unavailable = client.get("/v1/admin/provider-accounts", headers=auth("admin"))
    assert providers_unavailable.status_code == 503
    provider_get_unavailable = client.get("/v1/admin/provider-accounts/1", headers=auth("admin"))
    assert provider_get_unavailable.status_code == 503
    disable_unavailable = client.post(
        "/v1/admin/provider-accounts/1/disable", headers=auth("admin")
    )
    assert disable_unavailable.status_code == 503
    delete_unavailable = client.delete("/v1/admin/provider-accounts/1", headers=auth("admin"))
    assert delete_unavailable.status_code == 503

    known_forbidden = client.get("/v1/admin/providers", headers=auth("models"))
    assert known_forbidden.status_code == 403
    known = client.get("/v1/admin/providers", headers=auth("admin"))
    assert known.status_code == 200
    assert known.json()["providers"][-1]["id"] == "custom"

    keys_forbidden = client.get("/v1/admin/provider-accounts/1/keys", headers=auth("models"))
    assert keys_forbidden.status_code == 403
    keys_unavailable = client.get("/v1/admin/provider-accounts/1/keys", headers=auth("admin"))
    assert keys_unavailable.status_code == 503

    quota_forbidden = client.post(
        "/v1/admin/quota-policies",
        headers=auth("models"),
        json={"issuer": "https://id.example", "limit_tokens": 10},
    )
    assert quota_forbidden.status_code == 403
    quota_unavailable = client.get("/v1/admin/quota-policies", headers=auth("admin"))
    assert quota_unavailable.status_code == 503

    account = client.post(
        "/v1/admin/provider-accounts",
        headers=auth("admin"),
        json={
            "provider": "openai",
            "base_url": "https://api.example/v1",
            "key_reference": "kms://llm/openai",
            "key_fingerprint": "sha256:abcd",
            "key_version": "1",
        },
    )
    assert account.status_code == 503


def test_eval_admin_routes_require_scope_and_storage() -> None:
    client = TestClient(build_app().fastapi())
    body: dict[str, Any] = {
        "request_id": 1,
        "metric_name": "faithfulness",
        "score": "0.75",
        "source": "human",
    }

    forbidden_record = client.post("/v1/admin/eval-scores", headers=auth("chat"), json=body)
    assert forbidden_record.status_code == 403

    unavailable_record = client.post("/v1/admin/eval-scores", headers=auth("admin"), json=body)
    assert unavailable_record.status_code == 503
    assert unavailable_record.json()["error"]["code"] == "service_unavailable"

    forbidden_summary = client.get("/v1/admin/eval-scores", headers=auth("chat"))
    assert forbidden_summary.status_code == 403

    unavailable_summary = client.get("/v1/admin/eval-scores", headers=auth("admin"))
    assert unavailable_summary.status_code == 503


def test_docs_can_be_disabled() -> None:
    default = TestClient(build_app().fastapi())
    assert default.get("/openapi.json").status_code == 200
    assert default.get("/docs").status_code == 200

    quiet = LlmCenterApp.build(
        config=LlmCenterConfig.from_env({"LLM_CENTER_DOCS_ENABLED": "false"}),
        provider=FakeProvider(deltas=DEFAULT_DELTAS),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )
    client = TestClient(quiet.fastapi())
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/docs").status_code == 404


def test_rate_limit_answers_429_with_retry_after() -> None:
    app = LlmCenterApp.build(
        config=LlmCenterConfig.from_env({"LLM_CENTER_RATE_LIMIT": "2/minute"}),
        provider=FakeProvider(deltas=DEFAULT_DELTAS),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )
    client = TestClient(app.fastapi())
    assert client.get("/v1/models", headers=auth("models")).status_code == 200
    assert client.get("/v1/models", headers=auth("models")).status_code == 200
    limited = client.get("/v1/models", headers=auth("models"))
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"
    assert limited.json()["error"]["code"] == "rate_limited"

    body = {**CHAT_BODY, "stream": True}
    for _ in range(2):
        assert client.post("/v1/chat/stream", headers=auth("chat"), json=body).status_code == 200
    sse_limited = client.post("/v1/chat/stream", headers=auth("chat"), json=body)
    assert sse_limited.status_code == 429
    assert sse_limited.headers["retry-after"] == "60"


def test_sse_accepts_idempotency_header() -> None:
    provider = FakeProvider(deltas=DEFAULT_DELTAS)
    client = TestClient(build_app(provider).fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers={**auth("chat"), "Idempotency-Key": "hdr-1"},
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 200
    assert provider.calls[0].request.idempotency_key == "hdr-1"

    conflict = client.post(
        "/v1/chat/stream",
        headers={**auth("chat"), "Idempotency-Key": "hdr-2"},
        json={**CHAT_BODY, "stream": True, "idempotency_key": "body-key"},
    )
    assert conflict.status_code == 422
    assert conflict.json()["error"]["code"] == "invalid_request"


def test_sse_heartbeat_keeps_the_stream_alive() -> None:
    class SlowProvider(FakeProvider):
        async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
            self.calls.append(call)
            yield ProviderTextDelta(text="a")
            await asyncio.sleep(0.1)
            yield ProviderTextDelta(text="b")
            yield ProviderFinished(finish_reason="stop", usage=None)

    app = LlmCenterApp.build(
        config=LlmCenterConfig.from_env({"LLM_CENTER_SSE_HEARTBEAT_SECONDS": "0.01"}),
        provider=SlowProvider(),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )
    client = TestClient(app.fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers=auth("chat"),
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 200
    assert ": keep-alive" in response.text
    assert "text_delta" in response.text


async def test_mcp_tool_annotations_match_action_effects() -> None:
    app = build_app()
    server = app.mcp_server()
    mounted = {
        mounted.spec.mcp.tool: mounted.spec
        for mounted in app.application.actions
        if mounted.spec.mcp is not None
    }
    tools = server._tool_manager._tools
    assert set(tools) <= set(mounted)
    for name, tool in tools.items():
        spec = mounted[name]
        annotations = tool.annotations
        assert annotations is not None, name
        expected_read_only = (
            spec.mcp.read_only_hint
            if spec.mcp is not None and spec.mcp.read_only_hint is not None
            else spec.effect == "read"
        )
        assert annotations.read_only_hint is expected_read_only, name
        expected_open_world = (
            spec.mcp.open_world_hint
            if spec.mcp is not None and spec.mcp.open_world_hint is not None
            else spec.effect == "external"
        )
        assert annotations.open_world_hint is expected_open_world, name
        assert annotations.idempotent_hint is spec.is_idempotent, name


def test_manifest_reflects_mounted_surfaces() -> None:
    app = build_app()
    surfaces = set(app.manifest.capabilities["surfaces"])
    mounted = {surface for mounted in app.application.actions for surface in mounted.spec.surfaces}
    assert surfaces == mounted | ({"web"} if app.config.web_enabled else set())

    web_app = LlmCenterApp.build(
        config=LlmCenterConfig.from_env({"LLM_CENTER_WEB_ENABLED": "true"}),
        provider=FakeProvider(deltas=DEFAULT_DELTAS),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )
    assert "web" in web_app.manifest.capabilities["surfaces"]


def test_manifest_doctor_is_consistent() -> None:
    from rhosocial.llm_center.app.manifest import ManifestDoctor

    app = build_app()
    report = ManifestDoctor.check(
        app.config,
        app.manifest,
        tuple(mounted.spec for mounted in app.application.actions),
    )
    assert report.ok is True
    assert report.exit_code == 0
    assert {check.name for check in report.checks} == {
        "app_id",
        "permissions_complete",
        "action_scopes_declared",
        "surfaces",
        "entry_points",
        "languages",
    }


def test_manifest_doctor_catches_mismatches() -> None:
    import dataclasses

    from rhosocial.llm_center.app.manifest import LlmCenterManifest, ManifestDoctor

    app = build_app()
    specs = tuple(mounted.spec for mounted in app.application.actions)

    bogus = dataclasses.replace(
        specs[0],
        id="bogus.action",
        scopes=frozenset({"zzz.bogus:read"}),
    )
    report = ManifestDoctor.check(app.config, app.manifest, (*specs, bogus))
    assert report.ok is False
    assert report.exit_code == 2
    failed = {check.name for check in report.checks if not check.ok}
    assert failed == {"action_scopes_declared"}

    web_manifest = LlmCenterManifest.build(
        LlmCenterConfig.from_env({"LLM_CENTER_WEB_ENABLED": "true"})
    )
    surface_report = ManifestDoctor.check(app.config, web_manifest, specs)
    assert surface_report.ok is False
    assert "surfaces" in {check.name for check in surface_report.checks if not check.ok}
