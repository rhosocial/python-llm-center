# tests/test_identity_trace.py

"""Local user provisioning and trace-context propagation.

Storage tests run the real repository on an in-process SQLite database; HTTP
tests drive the FastAPI app with a fake provider and a fake principal resolver,
never a real network or Keycloak.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.tracing import TraceContext
from rhosocial.llm_center.models import (
    AsyncLocalUserAuditRecord,
    AsyncLocalUserRecord,
    AsyncRequestRecord,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.storage import AsyncUserRepository, LlmStorageModule

ISSUER = "https://id.example"
PRINCIPALS = {
    "chat": Principal(
        "user-1",
        frozenset({"llm.chat:invoke"}),
        client_id="console",
        issuer=ISSUER,
    ),
}
PRINCIPAL = PrincipalKey(issuer=ISSUER, subject="user-1", client_id="console")
CHAT_BODY = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
MOMENT = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
TRACEPARENT_PATTERN = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
VALID_TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class FakeProvider:
    """A provider that answers deterministic text without any network."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls += 1
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls += 1
        yield ProviderTextDelta(text="hello")
        yield ProviderFinished(finish_reason="stop", usage=None)


def build_app(
    storage: LlmStorageModule | None = None,
    provider: FakeProvider | None = None,
) -> LlmCenterApp:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
            "LLM_CENTER_SSE_HEARTBEAT_SECONDS": "0",
        }
    )
    return LlmCenterApp.build(
        config=config,
        provider=provider or FakeProvider(),
        storage=storage,
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
    )


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "llm.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


# ---- trace context (no storage) --------------------------------------------


def test_traceparent_parsing_accepts_only_valid_w3c_values() -> None:
    parsed = TraceContext.parse_traceparent(VALID_TRACEPARENT)
    assert parsed is not None
    assert parsed.trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert parsed.span_id == "00f067aa0ba902b7"
    assert parsed.trace_flags == "01"

    for invalid in (
        None,
        "",
        "bogus",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
        "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "00-" + "0" * 32 + "-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-" + "0" * 16 + "-01",
        "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
    ):
        assert TraceContext.parse_traceparent(invalid) is None


def test_trace_context_continues_a_valid_traceparent() -> None:
    context = TraceContext.from_headers({"traceparent": VALID_TRACEPARENT, "x-request-id": "req-1"})
    assert context.trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert context.parent_span_id == "00f067aa0ba902b7"
    assert context.span_id != context.parent_span_id
    assert context.request_id == "req-1"
    assert context.legacy_trace_id() == context.trace_id
    match = TRACEPARENT_PATTERN.fullmatch(context.traceparent())
    assert match is not None
    assert match.group(1) == context.trace_id
    assert match.group(2) == context.span_id


def test_trace_context_ignores_an_invalid_traceparent() -> None:
    context = TraceContext.from_headers(
        {"traceparent": "not-a-traceparent", "x-request-id": "req-2"}
    )
    assert context.parent_span_id is None
    assert context.request_id == "req-2"
    assert context.legacy_trace_id() == "req-2"
    assert re.fullmatch(r"[0-9a-f]{32}", context.trace_id)
    assert re.fullmatch(r"[0-9a-f]{16}", context.span_id)


def test_trace_context_generates_ids_when_headers_are_absent() -> None:
    first = TraceContext.from_headers(None)
    second = TraceContext.from_headers({})
    assert first.request_id != second.request_id
    assert re.fullmatch(r"[0-9a-f]{32}", first.trace_id)
    assert re.fullmatch(r"[0-9a-f]{16}", first.span_id)
    assert first.legacy_trace_id() == first.request_id
    # The derivation is deterministic: the same request id resolves the same ids.
    again = TraceContext.from_headers({}, request_id=first.request_id)
    assert again.trace_id == first.trace_id
    assert again.span_id == first.span_id


def test_trace_context_child_keeps_the_trace_and_parents_here() -> None:
    parent = TraceContext.from_headers({"traceparent": VALID_TRACEPARENT})
    child = parent.child()
    assert child.trace_id == parent.trace_id
    assert child.parent_span_id == parent.span_id
    assert child.span_id != parent.span_id
    assert child.request_id != parent.request_id
    assert child.traceparent().startswith(f"00-{parent.trace_id}-")


def test_trace_context_rejects_non_w3c_fields() -> None:
    with pytest.raises(ValueError):
        TraceContext(trace_id="0" * 32, span_id="a" * 16, request_id="r")
    with pytest.raises(ValueError):
        TraceContext(trace_id="a" * 32, span_id="0" * 16, request_id="r")
    with pytest.raises(ValueError):
        TraceContext(trace_id="a" * 31, span_id="b" * 16, request_id="r")


# ---- local users (SQLite) ---------------------------------------------------


async def test_provision_creates_once_and_touches_last_seen(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncUserRepository(storage)
    first = await repository.provision(PRINCIPAL, now=MOMENT)
    assert first.id > 0
    assert first.status == "active"
    assert first.created_at == MOMENT
    assert first.last_seen_at == MOMENT

    later = MOMENT + timedelta(minutes=5)
    second = await repository.provision(PRINCIPAL, now=later)
    assert second.id == first.id
    assert second.created_at == MOMENT
    assert second.last_seen_at == later

    async with storage.connection():
        users = await AsyncLocalUserRecord.query().all()
        audits = await AsyncLocalUserAuditRecord.query().all()
    assert len(users) == 1
    ordered = sorted(audits, key=lambda row: int(row.id or 0))
    assert [row.action for row in ordered] == ["provisioned", "seen"]
    assert ordered[0].actor_issuer == ISSUER
    assert ordered[0].actor_subject == "user-1"
    assert ordered[0].actor_type == "user"


async def test_provision_is_race_safe_for_the_unique_key(storage: LlmStorageModule) -> None:
    repository = AsyncUserRepository(storage)
    views = await asyncio.gather(*(repository.provision(PRINCIPAL) for _ in range(5)))
    assert len({view.id for view in views}) == 1
    async with storage.connection():
        users = await AsyncLocalUserRecord.query().all()
        audits = await AsyncLocalUserAuditRecord.query().all()
    assert len(users) == 1
    actions = [row.action for row in audits]
    assert actions.count("provisioned") == 1
    assert actions.count("seen") == 4


async def test_disabled_user_is_never_re_enabled(storage: LlmStorageModule) -> None:
    repository = AsyncUserRepository(storage)
    user = await repository.provision(PRINCIPAL, now=MOMENT)
    disabled = await repository.disable(
        user.id,
        actor=PRINCIPAL,
        now=MOMENT + timedelta(minutes=1),
    )
    assert disabled is not None
    assert disabled.status == "disabled"

    again = await repository.provision(PRINCIPAL, now=MOMENT + timedelta(minutes=2))
    assert again.status == "disabled"
    assert again.last_seen_at == MOMENT + timedelta(minutes=2)

    second_disable = await repository.disable(user.id)
    assert second_disable is not None
    assert second_disable.status == "disabled"

    stored = await repository.get(user.id)
    assert stored is not None and stored.status == "disabled"
    assert await repository.get(999_999) is None

    async with storage.connection():
        audits = await AsyncLocalUserAuditRecord.query().all()
    assert [row.action for row in audits].count("disabled") == 1


# ---- request path ----------------------------------------------------------


async def test_rest_chat_provisions_the_user_and_records_the_call_chain(
    storage: LlmStorageModule,
) -> None:
    client = TestClient(build_app(storage).fastapi())
    response = client.post(
        "/v1/chat",
        headers={**auth("chat"), "x-request-id": "parent-1"},
        json=CHAT_BODY,
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "parent-1"
    assert TRACEPARENT_PATTERN.fullmatch(response.headers["traceparent"]) is not None

    async with storage.connection():
        users = await AsyncLocalUserRecord.query().all()
        requests = await AsyncRequestRecord.query().all()
    assert len(users) == 1
    assert users[0].issuer == ISSUER
    assert users[0].subject == "user-1"
    assert users[0].principal_type == "user"
    assert users[0].client_id == "console"
    assert len(requests) == 1
    assert requests[0].local_user_id == users[0].id
    assert requests[0].caller_app_id == "console"
    assert requests[0].parent_request_id == "parent-1"
    assert requests[0].trace_id == "parent-1"


async def test_sse_chat_provisions_the_user_and_records_the_call_chain(
    storage: LlmStorageModule,
) -> None:
    client = TestClient(build_app(storage).fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers={**auth("chat"), "x-request-id": "parent-2"},
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "parent-2"
    assert TRACEPARENT_PATTERN.fullmatch(response.headers["traceparent"]) is not None

    async with storage.connection():
        users = await AsyncLocalUserRecord.query().all()
        requests = await AsyncRequestRecord.query().all()
    assert len(users) == 1
    assert len(requests) == 1
    assert requests[0].local_user_id == users[0].id
    assert requests[0].caller_app_id == "console"
    assert requests[0].parent_request_id == "parent-2"


async def test_disabled_principal_is_refused_on_rest_and_sse(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncUserRepository(storage)
    user = await repository.provision(PRINCIPAL)
    await repository.disable(user.id)
    provider = FakeProvider()
    client = TestClient(build_app(storage, provider).fastapi())

    rest = client.post("/v1/chat", headers=auth("chat"), json=CHAT_BODY)
    assert rest.status_code == 403
    assert rest.json()["error"]["code"] == "not_entitled"
    assert rest.json()["error"]["details"]["reason"] == "user_disabled"

    stream = client.post(
        "/v1/chat/stream",
        headers=auth("chat"),
        json={**CHAT_BODY, "stream": True},
    )
    assert stream.status_code == 403
    assert stream.json()["error"]["code"] == "not_entitled"
    assert stream.json()["error"]["details"]["reason"] == "user_disabled"
    assert provider.calls == 0

    async with storage.connection():
        users = await AsyncLocalUserRecord.query().all()
    assert len(users) == 1
    assert users[0].status == "disabled"


def test_rest_and_sse_echo_the_request_id_and_traceparent() -> None:
    client = TestClient(build_app().fastapi())
    rest = client.post(
        "/v1/chat",
        headers={**auth("chat"), "x-request-id": "echo-1"},
        json=CHAT_BODY,
    )
    assert rest.status_code == 200
    assert rest.headers["x-request-id"] == "echo-1"
    assert TRACEPARENT_PATTERN.fullmatch(rest.headers["traceparent"]) is not None
    assert rest.json()["trace_id"] == "echo-1"

    stream = client.post(
        "/v1/chat/stream",
        headers={**auth("chat"), "x-request-id": "echo-2"},
        json={**CHAT_BODY, "stream": True},
    )
    assert stream.status_code == 200
    assert stream.headers["x-request-id"] == "echo-2"
    assert TRACEPARENT_PATTERN.fullmatch(stream.headers["traceparent"]) is not None


def test_valid_inbound_traceparent_is_continued() -> None:
    client = TestClient(build_app().fastapi())
    response = client.post(
        "/v1/chat",
        headers={**auth("chat"), "traceparent": VALID_TRACEPARENT},
        json=CHAT_BODY,
    )
    assert response.status_code == 200
    assert response.json()["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    echoed = TRACEPARENT_PATTERN.fullmatch(response.headers["traceparent"])
    assert echoed is not None
    assert echoed.group(1) == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert echoed.group(2) != "00f067aa0ba902b7"
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])


def test_invalid_traceparent_is_ignored_not_rejected() -> None:
    client = TestClient(build_app().fastapi())
    response = client.post(
        "/v1/chat",
        headers={**auth("chat"), "traceparent": "bogus", "x-request-id": "req-fallback"},
        json=CHAT_BODY,
    )
    assert response.status_code == 200
    assert response.json()["trace_id"] == "req-fallback"
    assert TRACEPARENT_PATTERN.fullmatch(response.headers["traceparent"]) is not None
