# tests/test_delegation.py

"""Delegated access: contracts, storage, REST, MCP and the one-time Web page."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from babel.messages.pofile import read_po
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.errors import NotFound
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.delegation import (
    DelegatedLinkCreateInput,
    DelegatedLinkIssued,
    DelegatedLinkQuery,
    DelegatedLinkView,
    DelegatedTokenInput,
    DelegatedUsageView,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.storage import (
    AsyncDelegatedLinkRecord,
    AsyncDelegatedLinkRepository,
    AsyncDelegatedUseRecord,
    AsyncRequestRecord,
    LlmStorageModule,
)
from rhosocial.llm_center.web.i18n import WebI18n

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"

PRINCIPALS = {
    "issuer": Principal("issuer-1", frozenset({Scopes.DELEGATED_CREATE}), issuer=ISSUER),
    "reader": Principal("reader-1", frozenset({Scopes.USAGE_READ}), issuer=ISSUER),
}


# ---- fixtures and fakes ------------------------------------------------------


class FakeChatProvider:
    """A provider that is never called by these tests but satisfies assembly."""

    async def complete(self, call: Any) -> Any:  # pragma: no cover - not called
        raise NotImplementedError

    async def stream(self, call: Any) -> AsyncIterator[Any]:  # pragma: no cover - not called
        raise NotImplementedError
        yield  # pragma: no cover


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


def make_config(**overrides: str) -> LlmCenterConfig:
    values = {
        "LLM_CENTER_WEB_ENABLED": "true",
        "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
        "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    }
    values.update(overrides)
    return LlmCenterConfig.from_env(values)


def build_app(
    *,
    storage: LlmStorageModule | None = None,
    config: LlmCenterConfig | None = None,
) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=config or make_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory(PRINCIPALS),
        storage=storage,
    )


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def create_input(**overrides: Any) -> DelegatedLinkCreateInput:
    values: dict[str, Any] = {
        "principal": PrincipalKey(issuer=ISSUER, subject="user-1", principal_type="user"),
        "scopes": (Scopes.USAGE_READ,),
        "purpose": "usage review",
    }
    values.update(overrides)
    return DelegatedLinkCreateInput(**values)


async def issue(storage: LlmStorageModule, **overrides: Any) -> DelegatedLinkIssued:
    return await AsyncDelegatedLinkRepository(storage).create(create_input(**overrides))


async def seed_request(
    storage: LlmStorageModule,
    *,
    subject: str = "user-1",
    input_tokens: int = 3,
    output_tokens: int = 2,
    cost: Decimal = Decimal("0.000007"),
) -> int:
    """Insert one request row of *subject* (the repository's own shape)."""
    async with storage.connection():
        record = AsyncRequestRecord(
            principal_issuer=ISSUER,
            principal_subject=subject,
            principal_type="user",
            principal_client_id="llm-center-web",
            trace_id=f"trace-{subject}",
            model_id="default",
            provider="openai",
            upstream_model="gpt-4o-mini",
            revision="1",
            price_version="v1",
            finish_reason="stop",
            status="succeeded",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_source="provider",
            cost_amount=cost,
            cost_currency="USD",
            latency_ms=10,
            ttft_ms=5,
        )
        await record.save()
        return int(record.id or 0)


async def expire_link(storage: LlmStorageModule, link_id: int) -> None:
    """Move one link's expiry into the past (no sleeping in tests)."""
    async with storage.connection():
        async with AsyncDelegatedLinkRecord.transaction():
            record = (
                await AsyncDelegatedLinkRecord.query()
                .where(AsyncDelegatedLinkRecord.c.id == link_id)
                .one()
            )
            assert record is not None
            record.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
                seconds=60
            )
            await record.save()


async def uses_of(storage: LlmStorageModule) -> list[AsyncDelegatedUseRecord]:
    async with storage.connection():
        return list(
            await AsyncDelegatedUseRecord.query().order_by(AsyncDelegatedUseRecord.c.id).all()
        )


async def links_of(storage: LlmStorageModule) -> list[AsyncDelegatedLinkRecord]:
    async with storage.connection():
        return list(await AsyncDelegatedLinkRecord.query().all())


# ---- contracts --------------------------------------------------------------


def test_create_input_accepts_the_allowlist() -> None:
    data = create_input(scopes=(Scopes.USAGE_READ, Scopes.MODELS_READ))
    assert data.scopes == (Scopes.USAGE_READ, Scopes.MODELS_READ)
    assert data.ttl_seconds == 600
    assert data.max_uses == 1


@pytest.mark.parametrize("scope", [Scopes.CONTENT_READ, Scopes.CONTENT_ADMIN])
def test_create_input_refuses_content_scopes(scope: str) -> None:
    with pytest.raises(ValidationError):
        create_input(scopes=(scope,))


@pytest.mark.parametrize("scope", [Scopes.CHAT_INVOKE, Scopes.DELEGATED_CREATE, "llm.unknown"])
def test_create_input_refuses_scopes_outside_the_allowlist(scope: str) -> None:
    with pytest.raises(ValidationError):
        create_input(scopes=(scope,))


@pytest.mark.parametrize(
    "overrides",
    [
        {"ttl_seconds": 59},
        {"ttl_seconds": 3601},
        {"max_uses": 0},
        {"max_uses": 11},
        {"scopes": ()},
        {"scopes": (Scopes.USAGE_READ, Scopes.USAGE_READ)},
        {"purpose": "  "},
    ],
)
def test_create_input_bounds(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        create_input(**overrides)


def test_token_input_minimum_length() -> None:
    with pytest.raises(ValidationError):
        DelegatedTokenInput(token="short")
    assert DelegatedTokenInput(token="x" * 20).token == "x" * 20


def test_views_never_declare_token_or_hash_fields() -> None:
    for model in (DelegatedLinkView, DelegatedUsageView):
        assert "token_hash" not in model.model_fields
        assert "token" not in model.model_fields


# ---- storage ----------------------------------------------------------------


async def test_create_stores_only_the_hash(storage: LlmStorageModule) -> None:
    issued = await issue(storage)
    assert issued.token
    assert issued.link.state == "active"
    assert issued.link.used_count == 0
    assert issued.link.scopes == (Scopes.USAGE_READ,)

    rows = await links_of(storage)
    assert len(rows) == 1
    assert rows[0].token_hash == hashlib.sha256(issued.token.encode()).hexdigest()
    assert issued.token not in json.dumps(issued.link.model_dump(mode="json"))
    for name in AsyncDelegatedLinkRecord.__annotations__:
        if name.startswith("__") or name == "c":
            continue
        assert issued.token not in str(getattr(rows[0], name, ""))


async def test_one_time_redemption_second_attempt_fails(storage: LlmStorageModule) -> None:
    issued = await issue(storage)
    repository = AsyncDelegatedLinkRepository(storage)

    first = await repository.redeem(issued.token, channel="rest")
    assert first.granted is True
    assert first.outcome == "ok"
    assert first.link is not None
    assert first.link.used_count == 1
    assert first.link.state == "exhausted"

    second = await repository.redeem(issued.token, channel="rest")
    assert second.granted is False
    assert second.outcome == "exhausted"
    assert second.link is None

    (row,) = await links_of(storage)
    assert row.used_count == 1
    assert sorted(use.outcome for use in await uses_of(storage)) == ["exhausted", "ok"]


async def test_expiry(storage: LlmStorageModule) -> None:
    issued = await issue(storage)
    repository = AsyncDelegatedLinkRepository(storage)
    too_late = datetime.now(timezone.utc) + timedelta(seconds=601)
    refused = await repository.redeem(issued.token, channel="web", now=too_late)
    assert refused.outcome == "expired"
    (row,) = await links_of(storage)
    assert row.used_count == 0


async def test_revocation(storage: LlmStorageModule) -> None:
    issued = await issue(storage)
    repository = AsyncDelegatedLinkRepository(storage)
    revoked = await repository.revoke(issued.link.id)
    assert revoked.state == "revoked"

    refused = await repository.redeem(issued.token, channel="mcp")
    assert refused.outcome == "revoked"
    (row,) = await links_of(storage)
    assert row.used_count == 0
    assert [use.outcome for use in await uses_of(storage)] == ["revoked"]


async def test_max_uses(storage: LlmStorageModule) -> None:
    issued = await issue(storage, max_uses=2)
    repository = AsyncDelegatedLinkRepository(storage)
    granted = await repository.redeem(issued.token, channel="rest")
    for expected in (1, 2):
        assert granted.granted is True
        assert granted.link is not None
        assert granted.link.used_count == expected
        granted = await repository.redeem(issued.token, channel="rest")
    assert granted.outcome == "exhausted"


async def test_unknown_token_is_refused_and_audited(storage: LlmStorageModule) -> None:
    repository = AsyncDelegatedLinkRepository(storage)
    result = await repository.redeem("z" * 43, channel="rest")
    assert result.granted is False
    assert result.outcome == "invalid"
    (use,) = await uses_of(storage)
    assert use.link_id is None
    assert use.outcome == "invalid"
    assert use.channel == "rest"


async def test_audit_rows_record_channel_outcome_and_actor(storage: LlmStorageModule) -> None:
    issued = await issue(storage, max_uses=2)
    repository = AsyncDelegatedLinkRepository(storage)
    actor = PrincipalKey(issuer=ISSUER, subject="mcp-client", principal_type="service")
    await repository.redeem(issued.token, channel="mcp", actor=actor)
    await repository.redeem(issued.token, channel="web")

    rows = await uses_of(storage)
    assert [(use.channel, use.outcome) for use in rows] == [("mcp", "ok"), ("web", "ok")]
    assert rows[0].actor_subject == "mcp-client"
    assert rows[0].actor_type == "service"
    assert rows[1].actor_subject == ""
    assert all(use.link_id == issued.link.id for use in rows)


async def test_list_returns_metadata_only(storage: LlmStorageModule) -> None:
    issued = await issue(storage)
    listing = await AsyncDelegatedLinkRepository(storage).list(DelegatedLinkQuery())
    assert listing.total == 1
    assert listing.links[0].id == issued.link.id
    assert issued.token not in json.dumps(listing.model_dump(mode="json"))


async def test_no_token_in_logs(
    storage: LlmStorageModule,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    issued = await issue(storage)
    repository = AsyncDelegatedLinkRepository(storage)
    await repository.redeem(issued.token, channel="rest")
    await repository.redeem(issued.token, channel="rest")
    await repository.redeem("w" * 43, channel="web")
    assert issued.token not in caplog.text
    assert "w" * 43 not in caplog.text


async def test_revoke_is_idempotent_and_missing_is_not_found(
    storage: LlmStorageModule,
) -> None:
    issued = await issue(storage)
    repository = AsyncDelegatedLinkRepository(storage)
    assert (await repository.revoke(issued.link.id)).state == "revoked"
    assert (await repository.revoke(issued.link.id)).state == "revoked"
    with pytest.raises(NotFound):
        await repository.revoke(issued.link.id + 1)


# ---- REST -------------------------------------------------------------------


async def test_rest_create_list_revoke_scope_matrix(storage: LlmStorageModule) -> None:
    client = TestClient(build_app(storage=storage).fastapi())
    body = create_input().model_dump(mode="json")

    assert client.post("/v1/admin/delegated-links", json=body).status_code == 401
    denied = client.post("/v1/admin/delegated-links", json=body, headers=auth("reader"))
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "forbidden"

    created = client.post("/v1/admin/delegated-links", json=body, headers=auth("issuer"))
    assert created.status_code == 200
    link_id = created.json()["link"]["id"]

    assert client.get("/v1/admin/delegated-links", headers=auth("reader")).status_code == 403
    listed = client.get("/v1/admin/delegated-links", headers=auth("issuer"))
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    revoke = f"/v1/admin/delegated-links/{link_id}/revoke"
    assert client.post(revoke, headers=auth("reader")).status_code == 403
    revoked = client.post(revoke, headers=auth("issuer"))
    assert revoked.status_code == 200
    assert revoked.json()["state"] == "revoked"
    assert client.post(revoke, headers=auth("issuer")).status_code == 200
    missing = client.post(f"/v1/admin/delegated-links/{link_id + 1}/revoke", headers=auth("issuer"))
    assert missing.status_code == 404


async def test_rest_create_returns_the_token_once_with_the_web_url(
    storage: LlmStorageModule,
) -> None:
    client = TestClient(build_app(storage=storage).fastapi())
    created = client.post(
        "/v1/admin/delegated-links",
        json=create_input().model_dump(mode="json"),
        headers=auth("issuer"),
    ).json()
    token = created["token"]
    assert token
    assert created["web_url"] == f"https://llm.example.test/delegated/{token}"
    assert "token_hash" not in created["link"]

    listing = client.get("/v1/admin/delegated-links", headers=auth("issuer")).text
    assert token not in listing


async def test_rest_delegated_usage_needs_no_bearer(storage: LlmStorageModule) -> None:
    request_id = await seed_request(storage)
    token = (await issue(storage)).token
    client = TestClient(build_app(storage=storage).fastapi())

    response = client.post("/v1/delegated/usage", json={"token": token})
    assert response.status_code == 200
    payload = response.json()
    assert payload["principal"]["subject"] == "user-1"
    assert payload["usage"]["requests"] == 1
    assert payload["requests"]["entries"][0]["request_id"] == request_id

    spent = client.post("/v1/delegated/usage", json={"token": token})
    assert spent.status_code == 403
    assert spent.json()["error"]["code"] == "not_entitled"
    assert spent.json()["error"]["details"]["reason"] == "exhausted"


async def test_rest_delegated_usage_unknown_token_is_invalid_request(
    storage: LlmStorageModule,
) -> None:
    client = TestClient(build_app(storage=storage).fastapi())
    response = client.post("/v1/delegated/usage", json={"token": "y" * 43})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert "y" * 43 not in response.text

    short = client.post("/v1/delegated/usage", json={"token": "short"})
    assert short.status_code == 422


async def test_rest_delegated_usage_expired_link(storage: LlmStorageModule) -> None:
    issued = await issue(storage)
    await expire_link(storage, issued.link.id)
    client = TestClient(build_app(storage=storage).fastapi())
    response = client.post("/v1/delegated/usage", json={"token": issued.token})
    assert response.status_code == 403
    assert response.json()["error"]["details"]["reason"] == "expired"


async def test_rest_delegated_usage_requires_the_usage_scope(
    storage: LlmStorageModule,
) -> None:
    issued = await issue(storage, scopes=(Scopes.MODELS_READ,))
    client = TestClient(build_app(storage=storage).fastapi())
    response = client.post("/v1/delegated/usage", json={"token": issued.token})
    assert response.status_code == 403
    assert response.json()["error"]["details"]["reason"] == "missing_scope"


def test_rest_delegated_usage_without_storage_is_unavailable() -> None:
    client = TestClient(build_app().fastapi())
    response = client.post("/v1/delegated/usage", json={"token": "x" * 43})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


# ---- MCP --------------------------------------------------------------------


async def test_mcp_delegated_usage_tool_is_the_delegated_credential(
    storage: LlmStorageModule,
) -> None:
    await seed_request(storage)
    issued = await issue(storage)
    app = build_app(storage=storage)
    server = app.mcp_server()
    tool = server._tool_manager._tools["llm_delegated_usage"]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.idempotent_hint is False

    # No MCP credential at all: the delegated token in the arguments suffices.
    payload = await tool.fn(token=issued.token)
    assert payload["principal"]["subject"] == "user-1"
    assert payload["usage"]["requests"] == 1

    # An MCP client identity is audited but changes nothing about authority.
    issued = await issue(storage)
    token = auth_context_var.set(
        AuthenticatedUser(AccessToken(token="t", client_id="agent", scopes=[]))
    )
    try:
        await tool.fn(token=issued.token)
    finally:
        auth_context_var.reset(token)
    rows = await uses_of(storage)
    assert rows[-1].actor_subject == "agent"

    with pytest.raises(ToolError) as caught:
        await tool.fn(token=issued.token)
    assert "not_entitled" in str(caught.value)


# ---- Web --------------------------------------------------------------------


async def test_web_page_shows_the_principal_usage_and_requests(
    storage: LlmStorageModule,
) -> None:
    request_id = await seed_request(storage)
    issued = await issue(storage)
    client = TestClient(build_app(storage=storage).fastapi())

    response = client.get(f"/delegated/{issued.token}")
    assert response.status_code == 200
    body = response.text
    assert "user-1" in body
    assert ISSUER in body
    assert f"#{request_id}" in body
    assert "Recent requests" in body
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Cache-Control"] == "no-store"

    again = client.get(f"/delegated/{issued.token}")
    assert again.status_code == 410
    assert again.headers["Referrer-Policy"] == "no-referrer"
    assert issued.token not in again.text


async def test_web_invalid_token_renders_the_terminal_page(
    storage: LlmStorageModule,
) -> None:
    client = TestClient(build_app(storage=storage).fastapi())
    response = client.get("/delegated/" + "q" * 43)
    assert response.status_code == 410
    assert "Delegated link unavailable" in response.text
    assert "invalid, expired, revoked or already used" in response.text
    assert "q" * 43 not in response.text
    assert "/login" in response.text  # the page chrome still offers a way in


def test_web_page_without_storage_is_unavailable() -> None:
    client = TestClient(build_app().fastapi())
    response = client.get("/delegated/" + "q" * 43)
    assert response.status_code == 503
    assert "service_unavailable" in response.text


def test_web_route_absent_when_web_is_disabled() -> None:
    app = build_app(config=LlmCenterConfig.from_env({}))
    client = TestClient(app.fastapi())
    assert client.get("/delegated/" + "q" * 43).status_code == 404


def test_new_msgids_are_translated_in_every_catalog() -> None:
    i18n = WebI18n.discover()
    msgids = (
        "Delegated access",
        "This read-only page was opened with a one-time delegated link. It shows one "
        "principal's usage and never any request content.",
        "Issuer",
        "Subject",
        "Type",
        "Usage summary",
        "Recent requests",
        "Delegated link unavailable",
        "This link is invalid, expired, revoked or already used.",
        "Ask the person who issued the link for a new one.",
    )
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        for msgid in msgids:
            assert msgid in entries, f"{code} misses {msgid!r}"
            assert entries[msgid].string, f"{code} leaves {msgid!r} untranslated"
