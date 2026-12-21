# tests/test_identity_system.py

"""Identity-system selection, the local adapter and mode exclusivity.

Every test here is offline: the local identity system is a fake provider, the
agentplane resolver is the in-memory directory, and storage runs on an
in-process SQLite database. No real rhosocial-user, Keycloak or network is
required.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.features.async_.access import AsyncAccessFeature
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.app.local_identity import LocalAccessTokenResolver
from rhosocial.llm_center.app.manifest import LlmCenterManifest
from rhosocial.llm_center.contracts.identity import (
    LOCAL_IDENTITY_ISSUER,
    LocalSessionIdentity,
    LocalTokenIdentity,
)
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.storage import (
    AsyncLocalUserRecord,
    AsyncRequestRecord,
    LlmStorageModule,
)

NOW = datetime.now(timezone.utc)
CHAT_BODY: dict[str, Any] = {
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
}
CSRF = "csrf-token-for-the-local-session"


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def csrf_hash(token: str = CSRF) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class FakeProvider:
    """A provider that answers deterministically without any network."""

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


class FakeLocalIdentityProvider:
    """The local identity seam without a database: canned sessions and tokens."""

    def __init__(
        self,
        *,
        sessions: dict[str, LocalSessionIdentity] | None = None,
        tokens: dict[str, LocalTokenIdentity] | None = None,
        user_scopes: dict[int, frozenset[str]] | None = None,
    ) -> None:
        self.sessions = dict(sessions or {})
        self.tokens = dict(tokens or {})
        self.user_scopes = dict(user_scopes or {})
        self.session_requests: list[str] = []
        self.token_requests: list[str] = []
        self.scope_requests: list[int] = []

    async def authenticate_session(self, raw_token: str) -> LocalSessionIdentity | None:
        self.session_requests.append(raw_token)
        return self.sessions.get(raw_token)

    async def authenticate_access_token(self, raw_token: str) -> LocalTokenIdentity | None:
        self.token_requests.append(raw_token)
        return self.tokens.get(raw_token)

    async def scopes_for_user(self, user_id: int) -> frozenset[str]:
        self.scope_requests.append(user_id)
        return self.user_scopes.get(user_id, frozenset())


def local_session(
    user_id: int = 7,
    *,
    elevated_until: datetime | None = None,
    created_at: datetime | None = None,
) -> LocalSessionIdentity:
    return LocalSessionIdentity(
        user_id=user_id,
        session_id=11,
        created_at=created_at or NOW,
        expires_at=NOW + timedelta(hours=1),
        elevated_until=elevated_until,
        csrf_hash=csrf_hash(),
    )


def local_token(
    user_id: int = 7,
    *,
    scopes: frozenset[str] | set[str] = frozenset({Scopes.MODELS_READ}),
    token_id: int = 3,
) -> LocalTokenIdentity:
    return LocalTokenIdentity(
        user_id=user_id,
        token_id=token_id,
        scopes=frozenset(scopes),
        expires_at=NOW + timedelta(hours=1),
    )


def make_config(**overrides: str) -> LlmCenterConfig:
    values = {
        "LLM_CENTER_IDENTITY_SYSTEM": "local",
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    }
    values.update(overrides)
    return LlmCenterConfig.from_env(values)


def build_local_app(
    provider: FakeLocalIdentityProvider,
    *,
    config: LlmCenterConfig | None = None,
    storage: LlmStorageModule | None = None,
) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=config or make_config(),
        provider=FakeProvider(),
        storage=storage,
        local_identity=provider,
    )


def build_web_app(
    provider: FakeLocalIdentityProvider,
    *,
    storage: LlmStorageModule | None = None,
) -> LlmCenterApp:
    # No LLM_CENTER_WEB_SESSION_KEY: the local identity system needs none.
    return build_local_app(
        provider,
        config=make_config(LLM_CENTER_WEB_ENABLED="true"),
        storage=storage,
    )


def web_client(app: LlmCenterApp, *, session: str | None = None) -> TestClient:
    client = TestClient(app.fastapi())
    if session is not None:
        client.cookies.set("RHOSOCIAL_SESSION", session)
        client.cookies.set("csrf_token", CSRF)
    return client


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "llm.db"))),
        schema=None,
    )
    try:
        await module.provision()
        yield module
    finally:
        await module.close()


# ---- configuration: one identity system per deployment ----------------------


def test_identity_system_defaults_to_agentplane() -> None:
    config = LlmCenterConfig.from_env({})
    assert config.identity_system == "agentplane"
    assert config.identity_database is not None
    assert config.identity_database.explicit is False


def test_local_identity_system_reads_its_database_block() -> None:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_IDENTITY_SYSTEM": "local",
            "LLM_CENTER_IDENTITY_DB_HOST": "identity.example",
            "LLM_CENTER_IDENTITY_DB_NAME": "user_dev",
            "LLM_CENTER_IDENTITY_DB_USERNAME": "reader",
            "LLM_CENTER_IDENTITY_DB_PASSWORD": "not-printed",
        }
    )
    assert config.identity_system == "local"
    assert config.identity_database is not None
    assert config.identity_database.explicit is True
    assert config.identity_database.postgres.host == "identity.example"
    assert config.identity_database.postgres.database == "user_dev"
    # Identity tables have no llm prefix: their starting schema is public.
    assert config.identity_database.postgres.schema_name == "public"


def test_local_identity_defaults_to_the_app_database() -> None:
    config = LlmCenterConfig.from_env(
        {"LLM_CENTER_IDENTITY_SYSTEM": "local", "LLM_CENTER_DB_HOST": "app.example"}
    )
    assert config.identity_database is not None
    assert config.identity_database.explicit is False
    assert config.identity_database.postgres.host == "app.example"


def test_local_mode_refuses_keycloak_configuration() -> None:
    with pytest.raises(ValidationError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "local",
                "LLM_CENTER_KEYCLOAK_ISSUER": "https://keycloak.example/realms/rhosocial",
            }
        )


def test_agentplane_mode_refuses_local_configuration() -> None:
    with pytest.raises(ValidationError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "agentplane",
                "LLM_CENTER_IDENTITY_DB_HOST": "identity.example",
                "LLM_CENTER_IDENTITY_DB_NAME": "user_dev",
                "LLM_CENTER_IDENTITY_DB_USERNAME": "reader",
            }
        )


def test_identity_connection_and_database_block_cannot_be_combined() -> None:
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "local",
                "LLM_CENTER_IDENTITY_CONNECTION": "connections.identity",
                "LLM_CENTER_IDENTITY_DB_HOST": "identity.example",
            }
        )


def test_incomplete_identity_database_block_is_refused() -> None:
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "local",
                "LLM_CENTER_IDENTITY_DB_HOST": "identity.example",
            }
        )


def test_unknown_identity_system_is_refused() -> None:
    with pytest.raises(ValidationError):
        LlmCenterConfig.from_env({"LLM_CENTER_IDENTITY_SYSTEM": "keycloak"})


def test_identity_system_is_immutable_deployment_state() -> None:
    config = make_config()
    with pytest.raises(ValidationError):
        config.identity_system = "agentplane"  # type: ignore[misc]


def test_local_provider_is_refused_in_agentplane_mode() -> None:
    with pytest.raises(ValueError):
        LlmCenterApp.build(
            config=LlmCenterConfig.from_env({}),
            provider=FakeProvider(),
            local_identity=FakeLocalIdentityProvider(),
        )


# ---- REST / MCP / SSE share one resolver seam --------------------------------


async def test_local_access_token_resolves_to_the_canonical_principal() -> None:
    provider = FakeLocalIdentityProvider(
        tokens={"opaque": local_token(user_id=42, scopes={Scopes.CHAT_INVOKE})}
    )
    resolver = LocalAccessTokenResolver(provider)
    principal = await resolver.resolve("opaque")
    assert principal is not None
    assert principal.subject == "42"
    assert principal.issuer == LOCAL_IDENTITY_ISSUER
    assert principal.scopes == frozenset({Scopes.CHAT_INVOKE})
    assert principal.claims["principal_type"] == "user"
    assert await resolver.resolve("unknown") is None


def test_one_resolver_serves_rest_mcp_and_sse() -> None:
    provider = FakeLocalIdentityProvider()
    app = build_local_app(provider)
    assert isinstance(app.resolver, LocalAccessTokenResolver)
    access = next(
        feature
        for feature in app.application.surfaces["api"].features
        if isinstance(feature, AsyncAccessFeature)
    )
    assert access.config.resolver is app.resolver


def test_rest_refuses_missing_unknown_and_unscoped_local_tokens() -> None:
    provider = FakeLocalIdentityProvider(
        tokens={
            "models": local_token(scopes={Scopes.MODELS_READ}),
            "chat": local_token(scopes={Scopes.CHAT_INVOKE}),
        }
    )
    client = TestClient(build_local_app(provider).fastapi())
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=auth("unknown")).status_code == 401
    assert client.get("/v1/models", headers=auth("chat")).status_code == 403
    assert client.get("/v1/models", headers=auth("models")).status_code == 200
    assert provider.token_requests == ["unknown", "chat", "models"]


def test_a_request_cannot_switch_the_identity_system() -> None:
    provider = FakeLocalIdentityProvider(
        tokens={"local-token": local_token(scopes={Scopes.MODELS_READ})}
    )
    client = TestClient(build_local_app(provider).fastapi())
    switched = client.get(
        "/v1/models",
        headers={**auth("local-token"), "X-Identity-System": "agentplane"},
    )
    assert switched.status_code == 200
    # And a Keycloak-shaped credential is still only checked by the local system.
    refused = client.get(
        "/v1/models",
        headers={**auth("keycloak-jwt"), "X-Identity-System": "local"},
    )
    assert refused.status_code == 401


async def test_sse_accepts_the_local_access_token(storage: LlmStorageModule) -> None:
    provider = FakeLocalIdentityProvider(
        tokens={"stream": local_token(user_id=9, scopes={Scopes.CHAT_INVOKE})}
    )
    app = build_local_app(provider, storage=storage)
    client = TestClient(app.fastapi())
    response = client.post(
        "/v1/chat/stream",
        headers=auth("stream"),
        json={**CHAT_BODY, "stream": True},
    )
    assert response.status_code == 200
    assert "text_delta" in response.text


async def test_local_principal_is_the_canonical_subject(storage: LlmStorageModule) -> None:
    provider = FakeLocalIdentityProvider(
        tokens={"machine": local_token(user_id=42, scopes={Scopes.CHAT_INVOKE})}
    )
    client = TestClient(build_local_app(provider, storage=storage).fastapi())
    response = client.post("/v1/chat", headers=auth("machine"), json=CHAT_BODY)
    assert response.status_code == 200
    async with storage.connection():
        users = await AsyncLocalUserRecord.query().all()
        requests = await AsyncRequestRecord.query().all()
    assert len(users) == 1
    assert users[0].issuer == LOCAL_IDENTITY_ISSUER
    assert users[0].subject == "42"
    assert len(requests) == 1
    assert requests[0].principal_issuer == LOCAL_IDENTITY_ISSUER
    assert requests[0].principal_subject == "42"
    assert requests[0].local_user_id == users[0].id


# ---- Web: trust the identity application's session ---------------------------


def test_local_web_has_no_second_login_flow() -> None:
    provider = FakeLocalIdentityProvider()
    client = TestClient(build_web_app(provider).fastapi())
    response = client.get("/login", follow_redirects=False)
    assert response.status_code == 401
    assert "location" not in response.headers
    assert "local identity application" in response.text


def test_local_web_requires_a_session_cookie() -> None:
    provider = FakeLocalIdentityProvider()
    client = TestClient(build_web_app(provider).fastapi(), follow_redirects=False)
    response = client.get("/models")
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login")
    assert provider.session_requests == []


def test_local_web_trusts_the_validated_session() -> None:
    provider = FakeLocalIdentityProvider(
        sessions={"browser": local_session(user_id=7)},
        user_scopes={7: frozenset({Scopes.MODELS_READ})},
    )
    client = web_client(build_web_app(provider), session="browser")
    response = client.get("/models")
    assert response.status_code == 200
    assert provider.session_requests == ["browser"]
    assert provider.scope_requests == [7]


def test_local_web_refuses_a_revoked_session() -> None:
    provider = FakeLocalIdentityProvider()  # the identity helper returns None
    client = web_client(build_web_app(provider), session="revoked")
    response = client.get("/models", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login")


def test_local_web_without_scope_is_forbidden() -> None:
    provider = FakeLocalIdentityProvider(
        sessions={"browser": local_session()},
        user_scopes={7: frozenset({Scopes.CHAT_INVOKE})},
    )
    client = web_client(build_web_app(provider), session="browser")
    assert client.get("/models").status_code == 403


def test_local_web_csrf_comes_from_the_identity_cookie() -> None:
    provider = FakeLocalIdentityProvider(
        sessions={"browser": local_session()},
        user_scopes={7: frozenset({Scopes.MODELS_READ})},
    )
    client = web_client(build_web_app(provider), session="browser")
    rejected = client.post("/logout", data={"csrf_token": "wrong-token"})
    assert rejected.status_code == 403
    assert "csrf_rejected" in rejected.text
    accepted = client.post("/logout", data={"csrf_token": CSRF}, follow_redirects=False)
    assert accepted.status_code == 303


def test_local_web_step_up_reads_elevated_until() -> None:
    provider = FakeLocalIdentityProvider(
        sessions={
            "fresh": local_session(elevated_until=NOW + timedelta(minutes=10)),
            "stale": local_session(elevated_until=NOW - timedelta(minutes=1)),
        },
        user_scopes={7: frozenset({Scopes.CONTENT_READ})},
    )
    app = build_web_app(provider)
    fresh = web_client(app, session="fresh").get("/admin/content/1")
    # Step-up passed; the content repository is simply not configured here.
    assert fresh.status_code == 503
    stale = web_client(app, session="stale").get("/admin/content/1")
    assert stale.status_code == 403
    assert "step_up_required" in stale.text


# ---- manifest ---------------------------------------------------------------


def test_manifest_identity_follows_the_selected_system() -> None:
    local = LlmCenterManifest.build(make_config())
    assert local.identity == {
        "system": "local",
        "issuer": LOCAL_IDENTITY_ISSUER,
        "principal_types": ["user"],
    }
    agentplane = LlmCenterManifest.build(LlmCenterConfig.from_env({}))
    assert agentplane.identity == {
        "system": "agentplane",
        "audience": "llm-center",
        "principal_types": ["user", "service"],
    }


def test_agentplane_resolver_stays_unchanged() -> None:
    app = LlmCenterApp.build(
        config=LlmCenterConfig.from_env({}),
        provider=FakeProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
    )
    assert app.local_identity is None
    assert app.resolver is not None
