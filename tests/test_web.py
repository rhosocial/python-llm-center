# tests/test_web.py

"""Web surface: session codec, language negotiation, CSRF, pages, playground, content."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.admin import ProviderAccountInput
from rhosocial.llm_center.contracts.cost import CostCalculator
from rhosocial.llm_center.contracts.errors import UpstreamUnavailable
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey, PrincipalType
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.web.config_session import ConfigSessionCookieCodec
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import (
    IdentityError,
    KeycloakIdentityProvider,
    Pkce,
    WebIdentity,
)
from rhosocial.llm_center.web.routes import WebTemplates
from rhosocial.llm_center.web.session import (
    FixedClock,
    SessionCodec,
    SessionCookie,
    SignedCookie,
    WebSession,
)

WEB_KEY = "test-web-session-key-0123456789abcdef"
CONTENT_KEY = base64.b64encode(b"k" * 32).decode()
ISSUER = "https://id.example.test/realms/rhosocial"


# ---- fixtures and fakes ------------------------------------------------------


class FakeChatProvider:
    """A provider that answers deterministically and records its calls."""

    def __init__(
        self,
        *,
        text: str = "hello from the fake",
        error: Exception | None = None,
    ) -> None:
        self.text = text
        self.error = error
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text=self.text),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


class FakeIdentityProvider:
    """The page tests' identity provider: no network, canned identity."""

    def __init__(self, identity: WebIdentity) -> None:
        self.identity = identity
        self.authorization_calls: list[dict[str, Any]] = []
        self.exchanges: list[tuple[str, str, str]] = []

    async def authorization_url(
        self,
        *,
        state: str,
        nonce: str,
        code_challenge: str,
        max_age: int | None = None,
    ) -> str:
        self.authorization_calls.append(
            {
                "state": state,
                "nonce": nonce,
                "code_challenge": code_challenge,
                "max_age": max_age,
            }
        )
        return f"https://id.example.test/authorize?state={state}&nonce={nonce}"

    async def exchange(self, *, code: str, verifier: str, nonce: str) -> WebIdentity:
        self.exchanges.append((code, verifier, nonce))
        return self.identity


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "web.db"))),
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
        "LLM_CENTER_CONTENT_RETENTION": "both",
        "LLM_CENTER_CONTENT_KEYS": f"v1:{CONTENT_KEY}",
        "LLM_CENTER_CONTENT_ACTIVE_KEY": "v1",
    }
    values.update(overrides)
    return LlmCenterConfig.from_env(values)


def make_identity(
    *,
    subject: str = "user-1",
    scopes: frozenset[str] | set[str] = frozenset(),
    auth_time: datetime | None = None,
    principal_type: PrincipalType = "user",
    client_id: str = "llm-center-web",
) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        principal_type=principal_type,
        client_id=client_id,
        scopes=frozenset(scopes),
        auth_time=auth_time or datetime.now(timezone.utc),
    )


def make_session(
    identity: WebIdentity,
    *,
    scopes: frozenset[str] | set[str] | None = None,
    auth_age_seconds: int = 0,
    clock: FixedClock | None = None,
    language: str = "en",
) -> WebSession:
    moment = clock.now() if clock is not None else datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=frozenset(identity.scopes if scopes is None else scopes),
        issued_at=moment,
        auth_time=moment - timedelta(seconds=auth_age_seconds),
        csrf_token=CsrfProtector.issue(),
        language=language,
    )


def session_token(session: WebSession, *, codec: SessionCodec | None = None) -> str:
    return (codec or SessionCodec(SecretStr(WEB_KEY))).sign(session)


def build_app(
    *,
    identity_provider: FakeIdentityProvider | None = None,
    provider: FakeChatProvider | None = None,
    storage: LlmStorageModule | None = None,
    config: LlmCenterConfig | None = None,
) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=config or make_config(),
        provider=provider or FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
        web_identity=identity_provider,
    )


def signed_in_client(app: LlmCenterApp, session: WebSession) -> TestClient:
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, session_token(session))
    return client


def web_client(app: LlmCenterApp, *, https: bool = False) -> TestClient:
    """A client speaking https when a test needs Secure cookies to come back."""
    return TestClient(
        app.fastapi(),
        base_url="https://testserver" if https else "http://testserver",
    )


# ---- session codec ----------------------------------------------------------


def test_session_codec_round_trip() -> None:
    clock = FixedClock(datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc))
    codec = SessionCodec(SecretStr(WEB_KEY), max_age_seconds=600, clock=clock)
    session = make_session(make_identity(scopes={Scopes.CHAT_INVOKE}), clock=clock)
    token = codec.sign(session)
    assert codec.verify(token) == session


def test_session_codec_rejects_an_empty_key() -> None:
    with pytest.raises(ValueError):
        SessionCodec(SecretStr(""))


def test_session_codec_rejects_tampering() -> None:
    clock = FixedClock(datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc))
    codec = SessionCodec(SecretStr(WEB_KEY), max_age_seconds=600, clock=clock)
    token = codec.sign(make_session(make_identity(), clock=clock))
    version, stamp, body, signature = token.split(".")
    tampered = ("A" if signature[0] != "A" else "B") + signature[1:]
    assert codec.verify(".".join([version, stamp, body, tampered])) is None
    flipped = ("B" if body[0] != "B" else "C") + body[1:]
    assert codec.verify(".".join([version, stamp, flipped, signature])) is None
    assert codec.verify("not-a-cookie") is None
    assert codec.verify(None) is None


def test_session_codec_rejects_another_key() -> None:
    session = make_session(make_identity())
    token = session_token(session)
    other = SessionCodec(SecretStr("another-key-entirely-0123456789"))
    assert other.verify(token) is None


def test_session_codec_expiry() -> None:
    clock = FixedClock(datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc))
    codec = SessionCodec(SecretStr(WEB_KEY), max_age_seconds=600, clock=clock)
    token = codec.sign(make_session(make_identity(), clock=clock))
    clock.advance(599)
    assert codec.verify(token) is not None
    clock.advance(2)
    assert codec.verify(token) is None


def test_session_cookie_flags_follow_the_public_base_url() -> None:
    codec = SessionCodec(SecretStr(WEB_KEY))
    session = make_session(make_identity())
    secure = SessionCookie(codec, secure=True).set_header(session)
    assert "HttpOnly" in secure
    assert "SameSite=Lax" in secure
    assert "Secure" in secure
    assert f"Max-Age={codec.max_age_seconds}" in secure
    plain = SessionCookie(codec, secure=False).set_header(session)
    assert "Secure" not in plain
    assert "Max-Age=0" in SessionCookie(codec, secure=True).clear_header()
    assert SessionCookie.secure_for("https://llm.example.test") is True
    assert SessionCookie.secure_for("http://127.0.0.1:8000") is False
    assert SessionCookie.secure_for(None) is False


def test_the_web_cookie_names_are_deployment_values() -> None:
    """``LLM_CENTER_WEB_*_COOKIE`` renames the cookies; the defaults are unchanged."""
    default = make_config()

    assert default.web_session_cookie == "LLM_CENTER_WEB_SESSION"
    assert default.web_login_cookie == "LLM_CENTER_WEB_LOGIN"
    assert default.web_config_session_cookie == "LLM_CENTER_CONFIG_SESSION"

    overridden = make_config(
        LLM_CENTER_WEB_SESSION_COOKIE="tenant_session",
        LLM_CENTER_WEB_LOGIN_COOKIE="tenant_login",
        LLM_CENTER_WEB_CONFIG_SESSION_COOKIE="tenant_config_session",
    )

    assert overridden.web_session_cookie == "tenant_session"
    assert overridden.web_login_cookie == "tenant_login"
    assert overridden.web_config_session_cookie == "tenant_config_session"


def test_the_cookies_carry_the_configured_name_on_the_wire() -> None:
    configured = make_config(
        LLM_CENTER_WEB_SESSION_COOKIE="tenant_session",
        LLM_CENTER_WEB_CONFIG_SESSION_COOKIE="tenant_config_session",
    )
    session_cookie = SessionCookie(
        SessionCodec(SecretStr(WEB_KEY)), secure=False, name=configured.web_session_cookie
    )
    config_cookie = ConfigSessionCookieCodec(
        SignedCookie(SecretStr(WEB_KEY)),
        secure=False,
        name=configured.web_config_session_cookie,
    )

    assert session_cookie.clear_header().startswith("tenant_session=")
    assert config_cookie.clear_header().startswith("tenant_config_session=")
    assert SessionCookie(SessionCodec(SecretStr(WEB_KEY)), secure=False).name == SessionCookie.NAME
    assert (
        ConfigSessionCookieCodec(SignedCookie(SecretStr(WEB_KEY)), secure=False).name
        == ConfigSessionCookieCodec.NAME
    )


# ---- language negotiation ---------------------------------------------------


@pytest.mark.parametrize(
    ("cookie", "header", "expected"),
    [
        ("zh-TW", None, "zh-CN"),
        ("zh_Hant", "en", "zh-CN"),
        ("zh-HK", None, "zh-CN"),
        (None, "zh-Hant-TW", "zh-CN"),
        (None, "pt-BR", "es"),
        (None, "gl", "es"),
        (None, "ca-ES", "es"),
        (None, "uk-UA", "ru"),
        (None, "be", "ru"),
        (None, "fa-IR", "ar"),
        (None, "ur-PK", "ar"),
        (None, "de-DE", "en"),
        (None, "ja", "en"),
        (None, "fr-CA, en;q=0.5", "fr"),
        (None, "en;q=0.2, ru;q=0.9", "ru"),
        (None, "en;q=0, ru;q=0.9", "ru"),
        ("es", "fr", "es"),
        (None, None, "en"),
    ],
)
def test_language_negotiation(cookie: str | None, header: str | None, expected: str) -> None:
    i18n = WebI18n.discover()
    assert i18n.resolve(cookie=cookie, accept_language=header) == expected


def test_language_presentation_and_direction() -> None:
    i18n = WebI18n.discover()
    assert i18n.direction("ar") == "rtl"
    assert i18n.direction("zh-CN") == "ltr"
    assert i18n.html("ar") == {"lang": "ar", "dir": "rtl"}
    assert i18n.html("zh-TW") == {"lang": "zh-CN", "dir": "ltr"}
    tags = [tag for tag, _name in i18n.languages()]
    assert tags == ["en", "zh-CN", "ar", "fr", "ru", "es"]
    assert i18n.catalog("zh-TW") == "zh_CN"


# ---- templates --------------------------------------------------------------


def render_template(tag: str, template: str, **context: Any) -> str:
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    resolved = i18n.match(tag) or "en"
    defaults: dict[str, Any] = {
        "app_name": "LLM Center",
        "lang": resolved,
        "direction": i18n.direction(resolved),
        "languages": i18n.languages(),
        "session": None,
        "csrf_token": "",
        "path": "/",
        "static_prefix": "/static/web",
        "webui_base": "/static/webui",
        "admin_scopes": frozenset(),
        "error": None,
        "action_href": None,
        "action_label": None,
    }
    defaults.update(context)
    return templates.render(resolved, template, **defaults).body


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("en", "Model catalog"),
        ("zh-CN", "模型目录"),
        ("ar", "كتالوج النماذج"),
    ],
)
def test_models_page_renders_in_three_languages(tag: str, expected: str) -> None:
    body = render_template(tag, "models.html", models=())
    assert expected in body


def test_arabic_page_is_right_to_left() -> None:
    body = render_template("ar", "models.html", models=())
    assert 'dir="rtl"' in body
    assert 'lang="ar"' in body


def test_template_autoescapes_user_text() -> None:
    descriptor = make_config().catalog().models[0]
    hostile = descriptor.model_copy(update={"display_name": "<script>alert(1)</script>"})
    body = render_template("en", "models.html", models=(hostile,))
    assert "<script>alert(1)</script>" not in body
    assert "&lt;script&gt;" in body


# ---- application wiring -----------------------------------------------------


def test_web_is_off_by_default() -> None:
    config = LlmCenterConfig.from_env({})
    assert config.web_enabled is False
    app = LlmCenterApp.build(
        config=config,
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
    )
    client = TestClient(app.fastapi())
    assert client.get("/playground").status_code == 404
    assert client.get("/docs").status_code == 200


def test_api_docs_move_under_api_when_web_is_enabled() -> None:
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(make_identity())),
        make_session(make_identity()),
    )
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200
    portal = client.get("/docs", follow_redirects=False)
    assert portal.status_code == 200


def test_manifest_declares_the_web_surface() -> None:
    app = build_app(identity_provider=FakeIdentityProvider(make_identity()))
    mapping = app.manifest.to_mapping()
    assert "web" in mapping["capabilities"]["surfaces"]
    assert mapping["entry_points"]["web"] == "https://llm.example.test/"


def test_health_alias_is_served() -> None:
    client = TestClient(build_app().fastapi())
    response = client.get("/health")
    assert response.status_code == 200


def test_shared_webui_styles_are_local_by_default_and_configurable() -> None:
    identity = make_identity()
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(identity)),
        make_session(identity),
    )
    page = client.get("/")
    assert page.status_code == 200
    assert "/static/webui/tokens.css" in page.text
    assert "/static/webui/base.css" in page.text
    assert page.text.index("/static/webui/tokens.css") < page.text.index("/static/web/app.css")
    served = client.get("/static/webui/tokens.css")
    assert served.status_code == 200
    assert "--font-sans" in served.text
    assert "style-src 'self';" in page.headers["content-security-policy"]

    cdn = build_app(
        identity_provider=FakeIdentityProvider(identity),
        config=make_config(LLM_CENTER_WEB_ASSET_BASE_URL="https://cdn.example.test/webui/"),
    )
    page = signed_in_client(cdn, make_session(identity)).get("/")
    assert "https://cdn.example.test/webui/tokens.css" in page.text
    assert "https://cdn.example.test/webui/base.css" in page.text
    assert "/static/webui/tokens.css" not in page.text
    policy = page.headers["content-security-policy"]
    assert "style-src 'self' https://cdn.example.test;" in policy


# ---- login flow -------------------------------------------------------------


def test_login_and_callback_open_a_session() -> None:
    provider = FakeIdentityProvider(make_identity(scopes={Scopes.MODELS_READ}))
    client = web_client(build_app(identity_provider=provider), https=True)

    start = client.get("/login?next=%2Fmodels&max_age=0", follow_redirects=False)
    assert start.status_code == 303
    assert start.headers["location"].startswith("https://id.example.test/authorize")
    assert provider.authorization_calls[0]["max_age"] == 0

    state = provider.authorization_calls[0]["state"]
    done = client.get(f"/callback?code=abc&state={state}", follow_redirects=False)
    assert done.status_code == 303
    assert done.headers["location"] == "/models"
    assert len(provider.exchanges) == 1
    code, verifier, nonce = provider.exchanges[0]
    assert code == "abc"
    assert verifier
    assert nonce == provider.authorization_calls[0]["nonce"]
    assert client.get("/models").status_code == 200


def test_login_requires_an_identity_provider() -> None:
    client = TestClient(build_app().fastapi())
    response = client.get("/login")
    assert response.status_code == 503
    assert "not configured" in response.text


def test_callback_rejects_a_state_mismatch() -> None:
    provider = FakeIdentityProvider(make_identity())
    client = web_client(build_app(identity_provider=provider), https=True)
    client.get("/login", follow_redirects=False)
    response = client.get("/callback?code=abc&state=unknown", follow_redirects=False)
    assert response.status_code == 400
    assert provider.exchanges == []


def test_callback_without_the_login_cookie_is_rejected() -> None:
    client = TestClient(
        build_app(identity_provider=FakeIdentityProvider(make_identity())).fastapi()
    )
    response = client.get("/callback?code=abc&state=x", follow_redirects=False)
    assert response.status_code == 400


def test_language_switch_sets_the_cookie() -> None:
    client = TestClient(build_app().fastapi())
    response = client.get("/language?lang=zh-TW&next=%2Fmodels", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/models"
    assert client.cookies.get(WebI18n.LANGUAGE_COOKIE) == "zh-CN"
    hostile = client.get("/language?lang=en&next=%2F%2Fevil.example", follow_redirects=False)
    assert hostile.headers["location"] == "/"


# ---- authorization matrix ---------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["/", "/models", "/docs", "/playground", "/admin", "/admin/providers", "/admin/permissions"],
)
def test_anonymous_pages_redirect_to_login(path: str) -> None:
    client = TestClient(
        build_app(identity_provider=FakeIdentityProvider(make_identity())).fastapi()
    )
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login?next=")


@pytest.mark.parametrize(
    ("path", "scope", "expected"),
    [
        ("/", None, 200),
        ("/docs", None, 200),
        ("/models", None, 403),
        ("/models", Scopes.MODELS_READ, 200),
        ("/playground", None, 403),
        ("/playground", Scopes.CHAT_INVOKE, 200),
        ("/admin", None, 403),
        ("/admin", Scopes.PROVIDERS_READ, 200),
        ("/admin/content/1", None, 403),
    ],
)
def test_page_authorization_matrix(path: str, scope: str | None, expected: int) -> None:
    identity = make_identity()
    app = build_app(identity_provider=FakeIdentityProvider(identity))
    session = make_session(identity, scopes={scope} if scope else set())
    client = signed_in_client(app, session)
    assert client.get(path).status_code == expected


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (None, 403),
        (Scopes.CHAT_INVOKE, 403),
        (Scopes.PROVIDERS_READ, 200),
        (Scopes.USAGE_READ, 200),
    ],
)
def test_permissions_page_uses_the_same_admin_gate(scope: str | None, expected: int) -> None:
    identity = make_identity()
    app = build_app(identity_provider=FakeIdentityProvider(identity))
    client = signed_in_client(app, make_session(identity, scopes={scope} if scope else set()))
    response = client.get("/admin/permissions")
    assert response.status_code == expected
    if expected == 200:
        assert "Who may view this page:" in response.text


def test_forbidden_page_renders_the_scope() -> None:
    identity = make_identity()
    app = build_app(identity_provider=FakeIdentityProvider(identity))
    client = signed_in_client(app, make_session(identity))
    response = client.get("/models")
    assert response.status_code == 403
    assert "forbidden" in response.text
    assert Scopes.MODELS_READ in response.text


# ---- CSRF -------------------------------------------------------------------


def test_csrf_is_required_on_every_post() -> None:
    identity = make_identity(scopes={Scopes.CHAT_INVOKE})
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(identity)), make_session(identity)
    )
    missing = client.post("/playground/chat", data={"message": "hi"})
    assert missing.status_code == 403
    assert "csrf_rejected" in missing.text
    wrong = client.post(
        "/playground/chat",
        data={"message": "hi", "csrf_token": "x" * 32},
    )
    assert wrong.status_code == 403


def test_logout_checks_csrf_and_clears_the_cookie() -> None:
    identity = make_identity()
    session = make_session(identity)
    client = signed_in_client(build_app(identity_provider=FakeIdentityProvider(identity)), session)
    assert client.post("/logout").status_code == 403
    response = client.post(
        "/logout",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert any("Max-Age=0" in value for value in response.headers.get_list("set-cookie"))


# ---- playground -------------------------------------------------------------


def test_playground_chat_calls_the_service() -> None:
    identity = make_identity(scopes={Scopes.CHAT_INVOKE})
    provider = FakeChatProvider(text="the fake answer")
    session = make_session(identity)
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(identity), provider=provider),
        session,
    )
    response = client.post(
        "/playground/chat",
        data={"message": "explain CAP", "csrf_token": session.csrf_token},
    )
    assert response.status_code == 200
    assert "the fake answer" in response.text
    assert len(provider.calls) == 1
    sent = provider.calls[0].request
    assert sent.messages[0].content[0].text == "explain CAP"


def test_playground_reports_a_normalized_error() -> None:
    identity = make_identity(scopes={Scopes.CHAT_INVOKE})
    provider = FakeChatProvider(error=UpstreamUnavailable("provider is down"))
    session = make_session(identity)
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(identity), provider=provider),
        session,
    )
    response = client.post(
        "/playground/chat",
        data={"message": "hi", "csrf_token": session.csrf_token},
    )
    assert response.status_code == 200
    assert "upstream_unavailable" in response.text
    assert "provider is down" in response.text


def test_playground_requires_a_message() -> None:
    identity = make_identity(scopes={Scopes.CHAT_INVOKE})
    session = make_session(identity)
    client = signed_in_client(build_app(identity_provider=FakeIdentityProvider(identity)), session)
    response = client.post(
        "/playground/chat",
        data={"message": "   ", "csrf_token": session.csrf_token},
    )
    assert response.status_code == 200
    assert "invalid_request" in response.text


# ---- admin pages ------------------------------------------------------------


async def test_admin_provider_accounts_page(storage: LlmStorageModule) -> None:
    identity = make_identity(scopes={Scopes.PROVIDERS_READ})
    app = build_app(
        identity_provider=FakeIdentityProvider(identity),
        storage=storage,
    )
    assert app.catalog_repository is not None
    await app.catalog_repository.upsert_provider_account(
        ProviderAccountInput(
            provider="openai",
            base_url="https://api.example/v1",
            key_reference="kms://llm/openai/primary",
            key_fingerprint="sha256:abcd",
            key_version="3",
        )
    )
    client = signed_in_client(app, make_session(identity))
    response = client.get("/admin/providers")
    assert response.status_code == 200
    assert "openai" in response.text
    assert "sha256:abcd" in response.text
    assert "kms://llm/openai/primary" not in response.text


def test_admin_providers_without_storage_is_unavailable() -> None:
    identity = make_identity(scopes={Scopes.PROVIDERS_READ})
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(identity)), make_session(identity)
    )
    response = client.get("/admin/providers")
    assert response.status_code == 503
    assert "service_unavailable" in response.text


def test_admin_content_lookup_redirects() -> None:
    identity = make_identity(scopes={Scopes.CONTENT_READ})
    client = signed_in_client(
        build_app(identity_provider=FakeIdentityProvider(identity)),
        make_session(identity),
    )
    index = client.get("/admin")
    assert index.status_code == 200
    assert "Request id" in index.text
    response = client.get("/admin/content?request_id=7", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/admin/content/7"


# ---- content read with step-up ---------------------------------------------


def chat_request() -> ChatRequest:
    return ChatRequest.from_protocol_data(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "secret prompt"}]}]}
    )


def chat_response(request: ChatRequest, config: LlmCenterConfig) -> ChatResponse:
    selection = config.catalog().select(request)
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    return ChatResponse(
        message=AssistantMessage(content=(TextPart(text="secret answer"),)),
        finish_reason="stop",
        usage=usage,
        cost=CostCalculator.compute(usage, selection.descriptor.price),
        binding=selection.binding,
    )


async def test_content_read_requires_step_up_and_is_audited(
    storage: LlmStorageModule,
) -> None:
    config = make_config()
    owner = PrincipalKey(issuer=ISSUER, subject="user-1")
    app = build_app(
        identity_provider=FakeIdentityProvider(make_identity()),
        storage=storage,
        config=config,
    )
    assert app.content is not None
    request = chat_request()
    await app.content.store(
        11,
        owner,
        request=request,
        response=chat_response(request, config),
    )

    owner_identity = make_identity(subject="user-1", scopes={Scopes.CONTENT_READ})
    fresh = signed_in_client(
        app,
        make_session(owner_identity, auth_age_seconds=0),
    )
    allowed = fresh.get("/admin/content/11")
    assert allowed.status_code == 200
    assert "secret prompt" in allowed.text
    assert "secret answer" in allowed.text
    outcomes = [(entry.action, entry.outcome) for entry in await app.content.audit_entries()]
    assert ("read", "ok") in outcomes

    stale = signed_in_client(
        app,
        make_session(owner_identity, auth_age_seconds=config.web_step_up_seconds + 1),
    )
    refused = stale.get("/admin/content/11")
    assert refused.status_code == 403
    assert "step_up_required" in refused.text
    after = [(entry.action, entry.outcome) for entry in await app.content.audit_entries()]
    assert after == outcomes


async def test_content_read_is_principal_scoped(storage: LlmStorageModule) -> None:
    config = make_config()
    owner = PrincipalKey(issuer=ISSUER, subject="user-1")
    app = build_app(
        identity_provider=FakeIdentityProvider(make_identity()),
        storage=storage,
        config=config,
    )
    assert app.content is not None
    request = chat_request()
    await app.content.store(12, owner, request=request, response=chat_response(request, config))

    other = make_identity(subject="user-2", scopes={Scopes.CONTENT_READ})
    denied = signed_in_client(app, make_session(other)).get("/admin/content/12")
    assert denied.status_code == 403

    cross_admin = make_identity(
        subject="admin-1",
        scopes={Scopes.CONTENT_READ, Scopes.CONTENT_ADMIN},
    )
    allowed = signed_in_client(app, make_session(cross_admin)).get("/admin/content/12")
    assert allowed.status_code == 200
    assert "secret prompt" in allowed.text


async def test_content_read_principal_filter_needs_admin(storage: LlmStorageModule) -> None:
    config = make_config()
    owner = PrincipalKey(issuer=ISSUER, subject="user-1")
    app = build_app(
        identity_provider=FakeIdentityProvider(make_identity()),
        storage=storage,
        config=config,
    )
    assert app.content is not None
    request = chat_request()
    await app.content.store(13, owner, request=request, response=chat_response(request, config))

    plain = make_identity(subject="user-2", scopes={Scopes.CONTENT_READ})
    refused = signed_in_client(app, make_session(plain)).get(
        "/admin/content/13?principal_subject=user-1"
    )
    assert refused.status_code == 403

    admin = make_identity(
        subject="admin-1",
        scopes={Scopes.CONTENT_READ, Scopes.CONTENT_ADMIN},
    )
    client = signed_in_client(app, make_session(admin))
    allowed = client.get("/admin/content/13?principal_subject=user-1")
    assert allowed.status_code == 200
    assert "secret prompt" in allowed.text
    assert client.get("/admin/content/13?principal_subject=user-9").status_code == 404


# ---- Keycloak provider over a mock transport --------------------------------


def rsa_material() -> tuple[bytes, dict[str, Any]]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    jwk: dict[str, Any] = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update({"kid": "test-key", "alg": "RS256", "use": "sig"})
    return private_pem, jwk


def keycloak_handler(
    private_pem: bytes,
    jwk: dict[str, Any],
    *,
    nonce: str = "nonce-1234",
) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": ISSUER,
                    "authorization_endpoint": f"{ISSUER}/protocol/openid-connect/auth",
                    "token_endpoint": f"{ISSUER}/protocol/openid-connect/token",
                    "jwks_uri": f"{ISSUER}/protocol/openid-connect/certs",
                },
            )
        if path.endswith("/protocol/openid-connect/certs"):
            return httpx.Response(200, json={"keys": [jwk]})
        if path.endswith("/protocol/openid-connect/token"):
            form = dict(httpx.QueryParams(request.content.decode()))
            assert form["code"] == "the-code"
            assert form["code_verifier"] == "the-verifier"
            moment = int(datetime.now(timezone.utc).timestamp())
            token = jwt.encode(
                {
                    "iss": ISSUER,
                    "aud": "llm-center-web",
                    "sub": "user-9",
                    "iat": moment,
                    "exp": moment + 300,
                    "auth_time": moment - 30,
                    "azp": "llm-center-web",
                    "scope": "openid llm.chat:invoke",
                    "nonce": nonce,
                    "principal_type": "user",
                },
                private_pem,
                algorithm="RS256",
                headers={"kid": "test-key"},
            )
            return httpx.Response(200, json={"id_token": token, "token_type": "Bearer"})
        return httpx.Response(404)

    return handler


async def test_keycloak_provider_discovers_exchanges_and_verifies() -> None:
    private_pem, jwk = rsa_material()
    client = httpx.AsyncClient(transport=httpx.MockTransport(keycloak_handler(private_pem, jwk)))
    try:
        provider = KeycloakIdentityProvider(
            issuer=ISSUER,
            client_id="llm-center-web",
            client_secret=SecretStr(""),
            redirect_uri="https://llm.example.test/callback",
            client=client,
        )
        url = await provider.authorization_url(
            state="s" * 20,
            nonce="n" * 20,
            code_challenge="the-challenge",
            max_age=0,
        )
        assert url.startswith(f"{ISSUER}/protocol/openid-connect/auth?")
        assert "code_challenge=the-challenge" in url
        assert "code_challenge_method=S256" in url
        assert "max_age=0" in url
        identity = await provider.exchange(
            code="the-code",
            verifier="the-verifier",
            nonce="nonce-1234",
        )
        assert identity.subject == "user-9"
        assert identity.client_id == "llm-center-web"
        assert identity.scopes == frozenset({"openid", "llm.chat:invoke"})
        assert identity.principal_key().subject == "user-9"
    finally:
        await client.aclose()


async def test_keycloak_provider_rejects_a_nonce_mismatch() -> None:
    private_pem, jwk = rsa_material()
    client = httpx.AsyncClient(transport=httpx.MockTransport(keycloak_handler(private_pem, jwk)))
    try:
        provider = KeycloakIdentityProvider(
            issuer=ISSUER,
            client_id="llm-center-web",
            client_secret=SecretStr(""),
            redirect_uri="https://llm.example.test/callback",
            client=client,
        )
        with pytest.raises(IdentityError):
            await provider.exchange(
                code="the-code",
                verifier="the-verifier",
                nonce="a-different-nonce",
            )
    finally:
        await client.aclose()


def test_pkce_challenge_is_s256() -> None:
    pkce = Pkce("a-verifier-long-enough")
    digest = hashlib.sha256(pkce.verifier.encode("ascii")).digest()
    expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    assert pkce.challenge == expected
    assert pkce.method == "S256"
