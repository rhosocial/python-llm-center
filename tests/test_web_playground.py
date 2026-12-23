# tests/test_web_playground.py

"""The simulated playground page: authorization, CSRF, scripts and rendering."""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.models import AssistantMessage, TextPart, Usage
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
SIMULATE = "/playground/simulate"


class RecordingChatProvider:
    """A provider that records calls; the simulation must never reach it."""

    def __init__(self) -> None:
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="real provider answer"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=1, output_tokens=1, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        yield ProviderTextDelta(text="real provider answer")
        yield ProviderFinished(finish_reason="stop")


def make_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
        }
    )


def make_identity(*, scopes: frozenset[str] | set[str] = frozenset()) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject="user-1",
        client_id="llm-center-web",
        scopes=frozenset(scopes),
        auth_time=datetime.now(timezone.utc),
    )


def make_session(identity: WebIdentity) -> WebSession:
    moment = datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=identity.scopes,
        issued_at=moment,
        auth_time=moment - timedelta(seconds=0),
        csrf_token=CsrfProtector.issue(),
        language="en",
    )


def build_app(provider: RecordingChatProvider | None = None) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=make_config(),
        provider=provider or RecordingChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
    )


def signed_in_client(app: LlmCenterApp, session: WebSession) -> TestClient:
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client


def simulate(
    client: TestClient,
    session: WebSession,
    *,
    message: str = "Show me the demo",
    script: str = "answer",
    csrf: str | None = None,
) -> httpx.Response:
    return client.post(
        SIMULATE,
        data={
            "message": message,
            "script": script,
            "csrf_token": session.csrf_token if csrf is None else csrf,
        },
    )


def chat_client(
    *, scopes: frozenset[str] | set[str] | None = None
) -> tuple[TestClient, WebSession, RecordingChatProvider]:
    """A signed-in client for the simulation, with a recording provider."""
    identity = make_identity(scopes={Scopes.CHAT_INVOKE} if scopes is None else scopes)
    session = make_session(identity)
    provider = RecordingChatProvider()
    return signed_in_client(build_app(provider), session), session, provider


# ---- authorization ----------------------------------------------------------


@pytest.mark.parametrize("method", ["get", "post"])
def test_anonymous_visitor_is_sent_to_login(method: str) -> None:
    client = TestClient(build_app().fastapi())
    response = getattr(client, method)(SIMULATE, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login?next=")


@pytest.mark.parametrize("method", ["get", "post"])
def test_chat_scope_is_required(method: str) -> None:
    identity = make_identity()
    client = signed_in_client(build_app(), make_session(identity))
    response = getattr(client, method)(SIMULATE)
    assert response.status_code == 403
    assert Scopes.CHAT_INVOKE in response.text


# ---- GET form ---------------------------------------------------------------


def test_get_renders_the_form_and_the_scripts() -> None:
    client, session, _provider = chat_client()
    response = client.get(SIMULATE)
    assert response.status_code == 200
    assert f'action="{SIMULATE}"' in response.text
    assert f'value="{session.csrf_token}"' in response.text
    for script in ("answer", "tool", "error"):
        assert f'value="{script}"' in response.text
    assert "Plain answer" in response.text
    assert "Tool call" in response.text
    assert "A failed turn" in response.text


def test_page_is_translated_by_the_language_cookie() -> None:
    client, _session, _provider = chat_client()
    client.cookies.set(WebI18n.LANGUAGE_COOKIE, "zh-CN")
    response = client.get(SIMULATE)
    assert response.status_code == 200
    assert "演练场模拟器" in response.text
    assert "普通回答" in response.text
    assert 'lang="zh-CN"' in response.text


# ---- POST scripts -----------------------------------------------------------


def test_plain_answer_script_renders_text_parts() -> None:
    client, session, provider = chat_client()
    response = simulate(client, session)
    assert response.status_code == 200
    assert "Hello! This answer comes from a scripted model" in response.text
    assert "assist-part--text" in response.text
    assert "assist-tool" not in response.text
    assert "Finish reason: stop" in response.text
    assert provider.calls == []


def test_tool_script_renders_the_tool_card() -> None:
    client, session, provider = chat_client()
    response = simulate(client, session, script="tool")
    assert response.status_code == 200
    assert "assist-part assist-tool" in response.text
    assert 'data-state="completed"' in response.text
    assert "weather" in response.text
    assert "Completed" in response.text
    assert "Weather lookup" in response.text
    assert "Paris: 21 °C, clear sky" in response.text
    assert "Finish reason: tool_calls" in response.text
    assert provider.calls == []


def test_error_script_renders_the_error_and_finish_reason() -> None:
    client, session, provider = chat_client()
    response = simulate(client, session, script="error")
    assert response.status_code == 200
    assert 'data-part="error"' in response.text
    assert "The scripted model failed: upstream unavailable." in response.text
    assert "Finish reason: error" in response.text
    assert provider.calls == []


# ---- CSRF and validation ----------------------------------------------------


def test_missing_csrf_token_is_rejected() -> None:
    client, session, _provider = chat_client()
    response = client.post(SIMULATE, data={"message": "hi", "script": "answer"})
    assert response.status_code == 403
    assert "csrf_rejected" in response.text
    assert "Hello! This answer comes from a scripted model" not in response.text


def test_wrong_csrf_token_is_rejected() -> None:
    client, session, _provider = chat_client()
    response = simulate(client, session, csrf="x" * 32)
    assert response.status_code == 403
    assert "csrf_rejected" in response.text


def test_blank_message_is_reported() -> None:
    client, session, _provider = chat_client()
    response = simulate(client, session, message="   ")
    assert response.status_code == 200
    assert "invalid_request" in response.text
    assert "Enter a message and choose one of the demo scripts." in response.text


def test_unknown_script_is_reported() -> None:
    client, session, _provider = chat_client()
    response = simulate(client, session, script="bogus")
    assert response.status_code == 200
    assert "invalid_request" in response.text


# ---- zero cost --------------------------------------------------------------


def test_simulation_opens_no_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    client, session, provider = chat_client()
    original_connect = socket.socket.connect

    def refuse(sock: socket.socket, address: Any, *args: Any, **kwargs: Any) -> Any:
        # The asyncio event loop creates its self-pipe over a loopback
        # socketpair; only connections leaving the machine are forbidden.
        host = address[0] if isinstance(address, tuple) else address
        if host in ("127.0.0.1", "::1", "localhost"):
            return original_connect(sock, address, *args, **kwargs)
        raise AssertionError("the simulation must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    response = simulate(client, session, script="tool")
    assert response.status_code == 200
    assert "assist-tool" in response.text
    assert provider.calls == []
