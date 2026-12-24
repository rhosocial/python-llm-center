# tests/test_playground_runs.py

"""Recorded simulator runs: storage, the save toggle, mode filters and replay."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import Role, TextPart, ToolCallPart
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.playground import (
    PlaygroundMessageDraft,
    PlaygroundSessionCreate,
    PlaygroundSessionMode,
    PlaygroundSessionQuery,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.playground import AsyncPlaygroundRepository
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")
SIMULATE = "/playground/simulate"
#: The link to a stored run, rendered after a saved simulation.
SESSION_LINK = re.compile(r"/playground/sessions/([0-9a-f-]{36})")


class FakeChatProvider:
    """A provider that answers deterministically; a simulation never calls it."""

    def __init__(self, text: str = "the fake answer") -> None:
        self.text = text
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        return ProviderReply(
            message=chat_contracts.AssistantMessage(
                content=(chat_contracts.TextPart(text=self.text),)
            ),
            finish_reason="stop",
            usage=chat_contracts.Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "runs.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
        }
    )


def signed_in_client(
    storage: LlmStorageModule,
    *,
    subject: str = "user-1",
) -> tuple[TestClient, WebSession]:
    """A Web client whose signed session is the verified principal of *subject*."""
    moment = datetime.now(timezone.utc)
    identity = WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=frozenset({Scopes.CHAT_INVOKE}),
        auth_time=moment,
    )
    session = WebSession(
        principal=identity.principal_key(),
        scopes=identity.scopes,
        issued_at=moment,
        auth_time=moment,
        csrf_token=CsrfProtector.issue(),
        language="en",
    )
    app = LlmCenterApp.build(
        config=web_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def simulate(
    client: TestClient,
    session: WebSession,
    *,
    message: str = "Show me the demo",
    script: str = "answer",
    discard: bool = False,
):
    data = {"message": message, "script": script, "csrf_token": session.csrf_token}
    if discard:
        data["discard"] = "1"
    return client.post(SIMULATE, data=data)


def stored_id(response) -> str:
    match = SESSION_LINK.search(response.text)
    assert match is not None, "the response carries no link to a stored run"
    return match.group(1)


def create_chat_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Chat session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


# ---- the stored run ---------------------------------------------------------


async def test_simulation_run_is_stored_with_its_tool_parts(
    storage: LlmStorageModule,
) -> None:
    client, session = signed_in_client(storage)
    response = simulate(client, session, script="tool")
    assert response.status_code == 200
    assert "View the stored run" in response.text

    page = await AsyncPlaygroundRepository(storage).page(stored_id(response), OWNER)
    assert page is not None
    assert page.session.mode is PlaygroundSessionMode.SIMULATE
    assert page.session.revision == 1
    assert page.session.title == "Show me the demo"
    assert [item.role for item in page.messages] == [Role.USER, Role.ASSISTANT]
    assert page.messages[0].parts[0].text == "Show me the demo"
    tool = next(part for part in page.messages[1].parts if isinstance(part, ToolCallPart))
    assert tool.state.value == "completed"
    assert tool.display is not None
    assert tool.display.preview == "Paris: 21 °C, clear sky"


async def test_simulation_error_is_stored_as_a_text_part(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage)
    response = simulate(client, session, script="error")
    assert response.status_code == 200

    page = await AsyncPlaygroundRepository(storage).page(stored_id(response), OWNER)
    assert page is not None
    texts = [part.text for part in page.messages[1].parts if isinstance(part, TextPart)]
    assert "The scripted model failed: upstream unavailable." in texts


async def test_do_not_save_toggle_writes_nothing(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage)
    response = simulate(client, session, discard=True)
    assert response.status_code == 200
    assert "This run was not saved." in response.text
    assert "View the stored run" not in response.text

    listing = await AsyncPlaygroundRepository(storage).list_sessions(
        OWNER, PlaygroundSessionQuery()
    )
    assert listing.total == 0


async def test_create_run_is_one_unit_of_work(storage: LlmStorageModule) -> None:
    repository = AsyncPlaygroundRepository(storage)
    appended = await repository.create_run(
        OWNER,
        PlaygroundSessionCreate(
            model="script:answer",
            mode=PlaygroundSessionMode.SIMULATE,
        ),
        (
            PlaygroundMessageDraft(role=Role.USER, parts=(TextPart(id="run-user", text="hello"),)),
            PlaygroundMessageDraft(
                role=Role.ASSISTANT, parts=(TextPart(id="run-answer", text="hi"),)
            ),
        ),
    )
    assert appended.session.mode is PlaygroundSessionMode.SIMULATE
    assert appended.session.title == "hello"
    assert appended.session.revision == 1
    assert [item.seq for item in appended.messages] == [0, 1]


# ---- mode filtering ---------------------------------------------------------


async def test_mode_filter_narrows_the_listing(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage)
    chat_id = create_chat_session(client, session)
    run_id = stored_id(simulate(client, session))

    repository = AsyncPlaygroundRepository(storage)
    chats = await repository.list_sessions(
        OWNER, PlaygroundSessionQuery(mode=PlaygroundSessionMode.CHAT)
    )
    runs = await repository.list_sessions(
        OWNER, PlaygroundSessionQuery(mode=PlaygroundSessionMode.SIMULATE)
    )
    everything = await repository.list_sessions(OWNER, PlaygroundSessionQuery())
    assert {item.id for item in chats.sessions} == {chat_id}
    assert {item.id for item in runs.sessions} == {run_id}
    assert everything.total == 2

    assert chat_id not in client.get("/playground/sessions?mode=simulate").text
    assert run_id in client.get("/playground/sessions?mode=simulate").text
    assert chat_id in client.get("/playground/sessions?mode=chat").text
    assert run_id not in client.get("/playground/sessions?mode=chat").text


# ---- replay -----------------------------------------------------------------


async def test_replay_creates_a_new_session_and_keeps_the_old(
    storage: LlmStorageModule,
) -> None:
    client, session = signed_in_client(storage)
    first_id = stored_id(simulate(client, session, script="tool"))
    repository = AsyncPlaygroundRepository(storage)
    before = await repository.page(first_id, OWNER)
    assert before is not None

    detail = client.get(f"/playground/sessions/{first_id}")
    assert detail.status_code == 200
    assert "Replay this run" in detail.text
    assert 'name="message" value="Show me the demo"' in detail.text
    assert 'name="script" value="tool"' in detail.text

    replay = simulate(client, session, script="tool")
    second_id = stored_id(replay)
    assert second_id != first_id

    after = await repository.page(first_id, OWNER)
    assert after is not None
    assert after.session.revision == before.session.revision
    assert [item.parts for item in after.messages] == [item.parts for item in before.messages]
    second = await repository.page(second_id, OWNER)
    assert second is not None
    assert [item.parts for item in second.messages] == [item.parts for item in before.messages]
    listing = await repository.list_sessions(
        OWNER, PlaygroundSessionQuery(mode=PlaygroundSessionMode.SIMULATE)
    )
    assert listing.total == 2


async def test_a_chat_session_is_viewed_not_replayed(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage)
    chat_id = create_chat_session(client, session)
    sent = client.post(
        f"/playground/sessions/{chat_id}/messages",
        data={"message": "explain CAP", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert sent.status_code == 303
    detail = client.get(f"/playground/sessions/{chat_id}")
    assert detail.status_code == 200
    assert "Replay this run" not in detail.text
    assert "Sending again is a new request; the previous answer is never reused." in detail.text


# ---- ownership --------------------------------------------------------------


async def test_cross_user_cannot_read_a_run(storage: LlmStorageModule) -> None:
    owner_client, owner_session = signed_in_client(storage)
    run_id = stored_id(simulate(owner_client, owner_session))

    other_client, _other_session = signed_in_client(storage, subject="user-2")
    assert other_client.get(f"/playground/sessions/{run_id}").status_code == 404
    repository = AsyncPlaygroundRepository(storage)
    assert await repository.page(run_id, OTHER) is None
    assert await repository.get(run_id, OTHER) is None
    listing = await repository.list_sessions(OTHER, PlaygroundSessionQuery())
    assert listing.total == 0
