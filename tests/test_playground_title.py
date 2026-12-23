# tests/test_playground_title.py

"""Playground session titles: migration 19, generation, cleaning and the Web rename.

Every model is a scripted chat provider, so a generated title, a failed title
call and an empty answer are deterministic. Generation is best effort: the
tests assert that the turn itself is always stored and that the derived
fallback survives every failure.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import MessagePart, Role, TextPart
from rhosocial.agentplane.errors import NotFound
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.errors import UpstreamUnavailable
from rhosocial.llm_center.contracts.playground import (
    PlaygroundMessageDraft,
    PlaygroundSessionCreate,
    PlaygroundTitlePrompt,
    PlaygroundTitleSource,
    PlaygroundTitleUpdate,
    TitleOutput,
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
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.playground import AsyncPlaygroundService
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.playground import AsyncPlaygroundRepository
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")
MOMENT = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)


# ---- fixtures and fakes ------------------------------------------------------


class ScriptedProvider:
    """A chat provider that answers from a script and records every call.

    Each script entry is one answer text or one exception to raise; an
    exhausted script keeps answering with ``text``. The title call is the
    second call of a first turn, so a script can make the answer succeed and
    the title fail.
    """

    def __init__(
        self,
        script: Sequence[str | Exception] = (),
        *,
        text: str = "the fake answer",
    ) -> None:
        self.script = list(script)
        self.text = text
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        entry: str | Exception = self.script.pop(0) if self.script else self.text
        if isinstance(entry, Exception):
            raise entry
        return ProviderReply(
            message=chat_contracts.AssistantMessage(content=(chat_contracts.TextPart(text=entry),)),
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
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "title.db"))),
        schema=None,
    )
    try:
        await module.provision()
        yield module
    finally:
        await module.close()


@pytest.fixture
async def repository(storage: LlmStorageModule) -> AsyncPlaygroundRepository:
    return AsyncPlaygroundRepository(storage)


def chat_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )


def web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )


def service(
    repository: AsyncPlaygroundRepository,
    provider: ScriptedProvider,
) -> AsyncPlaygroundService:
    return AsyncPlaygroundService(
        repository,
        AsyncChatService(chat_config().catalog(), provider),
    )


def draft(role: Role, part: MessagePart) -> PlaygroundMessageDraft:
    return PlaygroundMessageDraft(role=role, parts=(part,))


# ---- migration ---------------------------------------------------------------


async def test_migration_nineteen_adds_the_title_source(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m19.db"))),
        schema=None,
    )
    try:
        assert await module.migrate() == tuple(range(1, 21))
        # Rebuild the migration-18 shape: the column is gone and the history
        # no longer knows step 19, so migrate() must re-add it.
        async with module.connection() as backend:
            await backend.execute(
                'ALTER TABLE "llm_playground_sessions" DROP COLUMN "title_source"'
            )
            await backend.execute('DELETE FROM "llm_schema_migrations" WHERE "version" = 19')
            backend.introspector.clear_cache()
        assert await module.migrate() == (19,)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_playground_sessions")
            }
        assert "title_source" in columns
        # The default is 'derived', so a pre-existing session upgrades as a
        # fallback title that the first exchange may still replace.
        created = await AsyncPlaygroundRepository(module).create(
            OWNER, PlaygroundSessionCreate(title="upgraded")
        )
        assert created.title_source is PlaygroundTitleSource.DERIVED
    finally:
        await module.close()


# ---- generation --------------------------------------------------------------


async def test_send_generates_the_title_once(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = ScriptedProvider(["the first answer", "A short title", "the second answer"])
    playground = service(repository, provider)
    created = await playground.create(OWNER, PlaygroundSessionCreate())

    outcome = await playground.send(created.id, OWNER, "hello there", now=MOMENT)

    assert provider.calls[1].request.max_output_tokens == (
        AsyncPlaygroundService.TITLE_MAX_OUTPUT_TOKENS
    )
    prompt = provider.calls[1].request.messages[-1].content[0].text
    assert "hello there" in prompt
    assert "the first answer" in prompt
    assert outcome.appended.session.title == "A short title"
    assert outcome.appended.session.title_source is PlaygroundTitleSource.GENERATED
    page = await playground.page(created.id, OWNER)
    assert page is not None
    assert page.session.title == "A short title"

    # The title is only generated once: the second turn calls the model once.
    await playground.send(created.id, OWNER, "again")
    assert len(provider.calls) == 3
    refreshed = await playground.page(created.id, OWNER)
    assert refreshed is not None
    assert refreshed.session.title == "A short title"


async def test_user_title_is_never_overwritten(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = ScriptedProvider(
        ["the first answer", "a generated title", "the second answer", "must not appear"]
    )
    playground = service(repository, provider)
    created = await playground.create(OWNER, PlaygroundSessionCreate())
    await playground.send(created.id, OWNER, "hello")

    renamed = await playground.rename(
        created.id, OWNER, PlaygroundTitleUpdate(title="My own title")
    )
    assert renamed.title == "My own title"
    assert renamed.title_source is PlaygroundTitleSource.USER

    await playground.send(created.id, OWNER, "again")
    page = await playground.page(created.id, OWNER)
    assert page is not None
    assert page.session.title == "My own title"
    assert page.session.title_source is PlaygroundTitleSource.USER
    # No title call happened after the rename: the script's last entry is unused.
    assert len(provider.calls) == 3


async def test_generation_failure_keeps_the_derived_fallback(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = ScriptedProvider(
        ["the first answer", UpstreamUnavailable("the title model is down")]
    )
    playground = service(repository, provider)
    created = await playground.create(OWNER, PlaygroundSessionCreate())

    outcome = await playground.send(created.id, OWNER, "hello there")

    assert outcome.response.message.content[0].text == "the first answer"
    page = await playground.page(created.id, OWNER)
    assert page is not None
    assert len(page.messages) == 2
    assert page.session.title == "hello there"
    assert page.session.title_source is PlaygroundTitleSource.DERIVED


async def test_empty_title_answer_keeps_the_fallback(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = ScriptedProvider(["the first answer", "  \n  "])
    playground = service(repository, provider)
    created = await playground.create(OWNER, PlaygroundSessionCreate())

    await playground.send(created.id, OWNER, "hello there")

    page = await playground.page(created.id, OWNER)
    assert page is not None
    assert page.session.title == "hello there"
    assert page.session.title_source is PlaygroundTitleSource.DERIVED


async def test_unknown_model_keeps_the_fallback(storage: LlmStorageModule) -> None:
    repository = AsyncPlaygroundRepository(storage)
    created = await repository.create(
        OWNER, PlaygroundSessionCreate(model="a-model-this-deployment-lacks")
    )
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="u1", text="hello there")),
            draft(Role.ASSISTANT, TextPart(id="a1", text="the first answer")),
        ),
    )
    provider = ScriptedProvider()
    playground = AsyncPlaygroundService(
        repository,
        AsyncChatService(chat_config().catalog(), provider),
    )

    assert await playground.generate_title(created.id, OWNER) is None
    assert provider.calls == []
    page = await playground.page(created.id, OWNER)
    assert page is not None
    assert page.session.title == "hello there"
    assert page.session.title_source is PlaygroundTitleSource.DERIVED


# ---- output cleaning ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A plain title", "A plain title"),
        ('"A quoted title"', "A quoted title"),
        ("Title: A labelled title", "A labelled title"),
        ("TITLE:  Another one", "Another one"),
        ("\u201cCurly quotes\u201d", "Curly quotes"),
        ("**Emphasised**", "Emphasised"),
        ("first line\nsecond line", "first line"),
        ("  many   spaces\tcollapse  ", "many spaces collapse"),
    ],
)
def test_title_output_cleans_the_model_answer(raw: str, expected: str) -> None:
    assert TitleOutput.from_text(raw).title == expected


def test_title_output_is_bounded_and_refuses_an_empty_answer() -> None:
    long = TitleOutput.from_text("x" * 500)
    assert len(long.title) == TitleOutput.MAX_CHARS
    with pytest.raises(ValidationError):
        TitleOutput.from_text("   \n  ")


def test_title_prompt_bounds_both_sides() -> None:
    request = PlaygroundTitlePrompt.request("q" * 10_000, "a" * 10_000)
    text = request.messages[-1].content[0].text
    assert "q" * PlaygroundTitlePrompt.QUESTION_CHARS not in text
    assert "…" in text
    assert request.max_output_tokens == 64


# ---- Web rename --------------------------------------------------------------


def make_identity(subject: str = "user-1") -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=frozenset({Scopes.CHAT_INVOKE}),
        auth_time=MOMENT,
    )


def make_session(identity: WebIdentity) -> WebSession:
    moment = datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=identity.scopes,
        issued_at=moment,
        auth_time=moment,
        csrf_token=CsrfProtector.issue(),
        language="en",
    )


def signed_in_client(
    storage: LlmStorageModule,
    provider: ScriptedProvider,
    *,
    subject: str = "user-1",
) -> tuple[TestClient, WebSession]:
    app = LlmCenterApp.build(
        config=web_config(),
        provider=provider,
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    session = make_session(make_identity(subject))
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Web session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def test_web_rename_marks_the_title_user(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage, ScriptedProvider())
    session_id = create_session(client, session)

    renamed = client.post(
        f"/playground/sessions/{session_id}/title",
        data={"title": "  My   renamed title ", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert renamed.status_code == 303
    assert renamed.headers["location"].endswith("notice=title")

    page = client.get(f"/playground/sessions/{session_id}?notice=title")
    assert page.status_code == 200
    assert "My renamed title" in page.text
    assert "The session title was updated." in page.text


def test_web_rename_requires_csrf(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage, ScriptedProvider())
    session_id = create_session(client, session)

    refused = client.post(
        f"/playground/sessions/{session_id}/title",
        data={"title": "no token"},
    )
    assert refused.status_code == 403
    assert "csrf_rejected" in refused.text


def test_web_rename_of_a_foreign_session_is_not_found(storage: LlmStorageModule) -> None:
    owner_client, owner_session = signed_in_client(storage, ScriptedProvider())
    session_id = create_session(owner_client, owner_session)
    other_client, other_session = signed_in_client(storage, ScriptedProvider(), subject="user-2")

    refused = other_client.post(
        f"/playground/sessions/{session_id}/title",
        data={"title": "intrusion", "csrf_token": other_session.csrf_token},
    )
    assert refused.status_code == 404


async def test_cross_user_cannot_rename(repository: AsyncPlaygroundRepository) -> None:
    playground = service(repository, ScriptedProvider())
    created = await playground.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(NotFound):
        await playground.rename(created.id, OTHER, PlaygroundTitleUpdate(title="intrusion"))
    page = await playground.page(created.id, OWNER)
    assert page is not None
    assert page.session.title == ""
