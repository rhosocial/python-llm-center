# tests/test_playground_context_operations.py

"""Context operations: pinning, tool-result omission and on-demand compression."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from babel.messages.pofile import read_po
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import (
    ContextBudget,
    MessagePart,
    Role,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolOutcome,
    ToolResultPart,
    ToolState,
)
from rhosocial.agentplane.errors import NotFound, StateConflict
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.errors import InvalidRequest, UpstreamUnavailable
from rhosocial.llm_center.contracts.playground import (
    PlaygroundCompression,
    PlaygroundElision,
    PlaygroundMessageDraft,
    PlaygroundSessionCreate,
    PlaygroundToolResultDiscard,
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
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")
MOMENT = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)


# ---- fixtures and fakes ------------------------------------------------------


class FakeChatProvider:
    """A provider that answers deterministically and records its calls."""

    def __init__(self, *, text: str = "the fake answer", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return ProviderReply(
            message=chat_contracts.AssistantMessage(
                content=(chat_contracts.TextPart(text=self.text),)
            ),
            finish_reason="stop",
            usage=chat_contracts.Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


def catalog(context_window: int = 8192) -> ModelCatalog:
    """One capable catalog model with a chosen context window."""
    return ModelCatalog(
        (
            chat_contracts.ModelDescriptor(
                id="m0",
                provider="test-provider",
                upstream_model="upstream-m0",
                revision="1",
                capabilities=chat_contracts.ModelCapabilities(
                    tool_calling=True,
                    context_window=context_window,
                    max_output_tokens=1024,
                ),
                price=chat_contracts.ModelPrice(
                    version="v1",
                    currency="USD",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("2"),
                ),
            ),
        )
    )


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "ops.db"))),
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


def draft(role: Role, *parts: MessagePart) -> PlaygroundMessageDraft:
    return PlaygroundMessageDraft(role=role, parts=parts)


def service(
    repository: AsyncPlaygroundRepository,
    provider: FakeChatProvider | None = None,
    *,
    budget: ContextBudget | None = None,
) -> AsyncPlaygroundService:
    return AsyncPlaygroundService(
        repository,
        AsyncChatService(catalog(), provider or FakeChatProvider()),
        budget=budget,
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


def web_client(
    storage: LlmStorageModule,
    *,
    subject: str = "user-1",
    provider: FakeChatProvider | None = None,
) -> tuple[TestClient, WebSession]:
    """A signed-in client over the real app, with a fresh CSRF token."""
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
        provider=provider or FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_web_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Operations", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


# ---- migration --------------------------------------------------------------


async def test_migration_seventeen_adds_the_pin(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m17.db"))),
        schema=None,
    )
    try:
        assert await module.migrate() == tuple(range(1, 21))
        # Rebuild the migration-16 shape: the column is gone and the history no
        # longer knows step 17, so migrate() must add it again.
        async with module.connection() as backend:
            await backend.execute('ALTER TABLE "llm_playground_messages" DROP COLUMN "pinned"')
            await backend.execute('DELETE FROM "llm_schema_migrations" WHERE "version" = 17')
            backend.introspector.clear_cache()
        assert await module.migrate() == (17,)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_playground_messages")
            }
        assert "pinned" in columns
        # The default is FALSE, so a pre-existing row upgrades unpinned.
        repository = AsyncPlaygroundRepository(module)
        created = await repository.create(OWNER, PlaygroundSessionCreate(title="upgraded"))
        appended = await repository.append(
            created.id,
            OWNER,
            0,
            (draft(Role.USER, TextPart(id="u1", text="hello")),),
        )
        assert appended.messages[0].pinned is False
    finally:
        await module.close()


# ---- pinning ----------------------------------------------------------------


async def test_set_pinned_round_trips_and_is_owner_scoped(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    appended = await repository.append(
        created.id,
        OWNER,
        0,
        (draft(Role.USER, TextPart(id="u1", text="keep me")),),
    )
    message_id = appended.messages[0].id
    pinned = await repository.set_pinned(created.id, OWNER, message_id, True)
    assert pinned.pinned is True
    page = await repository.page(created.id, OWNER)
    assert page is not None and page.messages[0].pinned is True
    with pytest.raises(NotFound):
        await repository.set_pinned(created.id, OTHER, message_id, True)
    # A pin is a flag, not an append: the revision does not move.
    assert page.session.revision == 1


async def test_a_pinned_message_is_never_trimmed(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="p1", text="pinned question " * 20)),
            draft(Role.ASSISTANT, TextPart(id="a1", text="old answer " * 20)),
            draft(
                Role.TOOL,
                ToolResultPart(
                    id="t1",
                    call_id="call-1",
                    outcome=ToolOutcome.ok("tool output " * 20),
                ),
            ),
            draft(Role.USER, TextPart(id="u2", text="newest question " * 20)),
        ),
    )
    page = await repository.page(created.id, OWNER)
    assert page is not None
    tight = ContextBudget(max_tokens=30, recent_messages=1, keep_tool_results=0)
    loose = service(repository, budget=tight)

    trimmed = loose.context_for(page)
    kept = {part.id for message in trimmed.messages for part in message.parts}
    assert trimmed.plan.dropped
    assert "p1" not in kept
    assert "t1" not in kept
    assert "u2" in kept

    await repository.set_pinned(created.id, OWNER, page.messages[0].id, True)
    pinned_page = await repository.page(created.id, OWNER)
    assert pinned_page is not None
    protected = loose.context_for(pinned_page)
    kept_after = {part.id for message in protected.messages for part in message.parts}
    # The pin survives both the tool-result trim and the size trims, even
    # though the plan is now over its budget.
    assert "p1" in kept_after
    assert "a1" not in kept_after
    assert "t1" not in kept_after
    assert protected.used_tokens > protected.budget_tokens


# ---- omitting tool results --------------------------------------------------


def conversation() -> tuple[PlaygroundMessageDraft, ...]:
    """Text, a tool call, its result and a closing answer."""
    return (
        draft(Role.USER, TextPart(id="u1", text="what is the weather")),
        draft(
            Role.ASSISTANT,
            ToolCallPart(
                id="tc1",
                call=ToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"}),
            ),
        ),
        draft(
            Role.TOOL,
            ToolResultPart(
                id="r1",
                call_id="call-1",
                outcome=ToolOutcome.ok("Paris: 21 C, clear"),
            ),
        ),
        draft(Role.ASSISTANT, TextPart(id="a1", text="It is 21 C in Paris.")),
    )


async def test_discard_clears_only_tool_result_bodies(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(created.id, OWNER, 0, conversation())
    change = await repository.discard_tool_results(
        created.id, OWNER, PlaygroundToolResultDiscard(keep_recent=0)
    )
    assert change.changed_parts == 1
    assert change.session.revision == 2
    page = await repository.page(created.id, OWNER)
    assert page is not None
    result = next(part for part in page.messages[2].parts if isinstance(part, ToolResultPart))
    assert PlaygroundElision.is_elided(result)
    # The call id and the outcome state are kept; only the body is gone.
    assert result.call_id == "call-1"
    assert result.outcome.state is ToolState.COMPLETED
    assert result.outcome.content == ""
    # Text, reasoning and tool-call parts are byte-for-byte untouched.
    texts = [
        part.text
        for message in page.messages
        for part in message.parts
        if isinstance(part, TextPart)
    ]
    assert texts == ["what is the weather", "It is 21 C in Paris."]
    calls = [
        part
        for message in page.messages
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert [part.call.call_id for part in calls] == ["call-1"]


async def test_discard_keeps_the_most_recent_results(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.TOOL, ToolResultPart(id="r1", call_id="c1", outcome=ToolOutcome.ok("old"))),
            draft(Role.TOOL, ToolResultPart(id="r2", call_id="c2", outcome=ToolOutcome.ok("new"))),
        ),
    )
    change = await repository.discard_tool_results(
        created.id, OWNER, PlaygroundToolResultDiscard(keep_recent=1)
    )
    assert change.changed_parts == 1
    page = await repository.page(created.id, OWNER)
    assert page is not None
    results = [
        part
        for message in page.messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
    assert PlaygroundElision.is_elided(results[0])
    assert not PlaygroundElision.is_elided(results[1])
    assert results[1].outcome.content == "new"


async def test_discard_range_only_touches_that_range(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.TOOL, ToolResultPart(id="r1", call_id="c1", outcome=ToolOutcome.ok("one"))),
            draft(Role.USER, TextPart(id="u1", text="between")),
            draft(Role.TOOL, ToolResultPart(id="r2", call_id="c2", outcome=ToolOutcome.ok("two"))),
        ),
    )
    change = await repository.discard_tool_results(
        created.id,
        OWNER,
        PlaygroundToolResultDiscard(mode="range", from_seq=2, to_seq=2),
    )
    assert change.changed_parts == 1
    page = await repository.page(created.id, OWNER)
    assert page is not None
    results = [
        part
        for message in page.messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
    assert not PlaygroundElision.is_elided(results[0])
    assert PlaygroundElision.is_elided(results[1])


async def test_restore_brings_the_omitted_body_back(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(created.id, OWNER, 0, conversation())
    await repository.discard_tool_results(
        created.id, OWNER, PlaygroundToolResultDiscard(keep_recent=0)
    )
    change = await repository.restore_tool_results(created.id, OWNER)
    assert change.changed_parts == 1
    page = await repository.page(created.id, OWNER)
    assert page is not None
    result = next(part for part in page.messages[2].parts if isinstance(part, ToolResultPart))
    assert not PlaygroundElision.is_elided(result)
    assert result.outcome.content == "Paris: 21 C, clear"


async def test_an_omitted_result_is_left_out_of_the_context_plan(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(created.id, OWNER, 0, conversation())
    await repository.discard_tool_results(
        created.id, OWNER, PlaygroundToolResultDiscard(keep_recent=0)
    )
    page = await repository.page(created.id, OWNER)
    assert page is not None
    context = service(repository).context_for(page)
    kept = {part.id for message in context.messages for part in message.parts}
    assert "r1" not in kept
    # Its neighbors are still planned.
    assert {"u1", "tc1", "a1"} <= kept


# ---- compression ------------------------------------------------------------


async def test_compress_folds_the_prefix_and_advances_the_summary(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = FakeChatProvider(text="A folded summary.")
    playground = service(repository, provider)
    created = await playground.create(OWNER, PlaygroundSessionCreate())
    await playground.send(created.id, OWNER, "first question")
    await playground.send(created.id, OWNER, "second question")
    page = await playground.page(created.id, OWNER)
    assert page is not None
    boundary = page.messages[-1].id

    updated = await playground.compress(created.id, OWNER, PlaygroundCompression(boundary=boundary))
    assert updated.context_summary == "A folded summary."
    assert updated.summarized_through == page.messages[-2].id
    assert updated.revision == page.session.revision + 1
    # The summarizer read the prefix and the boundary itself stayed out.
    request = provider.calls[-1].request
    transcript = request.messages[-1].content[0].text
    assert "first question" in transcript
    assert "second question" in transcript
    assert "#2 user:" in transcript
    assert "#3 assistant:" not in transcript

    refreshed = await playground.page(created.id, OWNER)
    assert refreshed is not None
    visible = playground.visible(refreshed)
    assert [message.seq for message in visible] == [page.messages[-1].seq]


async def test_compress_defaults_to_the_last_pinned_message(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = FakeChatProvider(text="Pinned summary.")
    playground = service(repository, provider)
    created = await playground.create(OWNER, PlaygroundSessionCreate())
    await playground.send(created.id, OWNER, "first question")
    await playground.send(created.id, OWNER, "second question")
    page = await playground.page(created.id, OWNER)
    assert page is not None
    pinned = page.messages[2]
    await playground.set_pinned(created.id, OWNER, pinned.id, True)

    updated = await playground.compress(created.id, OWNER)
    assert updated.summarized_through == page.messages[1].id
    assert updated.context_summary == "Pinned summary."


async def test_compress_without_a_boundary_is_refused(
    repository: AsyncPlaygroundRepository,
) -> None:
    playground = service(repository)
    created = await playground.create(OWNER, PlaygroundSessionCreate())
    await playground.send(created.id, OWNER, "hello")
    with pytest.raises(InvalidRequest):
        await playground.compress(created.id, OWNER)


async def test_compress_failure_leaves_the_session_unchanged(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(created.id, OWNER, 0, conversation())
    page = await repository.page(created.id, OWNER)
    assert page is not None
    failing = service(repository, FakeChatProvider(error=UpstreamUnavailable("provider is down")))
    with pytest.raises(UpstreamUnavailable):
        await failing.compress(
            created.id, OWNER, PlaygroundCompression(boundary=page.messages[-1].id)
        )
    after = await repository.page(created.id, OWNER)
    assert after is not None
    assert after.session.context_summary == ""
    assert after.session.summarized_through is None
    assert after.session.revision == page.session.revision
    assert [item.parts for item in after.messages] == [item.parts for item in page.messages]


class RacingProvider(FakeChatProvider):
    """A provider that appends a message while the summary is being written."""

    def __init__(
        self,
        repository: AsyncPlaygroundRepository,
        session_id: str,
        revision: int,
    ) -> None:
        super().__init__(text="A stale summary.")
        self.repository = repository
        self.session_id = session_id
        self.revision = revision

    async def complete(self, call: ProviderCall) -> ProviderReply:
        await self.repository.append(
            self.session_id,
            OWNER,
            self.revision,
            (draft(Role.USER, TextPart(id="race-1", text="concurrent turn")),),
        )
        return await super().complete(call)


async def test_compress_conflict_leaves_the_summary_unchanged(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(created.id, OWNER, 0, conversation())
    page = await repository.page(created.id, OWNER)
    assert page is not None
    racing = service(repository, RacingProvider(repository, created.id, page.session.revision))
    with pytest.raises(StateConflict):
        await racing.compress(
            created.id, OWNER, PlaygroundCompression(boundary=page.messages[-1].id)
        )
    after = await repository.page(created.id, OWNER)
    assert after is not None
    assert after.session.context_summary == ""
    assert after.session.summarized_through is None
    # Only the racing append advanced the session.
    assert after.session.revision == page.session.revision + 1
    assert after.messages[-1].parts[0].id == "race-1"


async def test_cross_user_operations_are_not_found(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    appended = await repository.append(created.id, OWNER, 0, conversation())
    with pytest.raises(NotFound):
        await repository.set_pinned(created.id, OTHER, appended.messages[0].id, True)
    with pytest.raises(NotFound):
        await repository.discard_tool_results(
            created.id, OTHER, PlaygroundToolResultDiscard(keep_recent=0)
        )
    with pytest.raises(NotFound):
        await repository.restore_tool_results(created.id, OTHER)
    playground = service(repository)
    with pytest.raises(NotFound):
        await playground.compress(
            created.id, OTHER, PlaygroundCompression(boundary=appended.messages[-1].id)
        )


# ---- Web pages --------------------------------------------------------------


async def test_pin_from_the_page(storage: LlmStorageModule) -> None:
    client, session = web_client(storage)
    session_id = create_web_session(client, session)
    sent = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": "pin this", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert sent.status_code == 303
    repository = AsyncPlaygroundRepository(storage)
    page = await repository.page(session_id, OWNER)
    assert page is not None
    message_id = page.messages[0].id

    pinned = client.post(
        f"/playground/sessions/{session_id}/messages/{message_id}/pin",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert pinned.status_code == 303
    assert pinned.headers["location"].endswith("?notice=pinned")
    detail = client.get(pinned.headers["location"])
    assert "The message was pinned." in detail.text
    assert "Pinned" in detail.text

    unpinned = client.post(
        f"/playground/sessions/{session_id}/messages/{message_id}/unpin",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert unpinned.status_code == 303
    assert unpinned.headers["location"].endswith("?notice=unpinned")


async def test_discard_and_restore_from_the_page(storage: LlmStorageModule) -> None:
    client, session = web_client(storage)
    session_id = create_web_session(client, session)
    repository = AsyncPlaygroundRepository(storage)
    await repository.append(
        session_id,
        OWNER,
        0,
        (
            draft(
                Role.TOOL,
                ToolResultPart(id="r1", call_id="c1", outcome=ToolOutcome.ok("a long output")),
            ),
        ),
    )
    discarded = client.post(
        f"/playground/sessions/{session_id}/tool-results/discard",
        data={"mode": "recent", "keep_recent": "0", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert discarded.status_code == 303
    assert discarded.headers["location"].endswith("?notice=discarded")
    detail = client.get(discarded.headers["location"])
    assert "Old tool results were omitted." in detail.text
    assert 'data-elided="true"' in detail.text
    assert "Restore omitted tool results" in detail.text

    restored = client.post(
        f"/playground/sessions/{session_id}/tool-results/restore",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert restored.status_code == 303
    assert restored.headers["location"].endswith("?notice=restored")
    assert "Omitted tool results were restored." in client.get(restored.headers["location"]).text


async def test_compress_from_the_page(storage: LlmStorageModule) -> None:
    client, session = web_client(storage)
    session_id = create_web_session(client, session)
    for text in ("first question", "second question"):
        sent = client.post(
            f"/playground/sessions/{session_id}/messages",
            data={"message": text, "csrf_token": session.csrf_token},
            follow_redirects=False,
        )
        assert sent.status_code == 303
    repository = AsyncPlaygroundRepository(storage)
    page = await repository.page(session_id, OWNER)
    assert page is not None
    boundary = page.messages[-1].id
    compressed = client.post(
        f"/playground/sessions/{session_id}/compress",
        data={"boundary": boundary, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert compressed.status_code == 303
    assert compressed.headers["location"].endswith("?notice=compressed")
    detail = client.get(compressed.headers["location"])
    assert "The conversation was compressed." in detail.text
    assert "Summary" in detail.text
    assert "Summarized through #" in detail.text
    after = await repository.page(session_id, OWNER)
    assert after is not None
    assert after.session.context_summary == "the fake answer"
    assert after.session.summarized_through == page.messages[-2].id


async def test_compress_failure_renders_the_typed_error(
    storage: LlmStorageModule,
) -> None:
    client, session = web_client(storage)
    session_id = create_web_session(client, session)
    repository = AsyncPlaygroundRepository(storage)
    await repository.append(
        session_id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="u1", text="hello")),
            draft(Role.ASSISTANT, TextPart(id="a1", text="hi")),
        ),
    )
    page = await repository.page(session_id, OWNER)
    assert page is not None
    # A second app carries a provider that fails the summarization call.
    failing_client, failing_session = web_client(
        storage, provider=FakeChatProvider(error=UpstreamUnavailable("provider is down"))
    )
    response = failing_client.post(
        f"/playground/sessions/{session_id}/compress",
        data={"boundary": page.messages[-1].id, "csrf_token": failing_session.csrf_token},
    )
    assert response.status_code == 503
    assert "upstream_unavailable" in response.text
    assert "provider is down" in response.text
    after = await repository.page(session_id, OWNER)
    assert after is not None
    assert after.session.summarized_through is None


async def test_cross_user_operations_render_not_found(storage: LlmStorageModule) -> None:
    owner_client, owner_session = web_client(storage)
    session_id = create_web_session(owner_client, owner_session)
    repository = AsyncPlaygroundRepository(storage)
    appended = await repository.append(
        session_id,
        OWNER,
        0,
        (draft(Role.USER, TextPart(id="u1", text="mine")),),
    )
    other_client, other_session = web_client(storage, subject="user-2")
    response = other_client.post(
        f"/playground/sessions/{session_id}/messages/{appended.messages[0].id}/pin",
        data={"csrf_token": other_session.csrf_token},
    )
    assert response.status_code == 404
    response = other_client.post(
        f"/playground/sessions/{session_id}/tool-results/discard",
        data={"mode": "recent", "keep_recent": "0", "csrf_token": other_session.csrf_token},
    )
    assert response.status_code == 404
    response = other_client.post(
        f"/playground/sessions/{session_id}/tool-results/restore",
        data={"csrf_token": other_session.csrf_token},
    )
    assert response.status_code == 404
    response = other_client.post(
        f"/playground/sessions/{session_id}/compress",
        data={"boundary": appended.messages[0].id, "csrf_token": other_session.csrf_token},
    )
    assert response.status_code == 404


async def test_context_operations_require_csrf(storage: LlmStorageModule) -> None:
    client, session = web_client(storage)
    session_id = create_web_session(client, session)
    repository = AsyncPlaygroundRepository(storage)
    appended = await repository.append(
        session_id,
        OWNER,
        0,
        (draft(Role.USER, TextPart(id="u1", text="mine")),),
    )
    for path in (
        f"/playground/sessions/{session_id}/messages/{appended.messages[0].id}/pin",
        f"/playground/sessions/{session_id}/tool-results/discard",
        f"/playground/sessions/{session_id}/tool-results/restore",
        f"/playground/sessions/{session_id}/compress",
    ):
        response = client.post(path, data={})
        assert response.status_code == 403
        assert "csrf_rejected" in response.text


# ---- catalogs ---------------------------------------------------------------


def test_new_operation_msgids_are_translated_in_every_catalog() -> None:
    i18n = WebI18n.discover()
    msgids = (
        "Pinned",
        "Unpin",
        "Pin",
        "Context operations",
        "Compress now",
        "Compress before",
        "Last pinned message",
        "Discard tool results",
        "What to discard",
        "All but the most recent tool results",
        "A sequence range",
        "Keep the most recent",
        "From sequence",
        "To sequence",
        "Restore omitted tool results",
        "Omitted",
        "The tool result body was omitted; the call and its outcome are kept.",
        "Summarized through #%(seq)s",
        "Older messages are folded into the summary up to the chosen boundary; "
        "the boundary itself stays visible.",
        "Tool result bodies are omitted and recorded; text messages are never touched. "
        "Omitted results can be restored.",
        "The message was pinned.",
        "The message was unpinned.",
        "Old tool results were omitted.",
        "Omitted tool results were restored.",
        "The conversation was compressed.",
        "Enter a valid range: the first sequence must not exceed the last.",
        "Choose a boundary to compress up to.",
    )
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        for msgid in msgids:
            assert msgid in entries, f"{code} misses {msgid!r}"
            assert entries[msgid].string, f"{code} leaves {msgid!r} untranslated"
