# tests/test_playground_sessions.py

"""Playground sessions: migrations 11-14, revision-locked appends, context and Web."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from babel.messages.pofile import read_po
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.errors import DatabaseError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import (
    ChangeCard,
    ChangePart,
    ContextBudget,
    FileRefPart,
    Message,
    MessagePart,
    ReasoningPart,
    Role,
    StepPart,
    SummaryPart,
    TextPart,
    ToolCall,
    ToolCallDisplay,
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
    PlaygroundAppended,
    PlaygroundMessageDraft,
    PlaygroundParts,
    PlaygroundSessionCreate,
    PlaygroundSessionMode,
    PlaygroundSessionQuery,
    PlaygroundSummaryUpdate,
    PlaygroundTranscript,
    ReasoningEffort,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.models.records import (
    AsyncPlaygroundMessageRecord,
    AsyncPlaygroundSessionRecord,
    AsyncPlaygroundTurnEventRecord,
)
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
from rhosocial.llm_center.storage.repositories import AsyncRepository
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

    def __init__(
        self,
        *,
        text: str = "the fake answer",
        error: Exception | None = None,
        cached_tokens: int = 0,
    ) -> None:
        self.text = text
        self.error = error
        self.cached_tokens = cached_tokens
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
            usage=chat_contracts.Usage(
                input_tokens=3,
                output_tokens=2,
                cached_tokens=self.cached_tokens,
                source="provider",
            ),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "play.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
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


def two_model_catalog() -> ModelCatalog:
    """Two equally capable models so one session can switch mid-conversation."""
    return ModelCatalog(
        tuple(
            chat_contracts.ModelDescriptor(
                id=model_id,
                provider="test-provider",
                upstream_model=f"upstream-{model_id}",
                revision="1",
                capabilities=chat_contracts.ModelCapabilities(
                    tool_calling=True,
                    context_window=8192,
                    max_output_tokens=4096,
                ),
                price=chat_contracts.ModelPrice(
                    version="v1",
                    currency="USD",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("2"),
                ),
            )
            for model_id in ("m0", "m1")
        )
    )


def draft(
    role: Role,
    *parts: MessagePart,
    model: str = "",
    token_count: int = 0,
) -> PlaygroundMessageDraft:
    return PlaygroundMessageDraft(
        role=role,
        parts=tuple(parts),
        model=model,
        token_count=token_count,
    )


def every_part() -> tuple[MessagePart, ...]:
    """One instance of every message part kind."""
    return (
        TextPart(id="text-1", text="hello"),
        ReasoningPart(id="reasoning-1", text="thinking"),
        ToolCallPart(
            id="tool-1",
            call=ToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"}),
        ),
        ToolResultPart(
            id="result-1",
            call_id="call-1",
            outcome=ToolOutcome.ok("21 C, clear"),
        ),
        FileRefPart(id="file-1", media_id="media-1", name="chart.png"),
        ChangePart(
            id="change-1",
            change=ChangeCard(label="section 3", added=2, removed=1),
        ),
        SummaryPart(id="summary-1", text="earlier turns", covers=("text-1",)),
        StepPart(id="step-1", index=1),
    )


# ---- provisioning ----------------------------------------------------------


async def test_provisioning_creates_the_playground_tables(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "mig.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            for table in ("llm_playground_sessions", "llm_playground_messages"):
                assert await backend.introspector.table_exists(table) is True
        await SchemaApplier.provision_module(module)
    finally:
        await module.close()


async def test_provisioning_restores_the_turn_parameters(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m12.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        # An older deployment without the columns: provisioning adds them back.
        async with module.connection() as backend:
            for column in ("provider", "reasoning_effort", "cached_tokens", "cost"):
                await backend.execute(
                    f'ALTER TABLE "llm_playground_messages" DROP COLUMN "{column}"'
                )
            backend.introspector.clear_cache()
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_playground_messages")
            }
        assert {"provider", "reasoning_effort", "cached_tokens", "cost"} <= columns
    finally:
        await module.close()


async def test_provisioning_restores_the_upstream_model(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m13.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        # An older deployment without the column: provisioning adds it back.
        async with module.connection() as backend:
            await backend.execute(
                'ALTER TABLE "llm_playground_messages" DROP COLUMN "upstream_model"'
            )
            backend.introspector.clear_cache()
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_playground_messages")
            }
        assert "upstream_model" in columns
    finally:
        await module.close()


async def test_migration_fourteen_adds_the_session_mode(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m14.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        # An older deployment without the column: provisioning adds it back,
        # CHECK constraint included.
        async with module.connection() as backend:
            await backend.execute('ALTER TABLE "llm_playground_sessions" DROP COLUMN "mode"')
            backend.introspector.clear_cache()
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_playground_sessions")
            }
        assert "mode" in columns
        # The default is 'chat', so a pre-existing row upgrades as a chat, and
        # the CHECK refuses a value the enum cannot express.
        created = await AsyncPlaygroundRepository(module).create(
            OWNER, PlaygroundSessionCreate(title="upgraded")
        )
        assert created.mode is PlaygroundSessionMode.CHAT
        async with module.connection():
            with pytest.raises(DatabaseError):
                await AsyncPlaygroundSessionRecord(
                    id="00000000-0000-0000-0000-000000000014",
                    owner_issuer=OWNER.issuer,
                    owner_subject=OWNER.subject,
                    mode="bogus",
                ).save()
    finally:
        await module.close()


async def test_duplicate_sequence_is_refused_by_the_database(
    storage: LlmStorageModule, repository: AsyncPlaygroundRepository
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate(title="dup"))
    async with storage.connection():
        await AsyncPlaygroundMessageRecord(
            id="00000000-0000-0000-0000-000000000001",
            session_id=created.id,
            seq=0,
            role="user",
            parts=PlaygroundParts.encode((TextPart(id="a", text="first"),)),
        ).save()
        with pytest.raises(DatabaseError):
            await AsyncPlaygroundMessageRecord(
                id="00000000-0000-0000-0000-000000000002",
                session_id=created.id,
                seq=0,
                role="assistant",
                parts=PlaygroundParts.encode((TextPart(id="b", text="second"),)),
            ).save()


# ---- parts round trip -------------------------------------------------------


async def test_parts_are_bound_as_json_text_not_a_python_list(
    storage: LlmStorageModule,
) -> None:
    """The driver receives JSON text, never the Python container.

    A ``JsonBType`` column is a JSON document, so the framework routes a
    ``list``/``dict`` field to the JSON adapter from the declaration alone: the
    selected driver type is ``str``, not the list an array adapter would claim.
    The records name no field adapter of their own, and the backend's JSON
    adapter (the core one on PostgreSQL, its own on SQLite) is what does the
    conversion.
    """
    async with storage.connection():
        for model, field_names in (
            (AsyncPlaygroundMessageRecord, ("parts", "context_usage")),
            (AsyncPlaygroundTurnEventRecord, ("event",)),
        ):
            declared = getattr(model, "__field_adapters__", None) or {}
            adapters = model.get_field_type_adapters()
            for field_name in field_names:
                assert field_name not in declared, field_name
                _, target = adapters[field_name]
                assert target is str, field_name

        encoded = PlaygroundParts.encode((TextPart(id="t", text="hi"),))
        adapter, target = AsyncPlaygroundMessageRecord.get_field_type_adapters()["parts"]
        bound = adapter.to_database(encoded, target)
        assert isinstance(bound, str)
        assert json.loads(bound) == encoded

        event_adapter, event_target = AsyncPlaygroundTurnEventRecord.get_field_type_adapters()[
            "event"
        ]
        event_bound = event_adapter.to_database({"kind": "text"}, event_target)
        assert isinstance(event_bound, str)
        assert json.loads(event_bound) == {"kind": "text"}


def test_parts_round_trip_every_kind() -> None:
    parts = every_part()
    encoded = PlaygroundParts.encode(parts)
    assert all(item["schema_version"] == PlaygroundParts.VERSION for item in encoded)
    assert PlaygroundParts.decode(encoded) == parts
    # A backend that hands the JSONB column back as text is accepted too.
    assert PlaygroundParts.decode(json.dumps(encoded)) == parts


def test_parts_decoding_refuses_tampering() -> None:
    encoded = PlaygroundParts.encode((TextPart(id="t", text="hi"),))
    encoded[0]["schema_version"] = 999
    with pytest.raises(ValueError):
        PlaygroundParts.decode(encoded)
    with pytest.raises(TypeError):
        PlaygroundParts.decode({"parts": []})
    with pytest.raises(ValueError):
        PlaygroundParts.decode([{"schema_version": 1, "kind": "text", "id": "t", "text": "x"}])


def test_transcript_round_trips_reasoning_text_and_tool_parts() -> None:
    reply = chat_contracts.AssistantMessage(
        content=(chat_contracts.TextPart(text="checking"),),
        tool_calls=(
            chat_contracts.ToolCall(id="call-1", name="weather", arguments={"city": "Paris"}),
        ),
        reasoning=(chat_contracts.ReasoningPart(text="thinking"),),
    )
    parts = PlaygroundTranscript.parts_from_response(reply, prefix="m1")
    assert [part.kind.value for part in parts] == ["reasoning", "text", "tool_call"]
    assert PlaygroundParts.decode(PlaygroundParts.encode(parts)) == parts

    assistant = Message(role=Role.ASSISTANT, parts=parts)
    chat = PlaygroundTranscript.chat_message(assistant)
    assert chat is not None
    assert chat.content[0].text == "checking"
    assert chat.reasoning[0].text == "thinking"
    assert chat.tool_calls[0].id == "call-1"

    result = Message(
        role=Role.TOOL,
        parts=(
            ToolResultPart(
                id="r1",
                call_id="call-1",
                outcome=ToolOutcome.ok("21 C, clear"),
            ),
        ),
    )
    tool_message = PlaygroundTranscript.chat_message(result)
    assert tool_message is not None
    assert tool_message.role == "tool"
    assert tool_message.tool_call_id == "call-1"
    assert tool_message.content[0].text == "21 C, clear"


# ---- repository -------------------------------------------------------------


async def test_create_list_and_owner_scoping(repository: AsyncPlaygroundRepository) -> None:
    first = await repository.create(OWNER, PlaygroundSessionCreate(title="First"))
    await repository.create(OWNER, PlaygroundSessionCreate(title="Second"))
    await repository.create(OTHER, PlaygroundSessionCreate(title="Foreign"))

    listing = await repository.list_sessions(OWNER, PlaygroundSessionQuery())
    assert listing.total == 2
    assert {item.title for item in listing.sessions} == {"First", "Second"}
    assert all(item.message_count == 0 for item in listing.sessions)

    assert (await repository.get(first.id, OWNER)) is not None
    assert (await repository.get(first.id, OTHER)) is None
    assert (await repository.page(first.id, OTHER)) is None

    assist_session = first.to_assist()
    assert str(assist_session.id) == first.id
    assert assist_session.owner == f"{ISSUER}#user-1"
    assert assist_session.revision == first.revision


async def test_append_assigns_sequence_and_revision(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    first = await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="u1", text="hello there")),
            draft(Role.ASSISTANT, TextPart(id="a1", text="hi")),
        ),
        now=MOMENT,
    )
    assert first.session.revision == 1
    assert first.session.title == "hello there"
    assert [item.seq for item in first.messages] == [0, 1]
    assert [item.role for item in first.messages] == [Role.USER, Role.ASSISTANT]

    second = await repository.append(
        created.id,
        OWNER,
        1,
        (draft(Role.USER, TextPart(id="u2", text="again")),),
    )
    assert second.session.revision == 2
    assert [item.seq for item in second.messages] == [2]

    with pytest.raises(StateConflict):
        await repository.append(
            created.id,
            OWNER,
            1,
            (draft(Role.USER, TextPart(id="u3", text="stale")),),
        )


async def test_concurrent_appends_have_exactly_one_winner(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    results = await asyncio.gather(
        repository.append(created.id, OWNER, 0, (draft(Role.USER, TextPart(id="a", text="A")),)),
        repository.append(created.id, OWNER, 0, (draft(Role.USER, TextPart(id="b", text="B")),)),
        return_exceptions=True,
    )
    winners = [item for item in results if isinstance(item, PlaygroundAppended)]
    losers = [item for item in results if isinstance(item, StateConflict)]
    assert len(winners) == 1
    assert len(losers) == 1
    page = await repository.page(created.id, OWNER)
    assert page is not None
    assert page.session.revision == 1
    assert len(page.messages) == 1


async def test_append_round_trips_summary_and_cost_columns(
    repository: AsyncPlaygroundRepository,
) -> None:
    """The turn-parameter columns survive a real append and page read."""
    cost = chat_contracts.Cost(currency="USD", amount=Decimal("0.000007"), price_version="v1")
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    appended = await repository.append(
        created.id,
        OWNER,
        0,
        (
            PlaygroundMessageDraft(
                role=Role.ASSISTANT,
                parts=(
                    SummaryPart(id="s1", text="earlier turns"),
                    ReasoningPart(id="r1", text="why"),
                ),
                model="m1",
                provider="test-provider",
                reasoning_effort=ReasoningEffort.HIGH,
                cached_tokens=2,
                cost=cost,
            ),
        ),
    )
    stored = appended.messages[0]
    assert stored.provider == "test-provider"
    assert stored.reasoning_effort is ReasoningEffort.HIGH
    assert stored.cached_tokens == 2
    assert stored.cost == cost
    page = await repository.page(created.id, OWNER)
    assert page is not None
    assert page.messages[0].cost == cost
    assert [part.kind.value for part in page.messages[0].parts] == ["summary", "reasoning"]


def test_unavailable_keeps_the_typed_error_and_logs_the_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        error = AsyncRepository.unavailable("playground storage unavailable", ValueError("boom"))
    assert error.code == "service_unavailable"
    assert error.details == {"error": "ValueError"}
    # The cause stays in the log (traceback included), not in the envelope.
    assert any(record.exc_info for record in caplog.records)
    assert "ValueError" in caplog.text


async def test_archive_is_idempotent_and_makes_the_session_read_only(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    archived = await repository.archive(created.id, OWNER, now=MOMENT)
    assert archived is not None and archived.archived
    again = await repository.archive(created.id, OWNER, now=MOMENT + timedelta(hours=1))
    assert again is not None and again.archived_at == archived.archived_at
    with pytest.raises(StateConflict):
        await repository.append(
            created.id,
            OWNER,
            0,
            (draft(Role.USER, TextPart(id="a", text="blocked")),),
        )


async def test_cross_user_cannot_append_archive_or_delete(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(NotFound):
        await repository.append(
            created.id,
            OTHER,
            0,
            (draft(Role.USER, TextPart(id="a", text="intrusion")),),
        )
    assert await repository.archive(created.id, OTHER) is None
    assert await repository.delete(created.id, OTHER) is False
    assert (await repository.page(created.id, OWNER)) is not None


async def test_delete_removes_the_session_and_its_messages(
    storage: LlmStorageModule, repository: AsyncPlaygroundRepository
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(
        created.id,
        OWNER,
        0,
        (draft(Role.USER, TextPart(id="a", text="to be deleted")),),
    )
    assert await repository.delete(created.id, OWNER) is True
    assert (await repository.get(created.id, OWNER)) is None
    async with storage.connection():
        assert await AsyncPlaygroundMessageRecord.query().count() == 0


async def test_summary_advance_hides_covered_messages(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    appended = await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="u1", text="old question")),
            draft(Role.ASSISTANT, TextPart(id="a1", text="old answer")),
        ),
    )
    target = appended.messages[1].id
    updated = await repository.advance_summary(
        created.id,
        OWNER,
        PlaygroundSummaryUpdate(
            expected_revision=1,
            summary="The old exchange.",
            summarized_through=target,
        ),
    )
    assert updated.context_summary == "The old exchange."
    assert updated.summarized_through == target
    assert updated.revision == 2

    page = await repository.page(created.id, OWNER)
    assert page is not None
    service = AsyncPlaygroundService(
        repository, AsyncChatService(chat_config().catalog(), FakeChatProvider())
    )
    context = service.context_for(page)
    assert context.summary == "The old exchange."
    assert context.messages == ()

    await repository.append(
        created.id, OWNER, 2, (draft(Role.USER, TextPart(id="u2", text="new")),)
    )
    refreshed = await repository.page(created.id, OWNER)
    assert refreshed is not None
    assert [message.seq for message in service.context_for(refreshed).messages] == [2]

    with pytest.raises(StateConflict):
        await repository.advance_summary(
            created.id,
            OWNER,
            PlaygroundSummaryUpdate(
                expected_revision=3,
                summary="moving backwards",
                summarized_through=appended.messages[0].id,
            ),
        )
    with pytest.raises(NotFound):
        await repository.advance_summary(
            created.id,
            OWNER,
            PlaygroundSummaryUpdate(
                expected_revision=3,
                summary="not of this session",
                summarized_through="00000000-0000-0000-0000-000000000000",
            ),
        )


async def test_purge_expired_only_touches_archived_sessions(
    repository: AsyncPlaygroundRepository,
) -> None:
    live = await repository.create(OWNER, PlaygroundSessionCreate(title="live"))
    old = await repository.create(OWNER, PlaygroundSessionCreate(title="old"))
    recent = await repository.create(OWNER, PlaygroundSessionCreate(title="recent"))
    await repository.archive(old.id, OWNER, now=MOMENT - timedelta(days=30))
    await repository.archive(recent.id, OWNER, now=MOMENT)
    assert await repository.purge_expired(MOMENT - timedelta(days=7)) == 1
    assert (await repository.get(old.id, OWNER)) is None
    assert (await repository.get(recent.id, OWNER)) is not None
    assert (await repository.get(live.id, OWNER)) is not None


# ---- context budget ---------------------------------------------------------


async def test_context_budget_keeps_the_newest_message(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    drafts = tuple(draft(Role.USER, TextPart(id=f"u{index}", text="x" * 400)) for index in range(6))
    await repository.append(created.id, OWNER, 0, drafts)
    page = await repository.page(created.id, OWNER)
    assert page is not None
    service = AsyncPlaygroundService(
        repository,
        AsyncChatService(chat_config().catalog(), FakeChatProvider()),
        budget=ContextBudget(max_tokens=1, recent_messages=1, keep_tool_results=0),
    )
    context = service.context_for(page)
    assert context.plan.dropped
    assert context.messages
    assert context.messages[-1].seq == page.messages[-1].seq


# ---- service turns ----------------------------------------------------------


async def test_send_appends_the_whole_turn(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = FakeChatProvider(text="the model answer")
    service = AsyncPlaygroundService(
        repository, AsyncChatService(chat_config().catalog(), provider)
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    outcome = await service.send(created.id, OWNER, "hello there")
    assert provider.calls[0].request.messages[-1].content[0].text == "hello there"
    assert outcome.response.message.content[0].text == "the model answer"
    assert outcome.appended.session.revision == 1

    page = await service.page(created.id, OWNER)
    assert page is not None
    assert [message.role for message in page.messages] == [Role.USER, Role.ASSISTANT]
    assert page.messages[1].parts[0].kind.value == "text"
    stored_part = page.messages[1].parts[0]
    assert isinstance(stored_part, TextPart)
    assert stored_part.text == "the model answer"

    await service.send(created.id, OWNER, "again")
    # The first turn also made one best-effort title call; the latest call is
    # the second user turn, replayed with the whole stored history.
    replayed = provider.calls[-1].request.messages
    assert [message.role for message in replayed] == ["user", "assistant", "user"]


async def test_send_failure_appends_nothing(repository: AsyncPlaygroundRepository) -> None:
    provider = FakeChatProvider(error=UpstreamUnavailable("provider is down"))
    service = AsyncPlaygroundService(
        repository, AsyncChatService(chat_config().catalog(), provider)
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(UpstreamUnavailable):
        await service.send(created.id, OWNER, "hello")
    page = await service.page(created.id, OWNER)
    assert page is not None
    assert page.messages == ()
    assert page.session.revision == 0


async def test_send_refuses_blank_message_and_foreign_session(
    repository: AsyncPlaygroundRepository,
) -> None:
    service = AsyncPlaygroundService(
        repository, AsyncChatService(chat_config().catalog(), FakeChatProvider())
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(InvalidRequest):
        await service.send(created.id, OWNER, "   ")
    with pytest.raises(NotFound):
        await service.send(created.id, OTHER, "hi")


async def test_send_switches_model_mid_session(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = FakeChatProvider(text="the answer")
    service = AsyncPlaygroundService(repository, AsyncChatService(two_model_catalog(), provider))
    created = await service.create(OWNER, PlaygroundSessionCreate(model="m0"))
    await service.send(created.id, OWNER, "first")
    switched = await service.send(created.id, OWNER, "second", model="m1")

    # The first turn also makes one title call with the same model; the last
    # call is the second user turn with its per-turn override.
    assert provider.calls[0].request.model == "m0"
    assert provider.calls[-1].request.model == "m1"
    page = await service.page(created.id, OWNER)
    assert page is not None
    answers = [message for message in page.messages if message.role is Role.ASSISTANT]
    assert [message.model for message in answers] == ["m0", "m1"]
    # The per-turn override does not move the session's own default model.
    assert switched.appended.session.model == "m0"


async def test_send_records_the_turn_parameters_on_the_answer(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = FakeChatProvider(text="the answer", cached_tokens=2)
    service = AsyncPlaygroundService(
        repository, AsyncChatService(chat_config().catalog(), provider)
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.send(created.id, OWNER, "think hard", reasoning_effort=ReasoningEffort.HIGH)

    page = await service.page(created.id, OWNER)
    assert page is not None
    answer = page.messages[1]
    assert answer.provider == "openai-compatible"
    assert answer.reasoning_effort is ReasoningEffort.HIGH
    assert answer.cached_tokens == 2
    assert answer.cost is not None
    assert answer.cost.currency == "USD"
    assert answer.cost.price_version == "v1"
    assert answer.cost.amount > 0
    # The effort is recorded, never forwarded: this build's chat request has
    # no reasoning-effort field, so no vendor parameter is invented.
    assert "reasoning_effort" not in type(provider.calls[0].request).model_fields


def test_invalid_reasoning_effort_is_refused_by_the_draft() -> None:
    with pytest.raises(ValidationError):
        PlaygroundMessageDraft(role=Role.ASSISTANT, reasoning_effort="extreme")  # type: ignore[arg-type]


# ---- Web pages --------------------------------------------------------------


def make_identity(
    *, subject: str = "user-1", scopes: frozenset[str] | set[str] = frozenset()
) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=frozenset(scopes),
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


def web_app(
    storage: LlmStorageModule,
    provider: FakeChatProvider | None = None,
) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=web_config(),
        provider=provider or FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )


def signed_in_client(app: LlmCenterApp, session: WebSession) -> TestClient:
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client


def chat_client(
    storage: LlmStorageModule,
    *,
    subject: str = "user-1",
    scopes: frozenset[str] | set[str] = frozenset({Scopes.CHAT_INVOKE}),
    provider: FakeChatProvider | None = None,
) -> tuple[TestClient, WebSession, FakeChatProvider]:
    identity = make_identity(subject=subject, scopes=scopes)
    session = make_session(identity)
    actual_provider = provider or FakeChatProvider()
    client = signed_in_client(web_app(storage, actual_provider), session)
    return client, session, actual_provider


def create_session(client: TestClient, session: WebSession, title: str = "Web session") -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": title, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


async def test_sessions_page_requires_login(storage: LlmStorageModule) -> None:
    client = TestClient(web_app(storage).fastapi())
    response = client.get("/playground/sessions", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login?next=")


async def test_sessions_page_requires_the_chat_scope(storage: LlmStorageModule) -> None:
    client, _session, _provider = chat_client(storage, scopes=frozenset())
    response = client.get("/playground/sessions")
    assert response.status_code == 403
    assert Scopes.CHAT_INVOKE in response.text


async def test_list_page_renders_and_creates(storage: LlmStorageModule) -> None:
    client, session, _provider = chat_client(storage)
    listing = client.get("/playground/sessions")
    assert listing.status_code == 200
    assert "New session" in listing.text
    assert "No playground session yet." in listing.text

    session_id = create_session(client, session)
    detail = client.get(f"/playground/sessions/{session_id}")
    assert detail.status_code == 200
    assert "Web session" in detail.text
    assert "No message yet." in detail.text


async def test_send_from_the_page_appends_and_renders(storage: LlmStorageModule) -> None:
    client, session, provider = chat_client(storage)
    session_id = create_session(client, session)
    sent = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": "explain CAP", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert sent.status_code == 303
    assert provider.calls[0].request.messages[-1].content[0].text == "explain CAP"

    detail = client.get(f"/playground/sessions/{session_id}")
    assert detail.status_code == 200
    assert "explain CAP" in detail.text
    assert "the fake answer" in detail.text
    assert "revision 1" in detail.text


async def test_send_without_csrf_is_rejected(storage: LlmStorageModule) -> None:
    client, session, provider = chat_client(storage)
    session_id = create_session(client, session)
    response = client.post(f"/playground/sessions/{session_id}/messages", data={"message": "hi"})
    assert response.status_code == 403
    assert "csrf_rejected" in response.text
    assert provider.calls == []


async def test_web_send_forwards_model_and_reasoning_effort(
    storage: LlmStorageModule,
) -> None:
    client, session, provider = chat_client(storage)
    session_id = create_session(client, session)
    sent = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={
            "message": "explain CAP",
            "model": "default",
            "reasoning_effort": "high",
            "csrf_token": session.csrf_token,
        },
        follow_redirects=False,
    )
    assert sent.status_code == 303
    assert provider.calls[0].request.model == "default"
    page = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert page is not None
    answer = page.messages[-1]
    assert answer.model == "default"
    assert answer.reasoning_effort is ReasoningEffort.HIGH
    detail = client.get(f"/playground/sessions/{session_id}")
    assert "Reasoning: High" in detail.text


async def test_web_send_refuses_an_unknown_reasoning_effort(
    storage: LlmStorageModule,
) -> None:
    client, session, provider = chat_client(storage)
    session_id = create_session(client, session)
    response = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={
            "message": "hi",
            "reasoning_effort": "extreme",
            "csrf_token": session.csrf_token,
        },
    )
    assert response.status_code == 200
    assert "invalid_request" in response.text
    assert "Choose one of the offered reasoning efforts." in response.text
    assert provider.calls == []


async def test_foreign_session_is_not_found(storage: LlmStorageModule) -> None:
    owner_client, owner_session, _provider = chat_client(storage)
    session_id = create_session(owner_client, owner_session)
    other_client, other_session, _other_provider = chat_client(storage, subject="user-2")
    assert other_client.get(f"/playground/sessions/{session_id}").status_code == 404
    response = other_client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": "intrusion", "csrf_token": other_session.csrf_token},
    )
    assert response.status_code == 404


async def test_session_page_renders_summary_and_tool_parts(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncPlaygroundRepository(storage)
    created = await repository.create(OWNER, PlaygroundSessionCreate(title="Rich"))
    appended = await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="u1", text="question")),
            draft(
                Role.ASSISTANT,
                ToolCallPart(
                    id="tool-1",
                    call=ToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"}),
                    state=ToolState.COMPLETED,
                    display=ToolCallDisplay.for_call("Weather lookup", "Paris: 21 C"),
                ),
            ),
        ),
    )
    await repository.advance_summary(
        created.id,
        OWNER,
        PlaygroundSummaryUpdate(
            expected_revision=1,
            summary="Earlier turns are compressed.",
            summarized_through=appended.messages[1].id,
        ),
    )
    client, _session, _provider = chat_client(storage)
    response = client.get(f"/playground/sessions/{created.id}")
    assert response.status_code == 200
    assert "Earlier turns are compressed." in response.text
    assert 'data-part="tool_call"' in response.text
    assert "Weather lookup" in response.text
    assert "Paris: 21 C" in response.text
    assert "Completed" in response.text


async def test_session_page_collapses_reasoning_parts(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncPlaygroundRepository(storage)
    created = await repository.create(OWNER, PlaygroundSessionCreate(title="Thinking"))
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(
                Role.ASSISTANT,
                ReasoningPart(id="reasoning-1", text="weigh the options"),
                TextPart(id="text-1", text="the answer"),
            ),
        ),
    )
    client, _session, _provider = chat_client(storage)
    response = client.get(f"/playground/sessions/{created.id}")
    assert response.status_code == 200
    assert (
        '<details class="assist-part assist-part--reasoning" data-part="reasoning">'
        in response.text
    )
    assert '<summary class="assist-part__summary">Reasoning</summary>' in response.text
    assert "weigh the options" in response.text


async def test_archive_and_delete_from_the_page(storage: LlmStorageModule) -> None:
    client, session, _provider = chat_client(storage)
    session_id = create_session(client, session)
    archived = client.post(
        f"/playground/sessions/{session_id}/archive",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert archived.status_code == 303
    detail = client.get(f"/playground/sessions/{session_id}")
    assert "Archived sessions are read-only" in detail.text
    assert 'name="message"' not in detail.text
    assert session_id not in client.get("/playground/sessions").text
    assert session_id in client.get("/playground/sessions?archived=1").text

    deleted = client.post(
        f"/playground/sessions/{session_id}/delete",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert deleted.status_code == 303
    assert deleted.headers["location"] == "/playground/sessions"
    assert client.get(f"/playground/sessions/{session_id}").status_code == 404


async def test_sessions_page_without_storage_is_unavailable() -> None:
    identity = make_identity(scopes={Scopes.CHAT_INVOKE})
    app = LlmCenterApp.build(
        config=web_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
    )
    client = signed_in_client(app, make_session(identity))
    response = client.get("/playground/sessions")
    assert response.status_code == 503
    assert "service_unavailable" in response.text


# ---- catalogs ---------------------------------------------------------------


def test_new_msgids_are_translated_in_every_catalog() -> None:
    i18n = WebI18n.discover()
    msgids = (
        "Sessions",
        "Playground sessions",
        "New session",
        "Start session",
        "Untitled session",
        "No playground session yet.",
        "Archived sessions are read-only. Delete it or start a new one.",
        "Delete permanently",
        "Rename",
        "Session title",
        "Save title",
        "The session title was updated.",
        "Enter a title of at most 200 characters.",
        "Enter a message to send.",
        "Older messages are compressed into this summary before the model reads them.",
        "Reasoning",
        "Reasoning effort",
        "Low",
        "Medium",
        "High",
        "Not specified",
        "cached tokens",
        "Choose one of the offered reasoning efforts.",
        "Model parameters",
        "Prices are per million tokens. Expand a model to see its capabilities.",
        "Tool calling",
        "Input modalities",
        "Image sources",
        "Image detail",
        "Sampling parameters",
        "Structured output",
        "Cached input price",
        "None",
        "No model is available in the catalog.",
        "Requested: %(model)s → served: %(upstream)s",
        "Requested: %(model)s",
        "Served: %(upstream)s",
        "Do not save this run",
        "Saved in your sessions.",
        "View the stored run",
        "This run was not saved.",
        "Replay this run",
        "This is a recorded simulation. A replay starts a new run and never overwrites this one.",
        "Sending again is a new request; the previous answer is never reused.",
        "Mode",
        "All modes",
        "Chat",
        "Simulation",
        "Filter",
        "Scripted model",
        "Storage is not configured, so runs are not saved.",
        "Run a built-in demo script through the assist playground: no provider, no "
        "network. Runs are saved in your sessions by default; you can delete them, "
        "and archived sessions can be purged after their retention period.",
        "Your saved conversations with the chat service. Only you can see them; "
        "you can delete them at any time.",
        "Hello! This answer comes from a scripted model: no provider was called.",
    )
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        for msgid in msgids:
            assert msgid in entries, f"{code} misses {msgid!r}"
            assert entries[msgid].string, f"{code} leaves {msgid!r} untranslated"
