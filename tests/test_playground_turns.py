# tests/test_playground_turns.py

"""Resumable Playground turns: migration 20, the SQL TurnStore, the detached
executor, the checkpointing journal and the resumable SSE stream.

No provider and no network: the chat provider is a fake, the store runs on an
in-process SQLite database and the clocks are advanced by the tests, so lease
and checkpoint windows are never waited for.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import (
    AssistantEvent,
    AssistantReply,
    PartCreated,
    PartFinished,
    PartUpdated,
    StepFinished,
    StepStarted,
    TextPart,
    TurnAppend,
    TurnConflict,
    TurnFinished,
    TurnLeaseExpired,
    TurnNotFound,
    TurnOpen,
    TurnState,
    TurnStore,
)
from rhosocial.agentplane.errors import ServiceUnavailable, ValidationError
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.errors import UpstreamUnavailable
from rhosocial.llm_center.contracts.playground import (
    PlaygroundSessionCreate,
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
from rhosocial.llm_center.services.turns import (
    AsyncPlaygroundTurnExecutor,
    AsyncTurnEventJournal,
)
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.playground import (
    AsyncPlaygroundRepository,
    AsyncPlaygroundTurnStore,
)
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession
from rhosocial.llm_center.web.turns import AsyncTurnEventStream

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")
MOMENT = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
SESSION_ID = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")


# ---- fixtures and fakes ------------------------------------------------------


class MutableClock:
    """A clock the test advances, so no lease or checkpoint test sleeps."""

    def __init__(self, instant: datetime) -> None:
        self.instant = instant

    def now(self, tz: object = None) -> datetime:
        if tz is None:
            return self.instant
        return self.instant.astimezone(tz)  # type: ignore[arg-type]

    def advance(self, seconds: float) -> None:
        self.instant = self.instant + timedelta(seconds=seconds)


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


class GatedChatProvider(FakeChatProvider):
    """A provider that blocks until the test releases it.

    The gate makes the window between "the turn is running" and "the answer
    exists" observable, which is where cancel, shutdown and live subscription
    tests act.
    """

    def __init__(self, *, text: str = "the gated answer") -> None:
        super().__init__(text=text)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.entered.set()
        await self.release.wait()
        return await super().complete(call)


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "turns.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def chat_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )


def make_service(
    repository: AsyncPlaygroundRepository,
    provider: FakeChatProvider,
) -> AsyncPlaygroundService:
    return AsyncPlaygroundService(repository, AsyncChatService(chat_config().catalog(), provider))


async def make_session(service: AsyncPlaygroundService) -> str:
    created = await service.create(OWNER, PlaygroundSessionCreate(title="turns"))
    return created.id


def event_json(marker: str) -> dict:
    return PartCreated(part=TextPart(id=f"part-{marker}", text=marker)).to_json()


def frame_ids(frames: Sequence[str]) -> list[int]:
    """The SSE ``id`` of every event frame, in order."""
    ids: list[int] = []
    for frame in frames:
        for line in frame.splitlines():
            if line.startswith("id: "):
                ids.append(int(line[4:]))
    return ids


async def collect(stream: AsyncTurnEventStream, *, timeout: float = 10.0) -> list[str]:
    """Every frame of one stream, bounded so a stuck test fails instead of hanging."""
    frames: list[str] = []

    async def consume() -> None:
        async for frame in stream:
            frames.append(frame)

    await asyncio.wait_for(consume(), timeout)
    return frames


# ---- migration 20 and the SQL TurnStore --------------------------------------


async def test_migration_twenty_creates_the_turn_tables(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m20.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            for table in ("llm_playground_turns", "llm_playground_turn_events"):
                assert await backend.introspector.table_exists(table) is True
        await SchemaApplier.provision_module(module)
    finally:
        await module.close()


async def test_turn_store_satisfies_the_port(storage: LlmStorageModule) -> None:
    assert isinstance(AsyncPlaygroundTurnStore(storage), TurnStore)


async def test_open_append_replay_and_resume_reads(storage: LlmStorageModule) -> None:
    store = AsyncPlaygroundTurnStore(storage)
    turn = await store.open(TurnOpen(session_id=SESSION_ID, owner="worker-1"))
    assert turn.state is TurnState.RUNNING
    assert turn.last_seq == 0
    assert turn.session_id == SESSION_ID
    assert await store.record(turn.turn_id) == turn

    first = await store.append(TurnAppend(turn.turn_id, 0, (event_json("a"), event_json("b"))))
    assert first.last_seq == 2
    # A verbatim replay returns the record and stores nothing.
    replay = await store.append(TurnAppend(turn.turn_id, 0, (event_json("a"), event_json("b"))))
    assert replay == first
    events = await store.events_after(turn.turn_id, 0, limit=10)
    assert [event.seq for event in events] == [1, 2]
    assert [event.event["kind"] for event in events] == ["part.created", "part.created"]
    assert await store.events_after(turn.turn_id, 2, limit=10) == ()

    with pytest.raises(TurnConflict):
        await store.append(TurnAppend(turn.turn_id, 0, (event_json("other"),)))
    with pytest.raises(TurnNotFound):
        await store.events_after(uuid4(), 0, limit=1)
    with pytest.raises(ValidationError):
        await store.events_after(turn.turn_id, 0, limit=0)
    assert await store.record(uuid4()) is None


async def test_a_finished_turn_refuses_appends_but_still_reads(
    storage: LlmStorageModule,
) -> None:
    store = AsyncPlaygroundTurnStore(storage)
    turn = await store.open(TurnOpen(session_id=SESSION_ID, owner="worker-1"))
    await store.append(TurnAppend(turn.turn_id, 0, (event_json("a"),)))
    finished = await store.finish(turn.turn_id, TurnState.COMPLETED, expected_seq=1)
    assert finished.state is TurnState.COMPLETED
    with pytest.raises(TurnFinished):
        await store.append(TurnAppend(turn.turn_id, 1, (event_json("b"),)))
    with pytest.raises(TurnFinished):
        await store.renew(turn.turn_id, lease_seconds=30)
    assert await store.finish(turn.turn_id, TurnState.COMPLETED, expected_seq=99) == finished
    with pytest.raises(TurnFinished):
        await store.finish(turn.turn_id, TurnState.FAILED, expected_seq=1)
    assert [event.seq for event in await store.events_after(turn.turn_id, 0, limit=10)] == [1]
    with pytest.raises(ValidationError):
        await store.finish(turn.turn_id, TurnState.RUNNING, expected_seq=1)


async def test_a_lapsed_lease_is_interrupted_by_expire(storage: LlmStorageModule) -> None:
    clock = MutableClock(MOMENT)
    store = AsyncPlaygroundTurnStore(storage, lease_seconds=30, clock=clock)
    turn = await store.open(TurnOpen(session_id=SESSION_ID, owner="worker-1"))
    clock.advance(31)
    with pytest.raises(TurnLeaseExpired):
        await store.append(TurnAppend(turn.turn_id, 0, (event_json("a"),)))
    with pytest.raises(TurnLeaseExpired):
        await store.renew(turn.turn_id, lease_seconds=30)
    with pytest.raises(TurnLeaseExpired):
        await store.finish(turn.turn_id, TurnState.COMPLETED, expected_seq=0)
    expired = await store.expire(clock.instant)
    assert [record.turn_id for record in expired] == [turn.turn_id]
    assert expired[0].state is TurnState.INTERRUPTED
    assert await store.expire(clock.instant) == ()
    with pytest.raises(TurnFinished):
        await store.append(TurnAppend(turn.turn_id, 0, (event_json("a"),)))


async def test_events_after_paginates(storage: LlmStorageModule) -> None:
    store = AsyncPlaygroundTurnStore(storage)
    turn = await store.open(TurnOpen(session_id=SESSION_ID, owner="worker-1"))
    await store.append(
        TurnAppend(turn.turn_id, 0, tuple(event_json(str(index)) for index in range(5)))
    )
    first = await store.events_after(turn.turn_id, 0, limit=2)
    second = await store.events_after(turn.turn_id, first[-1].seq, limit=2)
    last = await store.events_after(turn.turn_id, second[-1].seq, limit=2)
    assert [event.seq for event in first + second + last] == [1, 2, 3, 4, 5]


# ---- the executor and its journal --------------------------------------------


async def test_turn_events_follow_part_boundaries(storage: LlmStorageModule) -> None:
    repository = AsyncPlaygroundRepository(storage)
    service = make_service(repository, FakeChatProvider(text="the fake answer"))
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)

    handle = await executor.start(session_id, OWNER, "hello there")
    result = await handle.wait()

    assert result.error is None
    assert result.value is not None
    record = await store.record(handle.turn_id)
    assert record is not None
    assert record.state is TurnState.COMPLETED
    events = await store.events_after(handle.turn_id, 0, limit=1000)
    assert [event.seq for event in events] == list(range(1, len(events) + 1))
    parsed = [AssistantEvent.from_json(event.event) for event in events]
    assert any(isinstance(event, StepStarted) for event in parsed)
    assert any(isinstance(event, StepFinished) for event in parsed)
    part_events = [event for event in parsed if not isinstance(event, (StepStarted, StepFinished))]
    created = [event.part.id for event in part_events if isinstance(event, PartCreated)]
    finished = [event.part_id for event in part_events if isinstance(event, PartFinished)]
    stored = [part.id for message in result.value.appended.messages for part in message.parts]
    assert created == stored
    assert finished == stored
    reply = AssistantReply.fold(part_events)
    assert "hello there" in reply.text
    assert "the fake answer" in reply.text


async def test_checkpoint_merges_text_updates(storage: LlmStorageModule) -> None:
    clock = MutableClock(MOMENT)
    store = AsyncPlaygroundTurnStore(storage, clock=clock)
    turn = await store.open(TurnOpen(session_id=SESSION_ID, owner="worker-1"))
    journal = AsyncTurnEventJournal(store, turn.turn_id, clock=clock, checkpoint_seconds=0.3)
    part = TextPart(id="text-1", text="")
    await journal.emit(PartCreated(part=part))
    text = "x" * 1000
    for end in range(100, len(text) + 1, 100):
        await journal.emit(PartUpdated(part=replace(part, text=text[:end])))
    # Every update landed inside the window: one merged checkpoint, the last.
    await journal.flush()
    events = await store.events_after(turn.turn_id, 0, limit=100)
    updates = [event for event in events if event.event["kind"] == "part.updated"]
    assert len(updates) == 1
    assert updates[0].event["part"]["text"] == text

    clock.advance(0.4)
    await journal.emit(PartUpdated(part=replace(part, text=text + "y" * 100)))
    await journal.flush()
    events = await store.events_after(turn.turn_id, 0, limit=100)
    updates = [event for event in events if event.event["kind"] == "part.updated"]
    assert len(updates) == 2
    assert updates[-1].event["part"]["text"] == text + "y" * 100


async def test_two_subscribers_receive_the_same_turn(storage: LlmStorageModule) -> None:
    provider = GatedChatProvider(text="shared answer")
    service = make_service(AsyncPlaygroundRepository(storage), provider)
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)

    handle = await executor.start(session_id, OWNER, "hi")
    await provider.entered.wait()
    left = asyncio.create_task(
        collect(
            AsyncTurnEventStream(
                store,
                handle.turn_id,
                notifier=executor.notifier,
                heartbeat_seconds=0.02,
            )
        )
    )
    right = asyncio.create_task(
        collect(
            AsyncTurnEventStream(
                store,
                handle.turn_id,
                notifier=executor.notifier,
                heartbeat_seconds=0.02,
            )
        )
    )
    await asyncio.sleep(0.05)
    provider.release.set()
    left_frames, right_frames = await asyncio.gather(left, right)

    left_ids = frame_ids(left_frames)
    right_ids = frame_ids(right_frames)
    assert left_ids == right_ids
    assert left_ids == list(range(1, len(left_ids) + 1))
    assert any(frame.startswith("event: turn") for frame in left_frames)
    assert any(frame.startswith("event: turn") for frame in right_frames)


async def test_a_silent_turn_stream_reports_heartbeats(storage: LlmStorageModule) -> None:
    provider = GatedChatProvider()
    service = make_service(AsyncPlaygroundRepository(storage), provider)
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)

    handle = await executor.start(session_id, OWNER, "slow")
    await provider.entered.wait()
    frames = await collect(
        AsyncTurnEventStream(
            store,
            handle.turn_id,
            notifier=executor.notifier,
            heartbeat_seconds=0.01,
            max_idle=2,
        )
    )
    assert ": keep-alive\n\n" in frames
    assert not any(frame.startswith("event: turn") for frame in frames)
    await executor.cancel(handle.turn_id)
    await handle.wait()


async def test_reconnect_from_last_event_id_does_not_repeat(
    storage: LlmStorageModule,
) -> None:
    service = make_service(AsyncPlaygroundRepository(storage), FakeChatProvider())
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)
    handle = await executor.start(session_id, OWNER, "hello")
    await handle.wait()

    complete = await collect(AsyncTurnEventStream(store, handle.turn_id, heartbeat_seconds=0.01))
    all_ids = frame_ids(complete)
    assert all_ids
    split = all_ids[len(all_ids) // 2]
    resumed = await collect(
        AsyncTurnEventStream(store, handle.turn_id, after=split, heartbeat_seconds=0.01)
    )
    assert frame_ids(resumed) == [seq for seq in all_ids if seq > split]


async def test_cancel_keeps_stored_events_and_marks_cancelled(
    storage: LlmStorageModule,
) -> None:
    provider = GatedChatProvider()
    service = make_service(AsyncPlaygroundRepository(storage), provider)
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)

    handle = await executor.start(session_id, OWNER, "slow")
    await provider.entered.wait()
    assert await executor.cancel(handle.turn_id) is True
    await handle.wait()

    record = await store.record(handle.turn_id)
    assert record is not None
    assert record.state is TurnState.CANCELLED
    events = await store.events_after(handle.turn_id, 0, limit=100)
    # The step event written before the model call survives the cancellation.
    assert [event.event["kind"] for event in events] == ["step.started"]
    assert record.last_seq == len(events)
    assert await executor.cancel(handle.turn_id) is False


async def test_model_failure_marks_failed_with_an_error_event(
    storage: LlmStorageModule,
) -> None:
    provider = FakeChatProvider(error=UpstreamUnavailable("provider is down"))
    service = make_service(AsyncPlaygroundRepository(storage), provider)
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)

    handle = await executor.start(session_id, OWNER, "doomed")
    result = await handle.wait()

    assert isinstance(result.error, UpstreamUnavailable)
    record = await store.record(handle.turn_id)
    assert record is not None
    assert record.state is TurnState.FAILED
    events = await store.events_after(handle.turn_id, 0, limit=100)
    errors = [event for event in events if event.event["kind"] == "error"]
    assert len(errors) == 1
    assert "provider is down" in errors[0].event["message"]


async def test_shutdown_interrupts_running_turns(storage: LlmStorageModule) -> None:
    provider = GatedChatProvider()
    service = make_service(AsyncPlaygroundRepository(storage), provider)
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)

    handle = await executor.start(session_id, OWNER, "slow")
    await provider.entered.wait()
    await executor.shutdown()

    record = await store.record(handle.turn_id)
    assert record is not None
    assert record.state is TurnState.INTERRUPTED
    assert executor.running == ()
    with pytest.raises(ServiceUnavailable):
        await executor.start(session_id, OWNER, "too late")


async def test_recover_interrupts_lapsed_turns(storage: LlmStorageModule) -> None:
    clock = MutableClock(MOMENT)
    service = make_service(AsyncPlaygroundRepository(storage), FakeChatProvider())
    store = AsyncPlaygroundTurnStore(storage, lease_seconds=30, clock=clock)
    executor = AsyncPlaygroundTurnExecutor(service, store, clock=clock)
    turn = await store.open(TurnOpen(session_id=SESSION_ID, owner="worker-1"))
    assert await executor.recover() == ()
    clock.advance(31)
    expired = await executor.recover()
    assert [record.turn_id for record in expired] == [turn.turn_id]
    assert expired[0].state is TurnState.INTERRUPTED


async def test_deleting_a_session_removes_its_turns(storage: LlmStorageModule) -> None:
    service = make_service(AsyncPlaygroundRepository(storage), FakeChatProvider())
    store = AsyncPlaygroundTurnStore(storage)
    executor = AsyncPlaygroundTurnExecutor(service, store)
    session_id = await make_session(service)
    handle = await executor.start(session_id, OWNER, "hello")
    await handle.wait()
    assert await store.for_session(session_id)
    await service.delete(session_id, OWNER)
    assert await store.for_session(session_id) == ()
    assert await store.record(handle.turn_id) is None


async def test_for_session_lists_newest_first(storage: LlmStorageModule) -> None:
    clock = MutableClock(MOMENT)
    store = AsyncPlaygroundTurnStore(storage, clock=clock)
    session_id = str(uuid4())
    first = await store.open(TurnOpen(session_id=UUID(session_id), owner="worker-1"))
    clock.advance(1)
    second = await store.open(TurnOpen(session_id=UUID(session_id), owner="worker-1"))
    turns = await store.for_session(session_id)
    assert [record.turn_id for record in turns] == [second.turn_id, first.turn_id]


# ---- the Web endpoints -------------------------------------------------------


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


def make_web_session(identity: WebIdentity) -> WebSession:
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


def chat_client(
    storage: LlmStorageModule,
    *,
    subject: str = "user-1",
    provider: FakeChatProvider | None = None,
) -> tuple[TestClient, WebSession]:
    identity = make_identity(subject=subject, scopes={Scopes.CHAT_INVOKE})
    session = make_web_session(identity)
    client = TestClient(web_app(storage, provider).fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Turn session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


async def send_web_message(
    storage: LlmStorageModule,
    client: TestClient,
    session: WebSession,
    session_id: str,
    message: str = "hello",
) -> str:
    """Send one message and return the id of the turn it ran."""
    response = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": message, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    # The turn store lives in the same SQLite file the app just wrote.
    turns = await AsyncPlaygroundTurnStore(storage).for_session(session_id)
    assert turns
    return str(turns[0].turn_id)


async def test_turn_events_page_requires_login(storage: LlmStorageModule) -> None:
    client = TestClient(web_app(storage).fastapi())
    response = client.get(
        f"/playground/sessions/{uuid4()}/turns/{uuid4()}/events",
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login")


async def test_sse_endpoint_replays_a_finished_turn_and_resumes(
    storage: LlmStorageModule,
) -> None:
    client, session = chat_client(storage)
    session_id = create_session(client, session)
    turn_id = await send_web_message(storage, client, session, session_id)
    url = f"/playground/sessions/{session_id}/turns/{turn_id}/events"

    response = client.get(url)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert "retry: 2000" in body
    assert "id: 1\n" in body
    assert "event: turn" in body

    resumed = client.get(url, headers={"Last-Event-ID": "1"})
    assert resumed.status_code == 200
    assert "id: 1\n" not in resumed.text
    assert "id: 2\n" in resumed.text


async def test_another_users_turn_is_not_found(storage: LlmStorageModule) -> None:
    owner_client, owner_session = chat_client(storage)
    session_id = create_session(owner_client, owner_session)
    turn_id = await send_web_message(storage, owner_client, owner_session, session_id)
    other_client, other_session = chat_client(storage, subject="user-2")

    events = other_client.get(
        f"/playground/sessions/{session_id}/turns/{turn_id}/events",
        follow_redirects=False,
    )
    assert events.status_code == 404
    cancel = other_client.post(
        f"/playground/sessions/{session_id}/turns/{turn_id}/cancel",
        data={"csrf_token": other_session.csrf_token},
        follow_redirects=False,
    )
    assert cancel.status_code == 404


async def test_cancel_endpoint_marks_a_running_turn(storage: LlmStorageModule) -> None:
    client, session = chat_client(storage)
    session_id = create_session(client, session)
    store = AsyncPlaygroundTurnStore(storage)
    turn = await store.open(TurnOpen(session_id=UUID(session_id), owner="worker-1"))

    response = client.post(
        f"/playground/sessions/{session_id}/turns/{turn.turn_id}/cancel",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    record = await store.record(turn.turn_id)
    assert record is not None
    assert record.state is TurnState.CANCELLED


async def test_a_turn_of_another_session_is_not_found(storage: LlmStorageModule) -> None:
    client, session = chat_client(storage)
    first = create_session(client, session)
    second = create_session(client, session)
    turn_id = await send_web_message(storage, client, session, first)
    response = client.get(
        f"/playground/sessions/{second}/turns/{turn_id}/events",
        follow_redirects=False,
    )
    assert response.status_code == 404
