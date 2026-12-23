# tests/test_playground_context.py

"""Context accounting: segments, stable prefix, budget, storage and the Web panel."""

from __future__ import annotations

import json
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
    ContextSegment,
    Message,
    MessagePart,
    Role,
    TextPart,
)
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.playground import (
    PlaygroundContextMeter,
    PlaygroundContextSegment,
    PlaygroundContextSource,
    PlaygroundContextUsage,
    PlaygroundMessageDraft,
    PlaygroundSessionCreate,
    PlaygroundSummaryUpdate,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.contracts.tokens import TokenCounter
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
from rhosocial.llm_center.storage.records import AsyncPlaygroundMessageRecord
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
MOMENT = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
WINDOW = 5000


# ---- fixtures and fakes ------------------------------------------------------


class FakeChatProvider:
    """A provider that answers deterministically and records its calls."""

    def __init__(self, *, text: str = "the fake answer", cached_tokens: int = 0) -> None:
        self.text = text
        self.cached_tokens = cached_tokens
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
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
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


def catalog(context_window: int = WINDOW) -> ModelCatalog:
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
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "ctx.db"))),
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


def make_identity() -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject="user-1",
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


def web_client(
    storage: LlmStorageModule,
    provider: FakeChatProvider,
    *,
    context_window: int = WINDOW,
) -> tuple[TestClient, WebSession]:
    """A signed-in client over the real app, with a known catalog window."""
    session = make_session(make_identity())
    app = LlmCenterApp.build(
        config=web_config(),
        provider=provider,
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
        catalog=catalog(context_window),
    )
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Context session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def send(client: TestClient, session: WebSession, session_id: str, message: str) -> None:
    response = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": message, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303


# ---- composition ------------------------------------------------------------


async def test_segments_follow_the_assembly_order_with_a_stable_prefix(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate(title="Ordered"))
    old = await repository.append(
        created.id,
        OWNER,
        0,
        (
            draft(Role.USER, TextPart(id="old-1", text="older question")),
            draft(Role.ASSISTANT, TextPart(id="old-2", text="older answer")),
        ),
    )
    await repository.advance_summary(
        created.id,
        OWNER,
        PlaygroundSummaryUpdate(
            expected_revision=1,
            summary="Earlier turns.",
            summarized_through=old.messages[-1].id,
        ),
    )
    await repository.append(
        created.id,
        OWNER,
        2,
        tuple(
            draft(Role.USER, TextPart(id=f"h{index}", text=f"history {index}"))
            for index in range(4)
        ),
    )
    page = await repository.page(created.id, OWNER)
    assert page is not None
    service = AsyncPlaygroundService(
        repository,
        AsyncChatService(catalog(), FakeChatProvider()),
        budget=ContextBudget(max_tokens=4000, recent_messages=2, keep_tool_results=2),
    )
    pending = Message(role=Role.USER, parts=(TextPart(id="pending-1", text="now"),))
    context = service.context_for(page, pending=(pending,))
    usage = PlaygroundContextMeter.measure(context, counter=TokenCounter(), current=pending)

    kinds = [segment.kind for segment in usage.segments]
    assert kinds[0] == PlaygroundContextSource.SUMMARY.value
    assert kinds[-1] == PlaygroundContextSource.CURRENT.value
    assert set(kinds[1:-1]) == {PlaygroundContextSource.HISTORY.value}
    assert usage.segments[-1].source_id == "pending-1"
    assert usage.segments[-1].stable is False
    assert usage.segments[0].stable is True
    # recent_messages=2 over 5 planned messages keeps the first three stable.
    history = [segment for segment in usage.segments if segment.kind == "history"]
    assert [segment.stable for segment in history] == [True, True, True, False]
    assert usage.budget == 4000
    assert usage.to_assist().stable_tokens == sum(
        segment.tokens for segment in usage.segments if segment.stable
    )


async def test_tool_catalog_leads_the_composition_and_is_stable(
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    page = await repository.page(created.id, OWNER)
    assert page is not None
    service = AsyncPlaygroundService(repository, AsyncChatService(catalog(), FakeChatProvider()))
    tool = chat_contracts.ToolDefinition(
        name="weather",
        description="Look up the weather",
        input_schema={"type": "object", "properties": {}},
    )
    context = service.context_for(page)
    usage = PlaygroundContextMeter.measure(context, counter=TokenCounter(), tools=(tool,))
    first = usage.segments[0]
    assert first.kind == PlaygroundContextSource.TOOLS.value
    assert first.source_id == "tool:weather"
    assert first.stable is True
    assert first.tokens == PlaygroundContextMeter.tool_tokens(tool, TokenCounter())
    assert first.tokens > 0


# ---- budget -----------------------------------------------------------------


async def test_the_budget_is_the_selected_models_context_window(
    repository: AsyncPlaygroundRepository,
) -> None:
    service = AsyncPlaygroundService(
        repository, AsyncChatService(catalog(1234), FakeChatProvider())
    )
    assert service.context_window("m0") == 1234
    assert service.context_window("stale-model") == service.DEFAULT_MAX_CONTEXT_TOKENS
    assert service.context_window() == 1234
    budget = service.budget_for("m0")
    assert budget.max_tokens == 1234
    assert budget.recent_messages == service.budget.recent_messages


async def test_send_accounts_the_turn_against_the_model_window(
    repository: AsyncPlaygroundRepository,
) -> None:
    service = AsyncPlaygroundService(repository, AsyncChatService(catalog(), FakeChatProvider()))
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.send(created.id, OWNER, "hello there")
    page = await service.page(created.id, OWNER)
    assert page is not None
    answer = page.messages[-1]
    usage = answer.context_usage
    assert usage is not None
    assert usage.budget == WINDOW
    assert usage.actual is not None
    assert usage.prompt_tokens == 3  # the provider-reported prompt, not the estimate
    assert usage.estimated_tokens > 3
    assert usage.cache_hit_rate == 0.0


# ---- actual versus estimate -------------------------------------------------


async def test_actual_usage_is_preferred_for_the_total_and_the_cache(
    repository: AsyncPlaygroundRepository,
) -> None:
    provider = FakeChatProvider(cached_tokens=2)
    service = AsyncPlaygroundService(repository, AsyncChatService(catalog(), provider))
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.send(created.id, OWNER, "hello")
    page = await service.page(created.id, OWNER)
    assert page is not None
    usage = page.messages[-1].context_usage
    assert usage is not None
    assert usage.actual is not None
    assert usage.cached_tokens == 2
    assert usage.prompt_tokens == 3
    assert usage.cache_hit_rate == pytest.approx(2 / 3)
    assert usage.utilization == pytest.approx(3 / WINDOW)
    # Without a provider report the same object falls back to the estimate.
    estimated = PlaygroundContextUsage(segments=usage.segments, budget=WINDOW)
    assert estimated.prompt_tokens == estimated.estimated_tokens
    assert estimated.cached_tokens == 0
    assert estimated.cache_hit_rate == 0.0


# ---- storage ----------------------------------------------------------------


async def test_context_usage_round_trips_as_jsonb(
    storage: LlmStorageModule,
    repository: AsyncPlaygroundRepository,
) -> None:
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    segments = (
        ContextSegment(kind="summary", source_id="summary", tokens=7, stable=True),
        ContextSegment(kind="current", source_id="u1", tokens=4),
    )
    usage = PlaygroundContextUsage(
        segments=tuple(PlaygroundContextSegment.of(segment) for segment in segments),
        budget=WINDOW,
        actual=chat_contracts.Usage(
            input_tokens=10, output_tokens=2, cached_tokens=5, source="provider"
        ),
    )
    appended = await repository.append(
        created.id,
        OWNER,
        0,
        (
            PlaygroundMessageDraft(
                role=Role.ASSISTANT,
                parts=(TextPart(id="a1", text="the answer"),),
                context_usage=usage,
            ),
        ),
        now=MOMENT,
    )
    assert appended.messages[0].context_usage == usage
    page = await repository.page(created.id, OWNER)
    assert page is not None
    assert page.messages[0].context_usage == usage
    async with storage.connection():
        record = await AsyncPlaygroundMessageRecord.find_one(
            AsyncPlaygroundMessageRecord.c.id == appended.messages[0].id
        )
    assert record is not None
    assert isinstance(record.context_usage, dict)
    assert set(record.context_usage) == {"schema_version", "segments", "budget", "actual"}
    # Only the accounting is stored, never a prompt text.
    assert "the answer" not in json.dumps(record.context_usage)


def test_context_usage_decoding_refuses_tampering() -> None:
    usage = PlaygroundContextUsage(budget=10)
    stored = usage.to_json()
    assert PlaygroundContextUsage.from_json(stored) == usage
    assert PlaygroundContextUsage.from_json(json.dumps(stored)) == usage
    with pytest.raises(ValueError):
        PlaygroundContextUsage.from_json({**stored, "schema_version": 999})
    with pytest.raises(ValueError):
        PlaygroundContextUsage.from_json({**stored, "prompt": "secret"})
    with pytest.raises(TypeError):
        PlaygroundContextUsage.from_json(["not", "an", "object"])


async def test_migration_sixteen_adds_the_context_usage(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m16.db"))),
        schema=None,
    )
    try:
        assert await module.migrate() == tuple(range(1, 21))
        # Rebuild the migration-15 shape: the column is gone and the history no
        # longer knows step 16, so migrate() must add it again.
        async with module.connection() as backend:
            await backend.execute(
                'ALTER TABLE "llm_playground_messages" DROP COLUMN "context_usage"'
            )
            await backend.execute('DELETE FROM "llm_schema_migrations" WHERE "version" = 16')
            backend.introspector.clear_cache()
        assert await module.migrate() == (16,)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_playground_messages")
            }
        assert "context_usage" in columns
    finally:
        await module.close()


# ---- Web page ---------------------------------------------------------------


async def test_session_page_renders_the_context_panel(storage: LlmStorageModule) -> None:
    provider = FakeChatProvider()
    client, session = web_client(storage, provider)
    session_id = create_session(client, session)
    send(client, session, session_id, "first question")
    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert "data-context-meter" in page.text
    assert 'class="assist-context__bar"' in page.text
    assert "assist-context__segment" in page.text
    assert "data-context-source" in page.text
    assert "Current message" in page.text
    assert "Cache hit: 0%" in page.text
    assert "Provider-reported usage" in page.text
    assert "Turn increment" in page.text
    assert "No previous turn to compare." in page.text

    send(client, session, session_id, "second question")
    again = client.get(f"/playground/sessions/{session_id}")
    assert again.status_code == 200
    assert "History" in again.text
    assert "Current message" in again.text
    assert "tokens compared to the previous turn" in again.text
    assert "assist-context__chart" in again.text
    assert "assist-context__turn is-active" in again.text


async def test_session_page_shows_the_reported_cache_hit(storage: LlmStorageModule) -> None:
    client, session = web_client(storage, FakeChatProvider(cached_tokens=2))
    session_id = create_session(client, session)
    send(client, session, session_id, "cached question")
    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    # 2 of 3 provider-reported prompt tokens were served from the cache.
    assert "Cache hit: 67%" in page.text


async def test_an_unaccounted_message_renders_no_panel(storage: LlmStorageModule) -> None:
    repository = AsyncPlaygroundRepository(storage)
    created = await repository.create(OWNER, PlaygroundSessionCreate(title="Plain"))
    await repository.append(
        created.id,
        OWNER,
        0,
        (draft(Role.ASSISTANT, TextPart(id="a1", text="no accounting")),),
    )
    client, _session = web_client(storage, FakeChatProvider())
    page = client.get(f"/playground/sessions/{created.id}")
    assert page.status_code == 200
    assert "no accounting" in page.text
    assert "data-context-meter" not in page.text


def test_new_context_msgids_are_translated_in_every_catalog() -> None:
    i18n = WebI18n.discover()
    msgids = (
        "Context",
        "Tools",
        "History",
        "System",
        "Current message",
        "Cache hit",
        "Turn increment",
        "Provider-reported usage",
        "Estimated usage",
        "Context composition by source",
        "Stable prefix",
        "tokens compared to the previous turn",
        "No previous turn to compare.",
        "Prompt tokens per turn",
    )
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        for msgid in msgids:
            assert msgid in entries, f"{code} misses {msgid!r}"
            assert entries[msgid].string, f"{code} leaves {msgid!r} untranslated"
