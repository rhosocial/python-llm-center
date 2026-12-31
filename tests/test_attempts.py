# tests/test_attempts.py

"""Per-attempt facts, failed request rows and provider health over SQLite."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.attempts import (
    ProviderHealthEntry,
    ProviderHealthQuery,
    RequestAttempt,
)
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.errors import UpstreamRateLimited, UpstreamUnavailable
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.quota import QuotaPolicy
from rhosocial.llm_center.models import (
    AsyncIdempotencyRecord,
    AsyncQuotaWindowRecord,
    AsyncRequestAttemptRecord,
    AsyncRequestRecord,
    AsyncUsageLedgerRecord,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.services.accounting import AsyncRequestAccounting
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.chat import ChatService
from rhosocial.llm_center.services.metrics import InMemoryMetrics, MetricName
from rhosocial.llm_center.storage import (
    AsyncIdempotencyRepository,
    AsyncQuotaRepository,
    AsyncUsageRepository,
    LlmStorageModule,
)
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

CONFIG = LlmCenterConfig.from_env(
    {
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    }
)
PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")
MOMENT = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
CONTENT_KEY = base64.b64encode(b"k" * 32).decode()


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    database = tmp_path / "attempts.db"
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def chat_request(**overrides: object) -> ChatRequest:
    data: dict[str, object] = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    }
    data.update(overrides)
    return ChatRequest.from_protocol_data(data)


def routed_request(**overrides: object) -> ChatRequest:
    """A request without a model pin, so the catalog routes it."""
    return chat_request(**overrides)


def make_routed_catalog(*context_windows: int) -> ModelCatalog:
    return ModelCatalog(
        tuple(
            ModelDescriptor(
                id=f"m{index}",
                provider="test-provider",
                upstream_model=f"upstream-m{index}",
                revision="1",
                capabilities=ModelCapabilities(
                    tool_calling=True,
                    context_window=window,
                    max_output_tokens=8192,
                ),
                price=ModelPrice(
                    version="v1",
                    currency="USD",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("2"),
                ),
            )
            for index, window in enumerate(context_windows)
        )
    )


def completed_reply() -> ProviderReply:
    return ProviderReply(
        message=AssistantMessage(content=(TextPart(text="hello"),)),
        finish_reason="stop",
        usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
    )


Outcome = Exception | ProviderReply | tuple[ProviderDelta, ...]


class SequenceAsyncProvider:
    """Answer or raise per call in script order; records every ProviderCall."""

    def __init__(self, outcomes: tuple[Outcome, ...]) -> None:
        self.outcomes = outcomes
        self.calls: list[ProviderCall] = []

    def outcome(self) -> Outcome:
        return self.outcomes[len(self.calls) - 1]

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        outcome = self.outcome()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, ProviderReply)
        return outcome

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        outcome = self.outcome()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, tuple)
        for delta in outcome:
            yield delta


class SequenceSyncProvider:
    """Sync twin of SequenceAsyncProvider."""

    def __init__(self, outcomes: tuple[Outcome, ...]) -> None:
        self.outcomes = outcomes
        self.calls: list[ProviderCall] = []

    def outcome(self) -> Outcome:
        return self.outcomes[len(self.calls) - 1]

    def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        outcome = self.outcome()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, ProviderReply)
        return outcome

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
        self.calls.append(call)
        outcome = self.outcome()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, tuple)
        yield from outcome


def attempt(
    index: int = 0,
    *,
    outcome: str = "served",
    error_code: str = "",
    provider: str = "openai",
    protocol: str = "openai_chat",
    latency_ms: int = 10,
    ttft_ms: int | None = None,
    produced_output: bool = True,
    retryable: bool = False,
) -> RequestAttempt:
    return RequestAttempt(
        attempt_index=index,
        provider=provider,
        protocol=protocol,
        upstream_model="gpt-4o-mini",
        revision="1",
        latency_ms=latency_ms,
        ttft_ms=ttft_ms if ttft_ms is not None else (latency_ms if produced_output else None),
        outcome=outcome,  # type: ignore[arg-type]
        error_code=error_code,
        retryable=retryable,
        produced_output=produced_output,
    )


# ---- contracts --------------------------------------------------------------


def test_request_attempt_validation() -> None:
    with pytest.raises(ValidationError):
        attempt(outcome="served", error_code="upstream_unavailable")
    with pytest.raises(ValidationError):
        RequestAttempt(
            attempt_index=0,
            outcome="failed",
            ttft_ms=5,
            produced_output=False,
        )
    with pytest.raises(ValidationError):
        RequestAttempt(attempt_index=-1, outcome="failed")


def test_provider_health_query_window_is_bounded() -> None:
    query = ProviderHealthQuery()
    since, until = query.window(MOMENT)
    assert until == MOMENT
    assert since == MOMENT - timedelta(days=7)
    with pytest.raises(ValidationError):
        ProviderHealthQuery(since=MOMENT - timedelta(days=91), until=MOMENT)
    with pytest.raises(ValidationError):
        ProviderHealthQuery(since=MOMENT, until=MOMENT - timedelta(hours=1))


def test_provider_health_entry_projection() -> None:
    entry = ProviderHealthEntry(
        provider="openai",
        protocol="openai_chat",
        attempts=4,
        failures=1,
        failure_rate=Decimal("0.25"),
        average_latency_ms=Decimal("12.5"),
        p95_latency_ms=30,
    )
    assert entry.failure_percent == Decimal("25.0")
    with pytest.raises(ValidationError):
        ProviderHealthEntry(attempts=1, failures=2)


# ---- storage ----------------------------------------------------------------


async def test_record_request_writes_attempt_rows(storage: LlmStorageModule) -> None:
    request = chat_request(idempotency_key="key-a")
    selection = CONFIG.catalog().select(request)
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    from rhosocial.llm_center.contracts.cost import CostCalculator

    repository = AsyncUsageRepository(storage)
    request_id = await repository.record_request(
        request,
        selection,
        PRINCIPAL,
        None,
        status="succeeded",
        finish_reason="stop",
        usage=usage,
        cost=CostCalculator.compute(usage, selection.descriptor.price),
        latency_ms=25,
        attempts=(attempt(0, latency_ms=25, provider=selection.binding.provider),),
    )
    async with storage.connection():
        rows = await AsyncRequestAttemptRecord.query().all()
    assert len(rows) == 1
    assert rows[0].request_id == request_id
    assert rows[0].attempt_index == 0
    assert rows[0].provider == selection.binding.provider
    assert rows[0].upstream_model == selection.binding.upstream_model
    assert rows[0].latency_ms == 25
    assert rows[0].outcome == "served"
    assert rows[0].produced_output is True


# ---- services ---------------------------------------------------------------


async def test_pre_output_terminal_failure_persists_request_and_attempt(
    storage: LlmStorageModule,
) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
        quota=AsyncQuotaRepository(storage),
        policy=QuotaPolicy(window_kind="minute", window_tokens=10_000),
    )
    provider = SequenceAsyncProvider((UpstreamUnavailable("down"),))
    service = AsyncChatService(
        CONFIG.catalog(),
        provider,
        accounting,
        protocol="openai_chat",
    )
    with pytest.raises(UpstreamUnavailable):
        await service.complete(
            chat_request(idempotency_key="key-failed"),
            principal=PRINCIPAL,
        )
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        attempts = await AsyncRequestAttemptRecord.query().all()
        ledger = await AsyncUsageLedgerRecord.query().all()
        window = await AsyncQuotaWindowRecord.query().one()
        claims = await AsyncIdempotencyRecord.query().all()
    assert len(requests) == 1
    failed = requests[0]
    assert failed.status == "failed"
    assert failed.finish_reason == "upstream_unavailable"
    assert failed.input_tokens == 0
    assert failed.output_tokens == 0
    assert failed.usage_source == "estimated"
    assert failed.cost_amount == Decimal("0")
    assert failed.price_version == "v1"
    assert failed.latency_ms >= 0
    assert failed.ttft_ms is None
    assert [entry.entry_type for entry in ledger] == ["reserve", "aborted", "release"]
    assert window is not None
    assert window.reserved_tokens == 0
    assert window.used_tokens == 0
    assert claims == []
    assert len(attempts) == 1
    recorded = attempts[0]
    assert recorded.request_id == failed.id
    assert recorded.attempt_index == 0
    assert recorded.provider == "openai-compatible"
    assert recorded.protocol == "openai_chat"
    assert recorded.outcome == "failed"
    assert recorded.error_code == "upstream_unavailable"
    assert recorded.retryable is True
    assert recorded.produced_output is False
    assert recorded.ttft_ms is None


async def test_fallback_chain_records_every_attempt(storage: LlmStorageModule) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
    )
    provider = SequenceAsyncProvider(
        (
            UpstreamUnavailable("down"),
            UpstreamRateLimited("slow down"),
            completed_reply(),
        )
    )
    service = AsyncChatService(
        make_routed_catalog(8192, 8192, 8192),
        provider,
        accounting,
        protocol="openai_chat",
    )
    response = await service.complete(routed_request(), principal=PRINCIPAL)
    assert response.binding.model == "m2"
    assert [binding.model for binding in response.fallback] == ["m0", "m1"]
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        attempts = await AsyncRequestAttemptRecord.query().all()
    assert len(requests) == 1
    assert requests[0].status == "succeeded"
    assert requests[0].fallback_count == 2
    ordered = sorted(attempts, key=lambda row: row.attempt_index)
    assert [row.attempt_index for row in ordered] == [0, 1, 2]
    assert [row.outcome for row in ordered] == ["failed", "failed", "served"]
    assert [row.error_code for row in ordered] == [
        "upstream_unavailable",
        "rate_limited",
        "",
    ]
    assert [row.retryable for row in ordered] == [True, True, False]
    assert [row.produced_output for row in ordered] == [False, False, True]


async def test_terminal_failure_after_fallbacks_keeps_the_chain(
    storage: LlmStorageModule,
) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
    )
    provider = SequenceAsyncProvider(
        (
            UpstreamUnavailable("down"),
            UpstreamRateLimited("slow down"),
        )
    )
    service = AsyncChatService(
        make_routed_catalog(8192, 8192),
        provider,
        accounting,
        protocol="openai_chat",
    )
    with pytest.raises(UpstreamRateLimited):
        await service.complete(routed_request(), principal=PRINCIPAL)
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        attempts = await AsyncRequestAttemptRecord.query().all()
    assert len(requests) == 1
    assert requests[0].status == "failed"
    assert requests[0].finish_reason == "rate_limited"
    assert requests[0].fallback_count == 1
    ordered = sorted(attempts, key=lambda row: row.attempt_index)
    assert [row.attempt_index for row in ordered] == [0, 1]
    assert [row.outcome for row in ordered] == ["failed", "failed"]
    assert [row.error_code for row in ordered] == ["upstream_unavailable", "rate_limited"]


async def test_post_output_stream_failure_keeps_partial_settlement(
    storage: LlmStorageModule,
) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
    )
    provider = SequenceAsyncProvider(((ProviderTextDelta(text="partial"),),))
    service = AsyncChatService(
        CONFIG.catalog(),
        provider,
        accounting,
        protocol="openai_chat",
    )

    async def failing_stream(call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        yield ProviderTextDelta(text="partial")
        raise UpstreamUnavailable("down")

    provider.stream = failing_stream  # type: ignore[method-assign]
    events = [
        event
        async for event in await service.stream(
            chat_request(stream=True, idempotency_key="key-partial"),
            principal=PRINCIPAL,
        )
    ]
    assert events[-1].type == "error"
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        attempts = await AsyncRequestAttemptRecord.query().all()
    assert len(requests) == 1
    assert requests[0].status == "failed"
    assert requests[0].usage_source == "estimated"
    assert len(attempts) == 1
    assert attempts[0].produced_output is True
    assert attempts[0].ttft_ms is not None
    assert attempts[0].error_code == "upstream_unavailable"


def test_sync_service_records_attempt_metrics() -> None:
    metrics = InMemoryMetrics()
    provider = SequenceSyncProvider((UpstreamUnavailable("down"), completed_reply()))
    service = ChatService(
        make_routed_catalog(8192, 8192),
        provider,
        metrics,
        protocol="openai_chat",
    )
    response = service.complete(routed_request())
    assert response.binding.model == "m1"
    served = {
        "provider": "test-provider",
        "protocol": "openai_chat",
        "outcome": "served",
        "code": "",
    }
    failed = {
        "provider": "test-provider",
        "protocol": "openai_chat",
        "outcome": "failed",
        "code": "upstream_unavailable",
    }
    assert metrics.counter(MetricName.ATTEMPTS, served) == 1
    assert metrics.counter(MetricName.ATTEMPTS, failed) == 1
    assert (
        len(
            metrics.observations(
                MetricName.ATTEMPT_LATENCY,
                {"provider": "test-provider", "protocol": "openai_chat"},
            )
        )
        == 2
    )


async def test_replay_adds_no_request_or_attempt_rows(storage: LlmStorageModule) -> None:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
            "LLM_CENTER_CONTENT_RETENTION": "response",
            "LLM_CENTER_CONTENT_KEYS": f"v1:{CONTENT_KEY}",
            "LLM_CENTER_CONTENT_ACTIVE_KEY": "v1",
        }
    )
    provider = SequenceAsyncProvider((completed_reply(),))
    app = LlmCenterApp.build(config=config, provider=provider, storage=storage)
    request = chat_request(idempotency_key="key-replay")
    first = await app.service.complete(request, principal=PRINCIPAL)
    second = await app.service.complete(request, principal=PRINCIPAL)
    assert second == first
    assert len(provider.calls) == 1
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        attempts = await AsyncRequestAttemptRecord.query().all()
    assert len(requests) == 1
    assert len(attempts) == 1


# ---- provider health --------------------------------------------------------


async def seed_attempt(
    storage: LlmStorageModule,
    *,
    provider: str,
    protocol: str,
    outcome: str,
    latency_ms: int,
    created_at: datetime = MOMENT,
) -> None:
    async with storage.connection():
        await AsyncRequestAttemptRecord(
            request_id=1,
            attempt_index=0,
            provider=provider,
            protocol=protocol,
            upstream_model="upstream",
            revision="1",
            latency_ms=latency_ms,
            outcome=outcome,
            error_code="" if outcome == "served" else "upstream_unavailable",
            retryable=outcome != "served",
            produced_output=outcome == "served",
            created_at=created_at,
        ).save()


async def test_provider_health_aggregates_and_derives_failure_rate(
    storage: LlmStorageModule,
) -> None:
    for index in range(20):
        await seed_attempt(
            storage,
            provider="openai",
            protocol="openai_chat",
            outcome="failed" if index < 5 else "served",
            latency_ms=index + 1,
        )
    await seed_attempt(
        storage,
        provider="anthropic",
        protocol="anthropic_messages",
        outcome="failed",
        latency_ms=40,
    )
    await seed_attempt(
        storage,
        provider="openai",
        protocol="openai_chat",
        outcome="served",
        latency_ms=1,
        created_at=MOMENT - timedelta(days=30),
    )

    repository = AsyncUsageRepository(storage)
    health = await repository.provider_health(
        ProviderHealthQuery(
            since=MOMENT - timedelta(days=1),
            until=MOMENT + timedelta(days=1),
        )
    )
    assert [entry.provider for entry in health] == ["anthropic", "openai"]
    openai = health[1]
    assert openai.protocol == "openai_chat"
    assert openai.attempts == 20
    assert openai.failures == 5
    assert openai.failure_rate == Decimal("0.250000")
    assert openai.failure_percent == Decimal("25.0")
    assert openai.average_latency_ms == Decimal("10.5")
    # Nearest rank over 1..20: ceil(20 * 0.95) = 19 -> the 19th value.
    assert openai.p95_latency_ms == 19
    assert health[0].attempts == 1
    assert health[0].failure_rate == Decimal("1.000000")


async def test_failed_request_appears_in_the_request_log(storage: LlmStorageModule) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
    )
    service = AsyncChatService(
        CONFIG.catalog(),
        SequenceAsyncProvider((UpstreamUnavailable("down"),)),
        accounting,
    )
    with pytest.raises(UpstreamUnavailable):
        await service.complete(chat_request(), principal=PRINCIPAL)

    from rhosocial.llm_center.contracts.observability import RequestLogQuery

    page = await AsyncUsageRepository(storage).list_requests(RequestLogQuery(status="failed"))
    assert page.total == 1
    entry = page.entries[0]
    assert entry.finish_reason == "upstream_unavailable"
    assert entry.usage_source == "estimated"
    assert entry.input_tokens == 0
    assert entry.cost_amount == Decimal("0")


# ---- web --------------------------------------------------------------------


def make_web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )


def signed_in_client(app: LlmCenterApp) -> TestClient:
    identity = WebIdentity(
        issuer=ISSUER,
        subject="admin-1",
        client_id="llm-center-web",
        scopes=frozenset({"llm.usage:read"}),
        auth_time=datetime.now(timezone.utc),
    )
    session = WebSession(
        principal=identity.principal_key(),
        scopes=identity.scopes,
        issued_at=datetime.now(timezone.utc),
        auth_time=datetime.now(timezone.utc),
        csrf_token="csrf-token-0123456789",
        language="en",
    )
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client


async def test_admin_usage_renders_provider_health(storage: LlmStorageModule) -> None:
    for outcome, latency in (("served", 10), ("failed", 30)):
        await seed_attempt(
            storage,
            provider="openai",
            protocol="openai_chat",
            outcome=outcome,
            latency_ms=latency,
        )
    app = LlmCenterApp.build(config=make_web_config(), provider=None, storage=storage)
    client = signed_in_client(app)
    body = client.get("/admin/usage?since=2026-12-17T00:00&until=2026-12-19T00:00").text
    assert "Provider health" in body
    assert "openai" in body
    assert "openai_chat" in body
    assert "50.0%" in body
    assert "20.0 ms" in body
    assert "30 ms" in body
