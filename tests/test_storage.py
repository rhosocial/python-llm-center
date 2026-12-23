# tests/test_storage.py

"""Operational-state storage tests over an in-process SQLite database."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path

import pytest
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import RateLimited, ServiceUnavailable, StateConflict
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.actions import ProviderAccountInput
from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.cli.database import DatabaseCli
from rhosocial.llm_center.contracts.cost import CostCalculator
from rhosocial.llm_center.contracts.errors import InvalidRequest, QuotaExceeded
from rhosocial.llm_center.contracts.evaluation import EvalScoreInput, EvalSummaryQuery
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Cost,
    EmbeddingsRequest,
    InputUsage,
    ModelPrice,
    ModelSelection,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.quota import QuotaPolicy
from rhosocial.llm_center.providers.base import (
    EmbeddingsProviderCall,
    EmbeddingsProviderReply,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.services.accounting import (
    AsyncEmbeddingsAccounting,
    AsyncRequestAccounting,
)
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.embeddings_async import AsyncEmbeddingsService
from rhosocial.llm_center.storage import (
    AsyncCatalogRepository,
    AsyncEvalScoreRepository,
    AsyncIdempotencyRecord,
    AsyncIdempotencyRepository,
    AsyncQuotaRepository,
    AsyncQuotaWindowRecord,
    AsyncRequestRecord,
    AsyncUsageLedgerRecord,
    AsyncUsageRepository,
    LlmStorageModule,
)
from rhosocial.llm_center.storage.settings import PostgresSettings

CONFIG = LlmCenterConfig.from_env(
    {
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    }
)
PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    database = tmp_path / "llm.db"
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema=None,
    )
    try:
        await module.provision()
        yield module
    finally:
        await module.close()


def chat_request(**overrides: object) -> ChatRequest:
    data: dict[str, object] = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    }
    data.update(overrides)
    return ChatRequest.from_protocol_data(data)


def response_for(request: ChatRequest) -> tuple[ModelSelection, ChatResponse]:
    selection = CONFIG.catalog().select(request)
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    response = ChatResponse(
        message=AssistantMessage(content=(TextPart(text="hello"),)),
        finish_reason="stop",
        usage=usage,
        cost=CostCalculator.compute(usage, selection.descriptor.price),
        binding=selection.binding,
    )
    return selection, response


async def test_provision_inspect_and_ping(storage: LlmStorageModule) -> None:
    state = await storage.inspect_schema()
    assert state.missing_tables == ()
    assert state.not_applicable is False
    assert storage.schema_state() == state
    assert await storage.ping() is True


async def test_catalog_upsert_and_listing(storage: LlmStorageModule) -> None:
    repository = AsyncCatalogRepository(storage)
    descriptor = CONFIG.model_descriptor()
    first_price = await repository.save_price(descriptor.price)
    assert first_price > 0
    assert await repository.save_price(descriptor.price) == first_price
    first_model = await repository.save_model(descriptor)
    assert await repository.save_model(descriptor) == first_model

    listed = await repository.list_models()
    assert [model.id for model in listed.models] == ["default"]
    model = listed.models[0]
    assert model.revision == "1"
    assert model.capabilities.tool_calling is True
    assert model.price.version == "v1"
    assert model.price.input_per_million == Decimal("1")

    assert (await repository.price_for("v1")) is not None
    assert (await repository.price_for("missing")) is None

    conflicting = ModelPrice(
        version="v1",
        currency="USD",
        input_per_million=Decimal("9"),
        output_per_million=Decimal("2"),
    )
    with pytest.raises(InvalidRequest):
        await repository.save_price(conflicting)


async def test_provider_account_stores_only_a_reference(storage: LlmStorageModule) -> None:
    repository = AsyncCatalogRepository(storage)
    account = ProviderAccountInput(
        provider="openai",
        protocol="openai_chat",
        display_name="OpenAI primary",
        base_url="https://api.example/v1",
        key_reference="kms://llm/openai/primary",
        key_fingerprint="sha256:abcd",
        key_version="3",
    )
    saved = await repository.upsert_provider_account(account)
    assert saved.id > 0
    assert saved.protocol == "openai_chat"
    again = await repository.upsert_provider_account(
        account.model_copy(update={"base_url": "https://api.example/v2", "key_version": "4"})
    )
    assert again.id == saved.id
    assert again.base_url == "https://api.example/v2"
    assert again.key_version == "4"


async def test_usage_repository_records_request_and_ledger(storage: LlmStorageModule) -> None:
    request = chat_request(idempotency_key="key-1")
    selection, response = response_for(request)
    repository = AsyncUsageRepository(storage)
    request_id = await repository.record_request(
        request,
        selection,
        PRINCIPAL,
        response,
        status="succeeded",
        finish_reason="stop",
        usage=response.usage,
        cost=response.cost,
        latency_ms=12,
        ttft_ms=8,
    )
    assert request_id > 0
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        ledger = await AsyncUsageLedgerRecord.query().all()
    assert len(requests) == 1
    assert requests[0].principal_subject == "user-1"
    assert requests[0].status == "succeeded"
    assert requests[0].input_tokens == 3
    assert requests[0].reasoning_tokens == 0
    assert requests[0].ttft_ms == 8
    assert str(requests[0].cost_amount) == "0.000007"
    assert len(ledger) == 1
    assert ledger[0].request_id == request_id
    assert ledger[0].idempotency_key == "key-1"


async def test_idempotency_claim_lifecycle(storage: LlmStorageModule) -> None:
    repository = AsyncIdempotencyRepository(storage)
    fingerprint = AsyncRequestAccounting.fingerprint(chat_request())
    claimed = await repository.claim(PRINCIPAL, "key-1", fingerprint)
    assert claimed.claim_id is not None
    assert claimed.state == "claimed"

    duplicate = await repository.claim(PRINCIPAL, "key-1", fingerprint)
    assert duplicate.state == "in_progress"
    assert duplicate.claim_id == claimed.claim_id

    with pytest.raises(InvalidRequest):
        await repository.claim(PRINCIPAL, "key-1", "different-fingerprint")

    await repository.complete(claimed.claim_id, request_id=42)  # type: ignore[arg-type]
    completed = await repository.claim(PRINCIPAL, "key-1", fingerprint)
    assert completed.state == "completed"
    assert completed.request_id == 42

    other_principal = PrincipalKey(issuer="https://id.example", subject="user-2")
    other = await repository.claim(other_principal, "key-1", fingerprint)
    assert other.claim_id is not None


async def test_idempotency_abandon_allows_retry(storage: LlmStorageModule) -> None:
    repository = AsyncIdempotencyRepository(storage)
    fingerprint = AsyncRequestAccounting.fingerprint(chat_request())
    claimed = await repository.claim(PRINCIPAL, "key-2", fingerprint)
    assert claimed.claim_id is not None
    await repository.abandon(claimed.claim_id)
    again = await repository.claim(PRINCIPAL, "key-2", fingerprint)
    assert again.claim_id is not None
    assert again.state == "claimed"


async def test_storage_failure_is_fail_closed(tmp_path: Path) -> None:
    database = tmp_path / "empty.db"
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema=None,
    )
    try:
        with pytest.raises(ServiceUnavailable):
            await AsyncCatalogRepository(module).list_models()
        with pytest.raises(ServiceUnavailable):
            await AsyncIdempotencyRepository(module).claim(PRINCIPAL, "k", "f")
        with pytest.raises(ServiceUnavailable):
            await AsyncQuotaRepository(module).reserve(
                PRINCIPAL, 10, "v1", QuotaPolicy(window_tokens=100)
            )
    finally:
        await module.close()


class FakeProvider:
    """A provider that streams scripted deltas and can fail after output."""

    def __init__(
        self,
        deltas: tuple[object, ...] = (),
        error: Exception | None = None,
    ) -> None:
        self.deltas = deltas
        self.error = error
        self.calls = 0

    async def complete(self, call: object) -> object:
        self.calls += 1
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: object):
        self.calls += 1
        for delta in self.deltas:
            yield delta
        if self.error is not None:
            raise self.error


async def test_service_accounting_records_usage_and_idempotency(
    storage: LlmStorageModule,
) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage), AsyncIdempotencyRepository(storage)
    )
    provider = FakeProvider()
    service = AsyncChatService(CONFIG.catalog(), provider, accounting)
    request = chat_request(idempotency_key="key-1")

    response = await service.complete(request, principal=PRINCIPAL)
    assert str(response.cost.amount) == "0.000007"
    with pytest.raises(StateConflict):
        await service.complete(request, principal=PRINCIPAL)
    assert provider.calls == 1

    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        ledger = await AsyncUsageLedgerRecord.query().all()
        claim = await AsyncIdempotencyRecord.query().one()
    assert len(requests) == 1
    assert requests[0].status == "succeeded"
    assert requests[0].trace_id == ""
    assert len(ledger) == 1
    assert ledger[0].idempotency_key == "key-1"
    assert claim is not None
    assert claim.state == "completed"
    assert claim.request_id == requests[0].id


async def test_service_accounting_stream_success(storage: LlmStorageModule) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage), AsyncIdempotencyRepository(storage)
    )
    provider = FakeProvider(
        deltas=(
            ProviderTextDelta(text="he"),
            ProviderTextDelta(text="llo"),
            ProviderFinished(
                finish_reason="stop",
                usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
            ),
        )
    )
    service = AsyncChatService(CONFIG.catalog(), provider, accounting)
    events = [
        event
        async for event in await service.stream(chat_request(stream=True), principal=PRINCIPAL)
    ]
    assert events[-1].type == "response_completed"
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
    assert len(requests) == 1
    assert requests[0].output_tokens == 2


async def test_service_accounting_records_partial_stream_failure(
    storage: LlmStorageModule,
) -> None:
    from rhosocial.llm_center.contracts.errors import UpstreamUnavailable

    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage), AsyncIdempotencyRepository(storage)
    )
    provider = FakeProvider(
        deltas=(ProviderTextDelta(text="partial output"),),
        error=UpstreamUnavailable("down"),
    )
    service = AsyncChatService(CONFIG.catalog(), provider, accounting)
    events = [
        event
        async for event in await service.stream(chat_request(stream=True), principal=PRINCIPAL)
    ]
    assert events[-1].type == "error"
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
    assert len(requests) == 1
    assert requests[0].status == "failed"
    assert requests[0].usage_source == "estimated"


async def test_quota_reserve_settle_release(storage: LlmStorageModule) -> None:
    repository = AsyncQuotaRepository(storage)
    policy = QuotaPolicy(window_kind="minute", window_tokens=100)
    first = await repository.reserve(PRINCIPAL, 60, "v1", policy)
    assert first.active
    second = await repository.reserve(PRINCIPAL, 30, "v1", policy)
    assert second.active

    with pytest.raises(QuotaExceeded) as caught:
        await repository.reserve(PRINCIPAL, 20, "v1", policy)
    assert isinstance(caught.value, RateLimited)
    assert caught.value.retry_after is not None
    assert caught.value.retry_after > 0
    assert caught.value.details["used_tokens"] == 0
    assert caught.value.details["reserved_tokens"] == 90

    await repository.settle(
        first,
        Usage(input_tokens=10, output_tokens=10, source="provider"),
        Cost(currency="USD", amount=Decimal("0.00004"), price_version="v1"),
    )
    await repository.release(second)

    async with storage.connection():
        window = await AsyncQuotaWindowRecord.query().one()
        ledger = await AsyncUsageLedgerRecord.query().all()
    assert window is not None
    assert window.reserved_tokens == 0
    assert window.used_tokens == 20
    assert [entry.entry_type for entry in ledger] == ["reserve", "reserve", "settle", "release"]


async def test_quota_window_rolls_over(storage: LlmStorageModule) -> None:
    from datetime import datetime, timezone

    repository = AsyncQuotaRepository(storage)
    policy = QuotaPolicy(window_kind="hour", window_tokens=10)
    moment = datetime(2026, 12, 18, 10, 30, tzinfo=timezone.utc)
    first = await repository.reserve(PRINCIPAL, 10, "v1", policy, now=moment)
    assert first.active
    with pytest.raises(QuotaExceeded):
        await repository.reserve(PRINCIPAL, 1, "v1", policy, now=moment)
    second = await repository.reserve(PRINCIPAL, 1, "v1", policy, now=moment.replace(hour=11))
    assert second.active
    assert second.window_start != first.window_start


async def test_service_refuses_when_quota_is_exhausted(storage: LlmStorageModule) -> None:
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
        quota=AsyncQuotaRepository(storage),
        policy=QuotaPolicy(window_kind="minute", window_tokens=1),
    )
    provider = FakeProvider()
    service = AsyncChatService(CONFIG.catalog(), provider, accounting)
    with pytest.raises(QuotaExceeded):
        await service.complete(chat_request(idempotency_key="key-q"), principal=PRINCIPAL)
    assert provider.calls == 0
    async with storage.connection():
        claims = await AsyncIdempotencyRecord.query().all()
    assert claims == []


async def test_stream_cancellation_settles_partial_usage(storage: LlmStorageModule) -> None:
    gate = asyncio.Event()

    class BlockingProvider:
        async def complete(self, call: object) -> object:
            raise AssertionError("not used")

        async def stream(self, call: object):
            yield ProviderTextDelta(text="partial")
            await gate.wait()
            yield ProviderFinished(finish_reason="stop", usage=None)

    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
        quota=AsyncQuotaRepository(storage),
        policy=QuotaPolicy(window_kind="minute", window_tokens=10_000),
    )
    service = AsyncChatService(CONFIG.catalog(), BlockingProvider(), accounting)
    events = await service.stream(chat_request(stream=True), principal=PRINCIPAL)
    assert (await anext(events)).type == "response_started"
    assert (await anext(events)).type == "text_delta"
    pending = asyncio.create_task(anext(events))
    await asyncio.sleep(0.01)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    # Let the shielded settlement task run.
    await asyncio.sleep(0.05)
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        window = await AsyncQuotaWindowRecord.query().one()
    assert len(requests) == 1
    assert requests[0].status == "failed"
    assert window is not None
    assert window.reserved_tokens == 0
    assert window.used_tokens > 0


async def test_migrator_applies_once(tmp_path: Path) -> None:
    database = tmp_path / "migrate.db"
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema=None,
    )
    try:
        assert await module.migration_versions() == set()
        assert await module.migrate() == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
        assert await module.migrate() == ()
        assert await module.migration_versions() == {
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
        }
        state = await module.inspect_schema()
        assert state.missing_tables == ()
    finally:
        await module.close()


def test_postgres_settings_defaults_and_secret() -> None:
    settings = PostgresSettings.from_env(
        {
            "LLM_CENTER_DB_PASSWORD": "s3cret-value",
            "LLM_CENTER_DB_HOST": "db.example",
            "LLM_CENTER_DB_SCHEMA": "llm",
        }
    )
    assert settings.host == "db.example"
    assert settings.search_path() == "llm,public"
    assert "s3cret-value" not in repr(settings)
    assert "s3cret-value" not in settings.model_dump_json()
    config = settings.connection_config()
    assert config.options["search_path"] == "llm,public"
    assert config.default_schema == "llm"
    assert config.password == "s3cret-value"


def test_database_cli_parser() -> None:
    parser = DatabaseCli().build_parser()
    assert parser.parse_args(["migrate"]).create_schema is False
    assert parser.parse_args(["migrate", "--create-schema"]).create_schema is True
    assert parser.parse_args(["inspect"]).command == "inspect"
    assert parser.parse_args(["drop"]).command == "drop"


async def test_database_cli_migrates_and_drops_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("LLM_CENTER_DB_SCHEMA", "main")
    cli = DatabaseCli(
        backend_factory=lambda settings: AsyncSQLiteBackend(
            SQLiteConnectionConfig(database=str(database))
        )
    )
    parser = cli.build_parser()
    assert await cli.run(parser.parse_args(["migrate"])) == 0
    assert await cli.run(parser.parse_args(["inspect"])) == 0

    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema="main",
    )
    try:
        assert await module.migration_versions() == {
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
        }
        assert (await module.inspect_schema()).missing_tables == ()
    finally:
        await module.close()

    assert await cli.run(parser.parse_args(["drop"])) == 0


async def test_usage_summary_filters_and_totals(storage: LlmStorageModule) -> None:
    from rhosocial.llm_center.contracts.admin import UsageQuery

    request = chat_request(idempotency_key="key-s1")
    selection, response = response_for(request)
    repository = AsyncUsageRepository(storage)
    await repository.record_request(
        request,
        selection,
        PRINCIPAL,
        response,
        status="succeeded",
        finish_reason="stop",
        usage=response.usage,
        cost=response.cost,
        latency_ms=5,
    )
    other = PrincipalKey(issuer="https://id.example", subject="user-2")
    await repository.record_request(
        chat_request(idempotency_key="key-s2"),
        selection,
        other,
        None,
        status="failed",
        finish_reason="error",
        usage=Usage(input_tokens=1, output_tokens=0, source="estimated"),
        cost=response.cost,
        latency_ms=9,
    )

    everything = await repository.summarize(UsageQuery())
    assert everything.requests == 2
    assert everything.succeeded == 1
    assert everything.failed == 1
    assert everything.input_tokens == 4
    assert everything.output_tokens == 2
    assert everything.cached_tokens == 0
    assert everything.reasoning_tokens == 0
    assert everything.cache_write_tokens == 0
    assert everything.cost_total == Decimal("0.000014")
    assert everything.latency_ms_total == 14
    assert everything.average_latency_ms == Decimal("7.0")

    mine = await repository.summarize(UsageQuery(principal_subject="user-1"))
    assert mine.requests == 1
    assert mine.succeeded == 1
    assert mine.failed == 0

    exact = await repository.summarize(
        UsageQuery(principal_issuer=PRINCIPAL.issuer, principal_subject=PRINCIPAL.subject)
    )
    assert exact.requests == 1
    assert exact.input_tokens == 3


async def test_admin_actions_require_storage_and_scopes(storage: LlmStorageModule) -> None:
    app = LlmCenterApp.build(
        config=CONFIG,
        provider=FakeProvider(),
        storage=storage,
    )
    admin = Principal(
        "admin",
        frozenset({"llm.providers:admin", "llm.models:admin", "llm.usage:read"}),
        issuer="https://id.example",
    )
    view = await app.application.dispatch(
        "providers.upsert",
        ActionContext(
            input=ProviderAccountInput(
                provider="openai",
                base_url="https://api.example/v1",
                key_reference="kms://llm/openai",
                key_fingerprint="sha256:abcd",
                key_version="1",
            ),
            identity=admin,
        ),
    )
    assert view.id > 0
    assert view.key_reference == "kms://llm/openai"

    summary = await app.application.dispatch(
        "usage.summary", ActionContext(input={"principal_subject": "nobody"}, identity=admin)
    )
    assert summary.requests == 0

    plain = Principal("plain", frozenset({"llm.chat:invoke"}), issuer="https://id.example")
    from rhosocial.agentplane.errors import PermissionDenied

    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "providers.upsert",
            ActionContext(
                input=ProviderAccountInput(
                    provider="openai",
                    base_url="https://api.example/v1",
                    key_reference="kms://llm/openai",
                    key_fingerprint="sha256:abcd",
                    key_version="1",
                ),
                identity=plain,
            ),
        )


async def test_admin_actions_without_storage_fail_closed() -> None:
    app = LlmCenterApp.build(config=CONFIG, provider=FakeProvider(), resolver=None)
    admin = Principal("admin", frozenset({"llm.usage:read"}), issuer="https://id.example")
    with pytest.raises(ServiceUnavailable):
        await app.application.dispatch("usage.summary", ActionContext(input={}, identity=admin))


EMBEDDINGS_CONFIG = LlmCenterConfig.from_env(
    {
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_EMBEDDINGS": "true",
    }
)


class FakeEmbeddingsProvider:
    """A provider that answers one deterministic vector without any network."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply:
        self.calls += 1
        return EmbeddingsProviderReply(
            embeddings=((0.1, 0.2),),
            usage=InputUsage(input_tokens=4, source="provider"),
        )


async def test_embeddings_accounting_records_request(storage: LlmStorageModule) -> None:
    accounting = AsyncEmbeddingsAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
        quota=AsyncQuotaRepository(storage),
        policy=QuotaPolicy(window_kind="minute", window_tokens=1000),
    )
    provider = FakeEmbeddingsProvider()
    service = AsyncEmbeddingsService(EMBEDDINGS_CONFIG.catalog(), provider, accounting)
    request = EmbeddingsRequest.from_protocol_data({"input": ["hello"], "idempotency_key": "emb-1"})
    response = await service.embed(request, principal=PRINCIPAL)
    assert response.cost.amount == Decimal("0.000004")
    assert response.usage.input_tokens == 4
    with pytest.raises(StateConflict):
        await service.embed(request, principal=PRINCIPAL)
    assert provider.calls == 1

    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        window = await AsyncQuotaWindowRecord.query().one()
        claim = await AsyncIdempotencyRecord.query().one()
    assert len(requests) == 1
    assert requests[0].input_tokens == 4
    assert requests[0].output_tokens == 0
    assert requests[0].usage_source == "provider"
    assert window is not None
    assert window.used_tokens == 4
    assert window.reserved_tokens == 0
    assert claim is not None
    assert claim.state == "completed"


async def test_eval_score_record_and_summary(storage: LlmStorageModule) -> None:
    repository = AsyncEvalScoreRepository(storage)
    first = await repository.record(
        EvalScoreInput(
            request_id=1,
            metric_name="faithfulness",
            score=Decimal("0.5"),
            source="human",
        )
    )
    assert first.id > 0
    await repository.record(
        EvalScoreInput(
            request_id=1,
            metric_name="faithfulness",
            score=Decimal("1.0"),
            source="human",
        )
    )
    await repository.record(
        EvalScoreInput(
            request_id=2,
            metric_name="faithfulness",
            score=Decimal("0.25"),
            source="judge",
        )
    )
    await repository.record(
        EvalScoreInput(
            request_id=2,
            metric_name="toxicity",
            score=Decimal("0"),
            source="judge",
        )
    )

    everything = await repository.summarize(EvalSummaryQuery())
    assert everything.total == 4
    groups = {(item.metric_name, item.source): item for item in everything.metrics}
    human = groups[("faithfulness", "human")]
    assert human.count == 2
    assert human.mean == Decimal("0.750000")
    assert human.minimum == Decimal("0.5")
    assert human.maximum == Decimal("1.0")

    second = await repository.summarize(EvalSummaryQuery(request_id=2))
    assert second.total == 2
    assert {(item.metric_name, item.source) for item in second.metrics} == {
        ("faithfulness", "judge"),
        ("toxicity", "judge"),
    }


async def test_eval_admin_actions_record_and_summarize(storage: LlmStorageModule) -> None:
    app = LlmCenterApp.build(config=CONFIG, provider=FakeProvider(), storage=storage)
    admin = Principal(
        "eval-admin",
        frozenset({"llm.evals:admin", "llm.evals:read"}),
        issuer="https://id.example",
    )
    view = await app.application.dispatch(
        "evals.record",
        ActionContext(
            input={
                "request_id": 7,
                "metric_name": "accuracy",
                "score": "0.9",
                "source": "suite",
            },
            identity=admin,
        ),
    )
    assert view.id > 0
    assert view.metric_name == "accuracy"

    summary = await app.application.dispatch(
        "evals.summary",
        ActionContext(input={"metric_name": "accuracy"}, identity=admin),
    )
    assert summary.total == 1
    assert summary.metrics[0].mean == Decimal("0.9")

    from rhosocial.agentplane.errors import PermissionDenied

    reader = Principal("reader", frozenset({"llm.evals:read"}), issuer="https://id.example")
    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "evals.record",
            ActionContext(
                input={
                    "request_id": 8,
                    "metric_name": "accuracy",
                    "score": "0.1",
                },
                identity=reader,
            ),
        )


async def test_chat_action_merges_idempotency_header(storage: LlmStorageModule) -> None:
    app = LlmCenterApp.build(config=CONFIG, provider=FakeProvider(), storage=storage)
    identity = Principal("caller", frozenset({"llm.chat:invoke"}), issuer="https://id.example")
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}

    first = ActionContext(input=body, identity=identity)
    first.transport["http"] = {"headers": {"idempotency-key": "hdr-1"}}
    response = await app.application.dispatch("chat.complete", first)
    assert response.usage.input_tokens == 3

    second = ActionContext(input=body, identity=identity)
    second.transport["http"] = {"headers": {"idempotency-key": "hdr-1"}}
    with pytest.raises(StateConflict):
        await app.application.dispatch("chat.complete", second)

    conflict = ActionContext(input={**body, "idempotency_key": "body-1"}, identity=identity)
    conflict.transport["http"] = {"headers": {"idempotency-key": "hdr-2"}}
    with pytest.raises(InvalidRequest):
        await app.application.dispatch("chat.complete", conflict)
