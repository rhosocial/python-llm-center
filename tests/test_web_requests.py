# tests/test_web_requests.py

"""Request log, request details and usage aggregation: storage and Web pages."""

from __future__ import annotations

import base64
import re
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from babel.messages.pofile import read_po
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.errors import ServiceUnavailable
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.admin import UsageQuery
from rhosocial.llm_center.contracts.cost import CostCalculator
from rhosocial.llm_center.contracts.errors import InvalidRequest
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.observability import (
    RequestLogEntry,
    RequestLogPage,
    RequestLogQuery,
    UsageBucket,
    UsageBucketQuery,
    UsageGroup,
    UsageSeries,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.models import AsyncRequestRecord
from rhosocial.llm_center.storage import AsyncUsageRepository, LlmStorageModule
from rhosocial.llm_center.web.charts import Chart, ChartDatum, UsageCharts
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.routes import Pagination, WebTemplates
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
CONTENT_KEY = base64.b64encode(b"k" * 32).decode()
ISSUER = "https://id.example.test/realms/rhosocial"
MOMENT = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
DAY = datetime(2026, 12, 17, tzinfo=timezone.utc)


# ---- fixtures and helpers ----------------------------------------------------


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
    }
    values.update(overrides)
    return LlmCenterConfig.from_env(values)


def make_identity(
    *,
    subject: str = "user-1",
    scopes: frozenset[str] | set[str] = frozenset(),
) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=frozenset(scopes),
        auth_time=MOMENT,
    )


def make_session(
    identity: WebIdentity,
    *,
    scopes: frozenset[str] | set[str] | None = None,
) -> WebSession:
    now = datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=frozenset(identity.scopes if scopes is None else scopes),
        issued_at=now,
        auth_time=now,
        csrf_token=CsrfProtector.issue(),
        language="en",
    )


def session_for(scopes: frozenset[str] | set[str] = frozenset()) -> WebSession:
    """A signed-in session for static template rendering."""
    return make_session(make_identity(scopes=scopes))


def build_app(
    *,
    storage: LlmStorageModule | None = None,
    config: LlmCenterConfig | None = None,
) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=config or make_config(),
        provider=None,
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )


def signed_in_client(app: LlmCenterApp, session: WebSession) -> TestClient:
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client


async def seed_request(
    storage: LlmStorageModule,
    *,
    subject: str = "user-1",
    created_at: datetime = MOMENT,
    model_id: str = "default",
    status: str = "succeeded",
    input_tokens: int = 3,
    output_tokens: int = 2,
    reasoning_tokens: int = 0,
    cost: Decimal = Decimal("0.000007"),
    latency_ms: int = 10,
    ttft_ms: int | None = 5,
    fallback_count: int = 0,
) -> int:
    """Insert one request row and pin its created_at (the mixin sets "now")."""
    async with storage.connection():
        record = AsyncRequestRecord(
            principal_issuer=ISSUER,
            principal_subject=subject,
            principal_type="user",
            principal_client_id="llm-center-web",
            trace_id=f"trace-{subject}-{created_at.isoformat()}",
            model_id=model_id,
            provider="openai",
            upstream_model="gpt-4o-mini",
            revision="2026-12-01",
            price_version="v1",
            finish_reason="stop" if status == "succeeded" else "error",
            status=status,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=1,
            reasoning_tokens=reasoning_tokens,
            cache_write_tokens=2,
            usage_source="provider",
            cost_amount=cost,
            cost_currency="USD",
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            fallback_count=fallback_count,
        )
        await record.save()
        await (
            AsyncRequestRecord.query()
            .where(AsyncRequestRecord.c.id == record.id)
            .update_all({"created_at": created_at})
        )
        return int(record.id or 0)


def make_entry(**overrides: Any) -> RequestLogEntry:
    values: dict[str, Any] = {
        "request_id": 7,
        "created_at": MOMENT,
        "trace_id": "trace-7",
        "principal_issuer": ISSUER,
        "principal_subject": "user-1",
        "principal_type": "user",
        "principal_client_id": "llm-center-web",
        "model_id": "default",
        "provider": "openai",
        "upstream_model": "gpt-4o-mini",
        "revision": "1",
        "price_version": "v1",
        "finish_reason": "stop",
        "status": "succeeded",
        "input_tokens": 3,
        "output_tokens": 2,
        "cached_tokens": 1,
        "reasoning_tokens": 0,
        "cache_write_tokens": 0,
        "usage_source": "provider",
        "cost_amount": Decimal("0.000007"),
        "cost_currency": "USD",
        "latency_ms": 12,
        "ttft_ms": 8,
        "fallback_count": 1,
    }
    values.update(overrides)
    return RequestLogEntry(**values)


def make_page(
    entries: tuple[RequestLogEntry, ...] = (),
    *,
    limit: int = 50,
    offset: int = 0,
    total: int | None = None,
) -> RequestLogPage:
    return RequestLogPage(
        entries=entries,
        limit=limit,
        offset=offset,
        total=len(entries) if total is None else total,
    )


def make_series() -> UsageSeries:
    first = UsageBucket(
        bucket_start=DAY,
        requests=2,
        succeeded=1,
        failed=1,
        input_tokens=4,
        output_tokens=2,
        reasoning_tokens=1,
        cost_total=Decimal("0.000014"),
        latency_ms_total=30,
        average_latency_ms=Decimal("15.0"),
    )
    second = UsageBucket(
        bucket_start=DAY + timedelta(days=1),
        requests=1,
        succeeded=1,
        input_tokens=5,
        output_tokens=4,
        cost_total=Decimal("0.000020"),
        latency_ms_total=30,
        average_latency_ms=Decimal("30.0"),
    )
    return UsageSeries(
        since=DAY,
        until=DAY + timedelta(days=2),
        bucket="day",
        buckets=(first, second),
        totals=first.model_copy(
            update={
                "requests": 3,
                "succeeded": 2,
                "failed": 1,
                "input_tokens": 9,
                "output_tokens": 6,
                "cost_total": Decimal("0.000034"),
                "latency_ms_total": 60,
                "average_latency_ms": Decimal("20.0"),
            }
        ),
        by_model=(UsageGroup(key="default", requests=3, cost_total=Decimal("0.000034")),),
        by_status=(
            UsageGroup(key="failed", requests=1),
            UsageGroup(key="succeeded", requests=2),
        ),
    )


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


# ---- contracts and storage ---------------------------------------------------


def test_request_log_entry_has_no_content_fields() -> None:
    names = set(RequestLogEntry.model_fields)
    forbidden = ("content", "message", "prompt", "completion", "text")
    assert [name for name in sorted(names) if any(word in name for word in forbidden)] == []
    assert {"request_id", "created_at", "trace_id", "cost_amount", "fallback_count"} <= names


def test_bucket_floor_is_utc() -> None:
    naive = datetime(2026, 12, 18, 9, 30, 45)
    assert UsageBucketQuery.floor(naive, "hour") == datetime(
        2026, 12, 18, 9, 0, tzinfo=timezone.utc
    )
    assert UsageBucketQuery.floor(naive, "day") == datetime(2026, 12, 18, tzinfo=timezone.utc)


def test_usage_window_defaults_and_bounds() -> None:
    query = UsageBucketQuery()
    since, until = query.window(MOMENT)
    assert until == MOMENT
    assert since == MOMENT - timedelta(days=7)
    with pytest.raises(ValidationError):
        UsageBucketQuery(since=DAY, until=DAY + timedelta(days=91))
    with pytest.raises(ValidationError):
        UsageBucketQuery(since=DAY, until=DAY - timedelta(hours=1))


async def test_request_log_filters_pagination_and_detail(storage: LlmStorageModule) -> None:
    first = await seed_request(
        storage, subject="user-1", created_at=DAY, model_id="model-a", status="succeeded"
    )
    second = await seed_request(
        storage,
        subject="user-1",
        created_at=DAY + timedelta(hours=1),
        model_id="model-b",
        status="failed",
    )
    third = await seed_request(
        storage,
        subject="user-2",
        created_at=DAY + timedelta(hours=2),
        model_id="model-a",
    )
    repository = AsyncUsageRepository(storage)

    everything = await repository.list_requests(RequestLogQuery())
    assert everything.total == 3
    assert [entry.request_id for entry in everything.entries] == [third, second, first]

    by_model = await repository.list_requests(RequestLogQuery(model_id="model-a"))
    assert [entry.request_id for entry in by_model.entries] == [third, first]

    failed = await repository.list_requests(RequestLogQuery(status="failed"))
    assert [entry.request_id for entry in failed.entries] == [second]

    mine = await repository.list_requests(RequestLogQuery(principal_subject="user-1"))
    assert mine.total == 2

    windowed = await repository.list_requests(
        RequestLogQuery(since=DAY + timedelta(hours=1), until=DAY + timedelta(hours=2))
    )
    assert [entry.request_id for entry in windowed.entries] == [third, second]

    page = await repository.list_requests(RequestLogQuery(limit=1, offset=1))
    assert page.total == 3
    assert page.limit == 1
    assert page.offset == 1
    assert [entry.request_id for entry in page.entries] == [second]

    entry = await repository.get_request(first)
    assert entry is not None
    assert entry.created_at == DAY
    assert entry.principal_subject == "user-1"
    assert entry.model_id == "model-a"
    assert entry.usage_source == "provider"
    assert await repository.get_request(9999) is None


async def test_usage_series_buckets_totals_and_groups(storage: LlmStorageModule) -> None:
    await seed_request(
        storage,
        subject="user-1",
        created_at=DAY + timedelta(hours=10),
        model_id="model-a",
        input_tokens=3,
        output_tokens=2,
        cost=Decimal("0.000010"),
        latency_ms=10,
        ttft_ms=4,
    )
    await seed_request(
        storage,
        subject="user-2",
        created_at=DAY + timedelta(hours=11),
        model_id="model-b",
        status="failed",
        input_tokens=1,
        output_tokens=0,
        cost=Decimal("0.000004"),
        latency_ms=20,
        ttft_ms=None,
    )
    await seed_request(
        storage,
        subject="user-1",
        created_at=DAY + timedelta(days=1, hours=9),
        model_id="model-a",
        input_tokens=5,
        output_tokens=4,
        cost=Decimal("0.000020"),
        latency_ms=30,
        ttft_ms=6,
    )
    repository = AsyncUsageRepository(storage)

    hourly = await repository.usage_series(
        UsageBucketQuery(
            since=DAY + timedelta(hours=10),
            until=DAY + timedelta(hours=12),
            bucket="hour",
        )
    )
    assert [bucket.bucket_start for bucket in hourly.buckets] == [
        DAY + timedelta(hours=10),
        DAY + timedelta(hours=11),
    ]
    assert [bucket.requests for bucket in hourly.buckets] == [1, 1]
    assert hourly.buckets[1].average_latency_ms == Decimal("20.0")
    assert hourly.totals.requests == 2

    daily = await repository.usage_series(
        UsageBucketQuery(since=DAY, until=DAY + timedelta(days=2), bucket="day")
    )
    assert [bucket.bucket_start for bucket in daily.buckets] == [DAY, DAY + timedelta(days=1)]
    assert daily.buckets[0].requests == 2
    assert daily.buckets[0].succeeded == 1
    assert daily.buckets[0].failed == 1
    assert daily.buckets[0].input_tokens == 4
    assert daily.buckets[0].cost_total == Decimal("0.000014")
    assert daily.buckets[0].average_latency_ms == Decimal("15.0")
    assert daily.buckets[1].requests == 1
    assert daily.totals.requests == 3
    assert daily.totals.average_ttft_ms == Decimal("5.0")
    assert [(group.key, group.requests) for group in daily.by_model] == [
        ("model-a", 2),
        ("model-b", 1),
    ]
    assert [(group.key, group.requests) for group in daily.by_status] == [
        ("failed", 1),
        ("succeeded", 2),
    ]

    default = await repository.usage_series(UsageBucketQuery(), now=DAY + timedelta(days=8))
    assert default.until == DAY + timedelta(days=8)
    assert default.since == DAY + timedelta(days=1)
    assert default.totals.requests == 1

    with pytest.raises(InvalidRequest):
        await repository.usage_series(UsageBucketQuery(since=DAY), now=DAY + timedelta(days=91))


async def test_request_log_fails_closed_without_schema(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "empty.db"))),
        schema=None,
    )
    try:
        repository = AsyncUsageRepository(module)
        with pytest.raises(ServiceUnavailable):
            await repository.list_requests(RequestLogQuery())
        with pytest.raises(ServiceUnavailable):
            await repository.usage_series(
                UsageBucketQuery(since=DAY, until=DAY + timedelta(days=1))
            )
    finally:
        await module.close()


async def test_recorded_fallback_and_ttft_reach_the_summary(storage: LlmStorageModule) -> None:
    config = make_config()
    request = chat_request()
    selection = config.catalog().select(request)
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    response = ChatResponse(
        message=AssistantMessage(content=(TextPart(text="hello"),)),
        finish_reason="stop",
        usage=usage,
        cost=CostCalculator.compute(usage, selection.descriptor.price),
        binding=selection.binding,
        fallback=(selection.binding,),
    )
    repository = AsyncUsageRepository(storage)
    request_id = await repository.record_request(
        request,
        selection,
        PrincipalKey(issuer=ISSUER, subject="user-1"),
        response,
        status="succeeded",
        finish_reason="stop",
        usage=usage,
        cost=response.cost,
        latency_ms=12,
        ttft_ms=8,
    )
    entry = await repository.get_request(request_id)
    assert entry is not None
    assert entry.fallback_count == 1
    assert entry.ttft_ms == 8
    summary = await repository.summarize(UsageQuery(principal_subject="user-1"))
    assert summary.fallback_total == 1
    assert summary.average_ttft_ms == Decimal("8.0")


# ---- charts ------------------------------------------------------------------


def test_bar_chart_scales_to_the_maximum() -> None:
    chart = Chart.bar_chart(
        (ChartDatum(label="a", value=Decimal("1")), ChartDatum(label="b", value=Decimal("2"))),
        width=320,
        height=160,
    )
    assert chart.kind == "bars"
    assert chart.maximum == Decimal("2")
    assert len(chart.bars) == 2
    assert chart.bars[1].height == 132.0
    assert chart.bars[0].height == chart.bars[1].height / 2
    assert [label.text for label in chart.labels] == ["a", "b"]
    assert chart.labels[0].anchor == "start"
    assert chart.labels[-1].anchor == "end"


def test_line_chart_points_and_polyline() -> None:
    chart = Chart.line_chart(
        (ChartDatum(label="a", value=Decimal("1")), ChartDatum(label="b", value=Decimal("3"))),
        width=320,
        height=160,
    )
    assert chart.kind == "line"
    assert len(chart.points) == 2
    assert chart.points[0].y > chart.points[1].y
    expected = " ".join(f"{point.x:.1f},{point.y:.1f}" for point in chart.points)
    assert chart.polyline == expected


def test_chart_edge_cases() -> None:
    empty = Chart.bar_chart(())
    assert empty.maximum == Decimal("0")
    assert empty.bars == ()
    assert empty.labels == ()
    flat = Chart.line_chart((ChartDatum(label="only", value=Decimal("0")),))
    assert flat.maximum == Decimal("0")
    assert flat.points[0].y == 140.0
    assert flat.labels[0].x == 320.0


def test_datum_text_formatting() -> None:
    assert ChartDatum(label="x", value=Decimal("0.000014")).text == "0.000014"
    assert ChartDatum(label="x", value=Decimal("100")).text == "100"
    assert ChartDatum(label="x", value=Decimal("12.50")).text == "12.5"
    assert ChartDatum(label="x", value=Decimal("0")).text == "0"


def test_usage_charts_build_from_the_series() -> None:
    charts = UsageCharts.of(make_series())
    assert charts.requests.kind == "bars"
    assert charts.tokens.kind == "line"
    assert [point.datum.value for point in charts.tokens.points] == [
        Decimal("6"),
        Decimal("9"),
    ]
    assert charts.cost.points[0].datum.value == Decimal("0.000014")
    assert charts.latency.points[0].datum.value == Decimal("15.0")
    assert charts.requests.bars[0].datum.label == "2026-12-17"


# ---- static rendering --------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("en", "Request log"),
        ("zh-CN", "请求日志"),
        ("ar", "سجل الطلبات"),
    ],
)
def test_requests_page_renders_in_three_languages(tag: str, expected: str) -> None:
    body = render_template(
        tag,
        "requests.html",
        page=make_page((make_entry(),)),
        filters=RequestLogQuery(),
        pagination=Pagination.of(RequestLogQuery(), 1),
        can_filter_principals=True,
    )
    assert expected in body
    assert "trace-7" not in body


def test_arabic_requests_page_is_right_to_left() -> None:
    body = render_template(
        "ar",
        "requests.html",
        page=make_page(),
        filters=RequestLogQuery(),
        pagination=Pagination.of(RequestLogQuery(), 0),
        can_filter_principals=False,
    )
    assert 'dir="rtl"' in body
    assert 'lang="ar"' in body


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("en", "Request details"),
        ("zh-CN", "请求详情"),
        ("ar", "تفاصيل الطلب"),
    ],
)
def test_request_detail_renders_in_three_languages(tag: str, expected: str) -> None:
    body = render_template(
        tag,
        "request_detail.html",
        session=session_for(),
        entry=make_entry(),
    )
    assert expected in body
    assert "trace-7" in body
    assert "0.000007" in body


@pytest.mark.parametrize(
    ("tag", "heading"),
    [
        ("en", "Requests over time"),
        ("zh-CN", "请求数趋势"),
        ("ar", "الطلبات عبر الزمن"),
    ],
)
def test_usage_page_renders_charts_tables_and_languages(tag: str, heading: str) -> None:
    series = make_series()
    body = render_template(
        tag,
        "admin_usage.html",
        session=session_for({Scopes.USAGE_READ}),
        series=series,
        filters=UsageBucketQuery(since=DAY, until=DAY + timedelta(days=2)),
        charts=UsageCharts.of(series),
    )
    assert heading in body
    assert "<svg" in body
    assert "<polyline" in body
    assert "2026-12-17" in body
    assert "default" in body
    assert "succeeded" in body


def test_arabic_usage_page_is_right_to_left_with_ltr_charts() -> None:
    series = make_series()
    body = render_template(
        "ar",
        "admin_usage.html",
        session=session_for({Scopes.USAGE_READ}),
        series=series,
        filters=UsageBucketQuery(since=DAY, until=DAY + timedelta(days=2)),
        charts=UsageCharts.of(series),
    )
    assert 'dir="rtl"' in body
    assert 'dir="ltr"' in body


class TestFilterFormLayout:
    """The shared filter form is one aligned grid in every language."""

    LANGUAGES = ("en", "zh-CN", "ar", "fr", "ru", "es")

    @staticmethod
    def form(body: str) -> str:
        start = body.index('class="card form filters"')
        return body[start : body.index("</form>", start)]

    @pytest.mark.parametrize("tag", LANGUAGES)
    def test_the_requests_filter_keeps_one_pair_per_field(self, tag: str) -> None:
        body = render_template(
            tag,
            "requests.html",
            page=make_page(()),
            filters=RequestLogQuery(),
            pagination=Pagination.of(RequestLogQuery(), 0),
            can_filter_principals=True,
        )
        form = self.form(body)
        labels = re.findall(r'<label for="([^"]+)">', form)
        assert labels == [
            "since",
            "until",
            "model_id",
            "status",
            "principal_issuer",
            "principal_subject",
        ]
        for name in labels:
            assert f'id="{name}"' in form
        # One flat grid: no per-row wrapper can create its own columns.
        assert "field-row" not in form
        assert 'class="actions"' in form

    @pytest.mark.parametrize("tag", ["en", "ar"])
    def test_the_usage_filter_keeps_one_pair_per_field(self, tag: str) -> None:
        series = make_series()
        body = render_template(
            tag,
            "admin_usage.html",
            session=session_for({Scopes.USAGE_READ}),
            series=series,
            filters=UsageBucketQuery(),
            charts=UsageCharts.of(series),
        )
        form = self.form(body)
        labels = re.findall(r'<label for="([^"]+)">', form)
        assert labels == [
            "since",
            "until",
            "bucket",
            "principal_issuer",
            "principal_subject",
        ]
        for name in labels:
            assert f'id="{name}"' in form
        assert "field-row" not in form

    def test_the_filter_form_is_uncapped_and_uses_shared_tracks(self) -> None:
        css = (
            Path(__file__).resolve().parent.parent / "src/rhosocial/llm_center/web/static/app.css"
        ).read_text(encoding="utf-8")

        rule = css[css.index(".filters {") :]
        rule = rule[: rule.index("}")]
        assert "display: grid" in rule
        assert (
            "grid-template-columns: max-content minmax(12rem, 1fr) max-content "
            "minmax(12rem, 1fr)" in rule
        )
        assert "max-inline-size: none" in rule
        assert ".filters .field-row" not in css

        controls = css[css.index('.filters input:not([type="checkbox"])') :]
        controls = controls[: controls.index("}")]
        assert "inline-size: 100%" in controls
        assert "min-inline-size: 0" in controls


def test_empty_usage_page_renders_the_empty_state() -> None:
    series = UsageSeries(since=DAY, until=DAY + timedelta(days=1))
    body = render_template(
        "en",
        "admin_usage.html",
        session=session_for({Scopes.USAGE_READ}),
        series=series,
        filters=UsageBucketQuery(),
        charts=UsageCharts.of(series),
    )
    assert "No usage in this window." in body
    assert "<svg" not in body


def test_every_template_msgid_is_translated() -> None:
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    pattern = re.compile(r'_\(\s*"((?:[^"\\]|\\.)*)"\s*\)')
    used: set[str] = set()
    for template in sorted(templates.directory.glob("*.html")):
        used.update(pattern.findall(template.read_text(encoding="utf-8")))
    assert used
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        assert sorted(used - set(entries)) == [], f"{code} misses template msgids"
        assert (
            sorted(msgid for msgid in used if not entries[msgid].string) == []
        ), f"{code} leaves template msgids untranslated"


# ---- pages over the real repositories ---------------------------------------


@pytest.mark.parametrize("path", ["/requests", "/requests/1", "/admin/usage"])
def test_anonymous_pages_redirect_to_login(path: str) -> None:
    client = TestClient(build_app().fastapi())
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login?next=")


def test_pages_without_storage_are_unavailable() -> None:
    identity = make_identity(scopes={Scopes.USAGE_READ})
    client = signed_in_client(build_app(), make_session(identity))
    for path in ("/requests", "/admin/usage"):
        response = client.get(path)
        assert response.status_code == 503
        assert "service_unavailable" in response.text


def test_admin_usage_requires_the_usage_scope() -> None:
    identity = make_identity()
    client = signed_in_client(build_app(), make_session(identity))
    response = client.get("/admin/usage")
    assert response.status_code == 403
    assert Scopes.USAGE_READ in response.text


async def test_request_list_scopes_to_the_principal(storage: LlmStorageModule) -> None:
    mine = await seed_request(storage, subject="user-1", model_id="model-a")
    other = await seed_request(storage, subject="user-2", model_id="model-b")
    client = signed_in_client(
        build_app(storage=storage), make_session(make_identity(subject="user-1"))
    )
    body = client.get("/requests").text
    assert f"#{mine}" in body
    assert f"#{other}" not in body
    assert "model-a" in body
    assert "model-b" not in body
    assert "Principal issuer" not in body


async def test_admin_can_filter_the_request_log_by_principal(
    storage: LlmStorageModule,
) -> None:
    mine = await seed_request(storage, subject="user-1")
    other = await seed_request(storage, subject="user-2")
    admin = make_identity(subject="admin-1", scopes={Scopes.USAGE_READ})
    client = signed_in_client(build_app(storage=storage), make_session(admin))

    everything = client.get("/requests").text
    assert f"#{mine}" in everything
    assert f"#{other}" in everything
    assert "Principal issuer" in everything

    filtered = client.get("/requests?principal_subject=user-2").text
    assert f"#{other}" in filtered
    assert f"#{mine}" not in filtered


async def test_request_list_refuses_principal_filters_without_the_scope(
    storage: LlmStorageModule,
) -> None:
    await seed_request(storage, subject="user-1")
    client = signed_in_client(
        build_app(storage=storage),
        make_session(make_identity(subject="user-1")),
    )
    response = client.get("/requests?principal_subject=user-2")
    assert response.status_code == 403
    assert Scopes.USAGE_READ in response.text


async def test_request_list_pagination_links(storage: LlmStorageModule) -> None:
    ids = [
        await seed_request(storage, created_at=MOMENT + timedelta(hours=index))
        for index in range(3)
    ]
    client = signed_in_client(build_app(storage=storage), make_session(make_identity()))
    body = client.get("/requests?limit=1&offset=1").text
    assert f"#{ids[1]}" in body
    assert f"#{ids[0]}" not in body
    assert f"#{ids[2]}" not in body
    assert "offset=0" in body
    assert "offset=2" in body
    assert "Next" in body
    assert "Previous" in body


async def test_request_detail_is_own_row_or_admin(storage: LlmStorageModule) -> None:
    mine = await seed_request(storage, subject="user-1")
    other = await seed_request(storage, subject="user-2")
    app = build_app(storage=storage)

    client = signed_in_client(app, make_session(make_identity(subject="user-1")))
    own = client.get(f"/requests/{mine}")
    assert own.status_code == 200
    assert "trace-user-1" in own.text
    assert client.get(f"/requests/{other}").status_code == 403
    assert client.get("/requests/9999").status_code == 404

    admin = signed_in_client(
        app,
        make_session(make_identity(subject="admin-1", scopes={Scopes.USAGE_READ})),
    )
    assert admin.get(f"/requests/{other}").status_code == 200


async def test_content_link_only_with_the_scope(storage: LlmStorageModule) -> None:
    request_id = await seed_request(storage)
    app = build_app(storage=storage)
    plain = signed_in_client(app, make_session(make_identity(subject="user-1")))
    assert f'href="/admin/content/{request_id}"' not in plain.get(f"/requests/{request_id}").text
    reader = signed_in_client(
        app,
        make_session(make_identity(subject="user-1", scopes={Scopes.CONTENT_READ})),
    )
    assert f'href="/admin/content/{request_id}"' in reader.get(f"/requests/{request_id}").text


async def test_log_pages_never_show_content(storage: LlmStorageModule) -> None:
    config = make_config(
        LLM_CENTER_CONTENT_RETENTION="both",
        LLM_CENTER_CONTENT_KEYS=f"v1:{CONTENT_KEY}",
        LLM_CENTER_CONTENT_ACTIVE_KEY="v1",
    )
    request_id = await seed_request(storage)
    app = build_app(storage=storage, config=config)
    assert app.content is not None
    request = chat_request()
    await app.content.store(
        request_id,
        PrincipalKey(issuer=ISSUER, subject="user-1"),
        request=request,
        response=chat_response(request, config),
    )
    client = signed_in_client(
        app,
        make_session(make_identity(subject="user-1", scopes={Scopes.CONTENT_READ})),
    )
    listing = client.get("/requests").text
    detail = client.get(f"/requests/{request_id}").text
    for body in (listing, detail):
        assert "secret prompt" not in body
        assert "secret answer" not in body
    assert f'href="/admin/content/{request_id}"' in detail


async def test_admin_usage_aggregates_and_filters(storage: LlmStorageModule) -> None:
    await seed_request(
        storage,
        subject="user-1",
        created_at=DAY + timedelta(hours=10),
        model_id="model-a",
        input_tokens=3,
        output_tokens=2,
        latency_ms=10,
    )
    await seed_request(
        storage,
        subject="user-2",
        created_at=DAY + timedelta(days=1, hours=9),
        model_id="model-b",
        status="failed",
        input_tokens=5,
        output_tokens=0,
        latency_ms=30,
    )
    admin = make_identity(subject="admin-1", scopes={Scopes.USAGE_READ})
    client = signed_in_client(build_app(storage=storage), make_session(admin))

    body = client.get("/admin/usage?since=2026-12-17T00:00&until=2026-12-19T00:00").text
    assert "<th>Requests</th><td>2</td>" in body
    assert "<svg" in body
    assert "model-a" in body
    assert "model-b" in body
    assert "failed" in body

    filtered = client.get(
        "/admin/usage?since=2026-12-17T00:00&until=2026-12-19T00:00&principal_subject=user-2"
    ).text
    assert "<th>Requests</th><td>1</td>" in filtered
    assert "model-b" in filtered
    assert "model-a" not in filtered


async def test_empty_states(storage: LlmStorageModule) -> None:
    identity = make_identity(scopes={Scopes.USAGE_READ})
    client = signed_in_client(build_app(storage=storage), make_session(identity))
    assert "No request matches the filter." in client.get("/requests").text
    assert "No usage in this window." in client.get("/admin/usage").text
