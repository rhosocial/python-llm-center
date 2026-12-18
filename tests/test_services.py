# tests/test_services.py

"""Sync and async chat service tests: selection, cost, events and failure policy."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal

import pytest

from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.errors import (
    ContentFiltered,
    ContextLengthExceeded,
    DeadlineExceeded,
    InvalidRequest,
    NotEntitled,
    QuotaExceeded,
    UpstreamRateLimited,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ErrorEvent,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    ReasoningDeltaEvent,
    ReasoningPart,
    ResponseCompletedEvent,
    ResponseStartedEvent,
    TextDeltaEvent,
    TextPart,
    ToolCall,
    ToolCallArgumentsDeltaEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
    Usage,
    UsageEvent,
)
from rhosocial.llm_center.contracts.tokens import TokenEstimator
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReasoningDelta,
    ProviderReply,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)
from rhosocial.llm_center.services.assembly import StreamAssembler
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.chat import ChatService
from rhosocial.llm_center.services.metrics import InMemoryMetrics, MetricName


def make_request(**overrides: object) -> ChatRequest:
    data: dict[str, object] = {
        "model": "default",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }
    data.update(overrides)
    return ChatRequest.from_protocol_data(data)


def make_catalog() -> ModelCatalog:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )
    return config.catalog()


def completed_reply() -> ProviderReply:
    return ProviderReply(
        message=AssistantMessage(content=(TextPart(text="hello"),)),
        finish_reason="stop",
        usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
    )


class SyncFakeProvider:
    def __init__(
        self,
        *,
        reply: ProviderReply | None = None,
        deltas: tuple[ProviderDelta, ...] = (),
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.reply = reply
        self.deltas = deltas
        self.error = error
        self.delay = delay
        self.calls: list[ProviderCall] = []

    def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        assert self.reply is not None
        return self.reply

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        yield from self.deltas


class AsyncFakeProvider:
    def __init__(
        self,
        *,
        reply: ProviderReply | None = None,
        deltas: tuple[ProviderDelta, ...] = (),
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.reply = reply
        self.deltas = deltas
        self.error = error
        self.delay = delay
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        assert self.reply is not None
        return self.reply

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        for delta in self.deltas:
            yield delta


def test_sync_complete_computes_cost_and_binding() -> None:
    provider = SyncFakeProvider(reply=completed_reply())
    service = ChatService(make_catalog(), provider)
    response = service.complete(make_request(), trace_id="trace-1")
    assert response.message.content[0].text == "hello"
    assert response.finish_reason == "stop"
    assert response.usage.source == "provider"
    assert response.cost.amount == Decimal("0.000007")
    assert response.cost.price_version == "v1"
    assert response.binding.model == "default"
    assert response.trace_id == "trace-1"
    assert len(provider.calls) == 1
    assert provider.calls[0].model.upstream_model == "gpt-4o-mini"
    assert provider.calls[0].timeout_seconds > 0


def test_sync_complete_estimates_usage_when_missing() -> None:
    reply = ProviderReply(
        message=AssistantMessage(content=(TextPart(text="hello"),)),
        finish_reason="stop",
        usage=None,
    )
    service = ChatService(make_catalog(), SyncFakeProvider(reply=reply))
    response = service.complete(make_request())
    assert response.usage.source == "estimated"
    assert response.usage.output_tokens > 0


def test_sync_complete_rejects_stream_and_filtered_finish() -> None:
    service = ChatService(make_catalog(), SyncFakeProvider(reply=completed_reply()))
    with pytest.raises(InvalidRequest):
        service.complete(make_request(stream=True))

    filtered = ProviderReply(
        message=AssistantMessage(content=(TextPart(text="blocked"),)),
        finish_reason="content_filter",
        usage=None,
    )
    service = ChatService(make_catalog(), SyncFakeProvider(reply=filtered))
    with pytest.raises(ContentFiltered) as caught:
        service.complete(make_request())
    assert caught.value.code == "content_filtered"


def test_complete_response_carries_measured_timing() -> None:
    provider = SyncFakeProvider(reply=completed_reply(), delay=0.02)
    service = ChatService(make_catalog(), provider)
    response = service.complete(make_request())
    assert response.latency_ms >= 15
    assert response.ttft_ms == response.latency_ms


def test_stream_response_carries_ttft_and_latency() -> None:
    provider = SyncFakeProvider(
        deltas=(
            ProviderTextDelta(text="hello"),
            ProviderFinished(
                finish_reason="stop",
                usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
            ),
        )
    )
    service = ChatService(make_catalog(), provider)
    events = list(service.stream(make_request(stream=True)))
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.ttft_ms is not None
    assert completed.response.latency_ms >= completed.response.ttft_ms


def test_sync_complete_enforces_deadline_after_provider_returns() -> None:
    provider = SyncFakeProvider(reply=completed_reply(), delay=0.02)
    service = ChatService(make_catalog(), provider)
    with pytest.raises(DeadlineExceeded):
        service.complete(make_request(deadline_ms=5))
    assert len(provider.calls) == 1


def test_sync_stream_text_event_sequence() -> None:
    provider = SyncFakeProvider(
        deltas=(
            ProviderTextDelta(text="Hel"),
            ProviderTextDelta(text="lo"),
            ProviderFinished(finish_reason="stop", usage=None),
        )
    )
    service = ChatService(make_catalog(), provider)
    events = list(service.stream(make_request(stream=True), trace_id="t-1"))
    assert [type(event) for event in events] == [
        ResponseStartedEvent,
        TextDeltaEvent,
        TextDeltaEvent,
        UsageEvent,
        ResponseCompletedEvent,
    ]
    assert events[0].binding.model == "default"
    assert events[0].trace_id == "t-1"
    assert [event.delta for event in events if isinstance(event, TextDeltaEvent)] == [
        "Hel",
        "lo",
    ]
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.message.content[0].text == "Hello"
    assert completed.response.usage.source == "estimated"
    assert len(provider.calls) == 1


def test_sync_stream_tool_call_events() -> None:
    provider = SyncFakeProvider(
        deltas=(
            ProviderToolCallStarted(id="c1", name="lookup"),
            ProviderToolCallArgumentsDelta(id="c1", delta='{"q":"x"}'),
            ProviderToolCallFinished(id="c1", name="lookup", arguments={"q": "x"}),
            ProviderFinished(finish_reason="tool_calls", usage=None),
        )
    )
    service = ChatService(make_catalog(), provider)
    events = list(service.stream(make_request(stream=True)))
    assert any(isinstance(event, ToolCallStartedEvent) for event in events)
    assert any(isinstance(event, ToolCallArgumentsDeltaEvent) for event in events)
    finished = [event for event in events if isinstance(event, ToolCallFinishedEvent)]
    assert len(finished) == 1
    assert finished[0].arguments == {"q": "x"}
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.message.tool_calls == (
        ToolCall(id="c1", name="lookup", arguments={"q": "x"}),
    )
    assert completed.response.finish_reason == "tool_calls"


def test_sync_stream_reasoning_events_precede_text_and_assemble_message() -> None:
    provider = SyncFakeProvider(
        deltas=(
            ProviderReasoningDelta(text="th"),
            ProviderReasoningDelta(text="ink"),
            ProviderReasoningDelta(signature="sig"),
            ProviderTextDelta(text="answer"),
            ProviderFinished(
                finish_reason="stop",
                usage=Usage(input_tokens=3, output_tokens=2, reasoning_tokens=1, source="provider"),
            ),
        )
    )
    service = ChatService(make_catalog(), provider)
    events = list(service.stream(make_request(stream=True)))
    assert [type(event) for event in events] == [
        ResponseStartedEvent,
        ReasoningDeltaEvent,
        ReasoningDeltaEvent,
        ReasoningDeltaEvent,
        TextDeltaEvent,
        UsageEvent,
        ResponseCompletedEvent,
    ]
    reasoning = [event for event in events if isinstance(event, ReasoningDeltaEvent)]
    assert [(event.delta, event.signature) for event in reasoning] == [
        ("th", None),
        ("ink", None),
        ("", "sig"),
    ]
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.message.reasoning == (ReasoningPart(text="think", signature="sig"),)
    assert completed.response.usage.reasoning_tokens == 1


def test_replay_events_include_reasoning_before_text() -> None:
    from rhosocial.llm_center.contracts.cost import CostCalculator

    selection = make_catalog().select(make_request())
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    response = ChatResponse(
        message=AssistantMessage(
            content=(TextPart(text="answer"),),
            reasoning=(ReasoningPart(text="hmm", signature="sig"),),
        ),
        finish_reason="stop",
        usage=usage,
        cost=CostCalculator.compute(usage, selection.descriptor.price),
        binding=selection.binding,
        trace_id="t-1",
    )
    events = StreamAssembler.replay_events(response)
    assert [type(event) for event in events] == [
        ResponseStartedEvent,
        ReasoningDeltaEvent,
        TextDeltaEvent,
        UsageEvent,
        ResponseCompletedEvent,
    ]
    assert events[1].delta == "hmm"
    assert events[1].signature == "sig"
    assert events[-1].response == response


def test_sync_stream_rejects_non_stream_request() -> None:
    service = ChatService(make_catalog(), SyncFakeProvider())
    with pytest.raises(InvalidRequest):
        service.stream(make_request(stream=False))


def test_sync_stream_error_before_output_raises() -> None:
    provider = SyncFakeProvider(error=UpstreamUnavailable("down"))
    service = ChatService(make_catalog(), provider)
    events = service.stream(make_request(stream=True))
    with pytest.raises(UpstreamUnavailable):
        list(events)
    assert len(provider.calls) == 1


def test_sync_stream_content_filter_after_output_is_terminal_event() -> None:
    provider = SyncFakeProvider(
        deltas=(
            ProviderTextDelta(text="partial"),
            ProviderFinished(finish_reason="content_filter", usage=None),
        )
    )
    service = ChatService(make_catalog(), provider)
    events = list(service.stream(make_request(stream=True)))
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "content_filtered"
    assert not any(isinstance(event, ResponseCompletedEvent) for event in events)
    # No silent retry or provider switch on content policy failure.
    assert len(provider.calls) == 1


def test_sync_stream_error_after_output_is_terminal_event() -> None:
    provider = SyncFakeProvider(
        deltas=(
            ProviderTextDelta(text="partial"),
            ProviderFinished(finish_reason="error", usage=None),
        )
    )
    service = ChatService(make_catalog(), provider)
    events = list(service.stream(make_request(stream=True)))
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_unavailable"
    assert len(provider.calls) == 1


def test_sync_stream_timeout_maps_to_deadline_when_expired() -> None:
    from rhosocial.llm_center.contracts.errors import UpstreamTimeout

    class SlowStreamProvider(SyncFakeProvider):
        def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
            self.calls.append(call)
            time.sleep(0.02)
            raise UpstreamTimeout("timed out")
            yield  # pragma: no cover - makes this a generator

    provider = SlowStreamProvider()
    service = ChatService(make_catalog(), provider)
    iterator = service.stream(make_request(stream=True, deadline_ms=5))
    with pytest.raises(DeadlineExceeded):
        list(iterator)


async def test_async_complete_and_stream() -> None:
    provider = AsyncFakeProvider(
        reply=completed_reply(),
        deltas=(
            ProviderTextDelta(text="he"),
            ProviderTextDelta(text="llo"),
            ProviderFinished(
                finish_reason="stop",
                usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
            ),
        ),
    )
    service = AsyncChatService(make_catalog(), provider)
    response: ChatResponse = await service.complete(make_request(), trace_id="a-1")
    assert response.cost.amount == Decimal("0.000007")
    assert response.trace_id == "a-1"

    events = [event async for event in await service.stream(make_request(stream=True))]
    assert [type(event) for event in events] == [
        ResponseStartedEvent,
        TextDeltaEvent,
        TextDeltaEvent,
        UsageEvent,
        ResponseCompletedEvent,
    ]
    assert isinstance(events[-1], ResponseCompletedEvent)
    assert events[-1].response.usage.source == "provider"


async def test_async_stream_error_after_output() -> None:
    provider = AsyncFakeProvider(
        deltas=(
            ProviderTextDelta(text="partial"),
            ProviderFinished(finish_reason="content_filter", usage=None),
        )
    )
    service = AsyncChatService(make_catalog(), provider)
    events = [event async for event in await service.stream(make_request(stream=True))]
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "content_filtered"
    assert len(provider.calls) == 1


async def test_async_complete_deadline() -> None:
    provider = AsyncFakeProvider(reply=completed_reply(), delay=0.02)
    service = AsyncChatService(make_catalog(), provider)
    with pytest.raises(DeadlineExceeded):
        await service.complete(make_request(deadline_ms=5))


def routed_request(**overrides: object) -> ChatRequest:
    """A request without a model pin, so the catalog routes it."""
    data: dict[str, object] = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }
    data.update(overrides)
    return ChatRequest.from_protocol_data(data)


def make_routed_catalog(*context_windows: int) -> ModelCatalog:
    """A catalog of equivalent models differing only in context window."""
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


class FailAfterOutput:
    """Scripted stream outcome: emit the deltas, then raise the error."""

    def __init__(self, deltas: tuple[ProviderDelta, ...], error: Exception) -> None:
        self.deltas = deltas
        self.error = error


Outcome = Exception | ProviderReply | tuple[ProviderDelta, ...] | FailAfterOutput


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
        if isinstance(outcome, FailAfterOutput):
            for delta in outcome.deltas:
                yield delta
            raise outcome.error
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
        if isinstance(outcome, FailAfterOutput):
            yield from outcome.deltas
            raise outcome.error
        assert isinstance(outcome, tuple)
        yield from outcome


async def test_async_complete_falls_back_before_output() -> None:
    provider = SequenceAsyncProvider((UpstreamUnavailable("down"), completed_reply()))
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider)
    response = await service.complete(routed_request())
    assert response.binding.model == "m1"
    assert response.binding.affinity is None
    assert [binding.model for binding in response.fallback] == ["m0"]
    assert [call.model.id for call in provider.calls] == ["m0", "m1"]


@pytest.mark.parametrize(
    "error",
    [
        ContentFiltered("blocked"),
        QuotaExceeded("over quota"),
        DeadlineExceeded("late"),
        NotEntitled("not allowed"),
        InvalidRequest("bad request"),
    ],
)
async def test_async_complete_never_falls_back_on_terminal_codes(error: Exception) -> None:
    provider = SequenceAsyncProvider((error, completed_reply()))
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider)
    with pytest.raises(type(error)):
        await service.complete(routed_request())
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    "error",
    [UpstreamRateLimited("slow down"), UpstreamTimeout("too slow"), UpstreamUnavailable("down")],
)
async def test_async_complete_retries_transient_codes(error: Exception) -> None:
    provider = SequenceAsyncProvider((error, completed_reply()))
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider)
    response = await service.complete(routed_request())
    assert response.binding.model == "m1"
    assert len(provider.calls) == 2


async def test_async_complete_is_bounded_to_three_attempts() -> None:
    provider = SequenceAsyncProvider(
        tuple(UpstreamUnavailable(f"down {index}") for index in range(5))
    )
    service = AsyncChatService(make_routed_catalog(8192, 8192, 8192, 8192, 8192), provider)
    with pytest.raises(UpstreamUnavailable):
        await service.complete(routed_request())
    assert [call.model.id for call in provider.calls] == ["m0", "m1", "m2"]


async def test_async_complete_context_length_reroutes_only_to_fitting_model() -> None:
    request = routed_request()
    required = TokenEstimator.estimate_input(request) + request.max_output_tokens

    too_small = SequenceAsyncProvider((ContextLengthExceeded("too long"), completed_reply()))
    service = AsyncChatService(make_routed_catalog(8192, required - 1), too_small)
    with pytest.raises(ContextLengthExceeded):
        await service.complete(request)
    assert len(too_small.calls) == 1

    fitting = SequenceAsyncProvider((ContextLengthExceeded("too long"), completed_reply()))
    service = AsyncChatService(make_routed_catalog(8192, required - 1, required), fitting)
    response = await service.complete(request)
    assert response.binding.model == "m2"
    assert [call.model.id for call in fitting.calls] == ["m0", "m2"]


async def test_async_complete_content_filter_finish_never_falls_back() -> None:
    filtered = ProviderReply(
        message=AssistantMessage(content=(TextPart(text="blocked"),)),
        finish_reason="content_filter",
        usage=None,
    )
    provider = SequenceAsyncProvider((filtered, completed_reply()))
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider)
    with pytest.raises(ContentFiltered):
        await service.complete(routed_request())
    assert len(provider.calls) == 1


async def test_async_stream_falls_back_before_output() -> None:
    provider = SequenceAsyncProvider(
        (
            UpstreamUnavailable("down"),
            (
                ProviderTextDelta(text="hi"),
                ProviderFinished(finish_reason="stop", usage=None),
            ),
        )
    )
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider)
    events = [event async for event in await service.stream(routed_request(stream=True))]
    started = [event for event in events if isinstance(event, ResponseStartedEvent)]
    assert len(started) == 1
    assert started[0].binding.model == "m1"
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert [binding.model for binding in completed.response.fallback] == ["m0"]
    assert [call.model.id for call in provider.calls] == ["m0", "m1"]


async def test_async_stream_never_falls_back_after_output() -> None:
    provider = SequenceAsyncProvider(
        (
            FailAfterOutput((ProviderTextDelta(text="partial"),), UpstreamUnavailable("down")),
            (
                ProviderTextDelta(text="other"),
                ProviderFinished(finish_reason="stop", usage=None),
            ),
        )
    )
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider)
    events = [event async for event in await service.stream(routed_request(stream=True))]
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_unavailable"
    assert len(provider.calls) == 1


def test_sync_complete_falls_back_before_output() -> None:
    provider = SequenceSyncProvider((UpstreamUnavailable("down"), completed_reply()))
    service = ChatService(make_routed_catalog(8192, 8192), provider)
    response = service.complete(routed_request())
    assert response.binding.model == "m1"
    assert [binding.model for binding in response.fallback] == ["m0"]
    assert [call.model.id for call in provider.calls] == ["m0", "m1"]


def test_sync_stream_never_falls_back_after_output() -> None:
    provider = SequenceSyncProvider(
        (
            FailAfterOutput((ProviderTextDelta(text="partial"),), UpstreamUnavailable("down")),
            (
                ProviderTextDelta(text="other"),
                ProviderFinished(finish_reason="stop", usage=None),
            ),
        )
    )
    service = ChatService(make_routed_catalog(8192, 8192), provider)
    events = list(service.stream(routed_request(stream=True)))
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_unavailable"
    assert len(provider.calls) == 1


def test_sync_stream_reasoning_delta_stops_fallback() -> None:
    provider = SequenceSyncProvider(
        (
            FailAfterOutput(
                (ProviderReasoningDelta(text="thinking"),),
                UpstreamUnavailable("down"),
            ),
            (
                ProviderTextDelta(text="other"),
                ProviderFinished(finish_reason="stop", usage=None),
            ),
        )
    )
    service = ChatService(make_routed_catalog(8192, 8192), provider)
    events = list(service.stream(routed_request(stream=True)))
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].error.code == "upstream_unavailable"
    assert len(provider.calls) == 1


def test_metrics_count_success_and_latency() -> None:
    metrics = InMemoryMetrics()
    service = ChatService(
        make_catalog(),
        SyncFakeProvider(reply=completed_reply()),
        metrics=metrics,
    )
    service.complete(make_request())
    assert metrics.counter(MetricName.REQUESTS) == 1
    assert metrics.counter(MetricName.SUCCESSES) == 1
    assert len(metrics.observations(MetricName.TTFT)) == 1
    assert len(metrics.observations(MetricName.LATENCY)) == 1
    text = metrics.render()
    assert "# TYPE llm_requests_total counter" in text
    assert "llm_requests_total 1" in text
    assert "llm_request_latency_seconds_count 1" in text


def test_metrics_count_errors_by_normalized_code() -> None:
    metrics = InMemoryMetrics()
    service = ChatService(
        make_catalog(),
        SyncFakeProvider(error=ContentFiltered("blocked")),
        metrics=metrics,
    )
    with pytest.raises(ContentFiltered):
        service.complete(make_request())
    assert metrics.counter(MetricName.ERRORS, {"code": "content_filtered"}) == 1
    assert 'llm_errors_total{code="content_filtered"} 1' in metrics.render()


async def test_metrics_count_fallbacks_and_ttft() -> None:
    metrics = InMemoryMetrics()
    provider = SequenceAsyncProvider(
        (
            UpstreamUnavailable("down"),
            (
                ProviderTextDelta(text="hi"),
                ProviderFinished(finish_reason="stop", usage=None),
            ),
        )
    )
    service = AsyncChatService(make_routed_catalog(8192, 8192), provider, metrics=metrics)
    _ = [event async for event in await service.stream(routed_request(stream=True))]
    assert metrics.counter(MetricName.FALLBACKS, {"from": "m0", "to": "m1"}) == 1
    assert len(metrics.observations(MetricName.TTFT)) == 1
    assert metrics.counter(MetricName.SUCCESSES) == 1


def test_sync_service_accepts_image_input_for_capable_model() -> None:
    descriptor = ModelDescriptor(
        id="vision",
        provider="test-provider",
        upstream_model="upstream-vision",
        revision="1",
        capabilities=ModelCapabilities(
            modalities=("text", "image"),
            image_sources=("url", "base64"),
        ),
        price=ModelPrice(
            version="v1",
            currency="USD",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("2"),
        ),
    )
    provider = SyncFakeProvider(reply=completed_reply())
    service = ChatService(ModelCatalog((descriptor,)), provider)
    request = ChatRequest.from_protocol_data(
        {
            "model": "vision",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/cat.png"},
                        },
                    ],
                }
            ],
        }
    )
    response = service.complete(request)
    assert response.binding.model == "vision"
    assert response.message.content[0].text == "hello"
    assert provider.calls[0].request.messages[0].content[1].type == "image"


def test_sync_service_refuses_image_input_for_text_only_model() -> None:
    provider = SyncFakeProvider(reply=completed_reply())
    service = ChatService(make_catalog(), provider)
    request = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/cat.png"},
                        },
                    ],
                }
            ]
        }
    )
    with pytest.raises(InvalidRequest) as caught:
        service.complete(request)
    assert caught.value.details["capability"] == "input.image"
    assert provider.calls == []
