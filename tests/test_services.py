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
    DeadlineExceeded,
    InvalidRequest,
    UpstreamUnavailable,
)
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ErrorEvent,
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
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.chat import ChatService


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
