# src/rhosocial/llm_center/services/assembly.py

"""Protocol-neutral assembly of provider deltas into public stream events."""

from __future__ import annotations

import json

from ..contracts.cost import CostCalculator
from ..contracts.errors import Cancelled, ContentFiltered, UpstreamUnavailable
from ..contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    FinishReason,
    ModelBinding,
    ModelSelection,
    ReasoningDeltaEvent,
    ReasoningPart,
    ResponseCompletedEvent,
    ResponseStartedEvent,
    StreamEvent,
    TextDeltaEvent,
    TextPart,
    ToolCall,
    ToolCallArgumentsDeltaEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
    Usage,
    UsageEvent,
)
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    ProviderDelta,
    ProviderFinished,
    ProviderReasoningDelta,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)


class StreamAssembler:
    """Turn one attempt's provider deltas into the stable event sequence.

    ``response_started`` is emitted once, before the first content event or the
    successful completion, whichever comes first. A malformed or filtered finish
    raises a normalized error; the service decides whether that is a terminal
    ``error`` event (after output) or a protocol error (before output).
    """

    def __init__(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        trace_id: str = "",
        fallback: tuple[ModelBinding, ...] = (),
    ) -> None:
        self._request = request
        self._selection = selection
        self._trace_id = trace_id
        self._fallback = fallback
        self._started = False
        self._finished = False
        self._text_chunks: list[str] = []
        self._reasoning_parts: list[ReasoningPart] = []
        self._tool_calls: list[ToolCall] = []
        self._finish_reason: FinishReason | None = None
        self._usage: Usage | None = None
        self._response: ChatResponse | None = None

    @property
    def has_started(self) -> bool:
        return self._started

    @classmethod
    def replay_events(cls, response: ChatResponse) -> list[StreamEvent]:
        """Re-emit the normalized event sequence of a stored response.

        Replay is deterministic protocol output, not a second provider call:
        no new request row, no new ledger entry, no billing.
        """
        events: list[StreamEvent] = [
            ResponseStartedEvent(binding=response.binding, trace_id=response.trace_id)
        ]
        for part in response.message.reasoning:
            # Opaque provider data has no stream projection; it still travels
            # inside the ``response_completed`` payload.
            if part.text or part.signature:
                events.append(ReasoningDeltaEvent(delta=part.text, signature=part.signature))
        text = "".join(part.text for part in response.message.content)
        if text:
            events.append(TextDeltaEvent(delta=text))
        for call in response.message.tool_calls:
            events.append(ToolCallStartedEvent(id=call.id, name=call.name))
            events.append(
                ToolCallArgumentsDeltaEvent(
                    id=call.id,
                    delta=json.dumps(call.arguments, ensure_ascii=False),
                )
            )
            events.append(
                ToolCallFinishedEvent(
                    id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                )
            )
        events.append(UsageEvent(usage=response.usage))
        events.append(ResponseCompletedEvent(response=response))
        return events

    @property
    def response(self) -> ChatResponse | None:
        """The completed response, once :meth:`finish` has produced it."""
        return self._response

    def partial_usage(self) -> Usage:
        """Estimate usage from what has been assembled so far (no finish yet)."""
        text = "".join(self._text_chunks)
        content = (TextPart(text=text),) if text else ()
        message = AssistantMessage(
            content=content,
            tool_calls=tuple(self._tool_calls),
            reasoning=tuple(self._reasoning_parts),
        )
        return TokenEstimator.estimate_usage(self._request, message)

    def started_event(self) -> ResponseStartedEvent:
        return ResponseStartedEvent(
            binding=self._selection.binding,
            trace_id=self._trace_id,
        )

    def mark_started(self, events: list[StreamEvent]) -> None:
        if self._started:
            return
        self._started = True
        events.append(self.started_event())

    def apply_reasoning(self, delta: ProviderReasoningDelta) -> None:
        """Fold one reasoning delta into the final message's reasoning parts.

        Text extends the open part; a signature closes the current part, so a
        following text delta starts a new one. This mirrors how providers
        stream one thinking segment (text, then its signature) after another.
        """
        if delta.text:
            if self._reasoning_parts and self._reasoning_parts[-1].signature is None:
                last = self._reasoning_parts[-1]
                self._reasoning_parts[-1] = last.model_copy(update={"text": last.text + delta.text})
            else:
                self._reasoning_parts.append(ReasoningPart(text=delta.text))
        if delta.signature is not None:
            if self._reasoning_parts and self._reasoning_parts[-1].signature is None:
                last = self._reasoning_parts[-1]
                self._reasoning_parts[-1] = last.model_copy(update={"signature": delta.signature})
            else:
                self._reasoning_parts.append(ReasoningPart(signature=delta.signature))

    def consume(self, delta: ProviderDelta) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if isinstance(delta, ProviderReasoningDelta):
            self.mark_started(events)
            self.apply_reasoning(delta)
            events.append(ReasoningDeltaEvent(delta=delta.text, signature=delta.signature))
        elif isinstance(delta, ProviderTextDelta):
            self.mark_started(events)
            self._text_chunks.append(delta.text)
            events.append(TextDeltaEvent(delta=delta.text))
        elif isinstance(delta, ProviderToolCallStarted):
            self.mark_started(events)
            events.append(ToolCallStartedEvent(id=delta.id, name=delta.name))
        elif isinstance(delta, ProviderToolCallArgumentsDelta):
            self.mark_started(events)
            events.append(ToolCallArgumentsDeltaEvent(id=delta.id, delta=delta.delta))
        elif isinstance(delta, ProviderToolCallFinished):
            self.mark_started(events)
            call = ToolCall.model_validate(
                {"id": delta.id, "name": delta.name, "arguments": dict(delta.arguments)}
            )
            self._tool_calls.append(call)
            events.append(
                ToolCallFinishedEvent(
                    id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                )
            )
        elif isinstance(delta, ProviderFinished):
            self._finish_reason = delta.finish_reason
            self._usage = delta.usage
        return events

    def finish(self, *, latency_ms: int = 0, ttft_ms: int | None = None) -> list[StreamEvent]:
        if self._finished:
            return []
        self._finished = True
        if self._finish_reason is None:
            raise UpstreamUnavailable("provider stream ended without a finish_reason")
        if self._finish_reason == "content_filter":
            raise ContentFiltered("provider blocked the response by content policy")
        if self._finish_reason == "cancelled":
            raise Cancelled("provider reported a cancelled response")
        if self._finish_reason == "error":
            raise UpstreamUnavailable("provider reported an error finish_reason")
        events: list[StreamEvent] = []
        self.mark_started(events)
        text = "".join(self._text_chunks)
        content = (TextPart(text=text),) if text else ()
        message = AssistantMessage(
            content=content,
            tool_calls=tuple(self._tool_calls),
            reasoning=tuple(self._reasoning_parts),
        )
        usage = self._usage or TokenEstimator.estimate_usage(self._request, message)
        cost = CostCalculator.compute(usage, self._selection.descriptor.price)
        response = ChatResponse(
            message=message,
            finish_reason=self._finish_reason,
            usage=usage,
            cost=cost,
            binding=self._selection.binding,
            fallback=self._fallback,
            trace_id=self._trace_id,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
        )
        self._response = response
        events.append(UsageEvent(usage=usage))
        events.append(ResponseCompletedEvent(response=response))
        return events
