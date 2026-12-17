# src/rhosocial/llm_center/services/chat.py

"""Synchronous chat service: selection, deadline, usage/cost and stream assembly."""

from __future__ import annotations

from collections.abc import Iterator

from ..contracts.catalog import ModelCatalog
from ..contracts.cost import CostCalculator
from ..contracts.deadline import Deadline
from ..contracts.errors import (
    Cancelled,
    ContentFiltered,
    DeadlineExceeded,
    ErrorBody,
    InvalidRequest,
    LlmCenterError,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    ErrorEvent,
    ModelCatalogResponse,
    ModelSelection,
    StreamEvent,
)
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    ChatProvider,
    ProviderCall,
    ProviderFinished,
    ProviderReply,
)
from .assembly import StreamAssembler


class ChatService:
    """Sync provider-neutral chat service.

    ``complete()`` performs one call and computes usage/cost; ``stream()``
    returns an iterator of normalized events. Neither path retries or switches
    models, so a ``content_filtered`` or post-output failure can never be
    silently bypassed.
    """

    def __init__(self, catalog: ModelCatalog, provider: ChatProvider) -> None:
        self._catalog = catalog
        self._provider = provider

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    @property
    def provider(self) -> ChatProvider:
        return self._provider

    def list_models(self) -> ModelCatalogResponse:
        return self._catalog.list_response()

    def complete(self, request: ChatRequest, *, trace_id: str = "") -> ChatResponse:
        if request.stream:
            raise InvalidRequest(
                "stream=true requires the streaming endpoint",
                details={"field": "stream"},
            )
        selection = self._catalog.select(request)
        deadline = Deadline.start(request.deadline_ms)
        call = ProviderCall(
            request=request,
            model=selection.descriptor,
            timeout_seconds=deadline.remaining_for_provider(),
        )
        try:
            reply = self._provider.complete(call)
        except UpstreamTimeout as exc:
            if deadline.expired():
                raise DeadlineExceeded(
                    "deadline_ms budget is exhausted",
                    details={"deadline_ms": request.deadline_ms},
                ) from exc
            raise
        deadline.check()
        return self.build_response(request, selection, reply, trace_id)

    def build_response(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        reply: ProviderReply,
        trace_id: str,
    ) -> ChatResponse:
        if reply.finish_reason == "content_filter":
            raise ContentFiltered("provider blocked the response by content policy")
        if reply.finish_reason == "cancelled":
            raise Cancelled("provider reported a cancelled response")
        if reply.finish_reason == "error":
            raise UpstreamUnavailable("provider reported an error finish_reason")
        usage = reply.usage or TokenEstimator.estimate_usage(request, reply.message)
        cost = CostCalculator.compute(usage, selection.descriptor.price)
        return ChatResponse(
            message=reply.message,
            finish_reason=reply.finish_reason,
            usage=usage,
            cost=cost,
            binding=selection.binding,
            trace_id=trace_id,
        )

    def stream(self, request: ChatRequest, *, trace_id: str = "") -> Iterator[StreamEvent]:
        """Validate eagerly, then return the event iterator."""
        if not request.stream:
            raise InvalidRequest(
                "stream=false cannot be used on the streaming endpoint",
                details={"field": "stream"},
            )
        selection = self._catalog.select(request)
        deadline = Deadline.start(request.deadline_ms)
        return self.run_stream(request, selection, deadline, trace_id)

    def run_stream(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        deadline: Deadline,
        trace_id: str,
    ) -> Iterator[StreamEvent]:
        assembler = StreamAssembler(request, selection, trace_id)
        finished = False
        try:
            call = ProviderCall(
                request=request,
                model=selection.descriptor,
                timeout_seconds=deadline.remaining_for_provider(),
            )
            for delta in self._provider.stream(call):
                deadline.check()
                for event in assembler.consume(delta):
                    yield event
                if isinstance(delta, ProviderFinished):
                    for event in assembler.finish():
                        yield event
                    finished = True
                    break
            if not finished:
                for event in assembler.finish():
                    yield event
        except UpstreamTimeout as exc:
            error: LlmCenterError = (
                DeadlineExceeded(
                    "deadline_ms budget is exhausted",
                    details={"deadline_ms": request.deadline_ms},
                )
                if deadline.expired()
                else exc
            )
            if not assembler.has_started:
                raise error from exc
            yield ErrorEvent(error=ErrorBody.from_error(error))
        except LlmCenterError as exc:
            if not assembler.has_started:
                raise
            yield ErrorEvent(error=ErrorBody.from_error(exc))
