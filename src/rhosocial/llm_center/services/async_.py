# src/rhosocial/llm_center/services/async_.py

"""Asynchronous chat service: selection, deadline, usage/cost and stream assembly.

Accounting is optional and injected: the no-database deployment keeps the same
behavior as before, while a stored deployment records request metadata and the
usage ledger, and guards idempotency keys with one claim per request. The sync
twin (``services/chat.py``) has no accounting because the storage seam is
async-only and the lightweight CLI never touches the database.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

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
from ..contracts.principal import PrincipalKey
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    AsyncChatProvider,
    ProviderCall,
    ProviderFinished,
    ProviderReply,
)
from .accounting import AsyncRequestAccounting, RequestClaim
from .assembly import StreamAssembler
from .ports import AsyncNullIdempotency, AsyncNullUsage


class AsyncChatService:
    """Async provider-neutral chat service; never imports the sync service."""

    def __init__(
        self,
        catalog: ModelCatalog,
        provider: AsyncChatProvider,
        accounting: AsyncRequestAccounting | None = None,
    ) -> None:
        self._catalog = catalog
        self._provider = provider
        self._accounting = accounting or AsyncRequestAccounting(
            AsyncNullUsage(),
            AsyncNullIdempotency(),
        )

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    @property
    def provider(self) -> AsyncChatProvider:
        return self._provider

    @property
    def accounting(self) -> AsyncRequestAccounting:
        return self._accounting

    def list_models(self) -> ModelCatalogResponse:
        return self._catalog.list_response()

    async def complete(
        self,
        request: ChatRequest,
        *,
        trace_id: str = "",
        principal: PrincipalKey | None = None,
    ) -> ChatResponse:
        if request.stream:
            raise InvalidRequest(
                "stream=true requires the streaming endpoint",
                details={"field": "stream"},
            )
        selection = self._catalog.select(request)
        deadline = Deadline.start(request.deadline_ms)
        started_at = time.monotonic()
        claim = await self._accounting.begin(request, selection, principal)
        if claim.replay is not None:
            return claim.replay
        call = ProviderCall(
            request=request,
            model=selection.descriptor,
            timeout_seconds=deadline.remaining_for_provider(),
        )
        try:
            reply = await self._provider.complete(call)
            deadline.check()
            response = self.build_response(request, selection, reply, trace_id)
        except UpstreamTimeout as exc:
            await self._accounting.release(claim)
            if deadline.expired():
                raise DeadlineExceeded(
                    "deadline_ms budget is exhausted",
                    details={"deadline_ms": request.deadline_ms},
                ) from exc
            raise
        except BaseException:
            await self._accounting.release(claim)
            raise
        await self._accounting.settle(
            claim,
            request,
            selection,
            principal,
            response,
            started_at=started_at,
        )
        return response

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

    async def stream(
        self,
        request: ChatRequest,
        *,
        trace_id: str = "",
        principal: PrincipalKey | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Validate eagerly, then return the async event iterator."""
        if not request.stream:
            raise InvalidRequest(
                "stream=false cannot be used on the streaming endpoint",
                details={"field": "stream"},
            )
        selection = self._catalog.select(request)
        deadline = Deadline.start(request.deadline_ms)
        return self.run_stream(request, selection, deadline, trace_id, principal)

    async def run_stream(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        deadline: Deadline,
        trace_id: str,
        principal: PrincipalKey | None = None,
    ) -> AsyncIterator[StreamEvent]:
        assembler = StreamAssembler(request, selection, trace_id)
        started_at = time.monotonic()
        claim = await self._accounting.begin(request, selection, principal)
        if claim.replay is not None:
            for event in StreamAssembler.replay_events(claim.replay):
                yield event
            return
        try:
            call = ProviderCall(
                request=request,
                model=selection.descriptor,
                timeout_seconds=deadline.remaining_for_provider(),
            )
            async for delta in self._provider.stream(call):
                deadline.check()
                for event in assembler.consume(delta):
                    yield event
                if isinstance(delta, ProviderFinished):
                    final_events = assembler.finish()
                    await self.settle(claim, request, selection, principal, assembler, started_at)
                    for event in final_events:
                        yield event
                    return
            final_events = assembler.finish()
            await self.settle(claim, request, selection, principal, assembler, started_at)
            for event in final_events:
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
                await self._accounting.release(claim)
                raise error from exc
            await self.fail(claim, request, selection, principal, assembler, started_at)
            yield ErrorEvent(error=ErrorBody.from_error(error))
        except LlmCenterError as exc:
            if not assembler.has_started:
                await self._accounting.release(claim)
                raise
            await self.fail(claim, request, selection, principal, assembler, started_at)
            yield ErrorEvent(error=ErrorBody.from_error(exc))
        except asyncio.CancelledError:
            # The caller went away: settle what was already produced. The
            # settlement is shielded because this task is being cancelled.
            try:
                await asyncio.shield(
                    self.fail(claim, request, selection, principal, assembler, started_at)
                )
            except asyncio.CancelledError:
                pass
            raise
        except GeneratorExit:
            # No await is allowed while an async generator is being closed;
            # the reservation expires with its window and the claim with its TTL.
            raise

    async def settle(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        assembler: StreamAssembler,
        started_at: float,
    ) -> None:
        """Record a finished stream before its terminal events are yielded."""
        response = assembler.response
        if response is None:
            raise UpstreamUnavailable("stream finished without a response")
        await self._accounting.settle(
            claim,
            request,
            selection,
            principal,
            response,
            started_at=started_at,
        )

    async def fail(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        assembler: StreamAssembler,
        started_at: float,
    ) -> None:
        """Settle the tokens already produced when a stream fails after output."""
        usage = assembler.partial_usage()
        cost = CostCalculator.compute(usage, selection.descriptor.price)
        await self._accounting.fail(
            claim,
            request,
            selection,
            principal,
            usage=usage,
            cost=cost,
            finish_reason="error",
            started_at=started_at,
        )
