# src/rhosocial/llm_center/services/async_.py

"""Asynchronous chat service: selection, bounded fallback, metrics and assembly.

Accounting is optional and injected: the no-database deployment keeps the same
behavior as before, while a stored deployment records request metadata and the
usage ledger, and guards idempotency keys with one claim per request. The sync
twin (``services/chat.py``) has no accounting because the storage seam is
async-only and the lightweight CLI never touches the database.

Before the first output event a failed attempt may fall back to the next
eligible catalog candidate under ``FallbackPolicy`` (at most two fallbacks).
Once any output was produced the terminal rule applies: one error event, never
a retry or a model switch.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from ..contracts.attempts import AttemptOutcome, RequestAttempt
from ..contracts.catalog import CatalogPort
from ..contracts.cost import CostCalculator
from ..contracts.deadline import Deadline
from ..contracts.errors import (
    Cancelled,
    ContentFiltered,
    ErrorBody,
    InvalidRequest,
    LlmCenterError,
    UpstreamUnavailable,
)
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    ErrorEvent,
    ModelBinding,
    ModelCatalogResponse,
    ModelDescriptor,
    ModelSelection,
    StreamEvent,
)
from ..contracts.principal import PrincipalKey
from ..contracts.tokens import TokenEstimator
from ..contracts.tracing import RequestProvenance
from ..providers.base import (
    AsyncChatProvider,
    ProviderCall,
    ProviderFinished,
    ProviderReply,
)
from .accounting import AsyncRequestAccounting, RequestClaim
from .assembly import StreamAssembler
from .metrics import MetricsPort, RequestMetrics
from .ports import AsyncCatalogRefresher, AsyncNullIdempotency, AsyncNullUsage
from .routing import FallbackPolicy


class AsyncChatService:
    """Async provider-neutral chat service; never imports the sync service."""

    def __init__(
        self,
        catalog: CatalogPort,
        provider: AsyncChatProvider,
        accounting: AsyncRequestAccounting | None = None,
        metrics: MetricsPort | None = None,
        *,
        protocol: str = "",
        refresher: AsyncCatalogRefresher | None = None,
    ) -> None:
        self._catalog = catalog
        self._provider = provider
        self._accounting = accounting or AsyncRequestAccounting(
            AsyncNullUsage(),
            AsyncNullIdempotency(),
        )
        self._metrics = RequestMetrics(metrics)
        self._protocol = protocol
        self._refresher = refresher

    @property
    def catalog(self) -> CatalogPort:
        return self._catalog

    @property
    def provider(self) -> AsyncChatProvider:
        return self._provider

    @property
    def accounting(self) -> AsyncRequestAccounting:
        return self._accounting

    @property
    def metrics(self) -> RequestMetrics:
        return self._metrics

    async def refresh_catalog(self) -> None:
        """Let a storage-backed catalog catch up before selecting a model."""
        if self._refresher is not None:
            await self._refresher.refresh()

    def list_models(self) -> ModelCatalogResponse:
        return self._catalog.list_response()

    async def complete(
        self,
        request: ChatRequest,
        *,
        trace_id: str = "",
        principal: PrincipalKey | None = None,
        provenance: RequestProvenance | None = None,
    ) -> ChatResponse:
        if request.stream:
            raise InvalidRequest(
                "stream=true requires the streaming endpoint",
                details={"field": "stream"},
            )
        await self.refresh_catalog()
        started_at = time.monotonic()
        self._metrics.request()
        try:
            response = await self.routed_complete(
                request,
                trace_id,
                principal,
                started_at,
                provenance=provenance,
            )
        except asyncio.CancelledError:
            self._metrics.error("cancelled", started_at)
            raise
        except LlmCenterError as exc:
            self._metrics.error(exc.code, started_at)
            raise
        self._metrics.ttft(started_at)
        self._metrics.success(started_at)
        return response

    async def routed_complete(
        self,
        request: ChatRequest,
        trace_id: str,
        principal: PrincipalKey | None,
        started_at: float,
        provenance: RequestProvenance | None = None,
    ) -> ChatResponse:
        """One accounting claim, up to three attempts across eligible models."""
        candidates = self._catalog.candidates(request)
        initial = self._catalog.selection_for(candidates[0], request)
        deadline = Deadline.start(request.deadline_ms)
        claim = await self._accounting.begin(request, initial, principal)
        if claim.replay is not None:
            return claim.replay
        fallbacks: list[ModelBinding] = []
        attempts: list[RequestAttempt] = []
        tried = 0
        index = 0
        while index < len(candidates) and tried < FallbackPolicy.MAX_ATTEMPTS:
            descriptor = candidates[index]
            index += 1
            tried += 1
            selection = self._catalog.selection_for(descriptor, request)
            self._metrics.fallback(fallbacks, descriptor.id)
            attempt_started = time.monotonic()
            produced = False
            try:
                call = ProviderCall(
                    request=request,
                    model=descriptor,
                    timeout_seconds=deadline.remaining_for_provider(),
                )
                reply = await self._provider.complete(call)
                produced = True
                deadline.check()
                response = self.build_response(
                    request,
                    selection,
                    reply,
                    trace_id,
                    fallback=tuple(fallbacks),
                    latency_ms=self.elapsed_ms(started_at),
                    ttft_ms=self.elapsed_ms(started_at),
                )
            except BaseException as exc:
                error = FallbackPolicy.normalized(exc, deadline, request)
                self.record_attempt(
                    attempts,
                    descriptor,
                    attempt_started,
                    outcome="failed",
                    error_code=error.code if error is not None else "",
                    produced_output=produced,
                    ttft_ms=self.elapsed_ms(attempt_started) if produced else None,
                )
                if error is None:
                    await self._accounting.release(claim)
                    raise
                next_index: int | None = None
                if tried < FallbackPolicy.MAX_ATTEMPTS:
                    next_index = FallbackPolicy.next_candidate(
                        error,
                        request,
                        candidates,
                        index - 1,
                        deadline,
                    )
                if next_index is None:
                    await self._accounting.fail_before_output(
                        claim,
                        request,
                        selection,
                        principal,
                        error=error,
                        started_at=started_at,
                        attempts=tuple(attempts),
                        provenance=provenance,
                    )
                    if error is exc:
                        raise
                    raise error from exc
                fallbacks.append(selection.binding)
                index = next_index
                continue
            self.record_attempt(
                attempts,
                descriptor,
                attempt_started,
                outcome="served",
                produced_output=True,
            )
            await self._accounting.settle(
                claim,
                request,
                selection,
                principal,
                response,
                started_at=started_at,
                attempts=tuple(attempts),
                provenance=provenance,
            )
            return response
        raise UpstreamUnavailable("no eligible model remained for the request")

    def attempt_record(
        self,
        descriptor: ModelDescriptor,
        attempt_index: int,
        started_at: float,
        *,
        outcome: AttemptOutcome,
        error_code: str = "",
        produced_output: bool = False,
        ttft_ms: int | None = None,
    ) -> RequestAttempt:
        """One attempt fact: measured latency, normalized code, retryable flag.

        ``ttft_ms`` falls back to the measured latency when the attempt
        produced output but no earlier first-output moment was captured (a
        non-streaming attempt emits everything at once).
        """
        latency = self.elapsed_ms(started_at)
        return RequestAttempt(
            attempt_index=attempt_index,
            provider=descriptor.provider,
            protocol=self._protocol,
            upstream_model=descriptor.upstream_model,
            revision=descriptor.revision,
            latency_ms=latency,
            ttft_ms=latency if produced_output and ttft_ms is None else ttft_ms,
            outcome=outcome,
            error_code=error_code,
            retryable=FallbackPolicy.retryable(error_code),
            produced_output=produced_output,
        )

    def record_attempt(
        self,
        attempts: list[RequestAttempt],
        descriptor: ModelDescriptor,
        started_at: float,
        *,
        outcome: AttemptOutcome,
        error_code: str = "",
        produced_output: bool = False,
        ttft_ms: int | None = None,
    ) -> RequestAttempt:
        """Append one attempt fact and record its metric series."""
        attempt = self.attempt_record(
            descriptor,
            len(attempts),
            started_at,
            outcome=outcome,
            error_code=error_code,
            produced_output=produced_output,
            ttft_ms=ttft_ms if produced_output else None,
        )
        attempts.append(attempt)
        self._metrics.attempt(attempt)
        return attempt

    @staticmethod
    def elapsed_ms(started_at: float) -> int:
        """Whole milliseconds since a monotonic start, never negative."""
        return max(0, int((time.monotonic() - started_at) * 1000))

    def build_response(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        reply: ProviderReply,
        trace_id: str,
        fallback: tuple[ModelBinding, ...] = (),
        latency_ms: int = 0,
        ttft_ms: int | None = None,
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
            fallback=fallback,
            trace_id=trace_id,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
        )

    async def stream(
        self,
        request: ChatRequest,
        *,
        trace_id: str = "",
        principal: PrincipalKey | None = None,
        provenance: RequestProvenance | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Validate eagerly, then return the async event iterator."""
        if not request.stream:
            raise InvalidRequest(
                "stream=false cannot be used on the streaming endpoint",
                details={"field": "stream"},
            )
        await self.refresh_catalog()
        candidates = self._catalog.candidates(request)
        deadline = Deadline.start(request.deadline_ms)
        return self.run_stream(
            request,
            candidates,
            deadline,
            trace_id,
            principal,
            provenance=provenance,
        )

    async def run_stream(
        self,
        request: ChatRequest,
        candidates: tuple[ModelDescriptor, ...],
        deadline: Deadline,
        trace_id: str,
        principal: PrincipalKey | None = None,
        provenance: RequestProvenance | None = None,
    ) -> AsyncIterator[StreamEvent]:
        started_at = time.monotonic()
        ttft_ms: int | None = None
        self._metrics.request()
        initial = self._catalog.selection_for(candidates[0], request)
        claim = await self._accounting.begin(request, initial, principal)
        if claim.replay is not None:
            for event in StreamAssembler.replay_events(claim.replay):
                yield event
            self._metrics.success(started_at)
            return
        fallbacks: list[ModelBinding] = []
        attempts: list[RequestAttempt] = []
        tried = 0
        index = 0
        while index < len(candidates) and tried < FallbackPolicy.MAX_ATTEMPTS:
            descriptor = candidates[index]
            index += 1
            tried += 1
            selection = self._catalog.selection_for(descriptor, request)
            self._metrics.fallback(fallbacks, descriptor.id)
            assembler = StreamAssembler(
                request,
                selection,
                trace_id,
                fallback=tuple(fallbacks),
            )
            ttft_pending = True
            attempt_started = time.monotonic()
            attempt_ttft: int | None = None
            try:
                call = ProviderCall(
                    request=request,
                    model=descriptor,
                    timeout_seconds=deadline.remaining_for_provider(),
                )
                async for delta in self._provider.stream(call):
                    deadline.check()
                    for event in assembler.consume(delta):
                        if ttft_pending:
                            self._metrics.ttft(started_at)

                            ttft_ms = self.elapsed_ms(started_at)
                            attempt_ttft = self.elapsed_ms(attempt_started)
                            ttft_pending = False
                        yield event
                    if isinstance(delta, ProviderFinished):
                        final_events = assembler.finish(
                            latency_ms=self.elapsed_ms(started_at),
                            ttft_ms=(
                                ttft_ms if ttft_ms is not None else self.elapsed_ms(started_at)
                            ),
                        )
                        self.record_attempt(
                            attempts,
                            descriptor,
                            attempt_started,
                            outcome="served",
                            produced_output=True,
                            ttft_ms=attempt_ttft,
                        )
                        await self.settle(
                            claim,
                            request,
                            selection,
                            principal,
                            assembler,
                            started_at,
                            attempts=tuple(attempts),
                            provenance=provenance,
                        )
                        for event in final_events:
                            if ttft_pending:
                                self._metrics.ttft(started_at)

                                ttft_ms = self.elapsed_ms(started_at)
                                attempt_ttft = self.elapsed_ms(attempt_started)
                                ttft_pending = False
                            yield event
                        self._metrics.success(started_at)
                        return
                final_events = assembler.finish(
                    latency_ms=self.elapsed_ms(started_at),
                    ttft_ms=(ttft_ms if ttft_ms is not None else self.elapsed_ms(started_at)),
                )
                self.record_attempt(
                    attempts,
                    descriptor,
                    attempt_started,
                    outcome="served",
                    produced_output=True,
                    ttft_ms=attempt_ttft,
                )
                await self.settle(
                    claim,
                    request,
                    selection,
                    principal,
                    assembler,
                    started_at,
                    attempts=tuple(attempts),
                    provenance=provenance,
                )
                for event in final_events:
                    if ttft_pending:
                        self._metrics.ttft(started_at)

                        ttft_ms = self.elapsed_ms(started_at)
                        attempt_ttft = self.elapsed_ms(attempt_started)
                        ttft_pending = False
                    yield event
                self._metrics.success(started_at)
                return
            except asyncio.CancelledError:
                self.record_attempt(
                    attempts,
                    descriptor,
                    attempt_started,
                    outcome="failed",
                    error_code="cancelled",
                    produced_output=assembler.has_started,
                    ttft_ms=attempt_ttft,
                )
                self._metrics.error("cancelled", started_at)
                # The caller went away: settle what was already produced. The
                # settlement is shielded because this task is being cancelled.
                try:
                    await asyncio.shield(
                        self.fail(
                            claim,
                            request,
                            selection,
                            principal,
                            assembler,
                            started_at,
                            attempts=tuple(attempts),
                            provenance=provenance,
                        )
                    )
                except asyncio.CancelledError:
                    pass
                raise
            except GeneratorExit:
                # No await is allowed while an async generator is being closed;
                # the reservation expires with its window and the claim with its TTL.
                raise
            except BaseException as exc:
                error = FallbackPolicy.normalized(exc, deadline, request)
                self.record_attempt(
                    attempts,
                    descriptor,
                    attempt_started,
                    outcome="failed",
                    error_code=error.code if error is not None else "",
                    produced_output=assembler.has_started,
                    ttft_ms=attempt_ttft,
                )
                if error is None:
                    await self._accounting.release(claim)
                    raise
                next_index: int | None = None
                if not assembler.has_started and tried < FallbackPolicy.MAX_ATTEMPTS:
                    next_index = FallbackPolicy.next_candidate(
                        error,
                        request,
                        candidates,
                        index - 1,
                        deadline,
                    )
                if next_index is not None:
                    fallbacks.append(selection.binding)
                    index = next_index
                    continue
                if not assembler.has_started:
                    await self._accounting.fail_before_output(
                        claim,
                        request,
                        selection,
                        principal,
                        error=error,
                        started_at=started_at,
                        attempts=tuple(attempts),
                        provenance=provenance,
                    )
                    self._metrics.error(error.code, started_at)
                    if error is exc:
                        raise
                    raise error from exc
                await self.fail(
                    claim,
                    request,
                    selection,
                    principal,
                    assembler,
                    started_at,
                    attempts=tuple(attempts),
                    provenance=provenance,
                )
                self._metrics.error(error.code, started_at)
                yield ErrorEvent(error=ErrorBody.from_error(error))
                return

    async def settle(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        assembler: StreamAssembler,
        started_at: float,
        *,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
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
            attempts=attempts,
            provenance=provenance,
        )

    async def fail(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        assembler: StreamAssembler,
        started_at: float,
        *,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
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
            attempts=attempts,
            provenance=provenance,
        )
