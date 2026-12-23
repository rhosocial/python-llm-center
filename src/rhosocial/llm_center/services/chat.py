# src/rhosocial/llm_center/services/chat.py

"""Synchronous chat service: selection, bounded fallback, metrics and assembly.

Before the first output event a failed attempt may fall back to the next
eligible catalog candidate under ``FallbackPolicy`` (at most two fallbacks).
Once any output was produced the terminal rule applies: one error event, never
a retry or a model switch.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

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
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    ChatProvider,
    ProviderCall,
    ProviderFinished,
    ProviderReply,
)
from .assembly import StreamAssembler
from .metrics import MetricsPort, RequestMetrics
from .routing import FallbackPolicy


class ChatService:
    """Sync provider-neutral chat service.

    ``complete()`` performs one routed call and computes usage/cost;
    ``stream()`` returns an iterator of normalized events. Both may try the
    next eligible catalog model only while no output exists; a
    ``content_filtered`` or post-output failure is never silently bypassed.

    The sync twin has no ``accounting`` / ``refresh_catalog`` / ``settle`` /
    ``fail`` because the storage seam is async-only: the lightweight CLI runs
    without a center database, auth, quota or audit path. The async service
    owns those seams; this class never imports it.
    """

    def __init__(
        self,
        catalog: CatalogPort,
        provider: ChatProvider,
        metrics: MetricsPort | None = None,
        *,
        protocol: str = "",
    ) -> None:
        self._catalog = catalog
        self._provider = provider
        self._metrics = RequestMetrics(metrics)
        self._protocol = protocol

    @property
    def catalog(self) -> CatalogPort:
        return self._catalog

    @property
    def provider(self) -> ChatProvider:
        return self._provider

    @property
    def metrics(self) -> RequestMetrics:
        return self._metrics

    def list_models(self) -> ModelCatalogResponse:
        return self._catalog.list_response()

    def complete(self, request: ChatRequest, *, trace_id: str = "") -> ChatResponse:
        if request.stream:
            raise InvalidRequest(
                "stream=true requires the streaming endpoint",
                details={"field": "stream"},
            )
        started_at = time.monotonic()
        self._metrics.request()
        try:
            response = self.routed_complete(request, trace_id, started_at)
        except LlmCenterError as exc:
            self._metrics.error(exc.code, started_at)
            raise
        self._metrics.ttft(started_at)
        self._metrics.success(started_at)
        return response

    def routed_complete(
        self, request: ChatRequest, trace_id: str, started_at: float
    ) -> ChatResponse:
        """Up to three attempts across the eligible catalog candidates."""
        candidates = self._catalog.candidates(request)
        deadline = Deadline.start(request.deadline_ms)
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
                reply = self._provider.complete(call)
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
                attempt = self.attempt_record(
                    descriptor,
                    len(attempts),
                    attempt_started,
                    outcome="failed",
                    error_code=error.code if error is not None else "",
                    produced_output=produced,
                    ttft_ms=self.elapsed_ms(attempt_started) if produced else None,
                )
                attempts.append(attempt)
                self._metrics.attempt(attempt)
                if error is None:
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
                    if error is exc:
                        raise
                    raise error from exc
                fallbacks.append(selection.binding)
                index = next_index
                continue
            attempt = self.attempt_record(
                descriptor,
                len(attempts),
                attempt_started,
                outcome="served",
                produced_output=True,
            )
            attempts.append(attempt)
            self._metrics.attempt(attempt)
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

    def stream(self, request: ChatRequest, *, trace_id: str = "") -> Iterator[StreamEvent]:
        """Validate eagerly, then return the event iterator."""
        if not request.stream:
            raise InvalidRequest(
                "stream=false cannot be used on the streaming endpoint",
                details={"field": "stream"},
            )
        candidates = self._catalog.candidates(request)
        deadline = Deadline.start(request.deadline_ms)
        return self.run_stream(request, candidates, deadline, trace_id)

    def run_stream(
        self,
        request: ChatRequest,
        candidates: tuple[ModelDescriptor, ...],
        deadline: Deadline,
        trace_id: str,
    ) -> Iterator[StreamEvent]:
        started_at = time.monotonic()
        ttft_ms: int | None = None
        self._metrics.request()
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
                for delta in self._provider.stream(call):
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
                for event in final_events:
                    if ttft_pending:
                        self._metrics.ttft(started_at)

                        ttft_ms = self.elapsed_ms(started_at)
                        attempt_ttft = self.elapsed_ms(attempt_started)
                        ttft_pending = False
                    yield event
                self._metrics.success(started_at)
                return
            except GeneratorExit:
                # The consumer stopped early; nothing is owed beyond the
                # already-recorded counters.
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
                self._metrics.error(error.code, started_at)
                if not assembler.has_started:
                    if error is exc:
                        raise
                    raise error from exc
                yield ErrorEvent(error=ErrorBody.from_error(error))
                return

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
