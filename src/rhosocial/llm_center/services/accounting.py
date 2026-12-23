# src/rhosocial/llm_center/services/accounting.py

"""Request accounting: claim idempotency, reserve quota, record usage, retain.

This is the only place protocols share accounting. A caller without an
authenticated principal (the lightweight CLI, direct service tests) gets a
no-op claim, so the service code has no branches for "accounting is absent".
"""

from __future__ import annotations

import hashlib
import logging
import time

from pydantic import BaseModel, ConfigDict
from rhosocial.agentplane.errors import StateConflict

from ..contracts.attempts import RequestAttempt
from ..contracts.cost import CostCalculator
from ..contracts.errors import LlmCenterError
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    Cost,
    EmbeddingsRequest,
    EmbeddingsResponse,
    ModelSelection,
    Usage,
)
from ..contracts.principal import PrincipalKey
from ..contracts.quota import QuotaPolicy, QuotaReservation
from ..contracts.tokens import TokenEstimator
from ..contracts.tracing import RequestProvenance
from .ports import (
    AsyncContentPort,
    AsyncEmbeddingsUsagePort,
    AsyncIdempotencyPort,
    AsyncNullEmbeddingsUsage,
    AsyncNullIdempotency,
    AsyncNullQuota,
    AsyncQuotaPolicyPort,
    AsyncQuotaPort,
    AsyncUsagePort,
    StaticQuotaPolicyResolver,
)

logger = logging.getLogger(__name__)


class RequestAccountingBase:
    """Track-neutral helpers shared by the chat and embeddings accounting paths.

    It performs no I/O and owns no ports, so neither track depends on the
    other: a sync or async implementation inherits these helpers and keeps
    its own port types and methods.
    """

    @staticmethod
    def fingerprint(request: BaseModel) -> str:
        """A stable hash of the request, excluding the idempotency key itself."""
        payload = request.model_dump_json(exclude={"idempotency_key"})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def latency_ms(started_at: float) -> int:
        return max(0, int((time.monotonic() - started_at) * 1000))


class RequestClaim(BaseModel):
    """What one in-flight request holds: claim, reservation and maybe a replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: int | None = None
    key: str | None = None
    reservation: QuotaReservation = QuotaReservation()
    replay: ChatResponse | None = None

    @property
    def active(self) -> bool:
        return self.claim_id is not None

    @property
    def replayed(self) -> bool:
        return self.replay is not None


class AsyncRequestAccounting(RequestAccountingBase):
    """Claim, reserve, record and settle one request through the ports."""

    def __init__(
        self,
        usage: AsyncUsagePort,
        idempotency: AsyncIdempotencyPort,
        quota: AsyncQuotaPort | None = None,
        policy: QuotaPolicy | None = None,
        content: AsyncContentPort | None = None,
        policy_resolver: AsyncQuotaPolicyPort | None = None,
    ) -> None:
        self._usage = usage
        self._idempotency = idempotency
        self._quota = quota or AsyncNullQuota()
        self._policy = policy or QuotaPolicy()
        self._content = content
        self._policy_resolver = policy_resolver or StaticQuotaPolicyResolver(self._policy)

    @property
    def policy(self) -> QuotaPolicy:
        """The configured default; a resolver may answer more specifically."""
        return self._policy

    @property
    def policy_resolver(self) -> AsyncQuotaPolicyPort:
        return self._policy_resolver

    async def begin(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
    ) -> RequestClaim:
        """Claim the key, replay when possible, then reserve the token budget."""
        if principal is None:
            return RequestClaim()
        claim_id: int | None = None
        if request.idempotency_key is not None:
            found = await self._idempotency.claim(
                principal,
                request.idempotency_key,
                self.fingerprint(request),
            )
            claim_id = found.claim_id
            if found.completed:
                replay = await self.replay(found.request_id, principal)
                if replay is not None:
                    return RequestClaim(
                        claim_id=claim_id,
                        key=request.idempotency_key,
                        replay=replay,
                    )
                raise StateConflict(
                    "idempotency key is already completed",
                    details={
                        "idempotency_key": request.idempotency_key,
                        "request_id": found.request_id,
                    },
                )
            if found.in_progress:
                raise StateConflict(
                    "idempotency key is in progress",
                    details={"idempotency_key": request.idempotency_key},
                )
        tokens = TokenEstimator.estimate_input(request) + request.max_output_tokens
        try:
            # The resolver decides which policy applies to this principal; it
            # is the documented precedence over stored scopes, then the
            # configured default.
            policy = await self._policy_resolver.resolve(principal)
            if not policy.enabled:
                return RequestClaim(claim_id=claim_id, key=request.idempotency_key)
            reservation = await self._quota.reserve(
                principal,
                tokens,
                selection.binding.price_version,
                policy,
            )
        except BaseException:
            await self.abandon(claim_id)
            raise
        return RequestClaim(
            claim_id=claim_id,
            key=request.idempotency_key,
            reservation=reservation,
        )

    async def replay(
        self,
        request_id: int | None,
        principal: PrincipalKey,
    ) -> ChatResponse | None:
        """The stored response for a completed key, when retention allows it."""
        if self._content is None or request_id is None:
            return None
        return await self._content.load_response(request_id, principal)

    async def settle(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        response: ChatResponse,
        *,
        started_at: float,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
    ) -> int | None:
        """Settle usage, retain content, then complete the claim.

        A storage failure here is not swallowed: the request is accounted or
        the caller sees ``service_unavailable`` (fail-closed). Content retention
        is auxiliary and is the one exception -- its failure is logged so a
        served response is not lost, and the key simply stays non-replayable.
        The attempt facts are written in the same transaction as the request row.
        """
        if claim.reservation.active:
            await self._quota.settle(claim.reservation, response.usage, response.cost)
        request_id: int | None = None
        if principal is not None:
            request_id = await self._usage.record_request(
                request,
                selection,
                principal,
                response,
                status="succeeded",
                finish_reason=response.finish_reason,
                usage=response.usage,
                cost=response.cost,
                latency_ms=self.latency_ms(started_at),
                trace_id=response.trace_id,
                attempts=attempts,
                provenance=provenance,
            )
            await self.retain(request_id, request, principal, response=response)
        if claim.claim_id is not None:
            await self._idempotency.complete(claim.claim_id, request_id or 0)
        return request_id

    async def retain(
        self,
        request_id: int | None,
        request: ChatRequest,
        principal: PrincipalKey,
        *,
        response: ChatResponse | None = None,
    ) -> None:
        """Store kept content; failure is logged, never raised."""
        if self._content is None or request_id is None:
            return
        try:
            await self._content.store(
                request_id,
                principal,
                request=request,
                response=response,
                trace_id=response.trace_id if response is not None else "",
                client_id=principal.client_id,
            )
        except Exception:  # noqa: BLE001 - retention is auxiliary
            logger.warning("failed to retain content for request %s", request_id, exc_info=True)

    async def release(self, claim: RequestClaim) -> None:
        """Give back an unfinished request: best effort, never masking its error.

        A failed release leaves the reservation to its window and the claim to
        its TTL; that is logged, not turned into a second exception.
        """
        if claim.reservation.active:
            try:
                await self._quota.release(claim.reservation)
            except Exception:  # noqa: BLE001 - the original error is the answer
                logger.warning("failed to release a quota reservation", exc_info=True)
        await self.abandon(claim.claim_id)

    async def abandon(self, claim_id: int | None) -> None:
        if claim_id is None:
            return
        try:
            await self._idempotency.abandon(claim_id)
        except Exception:  # noqa: BLE001 - the claim expires with its TTL
            logger.warning("failed to abandon an idempotency claim", exc_info=True)

    async def fail(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        *,
        usage: Usage,
        cost: Cost,
        finish_reason: str,
        started_at: float,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
    ) -> None:
        """Settle a partial stream after output began; best effort by design.

        The original stream error is the caller's answer, so an accounting
        failure here is logged rather than replacing it. The attempt facts are
        written with the request row.
        """
        try:
            if claim.reservation.active:
                await self._quota.settle(claim.reservation, usage, cost)
            if principal is not None:
                request_id = await self._usage.record_request(
                    request,
                    selection,
                    principal,
                    None,
                    status="failed",
                    finish_reason=finish_reason,
                    usage=usage,
                    cost=cost,
                    latency_ms=self.latency_ms(started_at),
                    attempts=attempts,
                    provenance=provenance,
                )
                await self.retain(request_id, request, principal)
            await self.abandon(claim.claim_id)
        except Exception:  # noqa: BLE001 - never mask the stream error
            logger.warning(
                "failed to settle a partial stream for principal %s",
                principal.subject if principal is not None else "anonymous",
                exc_info=True,
            )

    async def fail_before_output(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        *,
        error: LlmCenterError,
        started_at: float,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
    ) -> None:
        """Persist a terminal pre-output failure as a failed request row.

        Nothing reached the caller, so the usage is the honest zero with
        ``source="estimated"`` (no provider count exists) and the cost is zero
        against the price version captured at selection. The row exists so the
        failure rate and provider health have a denominator; the attempt facts
        are written with it. The quota reservation is then released (nothing
        measurable was consumed) and the idempotency claim abandoned so the
        caller may retry the key. Best effort by design: the provider error is
        the caller's answer, and a storage failure is logged instead of
        replacing it.
        """
        usage = Usage(input_tokens=0, output_tokens=0, source="estimated")
        cost = CostCalculator.compute(usage, selection.descriptor.price)
        try:
            if principal is not None:
                request_id = await self._usage.record_request(
                    request,
                    selection,
                    principal,
                    None,
                    status="failed",
                    finish_reason=error.code,
                    usage=usage,
                    cost=cost,
                    latency_ms=self.latency_ms(started_at),
                    attempts=attempts,
                    provenance=provenance,
                )
                await self.retain(request_id, request, principal)
        except Exception:  # noqa: BLE001 - never mask the provider error
            logger.warning(
                "failed to record a pre-output failure for principal %s",
                principal.subject if principal is not None else "anonymous",
                exc_info=True,
            )
        finally:
            await self.release(claim)


class EmbeddingsClaim(BaseModel):
    """What one in-flight embeddings request holds: claim and reservation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: int | None = None
    key: str | None = None
    reservation: QuotaReservation = QuotaReservation()

    @property
    def active(self) -> bool:
        return self.claim_id is not None


class AsyncEmbeddingsAccounting(RequestAccountingBase):
    """Claim, reserve, record and settle one embeddings request.

    Embeddings have no output side and nothing to replay: a completed
    idempotency key is a conflict (the response is not stored), and the quota
    reservation covers the estimated input tokens only.
    """

    def __init__(
        self,
        usage: AsyncEmbeddingsUsagePort,
        idempotency: AsyncIdempotencyPort,
        quota: AsyncQuotaPort | None = None,
        policy: QuotaPolicy | None = None,
    ) -> None:
        self._usage = usage
        self._idempotency = idempotency
        self._quota = quota or AsyncNullQuota()
        self._policy = policy or QuotaPolicy()

    @classmethod
    def null(cls) -> AsyncEmbeddingsAccounting:
        """The no-database accounting used when none is injected."""
        return cls(AsyncNullEmbeddingsUsage(), AsyncNullIdempotency())

    @property
    def policy(self) -> QuotaPolicy:
        return self._policy

    async def begin(
        self,
        request: EmbeddingsRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
    ) -> EmbeddingsClaim:
        """Claim the key, then reserve the estimated input token budget."""
        if principal is None:
            return EmbeddingsClaim()
        claim_id: int | None = None
        if request.idempotency_key is not None:
            found = await self._idempotency.claim(
                principal,
                request.idempotency_key,
                self.fingerprint(request),
            )
            claim_id = found.claim_id
            if found.completed:
                raise StateConflict(
                    "idempotency key is already completed",
                    details={
                        "idempotency_key": request.idempotency_key,
                        "request_id": found.request_id,
                    },
                )
            if found.in_progress:
                raise StateConflict(
                    "idempotency key is in progress",
                    details={"idempotency_key": request.idempotency_key},
                )
        if not self._policy.enabled:
            return EmbeddingsClaim(claim_id=claim_id, key=request.idempotency_key)
        tokens = TokenEstimator.estimate_embedding_input(request)
        try:
            reservation = await self._quota.reserve(
                principal,
                tokens,
                selection.binding.price_version,
                self._policy,
            )
        except BaseException:
            await self.abandon(claim_id)
            raise
        return EmbeddingsClaim(
            claim_id=claim_id,
            key=request.idempotency_key,
            reservation=reservation,
        )

    async def settle(
        self,
        claim: EmbeddingsClaim,
        request: EmbeddingsRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        response: EmbeddingsResponse,
        *,
        started_at: float,
    ) -> int | None:
        """Settle quota, record the request and its ledger entry, complete the claim."""
        if claim.reservation.active:
            await self._quota.settle(claim.reservation, response.usage, response.cost)
        request_id: int | None = None
        if principal is not None:
            request_id = await self._usage.record_embeddings_request(
                request,
                selection,
                principal,
                response,
                status="succeeded",
                usage=response.usage,
                cost=response.cost,
                latency_ms=self.latency_ms(started_at),
                trace_id=response.trace_id,
            )
        if claim.claim_id is not None:
            await self._idempotency.complete(claim.claim_id, request_id or 0)
        return request_id

    async def release(self, claim: EmbeddingsClaim) -> None:
        """Give back an unfinished request: best effort, never masking its error."""
        if claim.reservation.active:
            try:
                await self._quota.release(claim.reservation)
            except Exception:  # noqa: BLE001 - the original error is the answer
                logger.warning("failed to release a quota reservation", exc_info=True)
        await self.abandon(claim.claim_id)

    async def abandon(self, claim_id: int | None) -> None:
        if claim_id is None:
            return
        try:
            await self._idempotency.abandon(claim_id)
        except Exception:  # noqa: BLE001 - the claim expires with its TTL
            logger.warning("failed to abandon an idempotency claim", exc_info=True)
