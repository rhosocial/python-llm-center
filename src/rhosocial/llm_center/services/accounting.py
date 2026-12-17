# src/rhosocial/llm_center/services/accounting.py

"""Request accounting: claim idempotency, reserve quota, record usage.

This is the only place protocols share accounting. A caller without an
authenticated principal (the lightweight CLI, direct service tests) gets a
no-op claim, so the service code has no branches for "accounting is absent".
"""

from __future__ import annotations

import hashlib
import logging
import time

from pydantic import BaseModel, ConfigDict

from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    Cost,
    ModelSelection,
    Usage,
)
from ..contracts.principal import PrincipalKey
from ..contracts.quota import QuotaPolicy, QuotaReservation
from ..contracts.tokens import TokenEstimator
from .ports import (
    AsyncIdempotencyPort,
    AsyncNullQuota,
    AsyncQuotaPort,
    AsyncUsagePort,
)

logger = logging.getLogger(__name__)


class RequestClaim(BaseModel):
    """What one in-flight request holds: an idempotency claim and a reservation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: int | None = None
    key: str | None = None
    reservation: QuotaReservation = QuotaReservation()

    @property
    def active(self) -> bool:
        return self.claim_id is not None


class AsyncRequestAccounting:
    """Claim, reserve, record and settle one request through the ports."""

    def __init__(
        self,
        usage: AsyncUsagePort,
        idempotency: AsyncIdempotencyPort,
        quota: AsyncQuotaPort | None = None,
        policy: QuotaPolicy | None = None,
    ) -> None:
        self._usage = usage
        self._idempotency = idempotency
        self._quota = quota or AsyncNullQuota()
        self._policy = policy or QuotaPolicy()

    @property
    def policy(self) -> QuotaPolicy:
        return self._policy

    async def begin(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
    ) -> RequestClaim:
        """Claim the idempotency key, then reserve the worst-case token budget."""
        if principal is None:
            return RequestClaim()
        claim_id: int | None = None
        if request.idempotency_key is not None:
            claim_id = await self._idempotency.claim(
                principal,
                request.idempotency_key,
                self.fingerprint(request),
            )
        if not self._policy.enabled:
            return RequestClaim(claim_id=claim_id, key=request.idempotency_key)
        tokens = TokenEstimator.estimate_input(request) + request.max_output_tokens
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
        return RequestClaim(
            claim_id=claim_id,
            key=request.idempotency_key,
            reservation=reservation,
        )

    async def settle(
        self,
        claim: RequestClaim,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey | None,
        response: ChatResponse,
        *,
        started_at: float,
    ) -> int | None:
        """Settle real usage, record the request and complete the claim.

        A storage failure here is not swallowed: the request is accounted or
        the caller sees ``service_unavailable`` (fail-closed).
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
            )
        if claim.claim_id is not None:
            await self._idempotency.complete(claim.claim_id, request_id or 0)
        return request_id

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
    ) -> None:
        """Settle a partial stream after output began; best effort by design.

        The original stream error is the caller's answer, so an accounting
        failure here is logged rather than replacing it.
        """
        try:
            if claim.reservation.active:
                await self._quota.settle(claim.reservation, usage, cost)
            if principal is not None:
                await self._usage.record_request(
                    request,
                    selection,
                    principal,
                    None,
                    status="failed",
                    finish_reason=finish_reason,
                    usage=usage,
                    cost=cost,
                    latency_ms=self.latency_ms(started_at),
                )
            await self.abandon(claim.claim_id)
        except Exception:  # noqa: BLE001 - never mask the stream error
            logger.warning(
                "failed to settle a partial stream for principal %s",
                principal.subject if principal is not None else "anonymous",
                exc_info=True,
            )

    @staticmethod
    def fingerprint(request: ChatRequest) -> str:
        """A stable hash of the request, excluding the idempotency key itself."""
        payload = request.model_dump_json(exclude={"idempotency_key"})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def latency_ms(started_at: float) -> int:
        return max(0, int((time.monotonic() - started_at) * 1000))
