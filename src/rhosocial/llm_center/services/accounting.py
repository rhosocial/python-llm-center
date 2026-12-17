# src/rhosocial/llm_center/services/accounting.py

"""Request accounting: claim idempotency, record usage, settle or abandon.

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
from .ports import AsyncIdempotencyPort, AsyncUsagePort

logger = logging.getLogger(__name__)


class RequestClaim(BaseModel):
    """The idempotency claim held for one in-flight request, if any."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: int | None = None
    key: str | None = None

    @property
    def active(self) -> bool:
        return self.claim_id is not None


class AsyncRequestAccounting:
    """Claim, record and settle one request through the accounting ports."""

    def __init__(
        self,
        usage: AsyncUsagePort,
        idempotency: AsyncIdempotencyPort,
    ) -> None:
        self._usage = usage
        self._idempotency = idempotency

    async def begin(
        self,
        request: ChatRequest,
        principal: PrincipalKey | None,
    ) -> RequestClaim:
        """Claim the request's idempotency key before calling the provider."""
        if principal is None or request.idempotency_key is None:
            return RequestClaim()
        fingerprint = self.fingerprint(request)
        claim_id = await self._idempotency.claim(
            principal,
            request.idempotency_key,
            fingerprint,
        )
        return RequestClaim(claim_id=claim_id, key=request.idempotency_key)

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
        """Record the request and complete its claim; failures stay visible."""
        latency_ms = self.latency_ms(started_at)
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
                latency_ms=latency_ms,
                trace_id=response.trace_id,
            )
        if claim.active and claim.claim_id is not None:
            await self._idempotency.complete(claim.claim_id, request_id or 0)
        return request_id

    async def release(self, claim: RequestClaim) -> None:
        """Drop an unfinished claim so the caller may retry the same key."""
        if claim.active and claim.claim_id is not None:
            await self._idempotency.abandon(claim.claim_id)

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
        """Record a partial stream after output began; best effort by design.

        The original stream error is the caller's answer, so an accounting
        failure here is logged rather than replacing it.
        """
        try:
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
            await self.release(claim)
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
