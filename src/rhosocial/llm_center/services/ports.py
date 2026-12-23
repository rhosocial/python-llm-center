# src/rhosocial/llm_center/services/ports.py

"""Accounting ports the chat services depend on, and their no-op defaults.

The ports are async-only because the storage seam is async-only. Services stay
provider- and database-neutral: a port implementation decides where a usage
row, an idempotency claim or a quota reservation goes, and the no-op
implementations keep the no-database deployment (and the lightweight CLI)
exactly as before.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts.attempts import RequestAttempt
from ..contracts.idempotency import IdempotencyClaim
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    Cost,
    EmbeddingsRequest,
    EmbeddingsResponse,
    InputUsage,
    ModelSelection,
    Usage,
)
from ..contracts.principal import PrincipalKey
from ..contracts.quota import QuotaPolicy, QuotaReservation
from ..contracts.tracing import RequestProvenance


@runtime_checkable
class AsyncCatalogRefresher(Protocol):
    """Refresh the runtime catalog before a service call.

    A deployment that resolves its catalog from storage implements this; the
    no-database deployment passes nothing and every service keeps its fixed
    in-memory catalog. The return value is deliberately opaque: services only
    care that the refresh happened, not what was resolved.
    """

    async def refresh(self) -> object: ...


@runtime_checkable
class AsyncQuotaPort(Protocol):
    """Reserve before a provider call, then settle or release it."""

    async def reserve(
        self,
        principal: PrincipalKey,
        tokens: int,
        price_version: str,
        policy: QuotaPolicy,
    ) -> QuotaReservation: ...

    async def settle(
        self,
        reservation: QuotaReservation,
        usage: Usage | InputUsage,
        cost: Cost,
    ) -> None: ...

    async def release(self, reservation: QuotaReservation) -> None: ...


@runtime_checkable
class AsyncQuotaPolicyPort(Protocol):
    """Decide the effective quota policy of one principal."""

    async def resolve(self, principal: PrincipalKey) -> QuotaPolicy: ...


class StaticQuotaPolicyResolver:
    """One configured policy for every principal (no-database deployment).

    This is the default resolver: without storage there is nothing more
    specific to consult, and the configured policy is exactly what the
    documented "global default" level means.
    """

    def __init__(self, policy: QuotaPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> QuotaPolicy:
        return self._policy

    async def resolve(self, principal: PrincipalKey) -> QuotaPolicy:
        return self._policy


@runtime_checkable
class AsyncUsagePort(Protocol):
    """Persist one request's metadata and accounting outcome (never content)."""

    async def record_request(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey,
        response: ChatResponse | None,
        *,
        status: str,
        finish_reason: str,
        usage: Usage,
        cost: Cost,
        latency_ms: int,
        trace_id: str = "",
        ttft_ms: int | None = None,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
    ) -> int: ...


@runtime_checkable
class AsyncEmbeddingsUsagePort(Protocol):
    """Persist one embeddings request's metadata and accounting outcome."""

    async def record_embeddings_request(
        self,
        request: EmbeddingsRequest,
        selection: ModelSelection,
        principal: PrincipalKey,
        response: EmbeddingsResponse,
        *,
        status: str,
        usage: InputUsage,
        cost: Cost,
        latency_ms: int,
        trace_id: str = "",
    ) -> int: ...


@runtime_checkable
class AsyncIdempotencyPort(Protocol):
    """Claim, complete or abandon one idempotency key for a principal."""

    async def claim(
        self, principal: PrincipalKey, key: str, fingerprint: str
    ) -> IdempotencyClaim: ...

    async def complete(self, claim_id: int, request_id: int) -> None: ...

    async def abandon(self, claim_id: int) -> None: ...


@runtime_checkable
class AsyncContentPort(Protocol):
    """Optional governed retention: store kept payloads, read a response back."""

    async def store(
        self,
        request_id: int,
        principal: PrincipalKey,
        *,
        request: ChatRequest | None = None,
        response: ChatResponse | None = None,
        trace_id: str = "",
        client_id: str = "",
    ) -> tuple[str, ...]: ...

    async def load_response(
        self, request_id: int, principal: PrincipalKey
    ) -> ChatResponse | None: ...


class AsyncNullQuota:
    """The no-database quota: every reservation is a no-op."""

    async def reserve(
        self,
        principal: PrincipalKey,
        tokens: int,
        price_version: str,
        policy: QuotaPolicy,
    ) -> QuotaReservation:
        return QuotaReservation(principal=principal, tokens=tokens, price_version=price_version)

    async def settle(
        self,
        reservation: QuotaReservation,
        usage: Usage | InputUsage,
        cost: Cost,
    ) -> None:
        return None

    async def release(self, reservation: QuotaReservation) -> None:
        return None


class AsyncNullUsage:
    """The no-database usage sink: nothing is persisted."""

    async def record_request(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey,
        response: ChatResponse | None,
        *,
        status: str,
        finish_reason: str,
        usage: Usage,
        cost: Cost,
        latency_ms: int,
        trace_id: str = "",
        ttft_ms: int | None = None,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
    ) -> int:
        return 0


class AsyncNullEmbeddingsUsage:
    """The no-database embeddings usage sink: nothing is persisted."""

    async def record_embeddings_request(
        self,
        request: EmbeddingsRequest,
        selection: ModelSelection,
        principal: PrincipalKey,
        response: EmbeddingsResponse,
        *,
        status: str,
        usage: InputUsage,
        cost: Cost,
        latency_ms: int,
        trace_id: str = "",
    ) -> int:
        return 0


class AsyncNullIdempotency:
    """The no-database idempotency guard: every key is accepted once."""

    async def claim(self, principal: PrincipalKey, key: str, fingerprint: str) -> IdempotencyClaim:
        return IdempotencyClaim()

    async def complete(self, claim_id: int, request_id: int) -> None:
        return None

    async def abandon(self, claim_id: int) -> None:
        return None


class AsyncNullContent:
    """The no-database content sink: nothing is stored or replayed."""

    async def store(
        self,
        request_id: int,
        principal: PrincipalKey,
        *,
        request: ChatRequest | None = None,
        response: ChatResponse | None = None,
        trace_id: str = "",
        client_id: str = "",
    ) -> tuple[str, ...]:
        return ()

    async def load_response(self, request_id: int, principal: PrincipalKey) -> ChatResponse | None:
        return None
