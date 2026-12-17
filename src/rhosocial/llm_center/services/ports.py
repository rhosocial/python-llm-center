# src/rhosocial/llm_center/services/ports.py

"""Accounting ports the chat services depend on, and their no-op defaults.

The ports are async-only because the storage seam is async-only. Services stay
provider- and database-neutral: a port implementation decides where a usage
row or an idempotency claim goes, and the no-op implementations keep the
no-database deployment (and the lightweight CLI) exactly as before.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    Cost,
    ModelSelection,
    Usage,
)
from ..contracts.principal import PrincipalKey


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
    ) -> int: ...


@runtime_checkable
class AsyncIdempotencyPort(Protocol):
    """Claim, complete or abandon one idempotency key for a principal."""

    async def claim(self, principal: PrincipalKey, key: str, fingerprint: str) -> int: ...

    async def complete(self, claim_id: int, request_id: int) -> None: ...

    async def abandon(self, claim_id: int) -> None: ...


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
    ) -> int:
        return 0


class AsyncNullIdempotency:
    """The no-database idempotency guard: every key is accepted once."""

    async def claim(self, principal: PrincipalKey, key: str, fingerprint: str) -> int:
        return 0

    async def complete(self, claim_id: int, request_id: int) -> None:
        return None

    async def abandon(self, claim_id: int) -> None:
        return None
