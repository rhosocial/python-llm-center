# src/rhosocial/llm_center/services/embeddings_async.py

"""Asynchronous embeddings service: selection, deadline, usage/cost and accounting.

Accounting is optional and injected exactly like chat: the no-database
deployment keeps a null accounting, while a stored deployment claims the
idempotency key, reserves quota and records the request and its ledger entry.
The sync twin (``services/embeddings.py``) has no accounting because the
storage seam is async-only.
"""

from __future__ import annotations

import time

from ..contracts.catalog import CatalogPort
from ..contracts.cost import CostCalculator
from ..contracts.deadline import Deadline
from ..contracts.errors import DeadlineExceeded, UpstreamTimeout, UpstreamUnavailable
from ..contracts.models import (
    EmbeddingsRequest,
    EmbeddingsResponse,
    ModelSelection,
)
from ..contracts.principal import PrincipalKey
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    AsyncEmbeddingsProvider,
    EmbeddingsProviderCall,
    EmbeddingsProviderReply,
)
from .accounting import AsyncEmbeddingsAccounting
from .ports import AsyncCatalogRefresher


class AsyncEmbeddingsService:
    """Async provider-neutral embeddings service; never imports the sync one."""

    def __init__(
        self,
        catalog: CatalogPort,
        provider: AsyncEmbeddingsProvider,
        accounting: AsyncEmbeddingsAccounting | None = None,
        *,
        refresher: AsyncCatalogRefresher | None = None,
    ) -> None:
        self._catalog = catalog
        self._provider = provider
        self._accounting = accounting or AsyncEmbeddingsAccounting.null()
        self._refresher = refresher

    @property
    def catalog(self) -> CatalogPort:
        return self._catalog

    @property
    def provider(self) -> AsyncEmbeddingsProvider:
        return self._provider

    @property
    def accounting(self) -> AsyncEmbeddingsAccounting:
        return self._accounting

    async def refresh_catalog(self) -> None:
        """Let a storage-backed catalog catch up before selecting a model."""
        if self._refresher is not None:
            await self._refresher.refresh()

    async def embed(
        self,
        request: EmbeddingsRequest,
        *,
        trace_id: str = "",
        principal: PrincipalKey | None = None,
    ) -> EmbeddingsResponse:
        await self.refresh_catalog()
        selection = self._catalog.select_embedding(request)
        deadline = Deadline.start(request.deadline_ms)
        started_at = time.monotonic()
        claim = await self._accounting.begin(request, selection, principal)
        call = EmbeddingsProviderCall(
            request=request,
            model=selection.descriptor,
            timeout_seconds=deadline.remaining_for_provider(),
        )
        try:
            reply = await self._provider.embed(call)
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
        request: EmbeddingsRequest,
        selection: ModelSelection,
        reply: EmbeddingsProviderReply,
        trace_id: str,
    ) -> EmbeddingsResponse:
        if not reply.embeddings:
            raise UpstreamUnavailable("provider returned no embeddings")
        if len(reply.embeddings) != len(request.input):
            raise UpstreamUnavailable(
                "provider returned a different number of embeddings than inputs",
                details={"inputs": len(request.input), "embeddings": len(reply.embeddings)},
            )
        usage = reply.usage or TokenEstimator.estimate_embedding_usage(request)
        cost = CostCalculator.compute_input(usage, selection.descriptor.price)
        return EmbeddingsResponse(
            embeddings=reply.embeddings,
            usage=usage,
            cost=cost,
            binding=selection.binding,
            trace_id=trace_id,
        )
