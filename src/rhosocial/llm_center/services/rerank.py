# src/rhosocial/llm_center/services/rerank.py

"""Synchronous rerank service (declared, not yet served by any wire adapter).

No rerank endpoint is standardized yet, so this project ships the contract and
the service but no concrete wire adapter. A deployment without a rerank
provider refuses with ``not_entitled``: the operation is not offered, and the
service never invents scores. Injecting a provider (an adapter confirmed
against a real specification) enables the same path unchanged.
"""

from __future__ import annotations

from ..contracts.catalog import ModelCatalog
from ..contracts.deadline import Deadline
from ..contracts.errors import (
    DeadlineExceeded,
    NotEntitled,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from ..contracts.models import ModelSelection, RerankRequest, RerankResponse
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    RerankProvider,
    RerankProviderCall,
    RerankProviderReply,
)


class RerankService:
    """Sync rerank service; refuses when the deployment has no provider."""

    def __init__(
        self,
        catalog: ModelCatalog,
        provider: RerankProvider | None = None,
    ) -> None:
        self._catalog = catalog
        self._provider = provider

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    @property
    def provider(self) -> RerankProvider | None:
        return self._provider

    def rerank(self, request: RerankRequest) -> RerankResponse:
        if self._provider is None:
            raise NotEntitled(
                "rerank is not offered by this deployment",
                details={"operation": "rerank", "reason": "no_rerank_provider"},
            )
        selection = self._catalog.select_rerank(request)
        deadline = Deadline.start(request.deadline_ms)
        call = RerankProviderCall(
            request=request,
            model=selection.descriptor,
            timeout_seconds=deadline.remaining_for_provider(),
        )
        try:
            reply = self._provider.rerank(call)
        except UpstreamTimeout as exc:
            if deadline.expired():
                raise DeadlineExceeded(
                    "deadline_ms budget is exhausted",
                    details={"deadline_ms": request.deadline_ms},
                ) from exc
            raise
        deadline.check()
        return self.build_response(request, selection, reply)

    def build_response(
        self,
        request: RerankRequest,
        selection: ModelSelection,
        reply: RerankProviderReply,
    ) -> RerankResponse:
        results = reply.results
        for result in results:
            if result.index >= len(request.documents):
                raise UpstreamUnavailable(
                    "provider rerank result refers to an unknown document",
                    details={"index": result.index},
                )
        if request.top_n is not None:
            results = results[: request.top_n]
        usage = reply.usage or TokenEstimator.estimate_rerank_usage(request)
        return RerankResponse(results=results, usage=usage, binding=selection.binding)
