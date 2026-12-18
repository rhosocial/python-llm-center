# src/rhosocial/llm_center/services/embeddings.py

"""Synchronous embeddings service: selection, deadline and usage/cost."""

from __future__ import annotations

from ..contracts.catalog import ModelCatalog
from ..contracts.cost import CostCalculator
from ..contracts.deadline import Deadline
from ..contracts.errors import DeadlineExceeded, UpstreamTimeout, UpstreamUnavailable
from ..contracts.models import (
    EmbeddingsRequest,
    EmbeddingsResponse,
    ModelSelection,
)
from ..contracts.tokens import TokenEstimator
from ..providers.base import (
    EmbeddingsProvider,
    EmbeddingsProviderCall,
    EmbeddingsProviderReply,
)


class EmbeddingsService:
    """Sync provider-neutral embeddings service.

    One call, one deadline check, no retry: the provider's vectors are returned
    unchanged and the center only fills usage and cost. The sync twin has no
    accounting because the storage seam is async-only; the lightweight CLI
    never touches the database.
    """

    def __init__(self, catalog: ModelCatalog, provider: EmbeddingsProvider) -> None:
        self._catalog = catalog
        self._provider = provider

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    @property
    def provider(self) -> EmbeddingsProvider:
        return self._provider

    def embed(self, request: EmbeddingsRequest, *, trace_id: str = "") -> EmbeddingsResponse:
        selection = self._catalog.select_embedding(request)
        deadline = Deadline.start(request.deadline_ms)
        call = EmbeddingsProviderCall(
            request=request,
            model=selection.descriptor,
            timeout_seconds=deadline.remaining_for_provider(),
        )
        try:
            reply = self._provider.embed(call)
        except UpstreamTimeout as exc:
            if deadline.expired():
                raise DeadlineExceeded(
                    "deadline_ms budget is exhausted",
                    details={"deadline_ms": request.deadline_ms},
                ) from exc
            raise
        deadline.check()
        return self.build_response(request, selection, reply, trace_id)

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
