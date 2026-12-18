# src/rhosocial/llm_center/contracts/catalog.py

"""In-memory model catalog and selection policy.

Selection is deterministic: an explicit ``model`` pin is exclusive, otherwise a
known ``affinity`` hint that satisfies the request is tried first and the rest
of the catalog follows in declaration order. ``candidates()`` returns that full
eligible order so the chat services can fall back to the next candidate before
any output is produced.
"""

from __future__ import annotations

from collections.abc import Iterable

from .errors import InvalidRequest
from .models import (
    ChatRequest,
    EmbeddingsRequest,
    JsonSchemaFormat,
    ModelBinding,
    ModelCatalogResponse,
    ModelDescriptor,
    ModelSelection,
    NamedToolChoice,
    RerankRequest,
)


class ModelCatalog:
    """The selectable model versions and the deterministic selector."""

    def __init__(self, models: Iterable[ModelDescriptor]) -> None:
        descriptors = tuple(models)
        if not descriptors:
            raise ValueError("model catalog must declare at least one model")
        seen: set[str] = set()
        for descriptor in descriptors:
            if descriptor.id in seen:
                raise ValueError(f"duplicate model id {descriptor.id!r}")
            seen.add(descriptor.id)
        self.models = descriptors
        self.by_id = {descriptor.id: descriptor for descriptor in descriptors}

    def list_response(self) -> ModelCatalogResponse:
        """The typed catalog listing."""
        return ModelCatalogResponse(models=self.models)

    def select(self, request: ChatRequest) -> ModelSelection:
        """Select the first eligible model, capturing its price."""
        return self.selection_for(self.candidates(request)[0], request)

    def selection_for(
        self,
        descriptor: ModelDescriptor,
        request: ChatRequest | None = None,
    ) -> ModelSelection:
        """Capture one descriptor and echo the requested affinity in the binding."""
        binding = ModelBinding(
            provider=descriptor.provider,
            model=descriptor.id,
            upstream_model=descriptor.upstream_model,
            revision=descriptor.revision,
            price_version=descriptor.price.version,
            affinity=request.affinity if request is not None else None,
        )
        return ModelSelection(descriptor=descriptor, binding=binding)

    def candidates(self, request: ChatRequest) -> tuple[ModelDescriptor, ...]:
        """Eligible descriptors in attempt order.

        A ``model`` pin is exclusive (and validated). Otherwise every capable
        descriptor is eligible in catalog order, except that a known
        ``affinity`` descriptor that also satisfies the request is moved to
        the front. An unknown or unsuitable affinity is not fatal: it is
        ignored for selection and stays visible in the echoed binding.
        """
        needs_tool = self.needs_tool(request)
        if request.model is not None:
            pinned = self.by_id.get(request.model)
            if pinned is None:
                raise InvalidRequest(
                    f"unknown model: {request.model}",
                    details={"field": "model", "model": request.model},
                )
            self.validate_candidate(pinned, request, needs_tool)
            return (pinned,)
        eligible = tuple(
            descriptor
            for descriptor in self.models
            if self.satisfies(descriptor, request, needs_tool)
        )
        if not eligible:
            raise InvalidRequest(
                "no model satisfies the requested capabilities",
                details=self.unsatisfied_details(request, needs_tool),
            )
        preferred = self.by_id.get(request.affinity) if request.affinity else None
        if preferred is not None and self.satisfies(preferred, request, needs_tool):
            return (
                preferred,
                *(descriptor for descriptor in eligible if descriptor.id != preferred.id),
            )
        return eligible

    @staticmethod
    def needs_tool(request: ChatRequest) -> bool:
        """Whether the request asks for tool-calling support."""
        return (
            bool(request.tools)
            or "tool_calling" in request.needs
            or isinstance(request.tool_choice, NamedToolChoice)
        )

    def unsatisfied_details(self, request: ChatRequest, needs_tool: bool) -> dict[str, object]:
        """The request facts that made no catalog entry eligible."""
        return {
            "needs": list(request.needs),
            "tool_calling": needs_tool,
            "max_output_tokens": request.max_output_tokens,
            "sampling": list(self.requested_sampling(request)),
            "structured_output": self.requested_structured_output(request),
        }

    def select_embedding(self, request: EmbeddingsRequest) -> ModelSelection:
        """Select a model that declares the embeddings capability."""
        return self.selection_for(self.embedding_candidate(request.model))

    def embedding_candidate(self, model_id: str | None) -> ModelDescriptor:
        """The pinned model or the first catalog entry that serves embeddings."""
        if model_id is not None:
            descriptor = self.require_model(model_id)
            if not descriptor.capabilities.embeddings:
                raise InvalidRequest(
                    f"model {descriptor.id} does not support embeddings",
                    details={
                        "field": "model",
                        "model": descriptor.id,
                        "capability": "embeddings",
                    },
                )
            return descriptor
        for descriptor in self.models:
            if descriptor.capabilities.embeddings:
                return descriptor
        raise InvalidRequest(
            "no model supports embeddings",
            details={"capability": "embeddings"},
        )

    def select_rerank(self, request: RerankRequest) -> ModelSelection:
        """Select a model that declares the rerank capability."""
        return self.selection_for(self.rerank_candidate(request.model))

    def rerank_candidate(self, model_id: str | None) -> ModelDescriptor:
        """The pinned model or the first catalog entry that serves rerank."""
        if model_id is not None:
            descriptor = self.require_model(model_id)
            if not descriptor.capabilities.rerank:
                raise InvalidRequest(
                    f"model {descriptor.id} does not support rerank",
                    details={
                        "field": "model",
                        "model": descriptor.id,
                        "capability": "rerank",
                    },
                )
            return descriptor
        for descriptor in self.models:
            if descriptor.capabilities.rerank:
                return descriptor
        raise InvalidRequest(
            "no model supports rerank",
            details={"capability": "rerank"},
        )

    def require_model(self, model_id: str) -> ModelDescriptor:
        """The named catalog entry, or ``invalid_request`` when unknown."""
        descriptor = self.by_id.get(model_id)
        if descriptor is None:
            raise InvalidRequest(
                f"unknown model: {model_id}",
                details={"field": "model", "model": model_id},
            )
        return descriptor

    def validate_candidate(
        self,
        descriptor: ModelDescriptor,
        request: ChatRequest,
        needs_tool: bool,
    ) -> None:
        """Refuse a pinned model that cannot satisfy the request."""
        error = self.candidate_error(descriptor, request, needs_tool)
        if error is not None:
            raise error

    def satisfies(
        self,
        descriptor: ModelDescriptor,
        request: ChatRequest,
        needs_tool: bool,
    ) -> bool:
        """Whether a descriptor declares everything the request needs."""
        return self.candidate_error(descriptor, request, needs_tool) is None

    @classmethod
    def candidate_error(
        cls,
        descriptor: ModelDescriptor,
        request: ChatRequest,
        needs_tool: bool,
    ) -> InvalidRequest | None:
        """The specific capability a descriptor lacks, or ``None`` when it suffices."""
        if needs_tool and not descriptor.capabilities.tool_calling:
            return InvalidRequest(
                f"model {descriptor.id} does not support tool_calling",
                details={
                    "field": "needs",
                    "model": descriptor.id,
                    "capability": "tool_calling",
                },
            )
        if request.max_output_tokens > descriptor.capabilities.max_output_tokens:
            return InvalidRequest(
                f"max_output_tokens exceeds model {descriptor.id} limit",
                details={
                    "field": "max_output_tokens",
                    "model": descriptor.id,
                    "limit": descriptor.capabilities.max_output_tokens,
                },
            )
        if "text" not in descriptor.capabilities.modalities:
            return InvalidRequest(
                f"model {descriptor.id} does not accept text input",
                details={"field": "messages", "model": descriptor.id},
            )
        for parameter in cls.requested_sampling(request):
            if parameter not in descriptor.capabilities.sampling:
                return InvalidRequest(
                    f"model {descriptor.id} does not support {parameter}",
                    details={
                        "field": parameter,
                        "model": descriptor.id,
                        "capability": "sampling",
                    },
                )
        structured = cls.requested_structured_output(request)
        if structured is not None and structured not in descriptor.capabilities.structured_output:
            return InvalidRequest(
                f"model {descriptor.id} does not support {structured} output",
                details={
                    "field": "response_format",
                    "model": descriptor.id,
                    "capability": "structured_output",
                },
            )
        return None

    @staticmethod
    def requested_sampling(request: ChatRequest) -> tuple[str, ...]:
        """Sampling parameters the request actually asks for."""
        names: list[str] = []
        if request.temperature is not None:
            names.append("temperature")
        if request.top_p is not None:
            names.append("top_p")
        if request.seed is not None:
            names.append("seed")
        if request.stop:
            names.append("stop")
        return tuple(names)

    @staticmethod
    def requested_structured_output(request: ChatRequest) -> str | None:
        """The structured-output shape requested, if any."""
        if isinstance(request.response_format, JsonSchemaFormat):
            return "json_schema"
        if request.response_format == "json_object":
            return "json_object"
        return None
