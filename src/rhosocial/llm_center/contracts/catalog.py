# src/rhosocial/llm_center/contracts/catalog.py

"""In-memory model catalog and selection policy for the P0 slice."""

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
    """The selectable model versions and the deterministic P0 selector."""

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
        """Select a model by pin or needs/capabilities, capturing its price."""
        needs_tool = (
            bool(request.tools)
            or "tool_calling" in request.needs
            or isinstance(request.tool_choice, NamedToolChoice)
        )
        if request.model is not None:
            descriptor = self.require_model(request.model)
            self.validate_candidate(descriptor, request, needs_tool)
        else:
            descriptor = self.choose_candidate(request, needs_tool)
        return self.selection_for(descriptor)

    def selection_for(self, descriptor: ModelDescriptor) -> ModelSelection:
        """Capture one descriptor snapshot plus the binding echoed to the caller."""
        binding = ModelBinding(
            provider=descriptor.provider,
            model=descriptor.id,
            upstream_model=descriptor.upstream_model,
            revision=descriptor.revision,
            price_version=descriptor.price.version,
        )
        return ModelSelection(descriptor=descriptor, binding=binding)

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
        if needs_tool and not descriptor.capabilities.tool_calling:
            raise InvalidRequest(
                f"model {descriptor.id} does not support tool_calling",
                details={
                    "field": "needs",
                    "model": descriptor.id,
                    "capability": "tool_calling",
                },
            )
        if request.max_output_tokens > descriptor.capabilities.max_output_tokens:
            raise InvalidRequest(
                f"max_output_tokens exceeds model {descriptor.id} limit",
                details={
                    "field": "max_output_tokens",
                    "model": descriptor.id,
                    "limit": descriptor.capabilities.max_output_tokens,
                },
            )
        if "text" not in descriptor.capabilities.modalities:
            raise InvalidRequest(
                f"model {descriptor.id} does not accept text input",
                details={"field": "messages", "model": descriptor.id},
            )
        for parameter in self.requested_sampling(request):
            if parameter not in descriptor.capabilities.sampling:
                raise InvalidRequest(
                    f"model {descriptor.id} does not support {parameter}",
                    details={
                        "field": parameter,
                        "model": descriptor.id,
                        "capability": "sampling",
                    },
                )
        structured = self.requested_structured_output(request)
        if structured is not None and structured not in descriptor.capabilities.structured_output:
            raise InvalidRequest(
                f"model {descriptor.id} does not support {structured} output",
                details={
                    "field": "response_format",
                    "model": descriptor.id,
                    "capability": "structured_output",
                },
            )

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

    def choose_candidate(self, request: ChatRequest, needs_tool: bool) -> ModelDescriptor:
        """Pick the first catalog entry whose declared capabilities suffice."""
        sampling = self.requested_sampling(request)
        structured = self.requested_structured_output(request)
        for descriptor in self.models:
            if needs_tool and not descriptor.capabilities.tool_calling:
                continue
            if request.max_output_tokens > descriptor.capabilities.max_output_tokens:
                continue
            if "text" not in descriptor.capabilities.modalities:
                continue
            if any(name not in descriptor.capabilities.sampling for name in sampling):
                continue
            if (
                structured is not None
                and structured not in descriptor.capabilities.structured_output
            ):
                continue
            return descriptor
        raise InvalidRequest(
            "no model satisfies the requested capabilities",
            details={
                "needs": list(request.needs),
                "tool_calling": needs_tool,
                "max_output_tokens": request.max_output_tokens,
                "sampling": list(sampling),
                "structured_output": structured,
            },
        )
