# src/rhosocial/llm_center/contracts/catalog.py

"""In-memory model catalog and selection policy for the P0 slice."""

from __future__ import annotations

from collections.abc import Iterable

from .errors import InvalidRequest
from .models import (
    ChatRequest,
    ModelBinding,
    ModelCatalogResponse,
    ModelDescriptor,
    ModelSelection,
    NamedToolChoice,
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
            descriptor = self.by_id.get(request.model)
            if descriptor is None:
                raise InvalidRequest(
                    f"unknown model: {request.model}",
                    details={"field": "model", "model": request.model},
                )
            self.validate_candidate(descriptor, request, needs_tool)
        else:
            descriptor = self.choose_candidate(request, needs_tool)
        binding = ModelBinding(
            provider=descriptor.provider,
            model=descriptor.id,
            upstream_model=descriptor.upstream_model,
            revision=descriptor.revision,
            price_version=descriptor.price.version,
        )
        return ModelSelection(descriptor=descriptor, binding=binding)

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

    def choose_candidate(self, request: ChatRequest, needs_tool: bool) -> ModelDescriptor:
        """Pick the first catalog entry whose declared capabilities suffice."""
        for descriptor in self.models:
            if needs_tool and not descriptor.capabilities.tool_calling:
                continue
            if request.max_output_tokens > descriptor.capabilities.max_output_tokens:
                continue
            if "text" not in descriptor.capabilities.modalities:
                continue
            return descriptor
        raise InvalidRequest(
            "no model satisfies the requested capabilities",
            details={
                "needs": list(request.needs),
                "tool_calling": needs_tool,
                "max_output_tokens": request.max_output_tokens,
            },
        )
