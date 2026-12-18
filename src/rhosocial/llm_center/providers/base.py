# src/rhosocial/llm_center/providers/base.py

"""Provider boundary: calls, replies, deltas and the two I/O protocols.

Adapters own wire translation and normalized errors; services own selection,
deadlines, usage fallback, cost and public events. The sync and async provider
protocols are deliberately separate so no adapter bridges tracks.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts.models import (
    AssistantMessage,
    ChatRequest,
    EmbeddingsRequest,
    FinishReason,
    InputUsage,
    ModelDescriptor,
    RerankRequest,
    RerankResult,
    Usage,
)


class ProviderCall(BaseModel):
    """One provider invocation: the request, selected model and time budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: ChatRequest
    model: ModelDescriptor
    timeout_seconds: float = Field(gt=0)


class ProviderReply(BaseModel):
    """A completed provider reply, before center-side usage fallback and cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: AssistantMessage
    finish_reason: FinishReason
    usage: Usage | None = None


class ProviderDeltaBase(BaseModel):
    """Common config of raw provider-stream deltas."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProviderTextDelta(ProviderDeltaBase):
    type: Literal["text_delta"] = "text_delta"
    text: str = Field(min_length=1)


class ProviderReasoningDelta(ProviderDeltaBase):
    """One increment of provider reasoning text or its opaque signature.

    ``text`` may be empty when the increment is a signature only (Anthropic
    ``signature_delta``, OpenAI Responses encrypted reasoning content). The
    signature is provider state that must be echoed back verbatim.
    """

    type: Literal["reasoning_delta"] = "reasoning_delta"
    text: str = ""
    signature: str | None = None

    @model_validator(mode="after")
    def validate_payload(self) -> ProviderReasoningDelta:
        if not self.text and not self.signature:
            raise ValueError("reasoning delta must carry text or a signature")
        return self


class ProviderToolCallStarted(ProviderDeltaBase):
    type: Literal["tool_call_started"] = "tool_call_started"
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class ProviderToolCallArgumentsDelta(ProviderDeltaBase):
    type: Literal["tool_call_arguments_delta"] = "tool_call_arguments_delta"
    id: str = Field(min_length=1)
    delta: str = Field(min_length=1)


class ProviderToolCallFinished(ProviderDeltaBase):
    type: Literal["tool_call_finished"] = "tool_call_finished"
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, object] = Field(default_factory=dict)


class ProviderFinished(ProviderDeltaBase):
    type: Literal["finished"] = "finished"
    finish_reason: FinishReason
    usage: Usage | None = None


ProviderDelta: TypeAlias = (
    ProviderTextDelta
    | ProviderReasoningDelta
    | ProviderToolCallStarted
    | ProviderToolCallArgumentsDelta
    | ProviderToolCallFinished
    | ProviderFinished
)


@runtime_checkable
class ChatProvider(Protocol):
    """Structural sync provider contract."""

    def complete(self, call: ProviderCall) -> ProviderReply: ...

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]: ...


@runtime_checkable
class AsyncChatProvider(Protocol):
    """Structural async provider contract."""

    async def complete(self, call: ProviderCall) -> ProviderReply: ...

    def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]: ...


class EmbeddingsProviderCall(BaseModel):
    """One embeddings invocation: the batch request, selected model and budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: EmbeddingsRequest
    model: ModelDescriptor
    timeout_seconds: float = Field(gt=0)


class EmbeddingsProviderReply(BaseModel):
    """A completed embeddings reply before center-side usage fallback and cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    embeddings: tuple[tuple[float, ...], ...]
    usage: InputUsage | None = None


@runtime_checkable
class EmbeddingsProvider(Protocol):
    """Structural sync embeddings provider contract."""

    def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply: ...


@runtime_checkable
class AsyncEmbeddingsProvider(Protocol):
    """Structural async embeddings provider contract."""

    async def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply: ...


class RerankProviderCall(BaseModel):
    """One rerank invocation: the query/documents request, model and budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request: RerankRequest
    model: ModelDescriptor
    timeout_seconds: float = Field(gt=0)


class RerankProviderReply(BaseModel):
    """A completed rerank reply before the center assembles the public response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    results: tuple[RerankResult, ...]
    usage: InputUsage | None = None


@runtime_checkable
class RerankProvider(Protocol):
    """Structural sync rerank provider contract.

    No concrete wire adapter implements it: no rerank endpoint is standardized
    yet. A deployment may inject its own provider; otherwise the service
    refuses with ``not_entitled`` instead of inventing scores.
    """

    def rerank(self, call: RerankProviderCall) -> RerankProviderReply: ...


@runtime_checkable
class AsyncRerankProvider(Protocol):
    """Structural async rerank provider contract (see ``RerankProvider``)."""

    async def rerank(self, call: RerankProviderCall) -> RerankProviderReply: ...
