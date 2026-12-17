# src/rhosocial/llm_center/providers/base.py

"""Provider boundary: calls, replies, deltas and the two I/O protocols.

Adapters own wire translation and normalized errors; services own selection,
deadlines, usage fallback, cost and public events. The sync and async provider
protocols are deliberately separate so no adapter bridges tracks.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.models import (
    AssistantMessage,
    ChatRequest,
    FinishReason,
    ModelDescriptor,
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
