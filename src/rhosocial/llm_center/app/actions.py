# src/rhosocial/llm_center/app/actions.py

"""Agentplane actions for the non-streaming REST and MCP surfaces."""

from __future__ import annotations

from rhosocial.agentplane.action.async_ import AsyncAction
from rhosocial.agentplane.context import ActionContext

from ..contracts.inputs import ContractInput
from ..contracts.models import ChatRequest, ChatResponse, ModelCatalogResponse
from ..contracts.principal import PrincipalKey
from ..services.async_ import AsyncChatService


class ListModelsInput(ContractInput):
    """No query fields are accepted; unknown parameters are rejected."""


class ListModelsAction(AsyncAction):
    """Return the provider-neutral model catalog."""

    def __init__(self, service: AsyncChatService) -> None:
        self._service = service

    async def run(self, ctx: ActionContext) -> ModelCatalogResponse:
        ctx.require_identity()
        return self._service.list_models()


class ChatCompleteAction(AsyncAction):
    """Run one non-streaming chat completion and return the normalized response."""

    def __init__(self, service: AsyncChatService) -> None:
        self._service = service

    async def run(self, ctx: ActionContext) -> ChatResponse:
        identity = ctx.require_identity()
        request = ChatRequest.coerce(ctx.input)
        return await self._service.complete(
            request,
            trace_id=ctx.trace_id,
            principal=PrincipalKey.from_identity(identity),
        )
