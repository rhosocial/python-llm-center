# src/rhosocial/llm_center/app/application.py

"""Agentplane async application, REST + SSE hosting and MCP/CLI mounting."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, TextIO

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from rhosocial.agentplane import (
    AccessConfig,
    ActionSpec,
    AsyncApplication,
    AsyncCliShell,
    AsyncContainer,
    AsyncMountedAction,
    CliBinding,
    LoggingConfig,
    McpBinding,
    RestBinding,
)
from rhosocial.agentplane.errors import (
    AgentplaneError,
    PermissionDenied,
    Unauthenticated,
)
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal
from rhosocial.agentplane.security.keycloak import AsyncKeycloakResolver, KeycloakConfig
from rhosocial.agentplane.shell.rest.errors import error_payload, headers_for, status_for
from rhosocial.agentplane.surfaces.async_ import arest_surface

from .. import __version__
from ..contracts.catalog import ModelCatalog
from ..contracts.errors import InvalidRequest, UpstreamUnavailable
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    ModelCatalogResponse,
    StreamEvent,
)
from ..contracts.principal import PrincipalKey
from ..contracts.scopes import Scopes
from ..providers.base import AsyncChatProvider
from ..providers.openai.async_ import AsyncOpenAICompatibleProvider
from ..services.accounting import AsyncRequestAccounting
from ..services.async_ import AsyncChatService
from ..storage.module import LlmStorageModule
from ..storage.repositories import AsyncIdempotencyRepository, AsyncUsageRepository
from .actions import ChatCompleteAction, ListModelsAction, ListModelsInput
from .config import LlmCenterConfig
from .manifest import LlmCenterManifest


class LlmCenterApp:
    """One assembled LLM-center application with its protocol deployment shapes."""

    def __init__(
        self,
        *,
        config: LlmCenterConfig,
        catalog: ModelCatalog,
        provider: AsyncChatProvider,
        service: AsyncChatService,
        resolver: Any,
        application: AsyncApplication,
    ) -> None:
        self._config = config
        self._catalog = catalog
        self._provider = provider
        self._service = service
        self._resolver = resolver
        self._application = application
        self._manifest = LlmCenterManifest.build(config)

    @property
    def config(self) -> LlmCenterConfig:
        return self._config

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    @property
    def provider(self) -> AsyncChatProvider:
        return self._provider

    @property
    def service(self) -> AsyncChatService:
        return self._service

    @property
    def resolver(self) -> Any:
        return self._resolver

    @property
    def application(self) -> AsyncApplication:
        return self._application

    @property
    def manifest(self) -> Any:
        return self._manifest

    @classmethod
    def default_resolver(cls, config: LlmCenterConfig) -> Any:
        """Keycloak JWKS verification when configured, else a deny-all resolver."""
        if config.keycloak_issuer:
            keycloak = KeycloakConfig(
                issuer=config.keycloak_issuer,
                audience=config.keycloak_audience,
                jwks_uri=config.keycloak_jwks_uri,
            )
            return AsyncKeycloakResolver(keycloak)
        return AsyncInMemoryUserDirectory({})

    @classmethod
    def build(
        cls,
        *,
        config: LlmCenterConfig | None = None,
        catalog: ModelCatalog | None = None,
        provider: AsyncChatProvider | None = None,
        resolver: Any = None,
        storage: LlmStorageModule | None = None,
    ) -> LlmCenterApp:
        """Assemble the application. Sync callers supply their own async provider for tests.

        ``storage`` is optional: without it the center serves requests with no
        persistence, exactly like the standalone CLI.
        """
        settings = config or LlmCenterConfig.from_env()
        models = catalog or settings.catalog()
        chat_provider: AsyncChatProvider = (
            provider
            if provider is not None
            else AsyncOpenAICompatibleProvider(settings.openai_settings())
        )
        accounting: AsyncRequestAccounting | None = None
        if storage is not None:
            accounting = AsyncRequestAccounting(
                AsyncUsageRepository(storage),
                AsyncIdempotencyRepository(storage),
            )
        service = AsyncChatService(models, chat_provider, accounting)
        principal_resolver = resolver if resolver is not None else cls.default_resolver(settings)
        list_models = ListModelsAction(service)
        chat_complete = ChatCompleteAction(service)
        application = AsyncApplication(
            title=settings.name,
            settings=None,
            container=AsyncContainer(),
            actions=(
                AsyncMountedAction(spec=cls.models_spec(list_models), surface="api"),
                AsyncMountedAction(spec=cls.chat_spec(chat_complete), surface="api"),
            ),
            surfaces={
                "api": arest_surface(
                    access=AccessConfig(resolver=principal_resolver),
                    logging=LoggingConfig(),
                    name="api",
                )
            },
        )
        return cls(
            config=settings,
            catalog=models,
            provider=chat_provider,
            service=service,
            resolver=principal_resolver,
            application=application,
        )

    @classmethod
    def models_spec(cls, action: ListModelsAction) -> ActionSpec:
        return ActionSpec(
            id="models.list",
            action=action,
            track="async",
            summary="List model descriptors, capabilities and price versions",
            input=ListModelsInput,
            output=ModelCatalogResponse,
            scopes=frozenset({Scopes.MODELS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/models", method="GET"),
            cli=CliBinding(command=("models", "list"), help="list the model catalog"),
            mcp=McpBinding(
                tool="llm_models_list",
                title="List LLM models",
                description="List the provider-neutral model catalog with capabilities and prices.",
                read_only_hint=True,
            ),
        )

    @classmethod
    def chat_spec(cls, action: ChatCompleteAction) -> ActionSpec:
        return ActionSpec(
            id="chat.complete",
            action=action,
            track="async",
            summary="Run one non-streaming provider-neutral chat completion",
            input=ChatRequest,
            output=ChatResponse,
            scopes=frozenset({Scopes.CHAT_INVOKE}),
            effect="external",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/chat", method="POST"),
            mcp=McpBinding(
                tool="llm_chat",
                title="LLM chat completion",
                description=(
                    "Run one non-streaming provider-neutral chat completion. "
                    "Supports text messages and caller-supplied tools; "
                    "the center never executes tools."
                ),
                open_world_hint=True,
            ),
        )

    def fastapi(self, *, probes: bool = True) -> FastAPI:
        """The REST app: standard actions, probes, manifest and custom SSE route."""
        app = FastAPI(title=self._config.name, version=__version__)
        self._application.mount_rest(app, probes=probes)
        app.add_api_route(
            LlmCenterManifest.PATH,
            self.manifest_response,
            methods=["GET"],
            include_in_schema=False,
        )
        app.add_api_route(
            "/v1/chat/stream",
            self.chat_stream,
            methods=["POST"],
            name="llm_chat_stream",
        )
        return app

    async def manifest_response(self) -> JSONResponse:
        return JSONResponse(self._manifest.to_mapping())

    def sse_event(self, event: StreamEvent) -> str:
        payload = event.model_dump(mode="json")
        data = json.dumps(payload, ensure_ascii=False)
        return f"event: {event.type}\ndata: {data}\n\n"

    def error_response(self, exc: BaseException) -> JSONResponse:
        return JSONResponse(
            status_code=status_for(exc),
            content=error_payload(exc),
            headers=headers_for(exc),
        )

    async def authenticate_stream(self, request: Request) -> Principal:
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            raise Unauthenticated("missing bearer credential", details={"scheme": "bearer"})
        token = header[7:].strip()
        if not token:
            raise Unauthenticated("missing bearer credential", details={"scheme": "bearer"})
        principal: Principal | None = await self._resolver.resolve(token)
        if principal is None:
            raise Unauthenticated("invalid bearer credential")
        if not principal.has_scope(Scopes.CHAT_INVOKE):
            raise PermissionDenied(
                "missing required scope",
                details={"required_scope": Scopes.CHAT_INVOKE},
            )
        return principal

    async def chat_stream(self, request: Request) -> Response:
        """Custom SSE route reusing the same resolver, scope, contract and service."""
        try:
            principal = await self.authenticate_stream(request)
            raw_body = await request.body()
            try:
                raw = json.loads(raw_body) if raw_body else None
            except ValueError as exc:
                raise InvalidRequest("request body is not valid JSON") from exc
            if not isinstance(raw, dict):
                raise InvalidRequest("request body must be a JSON object")
            chat_request = ChatRequest.from_protocol_data(raw)
            events = await self._service.stream(
                chat_request,
                trace_id=request.headers.get("x-request-id", ""),
                principal=PrincipalKey.from_identity(principal),
            )
            try:
                first = await anext(events)
            except StopAsyncIteration as exc:
                raise UpstreamUnavailable("provider stream ended without events") from exc
        except AgentplaneError as exc:
            return self.error_response(exc)

        async def event_body() -> AsyncIterator[str]:
            yield self.sse_event(first)
            async for event in events:
                yield self.sse_event(event)

        return StreamingResponse(
            event_body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def mcp_server(self, *, name: str | None = None, **kwargs: Any) -> Any:
        """Mount the non-streaming actions as MCP tools on the official SDK server."""
        from mcp.server.mcpserver import MCPServer

        server = MCPServer(name or self._config.name, **kwargs)
        self._application.mount_mcp(server)
        return server

    def cli_shell(
        self,
        *,
        prog: str = "llm-center",
        out: TextIO | None = None,
        err: TextIO | None = None,
    ) -> AsyncCliShell:
        """Agentplane CLI shell for catalog inspection (not the lightweight chat CLI)."""
        shell = AsyncCliShell(
            prog=prog,
            description=self._config.name,
            out=out,
            err=err,
        )
        self._application.mount_async_cli(shell)
        return shell
