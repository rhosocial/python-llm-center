# src/rhosocial/llm_center/serve.py

"""Zero-argument deployment factories for the llm-center surfaces.

``create_app`` is the REST/SSE/Web application; ``create_mcp_asgi`` is the
**self-service** MCP surface (the fourth surface: a signed-in caller asks about
its own usage, models and limits, and nothing else). They are separate ASGI
applications because the MCP surface's RFC 9728 discovery document has to live
at the origin root (``/.well-known/oauth-protected-resource``), which a
deployment that mounts the REST routes below a prefix cannot provide.

Both need operational storage, and the pool can only be opened inside an event
loop while ``LlmCenterApp.build`` needs the pool. Neither factory can therefore
return the finished application: each returns :class:`StorageLifespan`, an ASGI
wrapper that opens the pool on startup, builds the application from it, starts
the application's own lifespan, and closes the pool on shutdown. The factories
stay zero-argument, which is what ``uvicorn --factory`` requires.

This module is the entry point; the deployment runs it under
``uvicorn rhosocial.llm_center.serve:create_mcp_asgi --factory``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from .app.application import LlmCenterApp
from .app.config import LlmCenterConfig
from .storage.module import LlmStorageModule
from .storage.settings import PostgresSettings

__all__ = [
    "Deployment",
    "StorageLifespan",
    "create_app",
    "create_mcp_asgi",
]


class StorageLifespan:
    """An ASGI surface whose application is assembled after its pool opens.

    The order is forced: a connection pool is asyncio work, and the application
    needs the pool, so the application cannot exist before the server starts.
    This layer owns that window — on startup it opens the storage module, builds
    the application from it, and forwards ``lifespan.startup`` to the
    application's own lifespan (the MCP session manager, the REST playground
    workers); it answers ``lifespan.startup.complete`` only once the inner
    lifespan has answered, so a half-started process never looks ready. On
    shutdown it does the same in reverse and closes the pool last.

    A request that arrives before startup is answered 503 rather than served
    against a pool that does not exist.
    """

    def __init__(
        self,
        *,
        open_storage: Callable[[], Awaitable[Any]],
        build: Callable[[Any], tuple[LlmCenterApp, Any]],
    ) -> None:
        self._open_storage = open_storage
        self._build = build
        self._storage: Any = None
        self._center: LlmCenterApp | None = None
        self._application: Any = None
        self._inbox: asyncio.Queue[Mapping[str, Any]] | None = None
        self._task: asyncio.Task[None] | None = None
        self._started = asyncio.Event()
        self._stopped = asyncio.Event()
        self._startup_error = ""
        self._shutdown_error = ""

    @property
    def center(self) -> LlmCenterApp | None:
        """The assembled application, once startup has finished."""
        return self._center

    @property
    def storage(self) -> Any:
        """The open storage module, once startup has finished."""
        return self._storage

    @property
    def application(self) -> Any:
        """The served ASGI application, once startup has finished."""
        return self._application

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "lifespan":
            if self._application is None:
                await self.refuse(scope, send)
                return
            await self._application(scope, receive, send)
            return
        await self.serve_lifespan(scope, receive, send)

    async def refuse(self, scope: Any, send: Any) -> None:
        """Answer a request that arrived before the surface started."""
        if scope["type"] != "http":
            return
        body = b'{"error":"service_unavailable"}'
        await send(
            {
                "type": "http.response.start",
                "status": 503,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def serve_lifespan(self, scope: Any, receive: Any, send: Any) -> None:
        """Own the lifespan messages, delegating the application's to it."""
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    await self.start(scope)
                except BaseException as exc:  # noqa: BLE001 - reported to the server
                    await send({"type": "lifespan.startup.failed", "message": str(exc)})
                    return
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                error = await self.stop()
                if error is None:
                    await send({"type": "lifespan.shutdown.complete"})
                else:
                    await send({"type": "lifespan.shutdown.failed", "message": error})
                return

    async def start(self, scope: Any) -> None:
        """Open the pool, build the application, start its lifespan."""
        storage = await self._open_storage()
        application: Any = None
        try:
            center, application = self._build(storage)
            await self.start_application(application, scope)
        except BaseException:
            if application is not None:
                with contextlib.suppress(BaseException):
                    await self.stop_application()
            with contextlib.suppress(BaseException):
                await storage.close()
            raise
        self._storage, self._center, self._application = storage, center, application

    async def stop(self) -> str | None:
        """Stop the application's lifespan, then close the pool; report the first error."""
        error: str | None = None
        try:
            await self.stop_application()
        except BaseException as exc:  # noqa: BLE001 - reported, not raised
            error = str(exc)
        try:
            if self._storage is not None:
                await self._storage.close()
        except BaseException as exc:  # noqa: BLE001 - reported, not raised
            error = error or str(exc)
        finally:
            self._storage = self._center = self._application = None
        return error

    async def start_application(self, application: Any, scope: Any) -> None:
        """Deliver ``lifespan.startup`` to *application* and wait for its answer."""
        self._inbox = asyncio.Queue()
        self._started = asyncio.Event()
        self._stopped = asyncio.Event()
        self._startup_error = ""
        self._shutdown_error = ""
        self._task = asyncio.create_task(application(scope, self.inner_receive, self.inner_send))
        await self._inbox.put({"type": "lifespan.startup"})
        await self._await_signal(self._started, what="startup")
        if self._startup_error:
            raise RuntimeError(self._startup_error)

    async def stop_application(self) -> None:
        """Deliver ``lifespan.shutdown`` to the application and wait for its answer."""
        task, inbox = self._task, self._inbox
        if task is None or inbox is None:
            return
        try:
            if not task.done():
                await inbox.put({"type": "lifespan.shutdown"})
                await self._await_signal(self._stopped, what="shutdown")
        finally:
            if not task.done():
                task.cancel()
            with contextlib.suppress(BaseException):
                await task
            self._task = self._inbox = None
        if self._shutdown_error:
            raise RuntimeError(self._shutdown_error)

    async def inner_receive(self) -> Any:
        """The application's own receive: only what this layer hands it."""
        inbox = self._inbox
        if inbox is None:
            return {"type": "lifespan.shutdown"}
        return await inbox.get()

    async def inner_send(self, message: Mapping[str, Any]) -> None:
        """Record the application's lifespan answers so startup/shutdown can wait."""
        kind = message["type"]
        if kind == "lifespan.startup.complete":
            self._started.set()
        elif kind == "lifespan.startup.failed":
            self._startup_error = str(message.get("message", ""))
            self._started.set()
        elif kind == "lifespan.shutdown.complete":
            self._stopped.set()
        elif kind == "lifespan.shutdown.failed":
            self._shutdown_error = str(message.get("message", ""))
            self._stopped.set()

    async def _await_signal(self, signal: asyncio.Event, *, what: str) -> None:
        """Wait for *signal*, unless the application ends first."""
        task = self._task
        waiter = asyncio.create_task(signal.wait())
        try:
            if task is None:
                await waiter
            else:
                await asyncio.wait({waiter, task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        if signal.is_set():
            return
        ended = None
        if task is not None and task.done() and not task.cancelled():
            ended = task.exception()
        raise RuntimeError(f"the application ended before its lifespan {what}: {ended!r}")


class Deployment:
    """One llm-center process, assembled from the deployment environment."""

    def __init__(
        self,
        config: LlmCenterConfig,
        storage: PostgresSettings,
        *,
        open_storage: Callable[[], Awaitable[Any]] | None = None,
    ) -> None:
        self._config = config
        self._storage_settings = storage
        self._storage_opener = open_storage

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        open_storage: Callable[[], Awaitable[Any]] | None = None,
    ) -> Deployment:
        """Read the configuration and the storage coordinates once."""
        source = os.environ if env is None else env
        return cls(
            LlmCenterConfig.from_env(source),
            PostgresSettings.from_env(source),
            open_storage=open_storage,
        )

    @property
    def config(self) -> LlmCenterConfig:
        return self._config

    @property
    def storage_settings(self) -> PostgresSettings:
        return self._storage_settings

    async def open_storage(self) -> Any:
        """Open the pool this process owns.

        Async-only on purpose: the pool's warmup is asyncio work, so a
        synchronous twin would run a second event loop and hand connection
        objects across it — exactly what the pool must not do. ``open_storage``
        may be injected (tests, an embedding host) to replace PostgreSQL.
        """
        if self._storage_opener is not None:
            return await self._storage_opener()
        from rhosocial.activerecord.backend.impl.postgres.backend import AsyncPostgresBackend

        settings = self._storage_settings
        return await LlmStorageModule.create(
            lambda: AsyncPostgresBackend(connection_config=settings.connection_config()),
            min_size=settings.pool_min_size,
            max_size=settings.pool_max_size,
            schema=settings.schema_name,
        )

    def build_center(self, storage: Any) -> LlmCenterApp:
        """The assembled application over the pool this process just opened."""
        return LlmCenterApp.build(config=self._config, storage=storage)

    def rest(self) -> StorageLifespan:
        """The REST/SSE/Web surface, with the pool owned by its lifespan."""
        return StorageLifespan(open_storage=self.open_storage, build=self.rest_surface)

    def self_service_mcp(self) -> StorageLifespan:
        """The self-service MCP surface, with the pool owned by its lifespan."""
        return StorageLifespan(
            open_storage=self.open_storage,
            build=self.self_service_surface,
        )

    def rest_surface(self, storage: Any) -> tuple[LlmCenterApp, Any]:
        """The application and its FastAPI shape, built once the pool is open."""
        center = self.build_center(storage)
        return center, center.fastapi()

    def self_service_surface(self, storage: Any) -> tuple[LlmCenterApp, Any]:
        """The application and its self-service MCP transport."""
        center = self.build_center(storage)
        return center, center.self_service_mcp_asgi_app()


def create_app() -> Any:
    """The REST application, for ``uvicorn rhosocial.llm_center.serve:create_app``."""
    return Deployment.from_env().rest()


def create_mcp_asgi() -> Any:
    """The self-service MCP transport, served at the origin root.

    A deployment runs it with
    ``uvicorn rhosocial.llm_center.serve:create_mcp_asgi --factory``; the pool
    opens on startup, so the storage-backed self-service tools answer instead of
    returning 503, and the protected-resource metadata answers at
    ``/.well-known/oauth-protected-resource`` when the deployment has an
    authorization server to discover (``agentplane`` mode; a ``local``
    deployment issues its own tokens and answers 404 there).
    """
    return Deployment.from_env().self_service_mcp()
