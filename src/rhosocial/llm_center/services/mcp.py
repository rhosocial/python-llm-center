# src/rhosocial/llm_center/services/mcp.py

"""MCP client seam, tool discovery, authorization and one bounded tool call.

The center speaks MCP as a *client*: a deployment registers servers, a session
enables some of them, and discovery asks each enabled server for its tools.
Everything here is provider-neutral and typed:

* :class:`AsyncMcpClient` is the narrow seam (``list_tools`` / ``call_tool``);
  :class:`AsyncSdkMcpClient` implements it over the official ``mcp`` SDK for
  stdio, streamable HTTP and SSE, and tests implement it as a fake -- no test
  ever starts a real server.
* :class:`AsyncMcpToolDiscovery` turns advertised tools into unique,
  provider-safe names (``server__tool``) and keeps an unreachable server as an
  unavailable entry instead of failing the whole catalog.
* :class:`McpToolAuthorizer` is the server-side decision of a call: the tool
  must be in its server's whitelist and the caller must present the server's
  required scope. A model's request is never approved implicitly.
* :class:`AsyncMcpToolExecutor` runs one authorized call under a timeout and
  a result budget, mapping every failure to a typed ``ToolOutcome`` instead of
  an exception the conversation would lose.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, Protocol, runtime_checkable

import httpx
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent
from rhosocial.agentplane.assist import (
    ToolBudget,
    ToolCall,
    ToolOutcome,
    ToolSpec,
)

from ..contracts.errors import InvalidRequest
from ..contracts.mcp import (
    McpCallResult,
    McpDiscoveredTool,
    McpServerAvailability,
    McpServerRegistration,
    McpServerRegistry,
    McpServerTools,
    McpToolCatalog,
    McpToolDeclaration,
    McpToolNaming,
    McpTransport,
)


@runtime_checkable
class AsyncMcpClient(Protocol):
    """One MCP server as a client sees it: tools in, one call out."""

    async def list_tools(self) -> tuple[McpToolDeclaration, ...]: ...

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
    ) -> McpCallResult: ...


@runtime_checkable
class AsyncMcpClientFactory(Protocol):
    """Builds a client for one registration; tests replace it with a fake."""

    def client(self, server: McpServerRegistration) -> AsyncMcpClient: ...


class AsyncSdkMcpClient:
    """One registered server reached through the official ``mcp`` SDK.

    A connection is opened per operation and closed when it finishes: the
    Playground calls a server for a listing or one tool run, never for a
    long-lived subscription, so no session is cached across requests. Secrets
    are read from the process environment by their registered names at
    connection time and never stored on the registration.
    """

    def __init__(
        self,
        server: McpServerRegistration,
        *,
        environ: Mapping[str, str] | None = None,
        read_timeout_seconds: float = 30.0,
    ) -> None:
        self._server = server
        self._environ = os.environ if environ is None else environ
        self._read_timeout_seconds = read_timeout_seconds

    @property
    def server(self) -> McpServerRegistration:
        return self._server

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[ClientSession]:
        """An initialized session of this server, closed on exit."""
        if self._server.transport is McpTransport.STDIO:
            parameters = StdioServerParameters(
                command=self._server.command,
                args=list(self._server.args),
                env=self._server.child_env(self._environ),
            )
            async with stdio_client(parameters) as (read, write):
                async with ClientSession(
                    read, write, read_timeout_seconds=self._read_timeout_seconds
                ) as session:
                    await session.initialize()
                    yield session
            return
        headers = self.headers()
        if self._server.transport is McpTransport.SSE:
            async with sse_client(self._server.url, headers=headers) as (read, write):
                async with ClientSession(
                    read, write, read_timeout_seconds=self._read_timeout_seconds
                ) as session:
                    await session.initialize()
                    yield session
            return
        async with httpx.AsyncClient(headers=headers) as http_client:
            async with streamable_http_client(self._server.url, http_client=http_client) as (
                read,
                write,
            ):
                async with ClientSession(
                    read, write, read_timeout_seconds=self._read_timeout_seconds
                ) as session:
                    await session.initialize()
                    yield session

    def headers(self) -> dict[str, str]:
        """The bearer header of an HTTP server, when its env var is set."""
        token = self._server.authorization_token(self._environ)
        return {} if token is None else {"Authorization": f"Bearer {token}"}

    async def list_tools(self) -> tuple[McpToolDeclaration, ...]:
        async with self.connect() as session:
            result = await session.list_tools()
        return tuple(
            McpToolDeclaration(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema or {}),
            )
            for tool in result.tools
        )

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
    ) -> McpCallResult:
        async with self.connect() as session:
            result = await session.call_tool(name, dict(arguments))
        return self.projected(result)

    @classmethod
    def projected(cls, result: CallToolResult) -> McpCallResult:
        """One SDK result as text plus the server's own error flag."""
        texts = [
            block.text for block in result.content if isinstance(block, TextContent) and block.text
        ]
        structured = result.structured_content
        content = "\n".join(texts)
        if not content and structured is not None:
            content = json.dumps(structured, ensure_ascii=False)
        return McpCallResult(
            content=content,
            is_error=bool(result.is_error),
            structured=None if structured is None else dict(structured),
        )


class AsyncSdkMcpClientFactory:
    """The deployment factory: every registration becomes an SDK client."""

    def __init__(self, *, environ: Mapping[str, str] | None = None) -> None:
        self._environ = environ

    def client(self, server: McpServerRegistration) -> AsyncMcpClient:
        return AsyncSdkMcpClient(server, environ=self._environ)


class AsyncMcpToolDiscovery:
    """Discover a selection of registered servers and route calls back to them.

    Discovery is per selection, never global: the catalog it returns is the
    enabled servers of one session, with unique qualified names. A server that
    raises (missing command, refused connection, bad handshake) becomes an
    unavailable entry carrying a bounded one-line reason; the other servers
    stay usable.
    """

    DISCOVERY_TIMEOUT_SECONDS = 5.0
    MAX_ERROR_CHARS = 300

    def __init__(
        self,
        registry: McpServerRegistry,
        clients: AsyncMcpClientFactory,
        *,
        discovery_timeout_seconds: float = DISCOVERY_TIMEOUT_SECONDS,
    ) -> None:
        self._registry = registry
        self._clients = clients
        self._discovery_timeout_seconds = discovery_timeout_seconds

    @property
    def registry(self) -> McpServerRegistry:
        return self._registry

    def select(self, servers: Sequence[str] | None = None) -> tuple[McpServerRegistration, ...]:
        """The enabled registrations of *servers* (all enabled ones by default)."""
        enabled = self._registry.enabled()
        if servers is None:
            return enabled
        wanted = set(servers)
        return tuple(server for server in enabled if server.name in wanted)

    async def discover(self, *, servers: Sequence[str] | None = None) -> McpToolCatalog:
        """List the tools of the selected servers, degrading per server."""
        naming = McpToolNaming()
        entries: list[McpServerTools] = []
        for server in self.select(servers):
            entries.append(await self.discover_server(server, naming))
        return McpToolCatalog(servers=tuple(entries))

    async def discover_server(
        self,
        server: McpServerRegistration,
        naming: McpToolNaming,
    ) -> McpServerTools:
        """One server's tools under unique names, or its bounded failure."""
        if not server.enabled:
            return McpServerTools(
                server=server,
                availability=McpServerAvailability.DISABLED,
            )
        try:
            declarations = await asyncio.wait_for(
                self._clients.client(server).list_tools(),
                self._discovery_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - one server must not hide the others
            return McpServerTools(
                server=server,
                availability=McpServerAvailability.UNAVAILABLE,
                error=self.describe(exc),
            )
        return McpServerTools(
            server=server,
            tools=tuple(
                self.discovered(server, declaration, naming) for declaration in declarations
            ),
        )

    @classmethod
    def discovered(
        cls,
        server: McpServerRegistration,
        declaration: McpToolDeclaration,
        naming: McpToolNaming,
    ) -> McpDiscoveredTool:
        """One advertised tool mapped to its qualified, provider-safe name."""
        return McpDiscoveredTool(
            server=server.name,
            tool=declaration.name,
            name=naming.allocate(server.name, declaration.name),
            description=declaration.description,
            input_schema=declaration.input_schema,
            required_scope=server.required_scope,
        )

    @classmethod
    def describe(cls, exc: BaseException) -> str:
        """A bounded one-line reason; never a stack trace or a secret."""
        detail = " ".join(f"{type(exc).__name__}: {exc}".split())
        return detail[: cls.MAX_ERROR_CHARS]

    async def call(
        self,
        tool: McpDiscoveredTool,
        arguments: Mapping[str, Any],
    ) -> McpCallResult:
        """Run one discovered tool on its server."""
        server = self._registry.by_name(tool.server)
        if server is None or not server.enabled:
            raise InvalidRequest(
                "the MCP server of this tool is not available",
                details={"server": tool.server, "tool": tool.tool},
            )
        return await self._clients.client(server).call_tool(tool.tool, arguments)


class McpToolAuthorizer:
    """The application's call decision, never the model's.

    ``ToolRegistry`` already enforces the spec's ``required_scope``; this
    authorizer adds the server rules: the server must be enabled and reachable
    and the raw tool must be on its whitelist. An empty whitelist therefore
    authorizes nothing.
    """

    def __init__(self, catalog: McpToolCatalog) -> None:
        self._catalog = catalog

    @property
    def catalog(self) -> McpToolCatalog:
        return self._catalog

    def permits(
        self,
        spec: ToolSpec,
        *,
        subject: str,
        scopes: frozenset[str],
    ) -> bool:
        discovered = self._catalog.lookup(spec.name)
        if discovered is None:
            return False
        entry = self._catalog.server(discovered.server)
        if entry is None or not entry.usable:
            return False
        if discovered.tool not in entry.server.allowed_tools:
            return False
        required = entry.server.required_scope
        return not required or required in scopes


class AsyncMcpToolExecutor:
    """Run one tool call under a timeout and a result budget.

    Every failure becomes a typed outcome: a refused call stays ``refused``
    (the server-side decision), a timeout or transport error is ``error`` with
    a bounded message, and a successful result is truncated to the budget with
    an explicit marker. The conversation always gets a result to show.
    """

    DEFAULT_TIMEOUT_SECONDS = 30.0

    def __init__(
        self,
        discovery: AsyncMcpToolDiscovery,
        catalog: McpToolCatalog,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        budget: ToolBudget | None = None,
    ) -> None:
        self._discovery = discovery
        self._catalog = catalog
        self._timeout_seconds = timeout_seconds
        self._budget = budget or ToolBudget()

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def budget(self) -> ToolBudget:
        return self._budget

    async def execute(self, call: ToolCall, *, authorized: bool) -> ToolOutcome:
        """One call: refused, failed or bounded success."""
        if not authorized:
            return ToolOutcome.refused(f"tool {call.name} is not allowed for this caller")
        tool = self._catalog.lookup(call.name)
        if tool is None:
            return ToolOutcome.refused(f"tool {call.name} is not in this session's catalog")
        try:
            result = await asyncio.wait_for(
                self._discovery.call(tool, call.arguments),
                self._timeout_seconds,
            )
        except TimeoutError:
            return ToolOutcome.failed(
                f"tool {call.name} timed out after {self._timeout_seconds:g}s"
            )
        except Exception as exc:  # noqa: BLE001 - a failed tool is a result, not a crash
            return ToolOutcome.failed(
                AsyncMcpToolDiscovery.describe(exc) or f"tool {call.name} failed"
            )
        content = self._budget.bound(result.content)
        if result.failed:
            return ToolOutcome.failed(content or "the tool reported an error", content=content)
        data = {} if result.structured is None else {"structured": result.structured}
        return ToolOutcome.ok(content, data=data)
