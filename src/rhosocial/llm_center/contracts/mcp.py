# src/rhosocial/llm_center/contracts/mcp.py

"""Typed MCP server registration, discovered tool catalogs and session selections.

MCP servers are *deployment* configuration, not stored state: a registration
says where a server lives (a stdio command or an HTTP endpoint), whether it is
enabled, which of its tools may ever be called and which scope a caller needs.
Secrets never travel through this contract as values -- a registration only
names environment variables (``env`` for a stdio child, ``authorization_env``
for a bearer header); the deployment's environment holds the value, and
nothing of it is ever written to the database or a page.

Discovery turns what a server advertises into names a model provider accepts:
``server__tool``, sanitized to the provider-safe alphabet, bounded to 64
characters and made unique per catalog. A server that cannot be reached is
kept in the catalog as an unavailable entry instead of failing the whole
discovery, so one broken registration never hides the others.

The session selection is the stored state of "this conversation enabled these
servers": one row per ``(session, kind, tool_id)``, owner-scoped like every
other Playground row.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from rhosocial.agentplane.assist import ToolSpec

#: Server names are stable ids: they prefix every qualified tool name.
MCP_SERVER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
#: Environment variable names (never values) a registration may reference.
ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class McpTransport(str, Enum):
    """How a registered server is reached."""

    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable_http"
    SSE = "sse"

    @property
    def remote(self) -> bool:
        """Whether the transport is an HTTP endpoint instead of a subprocess."""
        return self is not McpTransport.STDIO


class McpServerRegistration(BaseModel):
    """One deployment-declared MCP server.

    ``env`` and ``authorization_env`` are environment variable *names*: the
    stdio child inherits the named variables, and an HTTP transport sends the
    named variable's value as its bearer token. No secret value is ever part of
    this model, so serializing it (a page, a log line, the config dump) cannot
    leak one. ``allowed_tools`` is the authorization whitelist of the server
    (empty means no tool may be called) and ``required_scope`` the scope a
    caller must present besides chat invoke.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=MCP_SERVER_NAME_PATTERN.pattern)
    transport: McpTransport = McpTransport.STDIO
    enabled: bool = True
    command: str = Field(default="", max_length=500)
    args: tuple[str, ...] = ()
    url: str = Field(default="", max_length=2048)
    env: tuple[str, ...] = ()
    authorization_env: str = Field(default="", max_length=200)
    allowed_tools: tuple[str, ...] = ()
    required_scope: str = Field(default="", max_length=200)

    @field_validator("env")
    @classmethod
    def validate_env_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for name in value:
            if not ENV_NAME_PATTERN.match(name):
                raise ValueError(f"env entries must be environment variable names, got {name!r}")
        if len(set(value)) != len(value):
            raise ValueError("env names must be unique")
        return value

    @field_validator("authorization_env")
    @classmethod
    def validate_authorization_env(cls, value: str) -> str:
        name = value.strip()
        if name and not ENV_NAME_PATTERN.match(name):
            raise ValueError("authorization_env must be an environment variable name")
        return name

    @field_validator("args", "allowed_tools")
    @classmethod
    def stripped_entries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        entries = tuple(item.strip() for item in value)
        if any(not item for item in entries):
            raise ValueError("entries must be non-empty strings")
        if len(set(entries)) != len(entries):
            raise ValueError("entries must be unique")
        return entries

    @model_validator(mode="after")
    def validate_transport(self) -> McpServerRegistration:
        if not self.transport.remote:
            if not self.command.strip():
                raise ValueError("a stdio server needs a command")
            if self.url:
                raise ValueError("a stdio server has no url")
        else:
            if self.command or self.args:
                raise ValueError("an HTTP server has no command or args")
            parts = urlsplit(self.url)
            if parts.scheme not in {"http", "https"} or not parts.hostname:
                raise ValueError("an HTTP server needs an absolute http(s) url")
            if parts.username is not None or parts.password is not None:
                raise ValueError("the server url must not carry userinfo")
        return self

    def child_env(self, environ: Mapping[str, str]) -> dict[str, str]:
        """The environment of a stdio child: only the named variables that exist."""
        return {name: environ[name] for name in self.env if name in environ}

    def authorization_token(self, environ: Mapping[str, str]) -> str | None:
        """The bearer token of an HTTP server, read from its named variable."""
        if not self.authorization_env:
            return None
        return environ.get(self.authorization_env) or None


class McpServerRegistry(BaseModel):
    """The deployment's registered servers, in declaration order.

    Parsed from one JSON document (the ``LLM_CENTER_PLAYGROUND_MCP_SERVERS``
    environment variable): a list of server objects with the fields of
    :class:`McpServerRegistration`. Duplicate names are refused -- the name is
    the prefix of every tool the server contributes.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    servers: tuple[McpServerRegistration, ...] = ()

    @model_validator(mode="after")
    def validate_unique_names(self) -> McpServerRegistry:
        names = [server.name for server in self.servers]
        if len(set(names)) != len(names):
            raise ValueError("MCP server names must be unique")
        return self

    @classmethod
    def parse(cls, raw: str | Sequence[Mapping[str, Any]]) -> McpServerRegistry:
        """Read a JSON document (or already-decoded list) of registrations."""
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return cls()
            decoded: object = json.loads(text)
        else:
            decoded = list(raw)
        if not isinstance(decoded, list):
            raise ValueError("MCP server registration must be a JSON array")
        return cls(servers=tuple(McpServerRegistration.model_validate(item) for item in decoded))

    def enabled(self) -> tuple[McpServerRegistration, ...]:
        """The servers a deployment turned on."""
        return tuple(server for server in self.servers if server.enabled)

    def by_name(self, name: str) -> McpServerRegistration | None:
        """One registration by its stable name, or ``None``."""
        return next((server for server in self.servers if server.name == name), None)

    def names(self) -> tuple[str, ...]:
        return tuple(server.name for server in self.servers)


class McpToolDeclaration(BaseModel):
    """One tool exactly as a server advertises it (untrusted server data)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=4000)
    input_schema: dict[str, Any] = Field(default_factory=dict)


class McpCallResult(BaseModel):
    """One ``call_tool`` outcome, already projected to text.

    ``is_error`` is the server's own flag (the tool ran and failed); a
    transport failure is an exception instead, which the caller turns into a
    typed outcome.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str = ""
    is_error: bool = False
    structured: dict[str, Any] | None = None

    @property
    def failed(self) -> bool:
        return self.is_error


class McpServerAvailability(str, Enum):
    """What discovery knows about one registered server."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    DISABLED = "disabled"


class McpDiscoveredTool(BaseModel):
    """One advertised tool under its provider-safe, catalog-unique name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    server: str
    tool: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    required_scope: str = ""

    def spec(self) -> ToolSpec:
        """The assist declaration the model sees and the authorizer checks."""
        return ToolSpec(
            name=self.name,
            description=self.description or f"MCP tool {self.tool} of {self.server}",
            schema=self.input_schema or {"type": "object", "properties": {}},
            required_scope=self.required_scope or None,
        )


class McpServerTools(BaseModel):
    """One server's discovery result: its registration, state and tools."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    server: McpServerRegistration
    availability: McpServerAvailability = McpServerAvailability.AVAILABLE
    error: str = Field(default="", max_length=500)
    tools: tuple[McpDiscoveredTool, ...] = ()

    @property
    def name(self) -> str:
        return self.server.name

    @property
    def usable(self) -> bool:
        """Whether calls may be attempted: enabled and reachable."""
        return self.server.enabled and self.availability is McpServerAvailability.AVAILABLE

    def tool(self, raw_name: str) -> McpDiscoveredTool | None:
        return next((item for item in self.tools if item.tool == raw_name), None)


class McpToolCatalog(BaseModel):
    """Every discovered server of one selection, with the qualified tools.

    The catalog is the one lookup from a qualified tool name back to the
    server and the raw tool it came from, so an execution never guesses.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    servers: tuple[McpServerTools, ...] = ()

    @property
    def tools(self) -> tuple[McpDiscoveredTool, ...]:
        return tuple(tool for entry in self.servers for tool in entry.tools)

    @property
    def specs(self) -> dict[str, ToolSpec]:
        """The assist declarations keyed by qualified name."""
        return {tool.name: tool.spec() for tool in self.tools}

    @property
    def empty(self) -> bool:
        return not self.tools

    def lookup(self, qualified_name: str) -> McpDiscoveredTool | None:
        """The discovered tool behind one qualified name, or ``None``."""
        return next((tool for tool in self.tools if tool.name == qualified_name), None)

    def server(self, name: str) -> McpServerTools | None:
        """One server entry by its registration name, or ``None``."""
        return next((entry for entry in self.servers if entry.name == name), None)


class McpToolNaming:
    """Allocate provider-safe, unique qualified names for discovered tools.

    One instance is the allocator of one catalog: ``allocate`` remembers the
    names it handed out, so a later collision (two servers whose sanitized
    names coincide, or one server advertising the same tool twice) gets a
    numeric suffix instead of overwriting the earlier declaration.
    """

    MAX_LENGTH = 64
    SEPARATOR = "__"
    FALLBACK = "tool"
    DIGEST_LENGTH = 7
    INVALID = re.compile(r"[^A-Za-z0-9_-]+")

    def __init__(self) -> None:
        self._used: set[str] = set()

    @classmethod
    def sanitize(cls, value: str) -> str:
        """Keep the provider-safe alphabet, collapse runs, never empty."""
        cleaned = cls.INVALID.sub("_", value.strip())
        return cleaned or cls.FALLBACK

    @classmethod
    def base(cls, server: str, tool: str) -> str:
        """The preferred name: ``server__tool``, bounded with a stable digest."""
        joined = f"{cls.sanitize(server)}{cls.SEPARATOR}{cls.sanitize(tool)}"
        if len(joined) <= cls.MAX_LENGTH:
            return joined
        digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[: cls.DIGEST_LENGTH]
        keep = cls.MAX_LENGTH - cls.DIGEST_LENGTH - 1
        return f"{joined[:keep]}_{digest}"

    def allocate(self, server: str, tool: str) -> str:
        """The next unique qualified name for one advertised tool."""
        base = self.base(server, tool)
        candidate = base
        counter = 2
        while candidate in self._used:
            suffix = f"_{counter}"
            candidate = f"{base[: self.MAX_LENGTH - len(suffix)]}{suffix}"
            counter += 1
        self._used.add(candidate)
        return candidate


class PlaygroundToolKind(str, Enum):
    """What a session-enabled tool id refers to: an MCP server or a skill."""

    MCP = "mcp"
    SKILL = "skill"


class PlaygroundToolSelection(BaseModel):
    """One tool a form asks to enable (or disable) in a session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: PlaygroundToolKind = PlaygroundToolKind.MCP
    tool_id: str = Field(min_length=1, max_length=64)

    @classmethod
    def mcp(cls, server: str) -> PlaygroundToolSelection:
        return cls(kind=PlaygroundToolKind.MCP, tool_id=server)


class PlaygroundSessionTool(BaseModel):
    """One stored ``llm_playground_session_tools`` row of an owner session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str = Field(min_length=1, max_length=36)
    kind: PlaygroundToolKind
    tool_id: str = Field(min_length=1, max_length=64)
    created_at: datetime

    @property
    def selection(self) -> PlaygroundToolSelection:
        return PlaygroundToolSelection(kind=self.kind, tool_id=self.tool_id)


class PlaygroundSessionToolSet(BaseModel):
    """Every tool enabled in one session, oldest first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str = Field(min_length=1, max_length=36)
    tools: tuple[PlaygroundSessionTool, ...] = ()

    def mcp_servers(self) -> tuple[str, ...]:
        """The enabled MCP server names, in stored order."""
        return tuple(tool.tool_id for tool in self.tools if tool.kind is PlaygroundToolKind.MCP)

    def has(self, kind: PlaygroundToolKind, tool_id: str) -> bool:
        return any(tool.kind is kind and tool.tool_id == tool_id for tool in self.tools)

    def ids(self, kind: PlaygroundToolKind) -> tuple[str, ...]:
        return tuple(tool.tool_id for tool in self.tools if tool.kind is kind)
