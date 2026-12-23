# tests/test_playground_mcp.py

"""Playground MCP: migration 18, session tool selections, discovery and calls.

Every MCP server is a fake client -- no test starts a real server or opens a
socket. The tool loop is exercised with a scripted chat provider, so a tool
call, a second model round, a refusal, a timeout and a truncated result are
deterministic.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import (
    ToolResultPart,
    ToolState,
)
from rhosocial.agentplane.errors import NotFound, StateConflict
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.errors import InvalidRequest
from rhosocial.llm_center.contracts.mcp import (
    McpCallResult,
    McpServerRegistration,
    McpServerRegistry,
    McpToolDeclaration,
    McpToolNaming,
    PlaygroundToolKind,
    PlaygroundToolSelection,
)
from rhosocial.llm_center.contracts.playground import PlaygroundSessionCreate
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.mcp import AsyncMcpToolDiscovery
from rhosocial.llm_center.services.playground import AsyncPlaygroundService
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.playground import (
    AsyncPlaygroundRepository,
    AsyncPlaygroundSessionToolRepository,
)
from rhosocial.llm_center.storage.records import AsyncPlaygroundSessionToolRecord
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")


# ---- fakes ------------------------------------------------------------------


class FakeMcpClient:
    """A registered MCP server that answers from memory and records calls."""

    def __init__(
        self,
        tools: tuple[McpToolDeclaration, ...] = (),
        *,
        result: McpCallResult | None = None,
        list_error: Exception | None = None,
        call_error: Exception | None = None,
        list_delay: float = 0.0,
        call_delay: float = 0.0,
    ) -> None:
        self.tools = tools
        self.result = result or McpCallResult(content="tool output")
        self.list_error = list_error
        self.call_error = call_error
        self.list_delay = list_delay
        self.call_delay = call_delay
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def list_tools(self) -> tuple[McpToolDeclaration, ...]:
        if self.list_delay:
            await asyncio.sleep(self.list_delay)
        if self.list_error is not None:
            raise self.list_error
        return self.tools

    async def call_tool(self, name: str, arguments: dict[str, object]) -> McpCallResult:
        self.calls.append((name, dict(arguments)))
        if self.call_delay:
            await asyncio.sleep(self.call_delay)
        if self.call_error is not None:
            raise self.call_error
        return self.result


class FakeMcpFactory:
    """The test replacement of the SDK factory: one fake per server name."""

    def __init__(self, clients: dict[str, FakeMcpClient | Exception]) -> None:
        self.clients = clients
        self.requested: list[str] = []

    def client(self, server: McpServerRegistration) -> FakeMcpClient:
        self.requested.append(server.name)
        value = self.clients[server.name]
        if isinstance(value, Exception):
            raise value
        return value


class ScriptedChatProvider:
    """A chat provider that answers from a script and records its calls."""

    def __init__(self, replies: list[chat_contracts.AssistantMessage]) -> None:
        self.replies = list(replies)
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        reply = (
            self.replies.pop(0)
            if self.replies
            else chat_contracts.AssistantMessage(content=(chat_contracts.TextPart(text="done"),))
        )
        return ProviderReply(
            message=reply,
            finish_reason="stop",
            usage=chat_contracts.Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        yield ProviderTextDelta(text="streamed")
        yield ProviderFinished(finish_reason="stop")


class RecordingChatProvider(ScriptedChatProvider):
    """The Web fixture: never scripted, only records what it was asked."""

    def __init__(self) -> None:
        super().__init__([])


def tool_reply(
    name: str,
    arguments: dict[str, object],
    *,
    call_id: str = "call-1",
) -> chat_contracts.AssistantMessage:
    return chat_contracts.AssistantMessage(
        tool_calls=(chat_contracts.ToolCall(id=call_id, name=name, arguments=arguments),)
    )


def answer(text: str) -> chat_contracts.AssistantMessage:
    return chat_contracts.AssistantMessage(content=(chat_contracts.TextPart(text=text),))


def declaration(name: str = "forecast", **overrides: object) -> McpToolDeclaration:
    data: dict[str, object] = {
        "name": name,
        "description": f"The {name} tool",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
    data.update(overrides)
    return McpToolDeclaration.model_validate(data)


def registration(name: str = "weather", **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "name": name,
        "command": "fake-mcp-server",
        "allowed_tools": ["forecast"],
    }
    data.update(overrides)
    return data


def registry(*servers: dict[str, object]) -> McpServerRegistry:
    return McpServerRegistry.parse(json.dumps(list(servers)))


def chat_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )


# ---- fixtures ---------------------------------------------------------------


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "mcp.db"))),
        schema=None,
    )
    try:
        await module.provision()
        yield module
    finally:
        await module.close()


def make_service(
    storage: LlmStorageModule,
    provider: ScriptedChatProvider,
    *,
    servers: McpServerRegistry | None = None,
    factory: FakeMcpFactory | None = None,
    tool_result_chars: int = 8000,
    tool_timeout_seconds: float = 30.0,
) -> AsyncPlaygroundService:
    discovery = (
        None
        if servers is None
        else AsyncMcpToolDiscovery(
            servers,
            factory or FakeMcpFactory({}),
            discovery_timeout_seconds=0.05,
        )
    )
    return AsyncPlaygroundService(
        AsyncPlaygroundRepository(storage),
        AsyncChatService(chat_config().catalog(), provider),
        tools=AsyncPlaygroundSessionToolRepository(storage),
        mcp=discovery,
        tool_result_chars=tool_result_chars,
        tool_timeout_seconds=tool_timeout_seconds,
    )


# ---- registration -----------------------------------------------------------


def test_registry_parses_the_deployment_document() -> None:
    raw = json.dumps(
        [
            {
                "name": "github",
                "command": "npx",
                "args": ["-y", "server-github"],
                "env": ["GITHUB_TOKEN"],
                "allowed_tools": ["search_repositories"],
                "required_scope": "llm.chat:invoke",
            },
            {
                "name": "docs",
                "transport": "streamable_http",
                "url": "https://mcp.example.test/mcp",
                "enabled": False,
                "authorization_env": "DOCS_MCP_TOKEN",
            },
        ]
    )
    parsed = McpServerRegistry.parse(raw)
    assert parsed.names() == ("github", "docs")
    assert [server.name for server in parsed.enabled()] == ["github"]
    docs = parsed.by_name("docs")
    assert docs is not None
    assert docs.authorization_env == "DOCS_MCP_TOKEN"
    assert parsed.by_name("missing") is None
    # The registration carries names, never values.
    assert "GITHUB_TOKEN" in parsed.model_dump_json()
    assert "Bearer" not in parsed.model_dump_json()


def test_registry_comes_from_the_environment() -> None:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_PLAYGROUND_MCP_SERVERS": json.dumps(
                [registration("weather"), registration("docs", enabled=False)]
            )
        }
    )
    assert config.playground_mcp_servers.names() == ("weather", "docs")
    assert LlmCenterConfig.from_env({}).playground_mcp_servers.servers == ()


def test_registration_refuses_mismatched_transports() -> None:
    with pytest.raises(ValidationError):
        McpServerRegistry.parse(json.dumps([{"name": "no-command"}]))
    with pytest.raises(ValidationError):
        McpServerRegistry.parse(json.dumps([{"name": "no-url", "transport": "sse"}]))
    with pytest.raises(ValidationError):
        McpServerRegistry.parse(
            json.dumps(
                [
                    {
                        "name": "userinfo",
                        "transport": "sse",
                        "url": "https://user:pass@mcp.example.test/sse",
                    }
                ]
            )
        )
    with pytest.raises(ValidationError):
        McpServerRegistry.parse(json.dumps([registration("dup"), registration("dup")]))
    with pytest.raises(ValidationError):
        McpServerRegistry.parse(json.dumps([registration(env=["not a name"])]))


def test_child_environment_reads_only_named_variables() -> None:
    server = McpServerRegistry.parse(json.dumps([registration(env=["TOKEN", "MISSING"])])).servers[
        0
    ]
    assert server.child_env({"TOKEN": "secret", "OTHER": "x"}) == {"TOKEN": "secret"}
    remote = McpServerRegistry.parse(
        json.dumps(
            [
                {
                    "name": "docs",
                    "transport": "sse",
                    "url": "https://mcp.example.test/sse",
                    "authorization_env": "DOCS_TOKEN",
                }
            ]
        )
    ).servers[0]
    assert remote.authorization_token({"DOCS_TOKEN": "secret"}) == "secret"
    assert remote.authorization_token({}) is None
    assert "secret" not in remote.model_dump_json()


# ---- naming -----------------------------------------------------------------


def test_naming_sanitizes_bounds_and_deconflicts() -> None:
    naming = McpToolNaming()
    assert naming.allocate("a.b", "search.repos") == "a_b__search_repos"
    assert naming.allocate("a_b", "search.repos") == "a_b__search_repos_2"
    long_name = naming.allocate("server", "x" * 200)
    assert len(long_name) == McpToolNaming.MAX_LENGTH
    assert long_name.startswith("server__")
    assert McpToolNaming.sanitize("   ") == McpToolNaming.FALLBACK


# ---- migration 18 -----------------------------------------------------------


async def test_migration_eighteen_creates_the_session_tools_table(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m18.db"))),
        schema=None,
    )
    try:
        assert await module.migrate() == tuple(range(1, 21))
        async with module.connection() as backend:
            assert await backend.introspector.table_exists("llm_playground_session_tools")
            await backend.execute('DROP TABLE "llm_playground_session_tools"')
            await backend.execute('DELETE FROM "llm_schema_migrations" WHERE "version" = 18')
            backend.introspector.clear_cache()
        assert await module.migrate() == (18,)
        assert await module.migrate() == ()
    finally:
        await module.close()


# ---- session selections -----------------------------------------------------


async def test_session_tools_round_trip_and_keep_other_kinds(
    storage: LlmStorageModule,
) -> None:
    sessions = AsyncPlaygroundRepository(storage)
    tools = AsyncPlaygroundSessionToolRepository(storage)
    created = await sessions.create(OWNER, PlaygroundSessionCreate(title="tools"))

    first = await tools.enable(created.id, OWNER, PlaygroundToolSelection.mcp("weather"))
    again = await tools.enable(created.id, OWNER, PlaygroundToolSelection.mcp("weather"))
    assert again.created_at == first.created_at

    await tools.enable(
        created.id,
        OWNER,
        PlaygroundToolSelection(kind=PlaygroundToolKind.SKILL, tool_id="summarize"),
    )
    selected = await tools.replace(created.id, OWNER, PlaygroundToolKind.MCP, ["weather", "github"])
    assert set(selected.mcp_servers()) == {"weather", "github"}
    assert selected.ids(PlaygroundToolKind.SKILL) == ("summarize",)

    selected = await tools.replace(created.id, OWNER, PlaygroundToolKind.MCP, ["github"])
    assert selected.mcp_servers() == ("github",)
    assert selected.ids(PlaygroundToolKind.SKILL) == ("summarize",)
    assert await tools.disable(created.id, OWNER, PlaygroundToolSelection.mcp("github"))
    assert not await tools.disable(created.id, OWNER, PlaygroundToolSelection.mcp("github"))


async def test_session_tools_are_owner_scoped(storage: LlmStorageModule) -> None:
    sessions = AsyncPlaygroundRepository(storage)
    tools = AsyncPlaygroundSessionToolRepository(storage)
    created = await sessions.create(OWNER, PlaygroundSessionCreate())
    await tools.enable(created.id, OWNER, PlaygroundToolSelection.mcp("weather"))

    with pytest.raises(NotFound):
        await tools.list(created.id, OTHER)
    with pytest.raises(NotFound):
        await tools.enable(created.id, OTHER, PlaygroundToolSelection.mcp("weather"))
    with pytest.raises(NotFound):
        await tools.replace(created.id, OTHER, PlaygroundToolKind.MCP, [])
    assert (await tools.list(created.id, OWNER)).mcp_servers() == ("weather",)


async def test_session_tools_refuse_an_archived_session(storage: LlmStorageModule) -> None:
    sessions = AsyncPlaygroundRepository(storage)
    tools = AsyncPlaygroundSessionToolRepository(storage)
    created = await sessions.create(OWNER, PlaygroundSessionCreate())
    await sessions.archive(created.id, OWNER)
    with pytest.raises(StateConflict):
        await tools.replace(created.id, OWNER, PlaygroundToolKind.MCP, ["weather"])


async def test_deleting_the_session_deletes_its_tool_rows(storage: LlmStorageModule) -> None:
    sessions = AsyncPlaygroundRepository(storage)
    tools = AsyncPlaygroundSessionToolRepository(storage)
    created = await sessions.create(OWNER, PlaygroundSessionCreate())
    await tools.enable(created.id, OWNER, PlaygroundToolSelection.mcp("weather"))
    assert await sessions.delete(created.id, OWNER)
    async with storage.connection():
        assert await AsyncPlaygroundSessionToolRecord.query().count() == 0


# ---- discovery --------------------------------------------------------------


async def test_discovery_maps_tools_to_assist_specs() -> None:
    servers = registry(registration(allowed_tools=["forecast"]))
    factory = FakeMcpFactory({"weather": FakeMcpClient((declaration(),))})
    catalog = await AsyncMcpToolDiscovery(servers, factory).discover()

    assert [tool.name for tool in catalog.tools] == ["weather__forecast"]
    spec = catalog.specs["weather__forecast"]
    assert spec.description == "The forecast tool"
    assert spec.schema["properties"]["city"]["type"] == "string"
    assert catalog.lookup("weather__forecast").tool == "forecast"
    assert catalog.server("weather").usable


async def test_discovery_only_lists_the_selected_servers() -> None:
    servers = registry(registration("weather"), registration("docs", enabled=False))
    factory = FakeMcpFactory({"weather": FakeMcpClient((declaration(),))})
    discovery = AsyncMcpToolDiscovery(servers, factory)

    catalog = await discovery.discover()
    assert factory.requested == ["weather"]
    assert [entry.name for entry in catalog.servers] == ["weather"]

    await discovery.discover(servers=["docs"])
    # A disabled registration is never contacted, even when it is named.
    assert factory.requested == ["weather"]


async def test_discovery_deconflicts_names_across_servers() -> None:
    servers = registry(registration("weather", allowed_tools=["city.forecast", "city_forecast"]))
    factory = FakeMcpFactory(
        {"weather": FakeMcpClient((declaration("city.forecast"), declaration("city_forecast")))}
    )
    catalog = await AsyncMcpToolDiscovery(servers, factory).discover()
    assert [tool.name for tool in catalog.tools] == [
        "weather__city_forecast",
        "weather__city_forecast_2",
    ]
    assert catalog.lookup("weather__city_forecast").tool == "city.forecast"
    assert catalog.lookup("weather__city_forecast_2").tool == "city_forecast"


async def test_unavailable_server_degrades_the_catalog() -> None:
    servers = registry(registration("broken"), registration("weather"))
    factory = FakeMcpFactory(
        {
            "broken": RuntimeError("connection refused " + "x" * 1000),
            "weather": FakeMcpClient((declaration(),)),
        }
    )
    catalog = await AsyncMcpToolDiscovery(servers, factory).discover()

    broken = catalog.server("broken")
    assert broken is not None
    assert broken.availability.value == "unavailable"
    assert not broken.usable
    assert len(broken.error) <= AsyncMcpToolDiscovery.MAX_ERROR_CHARS
    assert [tool.name for tool in catalog.tools] == ["weather__forecast"]


async def test_discovery_timeout_marks_the_server_unavailable() -> None:
    servers = registry(registration("slow"))
    factory = FakeMcpFactory({"slow": FakeMcpClient(list_delay=0.5)})
    discovery = AsyncMcpToolDiscovery(servers, factory, discovery_timeout_seconds=0.01)
    catalog = await discovery.discover()
    assert catalog.server("slow").availability.value == "unavailable"
    assert "TimeoutError" in catalog.server("slow").error


# ---- tool catalog injection -------------------------------------------------


async def test_send_declares_the_enabled_tools(storage: LlmStorageModule) -> None:
    servers = registry(registration())
    factory = FakeMcpFactory({"weather": FakeMcpClient((declaration(),))})
    provider = ScriptedChatProvider([answer("ok")])
    service = make_service(storage, provider, servers=servers, factory=factory)
    created = await service.create(OWNER, PlaygroundSessionCreate())

    await service.update_session_tools(created.id, OWNER, ["weather"])
    await service.send(created.id, OWNER, "hello")

    declared = provider.calls[0].request.tools
    assert [tool.name for tool in declared] == ["weather__forecast"]
    assert declared[0].input_schema["type"] == "object"


async def test_send_without_enabled_servers_declares_no_tool(
    storage: LlmStorageModule,
) -> None:
    provider = ScriptedChatProvider([answer("ok")])
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.send(created.id, OWNER, "hello")
    assert provider.calls[0].request.tools == ()


async def test_enabling_an_unregistered_server_is_refused(
    storage: LlmStorageModule,
) -> None:
    servers = registry(registration("weather"))
    service = make_service(
        storage,
        ScriptedChatProvider([]),
        servers=servers,
        factory=FakeMcpFactory({"weather": FakeMcpClient()}),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(InvalidRequest):
        await service.update_session_tools(created.id, OWNER, ["unknown"])
    with pytest.raises(NotFound):
        await service.update_session_tools(created.id, OTHER, ["weather"])


# ---- the tool loop ----------------------------------------------------------


async def test_one_tool_round_is_stored_and_replayed(storage: LlmStorageModule) -> None:
    servers = registry(registration())
    client = FakeMcpClient((declaration(),), result=McpCallResult(content="Paris: 21 C"))
    provider = ScriptedChatProvider(
        [tool_reply("weather__forecast", {"city": "Paris"}), answer("It is 21 C.")]
    )
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])

    outcome = await service.send(
        created.id,
        OWNER,
        "weather in Paris?",
        scopes=frozenset({Scopes.CHAT_INVOKE}),
    )

    assert client.calls == [("forecast", {"city": "Paris"})]
    assert [message.role.value for message in outcome.appended.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    result = outcome.appended.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.outcome.state is ToolState.COMPLETED
    assert result.outcome.content == "Paris: 21 C"
    # The second model call carried the assistant tool call and the result.
    second = provider.calls[1].request.messages
    assert second[-2].role == "assistant"
    assert second[-2].tool_calls[0].id == "call-1"
    assert second[-1].role == "tool"
    assert second[-1].tool_call_id == "call-1"
    assert second[-1].content[0].text == "Paris: 21 C"
    assert outcome.response.message.content[0].text == "It is 21 C."


async def test_multiple_tool_rounds_stop_at_the_answer(storage: LlmStorageModule) -> None:
    servers = registry(registration(allowed_tools=["forecast", "history"]))
    client = FakeMcpClient(
        (declaration("forecast"), declaration("history")),
        result=McpCallResult(content="looked up"),
    )
    provider = ScriptedChatProvider(
        [
            tool_reply("weather__forecast", {"city": "Paris"}, call_id="call-1"),
            tool_reply("weather__history", {"city": "Paris"}, call_id="call-2"),
            answer("Here is the history."),
        ]
    )
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])

    outcome = await service.send(created.id, OWNER, "go", scopes=frozenset({Scopes.CHAT_INVOKE}))

    # Three conversation rounds plus one best-effort title call.
    assert len(provider.calls) == 4
    assert [name for name, _ in client.calls] == ["forecast", "history"]
    assert [message.role.value for message in outcome.appended.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]


async def test_unauthorized_tool_is_refused_not_called(storage: LlmStorageModule) -> None:
    servers = registry(registration(allowed_tools=["forecast"], required_scope="mcp:read"))
    client = FakeMcpClient((declaration(),))
    provider = ScriptedChatProvider(
        [tool_reply("weather__forecast", {"city": "Paris"}), answer("no data")]
    )
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])

    outcome = await service.send(created.id, OWNER, "go", scopes=frozenset({Scopes.CHAT_INVOKE}))

    assert client.calls == []
    result = outcome.appended.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.outcome.state is ToolState.REFUSED
    assert "mcp:read" not in (result.outcome.error or "")


async def test_tool_outside_the_whitelist_is_refused(storage: LlmStorageModule) -> None:
    servers = registry(registration(allowed_tools=[]))
    client = FakeMcpClient((declaration(),))
    provider = ScriptedChatProvider([tool_reply("weather__forecast", {}), answer("no data")])
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])
    outcome = await service.send(created.id, OWNER, "go", scopes=frozenset({Scopes.CHAT_INVOKE}))
    assert client.calls == []
    result = outcome.appended.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.outcome.state is ToolState.REFUSED


async def test_tool_timeout_is_a_typed_error(storage: LlmStorageModule) -> None:
    servers = registry(registration())
    client = FakeMcpClient((declaration(),), call_delay=0.5)
    provider = ScriptedChatProvider([tool_reply("weather__forecast", {}), answer("gave up")])
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
        tool_timeout_seconds=0.01,
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])
    outcome = await service.send(created.id, OWNER, "go", scopes=frozenset({Scopes.CHAT_INVOKE}))
    result = outcome.appended.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.outcome.state is ToolState.ERROR
    assert "timed out" in (result.outcome.error or "")


async def test_oversized_tool_result_is_truncated(storage: LlmStorageModule) -> None:
    servers = registry(registration())
    client = FakeMcpClient((declaration(),), result=McpCallResult(content="x" * 500))
    provider = ScriptedChatProvider([tool_reply("weather__forecast", {}), answer("done")])
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
        tool_result_chars=40,
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])
    outcome = await service.send(created.id, OWNER, "go", scopes=frozenset({Scopes.CHAT_INVOKE}))
    result = outcome.appended.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert len(result.outcome.content) == 40
    assert result.outcome.content.endswith("... [truncated]")


async def test_failed_tool_call_is_a_typed_error(storage: LlmStorageModule) -> None:
    servers = registry(registration())
    client = FakeMcpClient((declaration(),), call_error=RuntimeError("server exploded"))
    provider = ScriptedChatProvider([tool_reply("weather__forecast", {}), answer("failed")])
    service = make_service(
        storage,
        provider,
        servers=servers,
        factory=FakeMcpFactory({"weather": client}),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])
    outcome = await service.send(created.id, OWNER, "go", scopes=frozenset({Scopes.CHAT_INVOKE}))
    result = outcome.appended.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.outcome.state is ToolState.ERROR
    assert "server exploded" in (result.outcome.error or "")


# ---- Web --------------------------------------------------------------------


def web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
            "LLM_CENTER_PLAYGROUND_MCP_SERVERS": json.dumps([registration()]),
        }
    )


def make_identity(subject: str = "user-1") -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=frozenset({Scopes.CHAT_INVOKE}),
        auth_time=datetime.now(timezone.utc),
    )


def make_session(identity: WebIdentity) -> WebSession:
    moment = datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=identity.scopes,
        issued_at=moment,
        auth_time=moment,
        csrf_token=CsrfProtector.issue(),
        language="en",
    )


def signed_in_client(
    storage: LlmStorageModule,
    factory: FakeMcpFactory,
    *,
    subject: str = "user-1",
) -> tuple[TestClient, WebSession]:
    app = LlmCenterApp.build(
        config=web_config(),
        provider=RecordingChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
        mcp_client_factory=factory,
    )
    session = make_session(make_identity(subject))
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "MCP session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def test_web_session_page_lists_and_saves_servers(storage: LlmStorageModule) -> None:
    factory = FakeMcpFactory({"weather": FakeMcpClient((declaration(),))})
    client, session = signed_in_client(storage, factory)
    session_id = create_session(client, session)

    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert "Session tools" in page.text
    assert 'value="weather"' in page.text
    assert "stdio" in page.text

    saved = client.post(
        f"/playground/sessions/{session_id}/tools",
        data={"server": ["weather"], "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    assert saved.headers["location"].endswith("notice=tools")

    page = client.get(f"/playground/sessions/{session_id}?notice=tools")
    assert "checked" in page.text
    assert "weather__forecast" in page.text
    assert "The session tools were updated." in page.text

    cleared = client.post(
        f"/playground/sessions/{session_id}/tools",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert cleared.status_code == 303


def test_web_foreign_session_tools_are_not_found(storage: LlmStorageModule) -> None:
    factory = FakeMcpFactory({"weather": FakeMcpClient()})
    owner_client, owner_session = signed_in_client(storage, factory)
    session_id = create_session(owner_client, owner_session)
    other_client, other_session = signed_in_client(storage, factory, subject="user-2")
    response = other_client.post(
        f"/playground/sessions/{session_id}/tools",
        data={"server": ["weather"], "csrf_token": other_session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 404


def test_web_admin_lists_the_registered_servers(storage: LlmStorageModule) -> None:
    factory = FakeMcpFactory({"weather": FakeMcpClient()})
    app = LlmCenterApp.build(
        config=LlmCenterConfig.from_env(
            {
                "LLM_CENTER_WEB_ENABLED": "true",
                "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
                "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
                "LLM_CENTER_PLAYGROUND_MCP_SERVERS": json.dumps([registration()]),
            }
        ),
        provider=RecordingChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
        mcp_client_factory=factory,
    )
    identity = WebIdentity(
        issuer=ISSUER,
        subject="admin-1",
        client_id="llm-center-web",
        scopes=frozenset({Scopes.PROVIDERS_READ}),
        auth_time=datetime.now(timezone.utc),
    )
    session = make_session(identity)
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    response = client.get("/admin")
    assert response.status_code == 200
    assert "MCP servers" in response.text
    assert "weather" in response.text
    assert "fake-mcp-server" not in response.text
