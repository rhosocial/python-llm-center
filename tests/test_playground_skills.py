# tests/test_playground_skills.py

"""Playground skills: the server-owned catalog, on-demand loading and runs.

Every MCP server is a fake client and every model is a scripted chat provider,
so a load, a refusal, a whitelist intersection and a schema failure are
deterministic. A skill's template is only ever checked for *not* being in the
request until the model (or the user) asks for it.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import ToolResultPart, ToolState
from rhosocial.agentplane.errors import NotFound, StateConflict
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.errors import (
    InvalidRequest,
    NotEntitled,
    UpstreamUnavailable,
)
from rhosocial.llm_center.contracts.mcp import (
    McpCallResult,
    McpServerRegistration,
    McpServerRegistry,
    McpToolDeclaration,
    PlaygroundToolKind,
)
from rhosocial.llm_center.contracts.playground import PlaygroundSessionCreate
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.contracts.skills import (
    SkillCatalog,
    SkillRunRequest,
    SkillSpec,
    SkillTool,
)
from rhosocial.llm_center.models.impl.postgres import schema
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
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")
CHAT_ONLY = frozenset({Scopes.CHAT_INVOKE})

SUMMARY_TEMPLATE_MARKER = "Summarize the material below."
OUTLINE_TEMPLATE_MARKER = "Outline the material below."


# ---- fakes ------------------------------------------------------------------


class FakeMcpClient:
    """A registered MCP server that answers from memory and records calls."""

    def __init__(self, tools: tuple[McpToolDeclaration, ...] = ()) -> None:
        self.tools = tools
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def list_tools(self) -> tuple[McpToolDeclaration, ...]:
        return self.tools

    async def call_tool(self, name: str, arguments: dict[str, object]) -> McpCallResult:
        self.calls.append((name, dict(arguments)))
        return McpCallResult(content="tool output")


class FakeMcpFactory:
    """The test replacement of the SDK factory: one fake per server name."""

    def __init__(self, clients: dict[str, FakeMcpClient]) -> None:
        self.clients = clients
        self.requested: list[str] = []

    def client(self, server: McpServerRegistration) -> FakeMcpClient:
        self.requested.append(server.name)
        return self.clients[server.name]


class ScriptedChatProvider:
    """A chat provider that answers from a script and records its calls."""

    def __init__(
        self,
        replies: list[chat_contracts.AssistantMessage] | None = None,
        *,
        text: str = "the fake answer",
        error: Exception | None = None,
    ) -> None:
        self.replies = list(replies or [])
        self.text = text
        self.error = error
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        reply = (
            self.replies.pop(0)
            if self.replies
            else chat_contracts.AssistantMessage(content=(chat_contracts.TextPart(text=self.text),))
        )
        return ProviderReply(
            message=reply,
            finish_reason="stop",
            usage=chat_contracts.Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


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


def declaration(name: str = "forecast") -> McpToolDeclaration:
    return McpToolDeclaration(
        name=name,
        description=f"The {name} tool",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )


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


def weather_skill(tools: tuple[str, ...] = ("weather__forecast", "weather__history")) -> SkillSpec:
    return SkillSpec(
        id="weather-report",
        label_key="Weather report",
        description_key="Report the weather from the session tools.",
        prompt_template="Report the weather.\n\n{conversation}\n\n{input}",
        allowed_tools=tools,
    )


def catalog_with(*skills: SkillSpec) -> SkillCatalog:
    return SkillCatalog(specs=SkillCatalog.builtin().specs + tuple(skills))


def texts_of(messages: object) -> str:
    """Every text carried by a request's messages, as one searchable string."""
    return json.dumps(messages, default=str)


# ---- fixtures ---------------------------------------------------------------


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "skills.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def make_service(
    storage: LlmStorageModule,
    provider: ScriptedChatProvider,
    *,
    skills: SkillCatalog | None = None,
    servers: McpServerRegistry | None = None,
    factory: FakeMcpFactory | None = None,
) -> AsyncPlaygroundService:
    discovery = (
        None if servers is None else AsyncMcpToolDiscovery(servers, factory or FakeMcpFactory({}))
    )
    return AsyncPlaygroundService(
        AsyncPlaygroundRepository(storage),
        AsyncChatService(chat_config().catalog(), provider),
        tools=AsyncPlaygroundSessionToolRepository(storage),
        mcp=discovery,
        skills=skills,
    )


# ---- the catalog ------------------------------------------------------------


def test_builtin_catalog_has_the_two_skills_and_is_frozen() -> None:
    catalog = SkillCatalog.builtin()
    assert catalog.ids == ("summarize", "outline")
    summarize = catalog.by_id("summarize")
    assert summarize is not None
    assert summarize.label_key == "Summarize"
    assert summarize.description_key
    assert summarize.allowed_tools == ()
    assert summarize.output_schema is None
    assert catalog.by_id("outline").output_schema is not None
    with pytest.raises(ValidationError):
        summarize.id = "rewritten"
    assert catalog.by_id("missing") is None


def test_catalog_cannot_be_rewritten_by_a_colliding_declaration() -> None:
    with pytest.raises(ValueError, match="reserved"):
        SkillCatalog.parse(
            json.dumps(
                [
                    {
                        "id": "summarize",
                        "label_key": "Mine",
                        "description_key": "A rewritten template.",
                        "prompt_template": "Do something else.",
                    }
                ]
            )
        )
    extended = SkillCatalog.parse(
        json.dumps(
            [
                {
                    "id": "translate",
                    "label_key": "Translate",
                    "description_key": "Translate the material.",
                    "prompt_template": "Translate:\n{conversation}",
                }
            ]
        )
    )
    assert extended.ids == ("summarize", "outline", "translate")
    assert SkillCatalog.parse("").ids == ("summarize", "outline")


def test_template_placeholders_are_validated() -> None:
    with pytest.raises(ValidationError, match="placeholders"):
        SkillSpec(
            id="bad-template",
            label_key="Bad",
            description_key="Uses an unknown slot.",
            prompt_template="Answer {question}",
        )
    with pytest.raises(ValidationError):
        SkillSpec(
            id="Not An Id",
            label_key="Bad",
            description_key="Bad id.",
            prompt_template="{conversation}",
        )
    spec = SkillCatalog.summarize_spec()
    rendered = spec.render(conversation="hello", instruction="shorten")
    assert "hello" in rendered and "shorten" in rendered


def test_output_schema_is_validated() -> None:
    outline = SkillCatalog.outline_spec()
    valid = json.dumps({"title": "Plan", "sections": [{"heading": "A", "points": ["x"]}]})
    assert outline.validate_output(valid) == valid
    with pytest.raises(UpstreamUnavailable) as not_json:
        outline.validate_output("just prose")
    assert not_json.value.details["reason"] == "output_schema"
    with pytest.raises(UpstreamUnavailable):
        outline.validate_output(json.dumps({"title": "", "sections": []}))
    with pytest.raises(UpstreamUnavailable):
        outline.validate_output("   ")
    assert SkillCatalog.summarize_spec().validate_output(" free text ") == "free text"


def test_config_merges_deployment_skills_over_the_builtins() -> None:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_PLAYGROUND_SKILLS": json.dumps(
                [
                    {
                        "id": "translate",
                        "label_key": "Translate",
                        "description_key": "Translate the material.",
                        "prompt_template": "Translate:\n{conversation}",
                    }
                ]
            )
        }
    )
    assert config.playground_skills.ids == ("summarize", "outline", "translate")
    assert LlmCenterConfig.from_env({}).playground_skills.ids == ("summarize", "outline")


# ---- session selections -----------------------------------------------------


async def test_session_skill_selection_round_trip_and_owner_isolation(
    storage: LlmStorageModule,
) -> None:
    service = make_service(storage, ScriptedChatProvider())
    created = await service.create(OWNER, PlaygroundSessionCreate(title="skills"))

    selected = await service.update_session_skills(created.id, OWNER, ["summarize"])
    assert selected.ids(PlaygroundToolKind.SKILL) == ("summarize",)
    await service.update_session_tools(created.id, OWNER, [])

    selected = await service.update_session_skills(created.id, OWNER, ["summarize", "outline"])
    assert set(selected.ids(PlaygroundToolKind.SKILL)) == {"summarize", "outline"}
    stored = await service.session_tools(created.id, OWNER)
    assert set(stored.ids(PlaygroundToolKind.SKILL)) == {"summarize", "outline"}

    with pytest.raises(NotFound):
        await service.session_tools(created.id, OTHER)
    with pytest.raises(NotFound):
        await service.update_session_skills(created.id, OTHER, ["summarize"])


async def test_session_skill_selection_refuses_unknown_and_archived(
    storage: LlmStorageModule,
) -> None:
    service = make_service(storage, ScriptedChatProvider())
    created = await service.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(InvalidRequest):
        await service.update_session_skills(created.id, OWNER, ["not-a-skill"])
    await service.archive(created.id, OWNER)
    with pytest.raises(StateConflict):
        await service.update_session_skills(created.id, OWNER, ["summarize"])


# ---- on-demand loading ------------------------------------------------------


async def test_skill_list_is_not_preinjected(storage: LlmStorageModule) -> None:
    provider = ScriptedChatProvider([answer("hello")])
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_skills(created.id, OWNER, ["summarize"])

    await service.send(created.id, OWNER, "hi", scopes=CHAT_ONLY)

    request = provider.calls[0].request
    assert [tool.name for tool in request.tools] == [SkillTool.NAME]
    declaration = request.tools[0].description
    assert "summarize" in declaration
    assert "Fold the conversation or an article" in declaration
    assert SUMMARY_TEMPLATE_MARKER not in declaration
    assert SUMMARY_TEMPLATE_MARKER not in texts_of([item.model_dump() for item in request.messages])


async def test_loading_a_skill_injects_its_template_into_the_next_round(
    storage: LlmStorageModule,
) -> None:
    provider = ScriptedChatProvider(
        [tool_reply(SkillTool.NAME, {"id": "summarize"}), answer("the summary")]
    )
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_skills(created.id, OWNER, ["summarize"])

    outcome = await service.send(created.id, OWNER, "summarize this", scopes=CHAT_ONLY)

    # Two conversation rounds plus one best-effort title call.
    assert len(provider.calls) == 3
    second = texts_of([item.model_dump() for item in provider.calls[1].request.messages])
    assert SUMMARY_TEMPLATE_MARKER in second
    assert "(the conversation so far)" in second
    results = [
        part
        for message in outcome.appended.messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
    assert len(results) == 1
    assert results[0].outcome.state is ToolState.COMPLETED
    assert SUMMARY_TEMPLATE_MARKER in results[0].outcome.content


async def test_loading_a_skill_requires_session_enablement(
    storage: LlmStorageModule,
) -> None:
    provider = ScriptedChatProvider([tool_reply(SkillTool.NAME, {"id": "outline"}), answer("done")])
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_skills(created.id, OWNER, ["summarize"])

    outcome = await service.send(created.id, OWNER, "go", scopes=CHAT_ONLY)

    result = next(
        part
        for message in outcome.appended.messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    )
    assert result.outcome.state is ToolState.REFUSED
    assert OUTLINE_TEMPLATE_MARKER not in texts_of(
        [item.model_dump() for item in provider.calls[1].request.messages]
    )


async def test_loading_a_skill_with_unauthorized_tools_is_refused(
    storage: LlmStorageModule,
) -> None:
    servers = registry(registration(required_scope="mcp:read"))
    factory = FakeMcpFactory({"weather": FakeMcpClient((declaration(),))})
    provider = ScriptedChatProvider(
        [tool_reply(SkillTool.NAME, {"id": "weather-report"}), answer("no data")]
    )
    service = make_service(
        storage,
        provider,
        skills=catalog_with(weather_skill()),
        servers=servers,
        factory=factory,
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])
    await service.update_session_skills(created.id, OWNER, ["weather-report"])

    outcome = await service.send(created.id, OWNER, "go", scopes=CHAT_ONLY)

    result = next(
        part
        for message in outcome.appended.messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    )
    assert result.outcome.state is ToolState.REFUSED
    assert "mcp:read" not in (result.outcome.error or "")


# ---- runs -------------------------------------------------------------------


async def test_run_skill_stores_one_complete_turn(storage: LlmStorageModule) -> None:
    provider = ScriptedChatProvider([answer("a compact summary")])
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_skills(created.id, OWNER, ["summarize"])

    outcome = await service.run_skill(
        created.id,
        OWNER,
        SkillRunRequest(skill_id="summarize", input="keep it short"),
        scopes=CHAT_ONLY,
    )

    assert outcome.skill.id == "summarize"
    assert [message.role.value for message in outcome.appended.messages] == [
        "user",
        "assistant",
    ]
    user_message = outcome.appended.messages[0]
    assert user_message.parts[0].text == "[skill:summarize] keep it short"
    assert outcome.appended.messages[1].parts[0].text == "a compact summary"
    page = await service.require_page(created.id, OWNER)
    assert len(page.messages) == 2
    prompt = provider.calls[0].request.messages[0]
    assert "keep it short" in prompt.content[0].text


async def test_run_skill_declares_the_whitelist_intersection(
    storage: LlmStorageModule,
) -> None:
    servers = registry(registration(allowed_tools=["forecast"]))
    factory = FakeMcpFactory(
        {"weather": FakeMcpClient((declaration("forecast"), declaration("history")))}
    )
    provider = ScriptedChatProvider([answer("sunny")])
    service = make_service(
        storage,
        provider,
        skills=catalog_with(weather_skill()),
        servers=servers,
        factory=factory,
    )
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_tools(created.id, OWNER, ["weather"])
    await service.update_session_skills(created.id, OWNER, ["weather-report"])

    await service.run_skill(
        created.id,
        OWNER,
        SkillRunRequest(skill_id="weather-report"),
        scopes=CHAT_ONLY,
    )

    # weather__history is session-enabled but outside the server whitelist;
    # weather__forecast is the intersection the skill declares.
    assert [tool.name for tool in provider.calls[0].request.tools] == ["weather__forecast"]


async def test_run_skill_requires_enablement_and_scope(storage: LlmStorageModule) -> None:
    service = make_service(storage, ScriptedChatProvider([answer("ok")]))
    created = await service.create(OWNER, PlaygroundSessionCreate())
    with pytest.raises(InvalidRequest):
        await service.run_skill(
            created.id, OWNER, SkillRunRequest(skill_id="summarize"), scopes=CHAT_ONLY
        )
    await service.update_session_skills(created.id, OWNER, ["summarize"])
    with pytest.raises(NotEntitled):
        await service.run_skill(
            created.id,
            OWNER,
            SkillRunRequest(skill_id="summarize"),
            scopes=frozenset(),
        )
    with pytest.raises(InvalidRequest):
        await service.run_skill(
            created.id, OWNER, SkillRunRequest(skill_id="unknown"), scopes=CHAT_ONLY
        )


async def test_run_skill_schema_failure_writes_nothing(storage: LlmStorageModule) -> None:
    provider = ScriptedChatProvider(text="not json")
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_skills(created.id, OWNER, ["outline"])

    with pytest.raises(UpstreamUnavailable):
        await service.run_skill(
            created.id, OWNER, SkillRunRequest(skill_id="outline"), scopes=CHAT_ONLY
        )
    provider.text = json.dumps({"title": "", "sections": []})
    with pytest.raises(UpstreamUnavailable):
        await service.run_skill(
            created.id, OWNER, SkillRunRequest(skill_id="outline"), scopes=CHAT_ONLY
        )
    assert (await service.require_page(created.id, OWNER)).messages == ()


async def test_run_skill_provider_failure_writes_nothing(storage: LlmStorageModule) -> None:
    provider = ScriptedChatProvider(error=RuntimeError("provider exploded"))
    service = make_service(storage, provider)
    created = await service.create(OWNER, PlaygroundSessionCreate())
    await service.update_session_skills(created.id, OWNER, ["summarize"])

    with pytest.raises(RuntimeError, match="provider exploded"):
        await service.run_skill(
            created.id, OWNER, SkillRunRequest(skill_id="summarize"), scopes=CHAT_ONLY
        )
    assert (await service.require_page(created.id, OWNER)).messages == ()


async def test_skills_need_no_new_table(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "m.db"))),
        schema=None,
    )
    try:
        assert "llm_playground_session_tools" in schema.TABLES
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            assert await backend.introspector.table_exists("llm_playground_session_tools")
    finally:
        await module.close()


# ---- Web --------------------------------------------------------------------


def web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
            "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
            "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
        }
    )


def make_identity(
    subject: str = "user-1",
    *,
    scopes: frozenset[str] = CHAT_ONLY,
) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=scopes,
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
    provider: ScriptedChatProvider,
    *,
    subject: str = "user-1",
    scopes: frozenset[str] = CHAT_ONLY,
) -> tuple[TestClient, WebSession]:
    app = LlmCenterApp.build(
        config=web_config(),
        provider=provider,
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    session = make_session(make_identity(subject, scopes=scopes))
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Skill session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def test_web_session_page_lists_and_saves_skills(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage, ScriptedChatProvider())
    session_id = create_session(client, session)

    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert "Skills" in page.text
    assert 'value="summarize"' in page.text
    assert 'value="outline"' in page.text
    assert "Fold the conversation or an article" in page.text
    assert SUMMARY_TEMPLATE_MARKER not in page.text

    saved = client.post(
        f"/playground/sessions/{session_id}/skills",
        data={"skill": ["summarize"], "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    assert saved.headers["location"].endswith("notice=skills")

    page = client.get(f"/playground/sessions/{session_id}?notice=skills")
    assert "The session skills were updated." in page.text
    assert "checked" in page.text
    assert "Run a skill" in page.text


def test_web_skill_catalog_cannot_be_extended_from_a_form(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage, ScriptedChatProvider())
    session_id = create_session(client, session)

    refused = client.post(
        f"/playground/sessions/{session_id}/skills",
        data={"skill": ["evil-skill"], "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert refused.status_code == 422
    assert "only catalog skills can be enabled" in refused.text
    page = client.get(f"/playground/sessions/{session_id}")
    assert 'value="evil-skill"' not in page.text
    assert 'value="summarize"' in page.text


def test_web_run_skill_from_the_page(storage: LlmStorageModule) -> None:
    provider = ScriptedChatProvider([answer("the page summary")])
    client, session = signed_in_client(storage, provider)
    session_id = create_session(client, session)
    client.post(
        f"/playground/sessions/{session_id}/skills",
        data={"skill": ["summarize"], "csrf_token": session.csrf_token},
        follow_redirects=False,
    )

    ran = client.post(
        f"/playground/sessions/{session_id}/skills/summarize/run",
        data={"input": "short", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert ran.status_code == 303
    assert ran.headers["location"].endswith("notice=skill-ran")

    page = client.get(f"/playground/sessions/{session_id}?notice=skill-ran")
    assert "The skill finished and its answer was stored." in page.text
    assert "the page summary" in page.text
    assert "[skill:summarize] short" in page.text


def test_web_foreign_skill_run_is_not_found(storage: LlmStorageModule) -> None:
    owner_client, owner_session = signed_in_client(storage, ScriptedChatProvider())
    session_id = create_session(owner_client, owner_session)
    owner_client.post(
        f"/playground/sessions/{session_id}/skills",
        data={"skill": ["summarize"], "csrf_token": owner_session.csrf_token},
        follow_redirects=False,
    )
    other_client, other_session = signed_in_client(
        storage, ScriptedChatProvider(), subject="user-2"
    )
    response = other_client.post(
        f"/playground/sessions/{session_id}/skills/summarize/run",
        data={"csrf_token": other_session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 404


def test_web_admin_lists_the_skills_read_only(storage: LlmStorageModule) -> None:
    client, _session = signed_in_client(
        storage,
        ScriptedChatProvider(),
        subject="admin-1",
        scopes=frozenset({Scopes.PROVIDERS_READ}),
    )
    response = client.get("/admin")
    assert response.status_code == 200
    assert "Skills" in response.text
    assert "summarize" in response.text
    assert "outline" in response.text
    assert "Structured output" not in response.text
    assert "Declared" in response.text
    assert SUMMARY_TEMPLATE_MARKER not in response.text


def test_web_admin_skills_are_not_editable(storage: LlmStorageModule) -> None:
    client, _session = signed_in_client(
        storage,
        ScriptedChatProvider(),
        subject="admin-1",
        scopes=frozenset({Scopes.PROVIDERS_READ}),
    )
    response = client.post(
        "/admin",
        data={"skill": ["rewritten"]},
        follow_redirects=False,
    )
    # The administration page is read-only: no POST route exists for it.
    assert response.status_code in (405, 404)
