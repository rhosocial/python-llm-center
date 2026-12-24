# tests/test_playground_next_steps.py

"""Playground next steps: the command directory, the rules and the chips.

No model is involved: the deterministic provider derives the chips from the
session facts, and every Web turn is answered by a scripted chat provider, so
"a successful answer offers chips" and "a failed one does not" are exact.
"""

from __future__ import annotations

import html
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from babel.messages.pofile import read_po
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import (
    MessagePart,
    Role,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolState,
)
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.errors import UpstreamUnavailable
from rhosocial.llm_center.contracts.playground import PlaygroundMessage
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.contracts.skills import SkillCatalog, SkillSpec
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.playground import AsyncPlaygroundRepository
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.next_steps import (
    PlaygroundCommandDirectory,
    PlaygroundNextStepRules,
    PlaygroundNextSteps,
)
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
CHAT_ONLY = frozenset({Scopes.CHAT_INVOKE})


# ---- fakes ------------------------------------------------------------------


class ScriptedChatProvider:
    """A chat provider that answers from a script and records its calls."""

    def __init__(self, *, text: str = "the fake answer") -> None:
        self.text = text
        self.error: Exception | None = None
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return ProviderReply(
            message=chat_contracts.AssistantMessage(
                content=(chat_contracts.TextPart(text=self.text),)
            ),
            finish_reason="stop",
            usage=chat_contracts.Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        yield ProviderTextDelta(text=self.text)
        yield ProviderFinished(finish_reason="stop")


# ---- values -----------------------------------------------------------------


def stored_message(
    role: Role,
    *parts: MessagePart,
    seq: int = 0,
) -> PlaygroundMessage:
    return PlaygroundMessage(
        id=f"m{seq}",
        session_id="session",
        seq=seq,
        role=role,
        parts=parts,
        created_at=datetime.now(timezone.utc),
    )


def exchange(last_part: MessagePart | None = None) -> tuple[PlaygroundMessage, ...]:
    """One user message and one assistant answer, optionally ending otherwise."""
    answer = last_part or TextPart(id="a", text="the answer")
    return (
        stored_message(Role.USER, TextPart(id="u", text="hi"), seq=0),
        stored_message(Role.ASSISTANT, answer, seq=1),
    )


def long_exchange(length: int) -> tuple[PlaygroundMessage, ...]:
    """*length* stored messages, ending in an assistant answer."""
    messages = []
    for index in range(length):
        role = Role.ASSISTANT if index % 2 else Role.USER
        messages.append(stored_message(role, TextPart(id=f"t{index}", text="x"), seq=index))
    return tuple(messages)


def catalog_with(*skills: SkillSpec) -> SkillCatalog:
    return SkillCatalog(specs=SkillCatalog.builtin().specs + tuple(skills))


def extra_skill(skill_id: str, label: str) -> SkillSpec:
    return SkillSpec(
        id=skill_id,
        label_key=label,
        description_key=f"The {label} skill.",
        prompt_template=f"{label}:\n{{conversation}}\n{{input}}",
    )


def chip_section(page: str) -> str:
    match = re.search(r'<section class="assist-next-steps".*?</section>', page, re.S)
    return "" if match is None else match.group(0)


def chip_labels(page: str) -> list[str]:
    return [
        html.unescape(label)
        for label in re.findall(
            r'<button type="submit" class="assist-next-steps__chip">([^<]+)</button>',
            chip_section(page),
        )
    ]


def chip_prompts(page: str) -> list[str]:
    return [
        html.unescape(prompt)
        for prompt in re.findall(
            r'<input type="hidden" name="message" value="([^"]*)">',
            chip_section(page),
        )
    ]


# ---- the command directory ---------------------------------------------------


def test_directory_maps_enabled_skills_without_their_templates() -> None:
    registry = PlaygroundCommandDirectory.registry(SkillCatalog.builtin(), ("summarize",))
    assert registry.ids == ("summarize",)
    command = registry.command("summarize")
    assert command.label_key == "Summarize"
    assert command.required_scope == Scopes.CHAT_INVOKE
    assert command.prompt_template == PlaygroundCommandDirectory.TEMPLATE
    assert "Summarize the material" not in command.prompt_template
    assert command.tools == frozenset()


def test_directory_skips_ids_the_catalog_does_not_declare() -> None:
    registry = PlaygroundCommandDirectory.registry(
        SkillCatalog.builtin(), ("summarize", "not-a-skill")
    )
    assert registry.ids == ("summarize",)


def test_rules_only_reference_commands_the_directory_declares() -> None:
    registry = PlaygroundCommandDirectory.registry(
        SkillCatalog.builtin(), SkillCatalog.builtin().ids
    )
    rules = PlaygroundNextStepRules.over(registry)
    assert rules
    assert all(registry.find(rule.command_id) is not None for rule in rules)
    # The example rules of skills this deployment does not declare are dropped.
    assert {rule.command_id for rule in rules} == {"summarize", "outline"}


# ---- the derived chips -------------------------------------------------------


async def test_only_enabled_commands_are_proposed() -> None:
    one = await PlaygroundNextSteps.derive(
        messages=exchange(),
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=("summarize",),
        has_tools=False,
        failed=False,
    )
    assert [chip.command_id for chip in one.suggestions] == ["summarize"]
    assert [chip.label for chip in one.suggestions] == ["Summarize"]

    both = await PlaygroundNextSteps.derive(
        messages=exchange(),
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=("summarize", "outline"),
        has_tools=False,
        failed=False,
    )
    assert [chip.command_id for chip in both.suggestions] == ["summarize", "outline"]


async def test_the_same_page_derives_the_same_chips() -> None:
    first = await PlaygroundNextSteps.derive(
        messages=exchange(),
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=("summarize", "outline"),
        has_tools=True,
        failed=False,
    )
    second = await PlaygroundNextSteps.derive(
        messages=exchange(),
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=("summarize", "outline"),
        has_tools=True,
        failed=False,
    )
    assert first.model_dump() == second.model_dump()


async def test_empty_directory_has_no_chips() -> None:
    view = await PlaygroundNextSteps.derive(
        messages=exchange(),
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=(),
        has_tools=False,
        failed=False,
    )
    assert not view
    assert view.suggestions == ()


@pytest.mark.parametrize(
    "messages",
    [
        (),
        (stored_message(Role.USER, TextPart(id="u", text="hi")),),
        exchange(TextPart(id="run-error-0", text="the run failed")),
        exchange(
            ToolCallPart(
                id="tc",
                call=ToolCall(call_id="c1", name="forecast"),
                state=ToolState.RUNNING,
            )
        ),
    ],
)
async def test_unsuccessful_turn_has_no_chips(
    messages: tuple[PlaygroundMessage, ...],
) -> None:
    view = await PlaygroundNextSteps.derive(
        messages=messages,
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=SkillCatalog.builtin().ids,
        has_tools=False,
        failed=False,
    )
    assert view.suggestions == ()


async def test_page_error_suppresses_the_chips_of_an_older_answer() -> None:
    view = await PlaygroundNextSteps.derive(
        messages=exchange(),
        catalog=SkillCatalog.builtin(),
        enabled_skill_ids=SkillCatalog.builtin().ids,
        has_tools=False,
        failed=True,
    )
    assert view.suggestions == ()


def test_context_facts_come_from_the_page() -> None:
    context = PlaygroundNextSteps.context(
        messages=exchange(),
        enabled_command_ids=frozenset({"summarize"}),
        has_tools=True,
        failed=False,
    )
    assert context.has_messages is True
    assert context.last_turn_succeeded is True
    assert context.block_count == 2
    assert context.has_tools is True
    assert context.enabled_command_ids == frozenset({"summarize"})
    assert context.long_session is False


async def test_long_session_unlocks_the_long_rule() -> None:
    catalog = catalog_with(extra_skill("tighten", "Tighten"))
    ids = ("summarize", "tighten")
    short = await PlaygroundNextSteps.derive(
        messages=long_exchange(PlaygroundNextSteps.LONG_SESSION_MESSAGES - 2),
        catalog=catalog,
        enabled_skill_ids=ids,
        has_tools=False,
        failed=False,
    )
    assert "tighten" not in [chip.command_id for chip in short.suggestions]

    long = await PlaygroundNextSteps.derive(
        messages=long_exchange(PlaygroundNextSteps.LONG_SESSION_MESSAGES),
        catalog=catalog,
        enabled_skill_ids=ids,
        has_tools=False,
        failed=False,
    )
    assert "tighten" in [chip.command_id for chip in long.suggestions]


async def test_the_set_stays_bounded_to_four_chips() -> None:
    catalog = catalog_with(
        extra_skill("expand", "Continue expanding"),
        extra_skill("tighten", "Tighten"),
        extra_skill("accessibility", "Check accessibility"),
    )
    view = await PlaygroundNextSteps.derive(
        messages=long_exchange(PlaygroundNextSteps.LONG_SESSION_MESSAGES),
        catalog=catalog,
        enabled_skill_ids=catalog.ids,
        has_tools=True,
        failed=False,
    )
    assert len(view.suggestions) == 4


# ---- the Web page ------------------------------------------------------------

WEB_NOTES = {
    "LLM_CENTER_WEB_ENABLED": "true",
    "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
    "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
}


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(
            SQLiteConnectionConfig(database=str(tmp_path / "next-steps.db"))
        ),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(dict(WEB_NOTES))


def make_identity() -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject="user-1",
        client_id="llm-center-web",
        scopes=CHAT_ONLY,
        auth_time=datetime.now(timezone.utc),
    )


def make_session() -> WebSession:
    moment = datetime.now(timezone.utc)
    return WebSession(
        principal=make_identity().principal_key(),
        scopes=CHAT_ONLY,
        issued_at=moment,
        auth_time=moment,
        csrf_token=CsrfProtector.issue(),
        language="en",
    )


def signed_in_client(
    storage: LlmStorageModule,
    provider: ScriptedChatProvider,
) -> tuple[TestClient, WebSession]:
    app = LlmCenterApp.build(
        config=web_config(),
        provider=provider,
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    session = make_session()
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Next steps", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def enable_skills(
    client: TestClient,
    session: WebSession,
    session_id: str,
    skill_ids: tuple[str, ...],
) -> None:
    response = client.post(
        f"/playground/sessions/{session_id}/skills",
        data={"skill": list(skill_ids), "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303


def send_message(
    client: TestClient,
    session: WebSession,
    session_id: str,
    message: str = "hi",
) -> httpx.Response:
    return client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": message, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )


def test_web_successful_answer_offers_chips(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage, ScriptedChatProvider())
    session_id = create_session(client, session)
    enable_skills(client, session, session_id, ("summarize", "outline"))

    sent = send_message(client, session, session_id)
    assert sent.status_code == 303

    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert chip_labels(page.text) == ["Summarize", "Outline"]
    prompts = chip_prompts(page.text)
    assert PlaygroundNextStepRules.SUMMARIZE.prompt in prompts
    assert PlaygroundNextStepRules.OUTLINE.prompt in prompts
    assert f'value="{session.csrf_token}"' in chip_section(page.text)
    assert f'action="/playground/sessions/{session_id}/messages"' in chip_section(page.text)


def test_web_failed_answer_offers_no_chips(storage: LlmStorageModule) -> None:
    provider = ScriptedChatProvider()
    client, session = signed_in_client(storage, provider)
    session_id = create_session(client, session)
    enable_skills(client, session, session_id, ("summarize", "outline"))
    assert send_message(client, session, session_id).status_code == 303

    provider.error = UpstreamUnavailable("the provider is unavailable")
    failed = send_message(client, session, session_id, "again")
    assert failed.status_code == 503
    assert "upstream_unavailable" in failed.text
    assert "assist-next-steps" not in failed.text


def test_web_no_enabled_skill_offers_no_chips(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage, ScriptedChatProvider())
    session_id = create_session(client, session)

    assert send_message(client, session, session_id).status_code == 303
    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert "assist-next-steps" not in page.text


async def test_web_chip_submits_the_prompt_as_the_next_message(
    storage: LlmStorageModule,
) -> None:
    client, session = signed_in_client(storage, ScriptedChatProvider())
    session_id = create_session(client, session)
    enable_skills(client, session, session_id, ("summarize",))
    assert send_message(client, session, session_id).status_code == 303

    page = client.get(f"/playground/sessions/{session_id}")
    assert chip_labels(page.text) == ["Summarize"]
    (prompt,) = chip_prompts(page.text)
    assert prompt == PlaygroundNextStepRules.SUMMARIZE.prompt

    clicked = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": prompt, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert clicked.status_code == 303
    stored = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert stored is not None
    assert stored.messages[-2].role is Role.USER
    assert stored.messages[-2].parts[0].text == prompt


# ---- catalogs ----------------------------------------------------------------


def test_next_step_copy_is_translated_in_every_catalog() -> None:
    i18n = WebI18n.discover()
    msgids = (
        "Next steps",
        "Summarize",
        "Outline",
        "Continue expanding",
        "Tighten",
        "Check accessibility",
    )
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        for msgid in msgids:
            assert msgid in entries, f"{code} misses {msgid!r}"
            assert entries[msgid].string, f"{code} leaves {msgid!r} untranslated"
