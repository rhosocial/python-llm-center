# tests/test_model_picker.py

"""Model picker: provider grouping, parameter cards and the served upstream model."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import Role, TextPart
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.playground import (
    PlaygroundMessageDraft,
    PlaygroundSessionCreate,
)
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
from rhosocial.llm_center.services.playground import AsyncPlaygroundService
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.playground import AsyncPlaygroundRepository
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.routes import ModelOptionView, ModelPickerView
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")


# ---- helpers ----------------------------------------------------------------


def descriptor(
    model_id: str,
    provider: str = "provider-a",
    *,
    display_name: str = "",
    upstream_model: str | None = None,
    **capabilities: object,
) -> chat_contracts.ModelDescriptor:
    """One catalog descriptor with the picker-relevant fields overridable."""
    return chat_contracts.ModelDescriptor(
        id=model_id,
        provider=provider,
        upstream_model=upstream_model or f"upstream-{model_id}",
        revision="7",
        display_name=display_name,
        capabilities=chat_contracts.ModelCapabilities(**capabilities),  # type: ignore[arg-type]
        price=chat_contracts.ModelPrice(
            version="v2",
            currency="USD",
            input_per_million=Decimal("1.5"),
            output_per_million=Decimal("4"),
        ),
    )


class FakeChatProvider:
    """A provider that answers deterministically and records its calls."""

    def __init__(self, text: str = "the fake answer") -> None:
        self.text = text
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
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


def two_model_catalog() -> ModelCatalog:
    return ModelCatalog((descriptor("m0", "provider-a"), descriptor("m1", "provider-b")))


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "pick.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def web_config() -> LlmCenterConfig:
    return LlmCenterConfig.from_env(
        {
            "LLM_CENTER_WEB_ENABLED": "true",
            "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
        }
    )


def make_session() -> WebSession:
    moment = datetime.now(timezone.utc)
    identity = WebIdentity(
        issuer=ISSUER,
        subject="user-1",
        client_id="llm-center-web",
        scopes=frozenset({Scopes.CHAT_INVOKE}),
        auth_time=moment,
    )
    return WebSession(
        principal=identity.principal_key(),
        scopes=identity.scopes,
        issued_at=moment,
        auth_time=moment,
        csrf_token=CsrfProtector.issue(),
        language="en",
    )


def signed_in_client(storage: LlmStorageModule) -> tuple[TestClient, WebSession]:
    session = make_session()
    app = LlmCenterApp.build(
        config=web_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session


def create_session(client: TestClient, session: WebSession) -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Picker session", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


# ---- the picker views -------------------------------------------------------


def test_groups_keep_catalog_order_and_models_stay_inside_their_provider() -> None:
    picker = ModelPickerView.of(
        (
            descriptor("b1", "provider-b"),
            descriptor("a1", "provider-a"),
            descriptor("b2", "provider-b"),
        )
    )
    assert [group.provider for group in picker.groups] == ["provider-b", "provider-a"]
    assert [model.id for model in picker.groups[0].models] == ["b1", "b2"]
    assert [model.id for model in picker.groups[1].models] == ["a1"]
    assert not picker.empty


def test_option_label_is_display_name_then_id() -> None:
    named = ModelOptionView.of(descriptor("m0", display_name="Friendly name"))
    anonymous = ModelOptionView.of(descriptor("m1"))
    assert named.label == "Friendly name · m0"
    assert anonymous.label == "m1"


def test_card_projects_every_parameter_of_the_descriptor() -> None:
    view = ModelOptionView.of(
        descriptor(
            "vision-1",
            "provider-v",
            display_name="Vision",
            upstream_model="gpt-vision",
            tool_calling=True,
            context_window=1000,
            max_output_tokens=100,
            modalities=("text", "image"),
            image_sources=("url", "base64"),
            image_detail=True,
            sampling=("temperature", "seed"),
            structured_output=("json_object",),
        )
    )
    assert view.id == "vision-1"
    assert view.provider == "provider-v"
    assert view.upstream_model == "gpt-vision"
    assert view.revision == "7"
    assert view.context_window == 1000
    assert view.max_output_tokens == 100
    assert view.tool_calling is True
    assert view.modalities == ("text", "image")
    assert view.image_sources == ("url", "base64")
    assert view.image_detail is True
    assert view.sampling == ("temperature", "seed")
    assert view.structured_output == ("json_object",)
    assert view.input_per_million == "1.5"
    assert view.output_per_million == "4"
    assert view.cached_input_per_million == ""
    assert view.currency == "USD"
    assert view.price_version == "v2"


def test_empty_catalog_yields_no_groups() -> None:
    picker = ModelPickerView.of(())
    assert picker.empty
    assert picker.groups == ()


# ---- the pages --------------------------------------------------------------


def test_sessions_page_groups_the_dropdown_and_shows_the_card(
    storage: LlmStorageModule,
) -> None:
    client, _session = signed_in_client(storage)
    response = client.get("/playground/sessions")
    assert response.status_code == 200
    # The provider name comes from the catalog descriptor, never a constant.
    assert '<optgroup label="openai-compatible">' in response.text
    assert "Default chat model · default" in response.text
    assert "Model parameters" in response.text
    assert "gpt-4o-mini" in response.text  # upstream id of the card
    assert "128000" in response.text  # context window
    assert "16384" in response.text  # max output
    assert "Tool calling" in response.text
    assert "Input modalities" in response.text
    assert "Revision" in response.text


def test_sessions_page_reports_an_empty_catalog(
    storage: LlmStorageModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _session = signed_in_client(storage)
    monkeypatch.setattr(
        AsyncChatService,
        "list_models",
        lambda self: chat_contracts.ModelCatalogResponse(models=()),
    )
    response = client.get("/playground/sessions")
    assert response.status_code == 200
    assert "No model is available in the catalog." in response.text
    assert "<optgroup" not in response.text


def test_new_msgids_render_in_the_selected_language(storage: LlmStorageModule) -> None:
    client, _session = signed_in_client(storage)
    client.cookies.set(WebI18n.LANGUAGE_COOKIE, "zh-CN")
    response = client.get("/playground/sessions")
    assert response.status_code == 200
    assert "模型参数" in response.text
    assert "工具调用" in response.text


async def test_send_records_the_served_upstream_model(storage: LlmStorageModule) -> None:
    provider = FakeChatProvider()
    service = AsyncPlaygroundService(
        AsyncPlaygroundRepository(storage),
        AsyncChatService(two_model_catalog(), provider),
    )
    created = await service.create(OWNER, PlaygroundSessionCreate(model="m0"))
    outcome = await service.send(created.id, OWNER, "hello")
    assert outcome.response.binding.model == "m0"
    assert outcome.response.binding.upstream_model == "upstream-m0"
    page = await service.page(created.id, OWNER)
    assert page is not None
    answer = page.messages[1]
    assert answer.model == "m0"
    assert answer.upstream_model == "upstream-m0"


async def test_page_shows_requested_and_served_model(storage: LlmStorageModule) -> None:
    client, session = signed_in_client(storage)
    session_id = create_session(client, session)
    sent = client.post(
        f"/playground/sessions/{session_id}/messages",
        data={"message": "route me", "model": "default", "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert sent.status_code == 303
    detail = client.get(f"/playground/sessions/{session_id}")
    assert detail.status_code == 200
    assert "Requested: default → served: gpt-4o-mini" in detail.text


async def test_page_without_upstream_shows_only_the_requested_model(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncPlaygroundRepository(storage)
    created = await repository.create(OWNER, PlaygroundSessionCreate())
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            PlaygroundMessageDraft(
                role=Role.ASSISTANT,
                parts=(TextPart(id="a1", text="an answer of an older row"),),
                model="legacy-model",
            ),
        ),
    )
    client, _session = signed_in_client(storage)
    detail = client.get(f"/playground/sessions/{created.id}")
    assert detail.status_code == 200
    assert "Requested: legacy-model" in detail.text
    assert "→ served:" not in detail.text
