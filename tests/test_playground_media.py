# tests/test_playground_media.py

"""Multimodal input: media references, capability gating, parts and rendering."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path

import pytest
from babel.messages.pofile import read_po
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.assist import FileRefPart, Message, Role, TextPart
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts import models as chat_contracts
from rhosocial.llm_center.contracts.errors import InvalidRequest
from rhosocial.llm_center.contracts.media import MediaLimits
from rhosocial.llm_center.contracts.playground import (
    PlaygroundMediaRef,
    PlaygroundMessageDraft,
    PlaygroundParts,
    PlaygroundSessionCreate,
    PlaygroundTranscript,
    PlaygroundUpload,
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
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.media import AsyncLocalMediaStore, LocalMediaStore
from rhosocial.llm_center.storage.playground import (
    AsyncPlaygroundAttachmentRepository,
    AsyncPlaygroundRepository,
)
from rhosocial.llm_center.web.csrf import CsrfProtector
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.identity import WebIdentity
from rhosocial.llm_center.web.routes import PlaygroundMediaCapability
from rhosocial.llm_center.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "test-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
OWNER = PrincipalKey(issuer=ISSUER, subject="user-1")
OTHER = PrincipalKey(issuer=ISSUER, subject="user-2")
MOMENT = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
URL = "https://images.example.test/chart.png"
#: A payload the sniffer reads as PNG (only the header signature is checked).
PNG = b"\x89PNG\r\n\x1a\n" + b"playground-image-bytes"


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


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "media.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def web_config(
    *,
    images: bool = True,
    detail: bool = False,
    image_sources: str = "url,base64",
    media_dir: str = "",
) -> LlmCenterConfig:
    env = {
        "LLM_CENTER_WEB_ENABLED": "true",
        "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
        "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
        "LLM_CENTER_PLAYGROUND_MEDIA_DIR": media_dir,
    }
    if images:
        env.update(
            {
                "LLM_CENTER_MODALITIES": "text,image",
                "LLM_CENTER_IMAGE_SOURCES": image_sources,
                "LLM_CENTER_IMAGE_DETAIL": "true" if detail else "false",
            }
        )
    return LlmCenterConfig.from_env(env)


def make_session(subject: str = "user-1") -> WebSession:
    identity = WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="llm-center-web",
        scopes=frozenset({Scopes.CHAT_INVOKE}),
        auth_time=MOMENT,
    )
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
    *,
    images: bool = True,
    detail: bool = False,
    image_sources: str = "url,base64",
    media_dir: str = "",
    subject: str = "user-1",
) -> tuple[TestClient, WebSession, FakeChatProvider]:
    session = make_session(subject=subject)
    provider = FakeChatProvider()
    app = LlmCenterApp.build(
        config=web_config(
            images=images,
            detail=detail,
            image_sources=image_sources,
            media_dir=media_dir,
        ),
        provider=provider,
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )
    client = TestClient(app.fastapi())
    client.cookies.set(SessionCookie.NAME, SessionCodec(SecretStr(WEB_KEY)).sign(session))
    return client, session, provider


def create_session(client: TestClient, session: WebSession, model: str = "") -> str:
    response = client.post(
        "/playground/sessions",
        data={"title": "Media session", "model": model, "csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def send(
    client: TestClient,
    session: WebSession,
    session_id: str,
    *,
    message: str = "look at this",
    image_url: str = "",
    image_alt: str = "",
    image_detail: str = "",
    model: str = "",
    image_file: tuple[str, bytes, str] | None = None,
):
    return client.post(
        f"/playground/sessions/{session_id}/messages",
        data={
            "message": message,
            "model": model,
            "image_url": image_url,
            "image_alt": image_alt,
            "image_detail": image_detail,
            "csrf_token": session.csrf_token,
        },
        files=None if image_file is None else {"image_file": image_file},
        follow_redirects=False,
    )


# ---- the typed reference ----------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://images.example.test/a.png",
        "http://images.example.test/a.png",
    ],
)
def test_url_accepts_only_http_schemes(url: str) -> None:
    media = PlaygroundMediaRef(reference=url, alt="A chart")
    assert media.reference == url


@pytest.mark.parametrize(
    "url",
    [
        "ftp://images.example.test/a.png",
        "javascript:alert(1)",
        "data:image/png;base64,AAAA",
        "file:///etc/passwd",
        "/relative/a.png",
        "https://user:secret@images.example.test/a.png",
        "https://images.example.test/a b.png",
    ],
)
def test_url_refuses_other_schemes_and_shapes(url: str) -> None:
    with pytest.raises(ValidationError):
        PlaygroundMediaRef(reference=url, alt="A chart")


def test_url_length_is_bounded() -> None:
    with pytest.raises(ValidationError):
        PlaygroundMediaRef(reference="https://example.test/" + "a" * 2048, alt="A chart")


def test_alt_text_is_required_and_normalized() -> None:
    with pytest.raises(ValidationError):
        PlaygroundMediaRef(reference=URL, alt="   ")
    with pytest.raises(ValidationError):
        PlaygroundMediaRef(reference=URL, alt="a" * 501)
    assert PlaygroundMediaRef(reference=URL, alt="  A   chart ").alt == "A chart"


def test_media_type_is_an_image_hint_or_empty() -> None:
    assert PlaygroundMediaRef(reference=URL, alt="A chart").media_type == ""
    assert PlaygroundMediaRef(reference=URL, alt="A chart", media_type="image/png").media_type == (
        "image/png"
    )
    with pytest.raises(ValidationError):
        PlaygroundMediaRef(reference=URL, alt="A chart", media_type="application/pdf")


def test_for_url_guesses_the_image_type_from_the_path() -> None:
    assert PlaygroundMediaRef.for_url(URL, "A chart").media_type == "image/png"
    assert PlaygroundMediaRef.for_url("https://example.test/a", "A chart").media_type == ""
    assert (
        PlaygroundMediaRef.for_url("https://example.test/a.jpg", "A chart").media_type
        == "image/jpeg"
    )


def test_detail_defaults_to_auto_and_is_a_closed_set() -> None:
    assert PlaygroundMediaRef(reference=URL, alt="A chart").detail == "auto"
    assert PlaygroundMediaRef(reference=URL, alt="A chart", detail="").detail == "auto"
    assert PlaygroundMediaRef(reference=URL, alt="A chart", detail="high").detail == "high"
    with pytest.raises(ValidationError):
        PlaygroundMediaRef(reference=URL, alt="A chart", detail="max")  # type: ignore[arg-type]


# ---- parts round trip -------------------------------------------------------


def test_media_part_round_trips_without_bytes() -> None:
    media = PlaygroundMediaRef.for_url(URL, "A chart", detail="low")
    part = PlaygroundTranscript.media_part("m1.image", media)
    assert isinstance(part, FileRefPart)
    assert part.media_id == URL
    assert part.media_type == "image/png"
    assert part.name == "A chart"
    assert PlaygroundTranscript.media_detail(part) == "low"

    encoded = PlaygroundParts.encode((part,))
    assert PlaygroundParts.decode(encoded) == (part,)
    payload = json.dumps(encoded)
    # The reference only: no payload, no data URL, no base64 blob.
    assert "base64" not in payload
    assert "data:image" not in payload
    assert encoded[0]["media_id"] == URL


def test_legacy_media_part_without_suffix_reads_as_auto() -> None:
    part = FileRefPart(id="file-1", media_id="media-1", name="chart.png")
    assert PlaygroundTranscript.media_detail(part) == "auto"


# ---- transcript mapping -----------------------------------------------------


def test_user_message_maps_media_to_the_contract_image_part() -> None:
    media = PlaygroundMediaRef.for_url(URL, "A chart", detail="high")
    message = Message(
        role=Role.USER,
        parts=(
            TextPart(id="t1", text="look"),
            PlaygroundTranscript.media_part("m1.image", media),
        ),
    )
    converted = PlaygroundTranscript.chat_message(message)
    assert converted is not None
    assert [part.type for part in converted.content] == ["text", "image"]
    image = converted.content[1]
    assert isinstance(image, chat_contracts.ImagePart)
    assert isinstance(image.source, chat_contracts.UrlSource)
    assert image.source.url == URL
    assert image.detail == "high"


def test_media_only_user_message_is_convertible() -> None:
    media = PlaygroundMediaRef.for_url(URL, "A chart")
    message = Message(role=Role.USER, parts=(PlaygroundTranscript.media_part("m1.image", media),))
    converted = PlaygroundTranscript.chat_message(message)
    assert converted is not None
    assert converted.content[0].type == "image"


def test_assistant_message_does_not_carry_media() -> None:
    media = PlaygroundMediaRef.for_url(URL, "A chart")
    message = Message(
        role=Role.ASSISTANT,
        parts=(
            TextPart(id="t1", text="the answer"),
            PlaygroundTranscript.media_part("m1.image", media),
        ),
    )
    converted = PlaygroundTranscript.chat_message(message)
    assert converted is not None
    assert [part.type for part in converted.content] == ["text"]


def test_http_url_is_stored_but_refused_when_sent() -> None:
    media = PlaygroundMediaRef(reference="http://images.example.test/a.png", alt="A chart")
    message = Message(role=Role.USER, parts=(PlaygroundTranscript.media_part("m1.image", media),))
    with pytest.raises(InvalidRequest) as caught:
        PlaygroundTranscript.chat_message(message)
    assert caught.value.details["reason"] == "insecure_url"


def test_non_image_media_is_refused_when_sent() -> None:
    message = Message(
        role=Role.USER,
        parts=(FileRefPart(id="f1", media_id=URL, media_type="application/pdf", name="report"),),
    )
    with pytest.raises(InvalidRequest):
        PlaygroundTranscript.chat_message(message)


def test_attachment_reference_without_resolution_is_refused() -> None:
    message = Message(
        role=Role.USER,
        parts=(FileRefPart(id="f1", media_id="attachment-id", media_type="image/png", name="x"),),
    )
    with pytest.raises(InvalidRequest) as caught:
        PlaygroundTranscript.chat_message(message)
    assert caught.value.details["reason"] == "missing_attachment"


# ---- capability gating ------------------------------------------------------


def capability(
    *,
    modalities: tuple[str, ...] = ("text",),
    image_sources: tuple[str, ...] = (),
    image_detail: bool = False,
) -> PlaygroundMediaCapability:
    from rhosocial.llm_center.web.routes import ModelOptionView

    descriptor = chat_contracts.ModelDescriptor(
        id="m1",
        provider="provider-a",
        upstream_model="upstream-m1",
        revision="1",
        capabilities=chat_contracts.ModelCapabilities(
            modalities=modalities,  # type: ignore[arg-type]
            image_sources=image_sources,  # type: ignore[arg-type]
            image_detail=image_detail,
        ),
        price=chat_contracts.ModelPrice(
            version="v1",
            currency="USD",
            input_per_million=0,
            output_per_million=0,
        ),
    )
    return PlaygroundMediaCapability.of(ModelOptionView.of(descriptor))


def test_text_only_model_disables_every_image_control() -> None:
    view = capability()
    assert view.supports_image is False
    assert view.supports_url is False
    assert view.supports_upload is False
    assert view.url_reason == "The selected model does not accept image input."


def test_url_model_enables_only_the_url_control() -> None:
    view = capability(modalities=("text", "image"), image_sources=("url",))
    assert view.supports_url is True
    assert view.supports_upload is False
    assert view.url_reason == ""
    assert view.upload_reason == "The selected model does not accept uploaded images."


def test_detail_hint_needs_the_detail_capability() -> None:
    without = capability(modalities=("text", "image"), image_sources=("url",))
    with_detail = capability(
        modalities=("text", "image"), image_sources=("url",), image_detail=True
    )
    assert without.supports_detail is False
    assert without.detail_reason == "The selected model does not accept an image detail hint."
    assert with_detail.supports_detail is True
    assert with_detail.detail_reason == ""


def test_unknown_model_disables_the_controls() -> None:
    view = PlaygroundMediaCapability.of(None)
    assert view.supports_url is False
    assert view.url_reason == "No model is available, so no image can be sent."


# ---- the pages --------------------------------------------------------------


async def test_composer_enables_the_url_control_for_an_image_model(
    storage: LlmStorageModule,
) -> None:
    client, session, _provider = signed_in_client(storage, detail=True)
    session_id = create_session(client, session)
    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert 'name="image_url"' in page.text
    assert 'name="image_detail"' in page.text
    assert '<fieldset class="card media-input" disabled>' not in page.text


async def test_composer_disables_the_controls_for_a_text_only_model(
    storage: LlmStorageModule,
) -> None:
    client, session, _provider = signed_in_client(storage, images=False)
    session_id = create_session(client, session)
    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert 'class="card media-input" disabled' in page.text
    assert "The selected model does not accept image input." in page.text


async def test_session_default_model_gates_the_composer(
    storage: LlmStorageModule,
) -> None:
    """The session's own model decides when the composer selects none."""
    client, session, _provider = signed_in_client(storage, images=False)
    session_id = create_session(client, session, model="default")
    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert 'class="card media-input" disabled' in page.text


async def test_send_with_image_appends_the_reference_and_renders_a_thumbnail(
    storage: LlmStorageModule,
) -> None:
    client, session, provider = signed_in_client(storage, detail=True)
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_url=URL,
        image_alt="Revenue chart",
        image_detail="high",
    )
    assert response.status_code == 303
    request = provider.calls[0].request
    image = request.messages[-1].content[1]
    assert isinstance(image, chat_contracts.ImagePart)
    assert image.source.url == URL
    assert image.detail == "high"

    page = client.get(f"/playground/sessions/{session_id}")
    assert page.status_code == 200
    assert f'src="{URL}"' in page.text
    assert 'alt="Revenue chart"' in page.text
    assert "Revenue chart" in page.text
    assert "assist-media--image" in page.text
    assert "https:" in page.headers["content-security-policy"]

    stored = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert stored is not None
    part = stored.messages[0].parts[1]
    assert isinstance(part, FileRefPart)
    assert part.media_id == URL
    assert part.name == "Revenue chart"
    payload = json.dumps(PlaygroundParts.encode(stored.messages[0].parts))
    assert "data:image" not in payload
    assert "base64" not in payload


async def test_missing_alt_is_rejected_before_the_provider(
    storage: LlmStorageModule,
) -> None:
    client, session, provider = signed_in_client(storage)
    session_id = create_session(client, session)
    response = send(client, session, session_id, image_url=URL)
    assert response.status_code == 200
    assert "invalid_request" in response.text
    assert "Enter an http(s) image URL with an alt text" in response.text
    assert provider.calls == []


async def test_non_http_image_url_is_rejected_before_the_provider(
    storage: LlmStorageModule,
) -> None:
    client, session, provider = signed_in_client(storage)
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_url="data:image/png;base64,AAAA",
        image_alt="A chart",
    )
    assert response.status_code == 200
    assert "invalid_request" in response.text
    assert provider.calls == []


async def test_http_image_url_is_reported_when_sent(storage: LlmStorageModule) -> None:
    client, session, provider = signed_in_client(storage)
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_url="http://images.example.test/a.png",
        image_alt="A chart",
    )
    assert response.status_code == 422
    assert "image URLs must use https" in response.text
    assert provider.calls == []


async def test_text_only_model_refuses_a_crafted_image_post(
    storage: LlmStorageModule,
) -> None:
    """A disabled control is not the gate: the service refuses the image too."""
    client, session, provider = signed_in_client(storage, images=False)
    session_id = create_session(client, session)
    response = send(client, session, session_id, image_url=URL, image_alt="A chart")
    assert response.status_code == 422
    assert "invalid_request" in response.text
    assert provider.calls == []


async def test_stored_media_parts_render_even_without_a_provider(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncPlaygroundRepository(storage)
    created = await repository.create(OWNER, PlaygroundSessionCreate(title="Media"))
    await repository.append(
        created.id,
        OWNER,
        0,
        (
            PlaygroundMessageDraft(
                role=Role.USER,
                parts=(
                    TextPart(id="t1", text="see these"),
                    PlaygroundTranscript.media_part(
                        "m1.image", PlaygroundMediaRef.for_url(URL, "A chart")
                    ),
                    FileRefPart(
                        id="m1.file",
                        media_id="https://example.test/report.pdf",
                        media_type="application/pdf",
                        name="report.pdf",
                    ),
                ),
            ),
        ),
    )
    client, _session, _provider = signed_in_client(storage)
    page = client.get(f"/playground/sessions/{created.id}")
    assert page.status_code == 200
    assert f'src="{URL}"' in page.text
    assert 'alt="A chart"' in page.text
    assert "assist-media--file" in page.text
    assert "report.pdf" in page.text


# ---- the local media store --------------------------------------------------


def test_local_media_store_round_trips(tmp_path: Path) -> None:
    store = LocalMediaStore(tmp_path)
    stored = store.save(b"payload")
    assert stored.byte_size == len(b"payload")
    assert store.read(stored.key) == b"payload"
    assert store.exists(stored.key) is True
    assert store.delete(stored.key) is True
    assert store.read(stored.key) is None
    assert store.delete(stored.key) is False


def test_local_media_store_refuses_foreign_keys(tmp_path: Path) -> None:
    store = LocalMediaStore(tmp_path)
    for key in ("../escape", "aa/../../escape", str(tmp_path / "absolute")):
        with pytest.raises(ValueError):
            store.path_for(key)
        assert store.read(key) is None
        assert store.delete(key) is False


async def test_async_media_store_matches_the_sync_twin(tmp_path: Path) -> None:
    store = AsyncLocalMediaStore(LocalMediaStore(tmp_path))
    stored = await store.save(b"payload")
    assert await store.read(stored.key) == b"payload"
    assert await store.exists(stored.key) is True
    assert await store.delete(stored.key) is True
    assert await store.read(stored.key) is None


# ---- attachments ------------------------------------------------------------


def test_upload_sniffs_its_type_and_refuses_other_payloads() -> None:
    upload = PlaygroundUpload(payload=PNG, alt="A chart")
    assert upload.media_type == "image/png"
    with pytest.raises(ValidationError):
        PlaygroundUpload(payload=b"plain text", alt="A chart")
    with pytest.raises(ValidationError):
        PlaygroundUpload(payload=b"", alt="A chart")
    with pytest.raises(ValidationError):
        PlaygroundUpload(payload=PNG, alt="   ")


def test_upload_enforces_the_size_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MediaLimits, "IMAGE_MAX_BYTES", 8)
    with pytest.raises(ValidationError):
        PlaygroundUpload(payload=PNG, alt="A chart")


def test_attachment_reference_is_an_id_not_a_path() -> None:
    media = PlaygroundMediaRef.for_attachment(
        "00000000-0000-0000-0000-000000000001",
        media_type="image/png",
        alt="A chart",
        detail="low",
    )
    part = PlaygroundTranscript.media_part("m1.image", media)
    assert part.media_id == "00000000-0000-0000-0000-000000000001"
    assert PlaygroundParts.decode(PlaygroundParts.encode((part,))) == (part,)
    with pytest.raises(ValidationError):
        PlaygroundMediaRef.for_attachment("../etc/passwd", media_type="image/png", alt="x")


def test_a_resolved_attachment_maps_to_an_inline_image() -> None:
    attachment_id = "00000000-0000-0000-0000-000000000001"
    media = PlaygroundMediaRef.for_attachment(
        attachment_id, media_type="image/png", alt="A chart", detail="high"
    )
    part = PlaygroundTranscript.media_part("m1.image", media)
    resolved = chat_contracts.ImagePart(
        source=chat_contracts.Base64Source(
            media_type="image/png",
            data=base64.b64encode(PNG).decode("ascii"),
        ),
        detail="high",
    )
    converted = PlaygroundTranscript.chat_message(
        Message(role=Role.USER, parts=(part,)), media={part.id: resolved}
    )
    assert converted is not None
    assert converted.content[0] == resolved


async def test_attachment_repository_is_owner_scoped(storage: LlmStorageModule) -> None:
    sessions = AsyncPlaygroundRepository(storage)
    attachments = AsyncPlaygroundAttachmentRepository(storage)
    created = await sessions.create(OWNER, PlaygroundSessionCreate())
    row = await attachments.create(
        created.id,
        OWNER,
        mime="image/png",
        byte_size=3,
        sha256="a" * 64,
        storage_key=f"aa/{'b' * 30}",
        alt="A chart",
    )
    assert await attachments.get(row.id, OWNER) == row
    assert await attachments.get(row.id, OTHER) is None
    assert [item.id for item in await attachments.list_for_session(created.id, OWNER)] == [row.id]
    assert await attachments.list_for_session(created.id, OTHER) == ()
    assert await attachments.delete(row.id, OTHER) is False
    assert await attachments.delete(row.id, OWNER) is True


# ---- uploads from the page --------------------------------------------------


async def test_upload_sends_inline_image_and_serves_it(
    storage: LlmStorageModule, tmp_path: Path
) -> None:
    media_dir = tmp_path / "media"
    client, session, provider = signed_in_client(storage, detail=True, media_dir=str(media_dir))
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_alt="Uploaded chart",
        image_detail="high",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert response.status_code == 303
    image = provider.calls[0].request.messages[-1].content[1]
    assert isinstance(image, chat_contracts.ImagePart)
    assert isinstance(image.source, chat_contracts.Base64Source)
    assert image.source.media_type == "image/png"
    assert base64.b64decode(image.source.data) == PNG
    assert image.detail == "high"

    page = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert page is not None
    part = page.messages[0].parts[1]
    assert isinstance(part, FileRefPart)
    assert part.media_type == "image/png"
    assert part.name == "Uploaded chart"
    # The part is a reference: the stored JSON never carries the bytes.
    stored = json.dumps(PlaygroundParts.encode(page.messages[0].parts))
    assert base64.b64encode(PNG).decode("ascii") not in stored

    attachment_url = f"/playground/sessions/{session_id}/attachments/{part.media_id}"
    detail = client.get(f"/playground/sessions/{session_id}")
    assert detail.status_code == 200
    assert attachment_url in detail.text
    served = client.get(attachment_url)
    assert served.status_code == 200
    assert served.content == PNG
    assert served.headers["content-type"] == "image/png"


async def test_uploaded_attachment_deleted_still_renders_the_page(
    storage: LlmStorageModule, tmp_path: Path
) -> None:
    media_dir = tmp_path / "media"
    client, session, _provider = signed_in_client(storage, media_dir=str(media_dir))
    session_id = create_session(client, session)
    sent = send(
        client,
        session,
        session_id,
        image_alt="Uploaded chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert sent.status_code == 303
    page = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert page is not None
    part = page.messages[0].parts[1]
    assert isinstance(part, FileRefPart)
    attachment_url = f"/playground/sessions/{session_id}/attachments/{part.media_id}"

    deleted = client.post(
        f"/playground/sessions/{session_id}/attachments/{part.media_id}/delete",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert deleted.status_code == 303
    gone = client.get(attachment_url)
    assert gone.status_code == 404
    assert "The attachment is no longer available." in gone.text
    rendered = client.get(f"/playground/sessions/{session_id}")
    assert rendered.status_code == 200
    assert "Uploaded chart" in rendered.text
    assert await AsyncPlaygroundAttachmentRepository(storage).get(part.media_id, OWNER) is None


async def test_manually_removed_file_degrades_instead_of_failing(
    storage: LlmStorageModule, tmp_path: Path
) -> None:
    media_dir = tmp_path / "media"
    client, session, _provider = signed_in_client(storage, media_dir=str(media_dir))
    session_id = create_session(client, session)
    sent = send(
        client,
        session,
        session_id,
        image_alt="Uploaded chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert sent.status_code == 303
    page = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert page is not None
    part = page.messages[0].parts[1]
    assert isinstance(part, FileRefPart)
    row = await AsyncPlaygroundAttachmentRepository(storage).get(part.media_id, OWNER)
    assert row is not None
    LocalMediaStore(media_dir).path_for(row.storage_key).unlink()

    assert client.get(f"/playground/sessions/{session_id}").status_code == 200
    assert (
        client.get(f"/playground/sessions/{session_id}/attachments/{part.media_id}").status_code
        == 404
    )
    # A turn replaying the dangling reference is refused with a typed error.
    refused = send(client, session, session_id, message="again")
    assert refused.status_code == 422
    assert "the referenced attachment file is missing" in refused.text


async def test_deleting_a_session_removes_attachment_rows_and_files(
    storage: LlmStorageModule, tmp_path: Path
) -> None:
    media_dir = tmp_path / "media"
    client, session, _provider = signed_in_client(storage, media_dir=str(media_dir))
    session_id = create_session(client, session)
    sent = send(
        client,
        session,
        session_id,
        image_alt="Uploaded chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert sent.status_code == 303
    page = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert page is not None
    part = page.messages[0].parts[1]
    assert isinstance(part, FileRefPart)
    row = await AsyncPlaygroundAttachmentRepository(storage).get(part.media_id, OWNER)
    assert row is not None
    stored = LocalMediaStore(media_dir).path_for(row.storage_key)
    assert stored.is_file()

    deleted = client.post(
        f"/playground/sessions/{session_id}/delete",
        data={"csrf_token": session.csrf_token},
        follow_redirects=False,
    )
    assert deleted.status_code == 303
    assert stored.exists() is False
    assert await AsyncPlaygroundAttachmentRepository(storage).get(part.media_id, OWNER) is None


async def test_foreign_user_cannot_read_an_attachment(
    storage: LlmStorageModule, tmp_path: Path
) -> None:
    media_dir = tmp_path / "media"
    owner_client, owner_session, _provider = signed_in_client(storage, media_dir=str(media_dir))
    session_id = create_session(owner_client, owner_session)
    sent = send(
        owner_client,
        owner_session,
        session_id,
        image_alt="Uploaded chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert sent.status_code == 303
    page = await AsyncPlaygroundRepository(storage).page(session_id, OWNER)
    assert page is not None
    part = page.messages[0].parts[1]
    assert isinstance(part, FileRefPart)

    other_client, _other_session, _other_provider = signed_in_client(
        storage, subject="user-2", media_dir=str(media_dir)
    )
    response = other_client.get(f"/playground/sessions/{session_id}/attachments/{part.media_id}")
    assert response.status_code == 404
    assert response.content != PNG


async def test_upload_of_a_non_image_is_refused(storage: LlmStorageModule, tmp_path: Path) -> None:
    client, session, provider = signed_in_client(storage, media_dir=str(tmp_path / "media"))
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_alt="Notes",
        image_file=("notes.txt", b"plain text", "text/plain"),
    )
    assert response.status_code == 200
    assert "The uploaded file is not a supported image" in response.text
    assert provider.calls == []


async def test_upload_without_alt_is_refused(storage: LlmStorageModule, tmp_path: Path) -> None:
    client, session, provider = signed_in_client(storage, media_dir=str(tmp_path / "media"))
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_alt="",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert response.status_code == 200
    assert "Enter an alt text for the uploaded image." in response.text
    assert provider.calls == []


async def test_upload_is_disabled_without_a_media_directory(
    storage: LlmStorageModule,
) -> None:
    client, session, provider = signed_in_client(storage)
    session_id = create_session(client, session)
    page = client.get(f"/playground/sessions/{session_id}")
    assert "Uploads are not configured in this deployment." in page.text
    response = send(
        client,
        session,
        session_id,
        image_alt="A chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert response.status_code == 422
    assert "Uploads are not configured in this deployment." in response.text
    assert provider.calls == []


async def test_upload_needs_the_base64_source(storage: LlmStorageModule, tmp_path: Path) -> None:
    client, session, provider = signed_in_client(
        storage, image_sources="url", media_dir=str(tmp_path / "media")
    )
    session_id = create_session(client, session)
    page = client.get(f"/playground/sessions/{session_id}")
    assert "The selected model does not accept uploaded images." in page.text
    response = send(
        client,
        session,
        session_id,
        image_alt="A chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert response.status_code == 422
    assert provider.calls == []


async def test_url_and_upload_together_are_refused(
    storage: LlmStorageModule, tmp_path: Path
) -> None:
    client, session, provider = signed_in_client(storage, media_dir=str(tmp_path / "media"))
    session_id = create_session(client, session)
    response = send(
        client,
        session,
        session_id,
        image_url=URL,
        image_alt="A chart",
        image_file=("chart.png", PNG, "image/png"),
    )
    assert response.status_code == 200
    assert "Attach either an image URL or an uploaded image, not both." in response.text
    assert provider.calls == []


# ---- catalogs ---------------------------------------------------------------


def test_new_msgids_are_translated_in_every_catalog() -> None:
    i18n = WebI18n.discover()
    msgids = (
        "Image",
        "Image URL",
        "Image description (alt text)",
        "Image detail",
        "Auto",
        "Detail",
        "No model is available, so no image can be sent.",
        "The selected model does not accept image input.",
        "The selected model does not accept image URLs.",
        "The selected model does not accept uploaded images.",
        "The selected model does not accept an image detail hint.",
        "Enter an http(s) image URL with an alt text, or leave the image empty.",
        "Upload an image",
        "Uploads are not configured in this deployment.",
        "Attach either an image URL or an uploaded image, not both.",
        "The uploaded file is not a supported image within the size limit.",
        "Enter an alt text for the uploaded image.",
        "An image is stored as a reference in your session; the alt text is required.",
        "Delete attachment",
        "The attachment is no longer available.",
    )
    for code in ("zh_CN", "ar", "fr", "ru", "es"):
        with (i18n.locales_dir / code / "LC_MESSAGES" / "messages.po").open("rb") as stream:
            catalog = read_po(stream)
        entries = {message.id: message for message in catalog if message.id}
        for msgid in msgids:
            assert msgid in entries, f"{code} misses {msgid!r}"
            assert entries[msgid].string, f"{code} leaves {msgid!r} untranslated"
