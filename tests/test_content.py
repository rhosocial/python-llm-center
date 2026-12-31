# tests/test_content.py

"""Governed content retention: keyring, cipher, redaction, storage, replay, reads."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import (
    NotFound,
    PermissionDenied,
    ServiceUnavailable,
    StateConflict,
)
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.content import (
    ContentPolicy,
    ContentReadInput,
    RetentionMode,
)
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ReasoningPart,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.models import (
    AsyncContentAuditRecord,
    AsyncContentRecord,
    AsyncRequestRecord,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.services.accounting import AsyncRequestAccounting
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.storage import (
    AsyncContentRepository,
    AsyncIdempotencyRepository,
    AsyncUsageRepository,
    ContentCipher,
    ContentRedactor,
    EnvContentKeyProvider,
    KmsContentKeyProvider,
    LlmStorageModule,
)

KEY_V1 = base64.b64encode(b"k" * 32).decode()
KEY_V2 = base64.b64encode(b"n" * 32).decode()
KEYS = f"v1:{KEY_V1},v2:{KEY_V2}"

CONFIG = LlmCenterConfig.from_env(
    {
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    }
)
PRINCIPAL = PrincipalKey(
    issuer="https://id.example",
    subject="user-1",
    client_id="console",
)
OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    database = tmp_path / "content.db"
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def key_provider(active: str = "v1") -> EnvContentKeyProvider:
    return EnvContentKeyProvider.from_spec(KEYS, active)


def cipher(active: str = "v1") -> ContentCipher:
    return ContentCipher(key_provider(active))


def content_repository(
    storage: LlmStorageModule,
    *,
    mode: RetentionMode = "both",
    redact: tuple[str, ...] = (),
    ttl_seconds: int = 604_800,
    max_bytes: int = 1_048_576,
) -> AsyncContentRepository:
    return AsyncContentRepository(
        storage,
        cipher(),
        ContentPolicy(
            mode=mode,
            ttl_seconds=ttl_seconds,
            max_bytes=max_bytes,
            redact_patterns=redact,
        ),
    )


def chat_request(**overrides: object) -> ChatRequest:
    data: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello secret world"}],
            }
        ]
    }
    data.update(overrides)
    return ChatRequest.from_protocol_data(data)


def chat_response(request: ChatRequest, text: str = "hello back") -> ChatResponse:
    selection = CONFIG.catalog().select(request)
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    from rhosocial.llm_center.contracts.cost import CostCalculator

    return ChatResponse(
        message=AssistantMessage(content=(TextPart(text=text),)),
        finish_reason="stop",
        usage=usage,
        cost=CostCalculator.compute(usage, selection.descriptor.price),
        binding=selection.binding,
        trace_id="trace-1",
    )


class CountingProvider:
    """A provider that counts calls so replay can prove it did not run."""

    def __init__(self) -> None:
        self.complete_calls = 0
        self.stream_calls = 0

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.complete_calls += 1
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello back"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall):
        self.stream_calls += 1
        yield ProviderTextDelta(text="hello ")
        yield ProviderTextDelta(text="back")
        yield ProviderFinished(
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )


def accounting_for(
    storage: LlmStorageModule,
    content: AsyncContentRepository | None,
) -> AsyncRequestAccounting:
    return AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
        content=content,
    )


# ---- keyring and cipher ----------------------------------------------------


def test_keyring_parsing_and_secrecy() -> None:
    provider = key_provider("v2")
    assert provider.active_key().version == "v2"
    assert provider.key_for("v1") is not None
    assert provider.key_for("missing") is None
    assert "kkkk" not in repr(provider.active_key())
    assert KEY_V1 not in repr(provider.active_key())

    with pytest.raises(ValueError):
        EnvContentKeyProvider.from_spec("", "v1")
    with pytest.raises(ValueError):
        EnvContentKeyProvider.from_spec("v1:not-base64!", "v1")
    with pytest.raises(ValueError):
        EnvContentKeyProvider.from_spec(f"v1:{base64.b64encode(b'short').decode()}", "v1")
    with pytest.raises(ValueError):
        EnvContentKeyProvider.from_spec(f"v1:{KEY_V1}", "v2")


async def test_kms_keyring_fetches_needed_versions() -> None:
    class FakeKms:
        def __init__(self) -> None:
            self.fetched: list[str] = []

        async def active_version(self) -> str:
            return "v2"

        async def key(self, version: str) -> bytes:
            self.fetched.append(version)
            return (b"a" if version == "v1" else b"b") * 32

    client = FakeKms()
    provider = await KmsContentKeyProvider.create(client, ["v1"])
    assert provider.active_key().version == "v2"
    assert provider.key_for("v1") is not None
    assert client.fetched == ["v1", "v2"]

    class ShortKms(FakeKms):
        async def key(self, version: str) -> bytes:
            return b"short"

    with pytest.raises(ValueError):
        await KmsContentKeyProvider.create(ShortKms(), ["v1"])


def test_cipher_round_trip_and_aad_binding() -> None:
    engine = cipher()
    payload = engine.encrypt(b"top secret", aad="1:response:iss:sub")
    assert payload.key_version == "v1"
    assert payload.size_bytes == 10
    assert engine.decrypt(payload, aad="1:response:iss:sub") == b"top secret"

    with pytest.raises(ServiceUnavailable):
        engine.decrypt(payload, aad="1:request:iss:sub")
    with pytest.raises(ServiceUnavailable):
        engine.decrypt(payload, aad="2:response:iss:sub")

    tampered = payload.model_copy(
        update={"ciphertext": bytes([payload.ciphertext[0] ^ 1]) + payload.ciphertext[1:]}
    )
    with pytest.raises(ServiceUnavailable):
        engine.decrypt(tampered, aad="1:response:iss:sub")

    with pytest.raises(ServiceUnavailable):
        cipher().decrypt(
            payload.model_copy(update={"key_version": "v9"}),
            aad="1:response:iss:sub",
        )


def test_rotated_key_decrypts_old_rows() -> None:
    old = cipher("v1").encrypt(b"kept", aad="aad")
    assert cipher("v2").decrypt(old, aad="aad") == b"kept"


def test_redactor_covers_text_and_tool_arguments() -> None:
    redactor = ContentRedactor((r"sk-[A-Za-z0-9]+",))
    assert redactor.enabled
    assert redactor.text("key sk-abc123") == "key [redacted]"
    assert redactor.value({"nested": ["sk-abc123", 1]}) == {"nested": ["[redacted]", 1]}

    request = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "name": "lookup",
                            "arguments": {"token": "sk-abc123"},
                        }
                    ],
                }
            ]
        }
    )
    redacted = redactor.request(request)
    assert redacted.messages[0].tool_calls[0].arguments == {"token": "[redacted]"}

    disabled = ContentRedactor()
    assert disabled.request(request) is request


def test_redactor_covers_reasoning_text_but_not_opaque_fields() -> None:
    redactor = ContentRedactor((r"sk-[A-Za-z0-9]+",))
    message = AssistantMessage(
        reasoning=(
            ReasoningPart(text="token sk-abc123", signature="sk-opaque-signature"),
            ReasoningPart(provider_data={"redacted_thinking": "sk-opaque"}),
        )
    )
    redacted = redactor.assistant(message)
    assert redacted.reasoning[0].text == "token [redacted]"
    # Signatures and provider data are opaque provider state: kept verbatim.
    assert redacted.reasoning[0].signature == "sk-opaque-signature"
    assert redacted.reasoning[1].provider_data == {"redacted_thinking": "sk-opaque"}

    request = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "assistant",
                    "reasoning": [{"text": "token sk-abc123", "signature": "sk-signature"}],
                }
            ]
        }
    )
    redacted_request = redactor.request(request)
    assert redacted_request.messages[0].reasoning[0].text == "token [redacted]"
    assert redacted_request.messages[0].reasoning[0].signature == "sk-signature"


# ---- repository -----------------------------------------------------------


async def test_store_and_load_content(storage: LlmStorageModule) -> None:
    repository = content_repository(storage)
    request = chat_request()
    response = chat_response(request)
    written = await repository.store(
        1,
        PRINCIPAL,
        request=request,
        response=response,
        trace_id="trace-1",
        client_id="console",
    )
    assert written == ("request", "response")
    assert await repository.owner_of(1) == PRINCIPAL

    own = await repository.load(1, PRINCIPAL)
    assert own is not None
    assert own.principal.same_identity(PRINCIPAL)
    assert own.request == request
    assert own.response == response
    assert own.expires_at is not None

    assert await repository.load(1, OTHER) is None
    crossed = await repository.load(1, OTHER, cross_principal=True)
    assert crossed is not None
    assert crossed.response == response

    async with storage.connection():
        rows = await AsyncContentRecord.query().all()
    assert len(rows) == 2
    for row in rows:
        assert b"hello" not in row.ciphertext
        assert row.key_version == "v1"


async def test_retention_modes_and_size_limit(storage: LlmStorageModule) -> None:
    request = chat_request()
    response = chat_response(request)

    off = content_repository(storage, mode="off")
    assert await off.store(1, PRINCIPAL, request=request, response=response) == ()

    response_only = content_repository(storage, mode="response")
    assert await response_only.store(2, PRINCIPAL, request=request, response=response) == (
        "response",
    )
    view = await response_only.load(2, PRINCIPAL)
    assert view is not None
    assert view.request is None
    assert view.response == response

    both = content_repository(storage, mode="both")
    assert await both.store(3, PRINCIPAL, request=request) == ("request",)

    limited = content_repository(storage, max_bytes=1024)
    large = ChatRequest.from_protocol_data(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x" * 4096}]}]}
    )
    large_response = chat_response(large, text="y" * 4096)
    assert await limited.store(4, PRINCIPAL, request=large, response=large_response) == ()


async def test_expiry_and_purge(storage: LlmStorageModule) -> None:
    repository = content_repository(storage, ttl_seconds=60)
    request = chat_request()
    await repository.store(7, PRINCIPAL, request=request, response=chat_response(request))

    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    async with storage.connection():
        rows = await AsyncContentRecord.query().all()
        for row in rows:
            row.expires_at = past.replace(tzinfo=None)
            await row.save()

    assert await repository.owner_of(7) is None
    assert await repository.load(7, PRINCIPAL) is None
    assert await repository.purge() == 2
    async with storage.connection():
        assert await AsyncContentRecord.query().all() == []
        audit = await AsyncContentAuditRecord.query().all()
    assert len(audit) == 1
    assert audit[0].action == "purge"
    assert audit[0].outcome == "deleted:2"


# ---- replay ---------------------------------------------------------------


async def test_non_streaming_replay_does_not_call_the_provider(
    storage: LlmStorageModule,
) -> None:
    content = content_repository(storage)
    provider = CountingProvider()
    service = AsyncChatService(CONFIG.catalog(), provider, accounting_for(storage, content))
    request = chat_request(idempotency_key="replay-1")

    first = await service.complete(request, principal=PRINCIPAL)
    second = await service.complete(request, principal=PRINCIPAL)
    assert second == first
    assert provider.complete_calls == 1
    async with storage.connection():
        requests = await AsyncRequestRecord.query().all()
        audit = await AsyncContentAuditRecord.query().all()
    assert len(requests) == 1
    assert [(entry.action, entry.outcome) for entry in audit] == [("replay", "ok")]


async def test_streaming_replay_emits_events_without_calling_the_provider(
    storage: LlmStorageModule,
) -> None:
    content = content_repository(storage)
    provider = CountingProvider()
    service = AsyncChatService(CONFIG.catalog(), provider, accounting_for(storage, content))
    request = chat_request(stream=True, idempotency_key="replay-stream")

    first = [event async for event in await service.stream(request, principal=PRINCIPAL)]
    second = [event async for event in await service.stream(request, principal=PRINCIPAL)]
    assert provider.stream_calls == 1
    assert [event.type for event in second] == [
        "response_started",
        "text_delta",
        "usage",
        "response_completed",
    ]
    assert second[-1].response == first[-1].response


async def test_replay_falls_back_to_conflict_when_content_is_gone(
    storage: LlmStorageModule,
) -> None:
    content = content_repository(storage)
    provider = CountingProvider()
    service = AsyncChatService(CONFIG.catalog(), provider, accounting_for(storage, content))
    request = chat_request(idempotency_key="replay-gone")
    await service.complete(request, principal=PRINCIPAL)

    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    async with storage.connection():
        for row in await AsyncContentRecord.query().all():
            row.expires_at = past.replace(tzinfo=None)
            await row.save()

    with pytest.raises(StateConflict):
        await service.complete(request, principal=PRINCIPAL)
    assert provider.complete_calls == 1


async def test_replay_refuses_tampered_content(storage: LlmStorageModule) -> None:
    content = content_repository(storage)
    provider = CountingProvider()
    service = AsyncChatService(CONFIG.catalog(), provider, accounting_for(storage, content))
    request = chat_request(idempotency_key="replay-tampered")
    await service.complete(request, principal=PRINCIPAL)

    async with storage.connection():
        row = (
            await AsyncContentRecord.query()
            .where(AsyncContentRecord.c.content_kind == "response")
            .one()
        )
        assert row is not None
        row.ciphertext = bytes([row.ciphertext[0] ^ 1]) + row.ciphertext[1:]
        await row.save()

    with pytest.raises(ServiceUnavailable):
        await service.complete(request, principal=PRINCIPAL)
    assert provider.complete_calls == 1


# ---- content read surface -------------------------------------------------


def app_with_content(storage: LlmStorageModule) -> LlmCenterApp:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_CONTENT_RETENTION": "both",
            "LLM_CENTER_CONTENT_KEYS": KEYS,
            "LLM_CENTER_CONTENT_ACTIVE_KEY": "v1",
        }
    )
    return LlmCenterApp.build(
        config=config,
        provider=CountingProvider(),
        storage=storage,
    )


async def test_content_read_action_scoping_and_audit(
    storage: LlmStorageModule,
) -> None:
    app = app_with_content(storage)
    assert app.content is not None
    request = chat_request()
    await app.content.store(
        11,
        PRINCIPAL,
        request=request,
        response=chat_response(request),
    )

    own = Principal(
        "user-1",
        frozenset({"llm.content:read"}),
        issuer="https://id.example",
        client_id="console",
    )
    view = await app.application.dispatch(
        "content.read", ActionContext(input={"request_id": 11}, identity=own)
    )
    assert view.request == request

    other = Principal(
        "user-2",
        frozenset({"llm.content:read"}),
        issuer="https://id.example",
    )
    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "content.read", ActionContext(input={"request_id": 11}, identity=other)
        )

    admin = Principal(
        "admin",
        frozenset({"llm.content:read", "llm.content:admin"}),
        issuer="https://id.example",
    )
    crossed = await app.application.dispatch(
        "content.read", ActionContext(input={"request_id": 11}, identity=admin)
    )
    assert crossed.principal.same_identity(PRINCIPAL)

    missing = Principal(
        "user-1",
        frozenset({"llm.content:read"}),
        issuer="https://id.example",
        client_id="console",
    )
    with pytest.raises(NotFound):
        await app.application.dispatch(
            "content.read", ActionContext(input={"request_id": 999}, identity=missing)
        )

    outcomes = [(entry.action, entry.outcome) for entry in await app.content.audit_entries()]
    assert ("read", "ok") in outcomes
    assert ("read", "denied") in outcomes
    assert ("read", "missing") in outcomes


async def test_content_read_principal_filter_needs_admin_and_matches_exactly(
    storage: LlmStorageModule,
) -> None:
    app = app_with_content(storage)
    assert app.content is not None
    request = chat_request()
    await app.content.store(21, PRINCIPAL, request=request, response=chat_response(request))

    reader = Principal("user-2", frozenset({"llm.content:read"}), issuer="https://id.example")
    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "content.read",
            ActionContext(
                input={"request_id": 21, "principal_subject": "user-1"},
                identity=reader,
            ),
        )

    admin = Principal(
        "admin",
        frozenset({"llm.content:read", "llm.content:admin"}),
        issuer="https://id.example",
    )
    view = await app.application.dispatch(
        "content.read",
        ActionContext(
            input={
                "request_id": 21,
                "principal_issuer": "https://id.example",
                "principal_subject": "user-1",
            },
            identity=admin,
        ),
    )
    assert view.request == request

    with pytest.raises(NotFound):
        await app.application.dispatch(
            "content.read",
            ActionContext(input={"request_id": 21, "principal_subject": "user-9"}, identity=admin),
        )

    with pytest.raises(ValueError):
        ContentReadInput(request_id=21, principal_subject="user-*")


async def test_content_read_without_storage_is_unavailable() -> None:
    app = LlmCenterApp.build(config=CONFIG, provider=CountingProvider())
    identity = Principal(
        "user-1",
        frozenset({"llm.content:read"}),
        issuer="https://id.example",
    )
    with pytest.raises(ServiceUnavailable):
        await app.application.dispatch(
            "content.read", ActionContext(input={"request_id": 1}, identity=identity)
        )


async def test_database_cli_accepts_purge_content() -> None:
    from rhosocial.llm_center.cli.database import DatabaseCli

    parser = DatabaseCli().build_parser()
    assert parser.parse_args(["purge-content"]).command == "purge-content"
    assert parser.parse_args(["partitions"]).months_ahead == 1
    assert parser.parse_args(["partitions", "--months-ahead", "3"]).months_ahead == 3
