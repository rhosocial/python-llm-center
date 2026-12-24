# tests/test_provider_registry.py

"""Provider registry: known catalog, account lifecycle, scopes and provisioning.

Storage tests run the real repositories on an in-process SQLite database; the
provisioning test proves both paths: a fresh database (tables already carry the
columns, so the ALTER is skipped) and an older database (columns are added back).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from ddl_support import SchemaApplier
from pydantic import ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import NotFound, PermissionDenied, ServiceUnavailable
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.admin import ProviderAccountInput, ProviderAccountView
from rhosocial.llm_center.contracts.errors import InvalidRequest
from rhosocial.llm_center.contracts.providers import (
    KnownProvider,
    KnownProviderCatalog,
    ProviderProtocols,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderReply,
)
from rhosocial.llm_center.storage import AsyncCatalogRepository, LlmStorageModule

CONFIG = LlmCenterConfig.from_env({})


class FakeProvider:
    """A provider that refuses to be called: these tests never chat."""

    async def complete(self, call: ProviderCall) -> ProviderReply:
        raise NotImplementedError

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        empty: tuple[ProviderDelta, ...] = ()
        for delta in empty:
            yield delta


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "llm.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def account_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "provider": "openai",
        "protocol": "openai_chat",
        "display_name": "OpenAI primary",
        "base_url": "https://api.openai.com/v1",
        "key_reference": "kms://llm/openai/primary",
        "key_fingerprint": "sha256:abcd",
        "key_version": "1",
        "region": "us",
    }
    data.update(overrides)
    return data


def account(**overrides: Any) -> ProviderAccountInput:
    return ProviderAccountInput.model_validate(account_data(**overrides))


def reader() -> Principal:
    return Principal(
        "reader",
        frozenset({"llm.providers:read"}),
        issuer="https://id.example",
    )


def admin() -> Principal:
    return Principal(
        "admin",
        frozenset({"llm.providers:read", "llm.providers:admin"}),
        issuer="https://id.example",
    )


def plain() -> Principal:
    return Principal("plain", frozenset({"llm.chat:invoke"}), issuer="https://id.example")


def test_known_provider_catalog_is_validated_data() -> None:
    ids = KnownProviderCatalog.ids()
    expected = {
        "openai",
        "azure_openai",
        "anthropic",
        "google",
        "deepseek",
        "zhipu",
        "moonshot",
        "nvidia",
        "openrouter",
        "custom",
    }
    assert expected <= set(ids)
    assert len(set(ids)) == len(ids)

    openai = KnownProviderCatalog.get("openai")
    assert openai is not None
    assert openai.default_base_url.startswith("https://")
    assert openai.supports(ProviderProtocols.OPENAI_CHAT)
    assert not openai.supports(ProviderProtocols.ANTHROPIC_MESSAGES)

    custom = KnownProviderCatalog.get("custom")
    assert custom is not None
    assert custom.is_custom is True
    assert custom.default_base_url == ""
    assert custom.supports(ProviderProtocols.ANTHROPIC_MESSAGES)

    assert KnownProviderCatalog.get("missing") is None
    listing = KnownProviderCatalog.response()
    assert listing.providers == KnownProviderCatalog.all()
    assert listing.providers[-1].id == "custom"


def test_nvidia_nim_catalog_entry() -> None:
    nvidia = KnownProviderCatalog.get("nvidia")
    assert nvidia is not None
    assert nvidia.id == "nvidia"
    assert nvidia.display_name == "NVIDIA NIM"
    # The documented API-catalog endpoint; a deployment may override it.
    assert nvidia.default_base_url == "https://integrate.api.nvidia.com/v1"
    assert nvidia.protocols == (ProviderProtocols.OPENAI_CHAT,)
    assert nvidia.supports(ProviderProtocols.OPENAI_CHAT)
    assert not nvidia.supports(ProviderProtocols.ANTHROPIC_MESSAGES)
    assert nvidia.is_custom is False


def test_market_priority_catalog_entries() -> None:
    expected = {
        "google": (
            "Google Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1"),
        "zhipu": ("Zhipu GLM", "https://open.bigmodel.cn/api/paas/v4"),
        "moonshot": ("Moonshot Kimi", "https://api.moonshot.cn/v1"),
    }
    for provider_id, (display_name, base_url) in expected.items():
        entry = KnownProviderCatalog.get(provider_id)
        assert entry is not None
        assert entry.id == provider_id
        assert entry.display_name == display_name
        assert entry.default_base_url == base_url
        assert entry.protocols == (ProviderProtocols.OPENAI_CHAT,)
        assert entry.is_custom is False


def test_azure_openai_catalog_entry() -> None:
    azure = KnownProviderCatalog.get("azure_openai")
    assert azure is not None
    assert azure.display_name == "Azure OpenAI"
    # The resource and deployment are deployment-specific; the operator supplies them.
    assert azure.default_base_url == ""
    assert azure.requires_operator_base_url is True
    assert azure.auth_style == "api_key_header"
    assert azure.protocols == (ProviderProtocols.OPENAI_CHAT,)
    assert azure.is_custom is False


def test_known_provider_catalog_keeps_custom_last() -> None:
    providers = KnownProviderCatalog.all()
    assert providers[-1].id == "custom"
    assert providers[-1].is_custom is True
    assert all(not entry.is_custom for entry in providers[:-1])
    ids = KnownProviderCatalog.ids()
    assert ids.index("nvidia") < ids.index("custom")


def test_known_provider_rejects_inconsistent_entries() -> None:
    with pytest.raises(ValidationError):
        KnownProvider(
            id="empty",
            display_name="Empty",
            default_base_url="https://empty.example/v1",
            protocols=(),
        )
    with pytest.raises(ValidationError):
        KnownProvider(
            id="duplicate",
            display_name="Duplicate",
            default_base_url="https://duplicate.example/v1",
            protocols=(ProviderProtocols.OPENAI_CHAT, ProviderProtocols.OPENAI_CHAT),
        )
    with pytest.raises(ValidationError):
        KnownProvider(
            id="no-url",
            display_name="No URL",
            protocols=(ProviderProtocols.OPENAI_CHAT,),
        )
    operator_url = KnownProvider(
        id="operator-url",
        display_name="Operator URL",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
        requires_operator_base_url=True,
    )
    assert operator_url.default_base_url == ""
    assert operator_url.auth_style == "bearer"
    with pytest.raises(ValidationError):
        KnownProvider(
            id="custom-with-url",
            display_name="Custom",
            default_base_url="https://custom.example/v1",
            protocols=ProviderProtocols.ALL,
            is_custom=True,
        )


def test_account_input_refuses_unknown_provider() -> None:
    with pytest.raises(InvalidRequest):
        ProviderAccountInput.from_protocol_data(account_data(provider="unknown"))


def test_account_input_refuses_unsupported_protocol() -> None:
    with pytest.raises(InvalidRequest):
        ProviderAccountInput.from_protocol_data(
            account_data(provider="anthropic", protocol="openai_chat")
        )


def test_account_input_accepts_nvidia_nim() -> None:
    nvidia = account(
        provider="nvidia",
        protocol="openai_chat",
        base_url="https://integrate.api.nvidia.com/v1",
        key_reference="kms://llm/nvidia/primary",
        key_fingerprint="sha256:nvidia",
        key_version="1",
    )
    assert nvidia.provider == "nvidia"
    assert nvidia.protocol == "openai_chat"
    assert nvidia.base_url == "https://integrate.api.nvidia.com/v1"

    parsed = ProviderAccountInput.from_protocol_data(
        account_data(
            provider="nvidia",
            protocol="openai_chat",
            base_url="https://integrate.api.nvidia.com/v1",
        )
    )
    assert parsed.provider == "nvidia"

    # NIM only speaks the OpenAI-compatible protocol in the catalog.
    with pytest.raises(InvalidRequest):
        ProviderAccountInput.from_protocol_data(
            account_data(provider="nvidia", protocol="anthropic_messages")
        )


def test_provider_account_models_carry_no_secret_fields() -> None:
    secret_names = {"api_key", "secret", "password", "token", "client_secret"}
    for model in (ProviderAccountInput, ProviderAccountView):
        assert secret_names.isdisjoint(model.model_fields)
    with pytest.raises(ValidationError):
        account(api_key="sk-never-store-me")


def test_custom_provider_requires_display_name() -> None:
    with pytest.raises(ValidationError):
        account(provider="custom", display_name="")
    with pytest.raises(InvalidRequest):
        ProviderAccountInput.from_protocol_data(account_data(provider="custom", display_name=""))

    custom = account(provider="custom", display_name="Acme gateway")
    assert custom.provider == "custom"
    assert custom.display_name == "Acme gateway"


async def test_provider_account_repository_lifecycle(storage: LlmStorageModule) -> None:
    repository = AsyncCatalogRepository(storage)
    saved = await repository.upsert_provider_account(account())
    assert saved.id > 0
    assert saved.protocol == "openai_chat"
    assert saved.is_active is True
    assert saved.key_reference == "kms://llm/openai/primary"

    # Uniqueness stays (provider, region): the same pair updates in place.
    updated = await repository.upsert_provider_account(
        account(base_url="https://api.openai.com/v2", key_version="2")
    )
    assert updated.id == saved.id
    assert updated.base_url == "https://api.openai.com/v2"
    # A different region is a different account.
    other = await repository.upsert_provider_account(account(region="eu"))
    assert other.id != saved.id

    listed = await repository.list_provider_accounts()
    assert [item.id for item in listed.accounts] == [saved.id, other.id]
    assert listed.total == 2
    assert listed.limit == 50
    assert listed.offset == 0

    page = await repository.list_provider_accounts(limit=1, offset=1)
    assert [item.id for item in page.accounts] == [other.id]
    assert page.total == 2
    assert page.limit == 1
    assert page.offset == 1

    empty = await repository.list_provider_accounts(offset=10)
    assert empty.accounts == ()
    assert empty.total == 2

    fetched = await repository.get_provider_account(saved.id)
    assert fetched == updated
    assert await repository.get_provider_account(999) is None

    disabled = await repository.disable_provider_account(saved.id)
    assert disabled is not None
    assert disabled.is_active is False
    assert (await repository.get_provider_account(saved.id)) == disabled
    # Disabling twice keeps the state; no secret operation is involved.
    assert (await repository.disable_provider_account(saved.id)) == disabled

    assert await repository.delete_provider_account(saved.id) is True
    assert await repository.get_provider_account(saved.id) is None
    assert await repository.delete_provider_account(saved.id) is False
    assert await repository.disable_provider_account(saved.id) is None


async def test_provider_actions_scopes_and_dispatch(storage: LlmStorageModule) -> None:
    app = LlmCenterApp.build(config=CONFIG, provider=FakeProvider(), storage=storage)

    known = await app.application.dispatch(
        "providers.known", ActionContext(input={}, identity=reader())
    )
    assert known.providers[-1].id == "custom"

    empty = await app.application.dispatch(
        "providers.list", ActionContext(input={}, identity=reader())
    )
    assert empty.accounts == ()

    created = await app.application.dispatch(
        "providers.upsert",
        ActionContext(input=account_data(), identity=admin()),
    )
    assert isinstance(created, ProviderAccountView)
    assert created.protocol == "openai_chat"

    fetched = await app.application.dispatch(
        "providers.get",
        ActionContext(input={"account_id": created.id}, identity=reader()),
    )
    assert fetched == created

    listed = await app.application.dispatch(
        "providers.list", ActionContext(input={}, identity=reader())
    )
    assert [item.id for item in listed.accounts] == [created.id]

    disabled = await app.application.dispatch(
        "providers.disable",
        ActionContext(input={"account_id": created.id}, identity=admin()),
    )
    assert disabled.is_active is False

    deleted = await app.application.dispatch(
        "providers.delete",
        ActionContext(input={"account_id": created.id}, identity=admin()),
    )
    assert deleted.account_id == created.id
    assert deleted.deleted is True

    with pytest.raises(NotFound):
        await app.application.dispatch(
            "providers.get",
            ActionContext(input={"account_id": created.id}, identity=reader()),
        )

    for action_id in ("providers.list", "providers.get", "providers.known"):
        with pytest.raises(PermissionDenied):
            await app.application.dispatch(
                action_id, ActionContext(input={"account_id": 1}, identity=plain())
            )
    for action_id in ("providers.upsert", "providers.disable", "providers.delete"):
        with pytest.raises(PermissionDenied):
            await app.application.dispatch(
                action_id,
                ActionContext(input={"account_id": 1, **account_data()}, identity=reader()),
            )


async def test_provider_reads_without_storage_fail_closed() -> None:
    app = LlmCenterApp.build(config=CONFIG, provider=FakeProvider())
    known = await app.application.dispatch(
        "providers.known", ActionContext(input={}, identity=reader())
    )
    assert known.providers
    with pytest.raises(ServiceUnavailable):
        await app.application.dispatch("providers.list", ActionContext(input={}, identity=reader()))


async def test_fresh_database_provisions_without_duplicate_columns(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "fresh.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_provider_accounts")
            }
        assert {"protocol", "display_name"} <= columns
    finally:
        await module.close()


async def test_existing_database_gains_provider_columns(tmp_path: Path) -> None:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "old.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            # Rebuild the pre-provider-column shape: the table predates them.
            await backend.execute('ALTER TABLE "llm_provider_accounts" DROP COLUMN "protocol"')
            await backend.execute('ALTER TABLE "llm_provider_accounts" DROP COLUMN "display_name"')
            backend.introspector.clear_cache()
            old_columns = {
                info.name
                for info in await backend.introspector.list_columns("llm_provider_accounts")
            }
        assert "protocol" not in old_columns
        assert "display_name" not in old_columns

        await SchemaApplier.provision_module(module)
        async with module.connection() as backend:
            upgraded = {
                info.name
                for info in await backend.introspector.list_columns("llm_provider_accounts")
            }
            request_columns = {
                info.name for info in await backend.introspector.list_columns("llm_requests")
            }
        assert {"protocol", "display_name"} <= upgraded
        assert {"local_user_id", "caller_app_id", "parent_request_id"} <= request_columns
        await SchemaApplier.provision_module(module)
    finally:
        await module.close()
