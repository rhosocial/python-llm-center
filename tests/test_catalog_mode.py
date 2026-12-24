# tests/test_catalog_mode.py

"""Runtime catalog modes: environment bootstrap versus database-managed catalog.

Everything runs on an in-process SQLite database and fake providers/resolvers;
no real provider endpoint, KMS or Keycloak is involved.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import ServiceUnavailable
from rhosocial.agentplane.security.base import Principal
from rhosocial.agentplane.shell.rest.errors import status_for

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.catalog_resolver import (
    CatalogResolver,
    EnvProviderSecretResolver,
)
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.app.import_env import EnvironmentConfigImporter
from rhosocial.llm_center.cli.database import DatabaseCli
from rhosocial.llm_center.contracts.models import AssistantMessage, TextPart, Usage
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.providers.openai.async_ import AsyncOpenAICompatibleProvider
from rhosocial.llm_center.storage import (
    AsyncCatalogRepository,
    AsyncProviderKeyRepository,
    LlmStorageModule,
)
from rhosocial.llm_center.storage.records import (
    AsyncModelVersionRecord,
    AsyncPriceVersionRecord,
    AsyncProviderAccountRecord,
    AsyncProviderKeyVersionRecord,
)

SECRET = "sk-super-secret-value"
KEY_REFERENCE = "env:LLM_CENTER_PROVIDER_API_KEY"
MODELS_READER = Principal(
    "models-reader",
    frozenset({"llm.models:read"}),
    issuer="https://id.example",
)
CHAT_CALLER = Principal(
    "chat-caller",
    frozenset({"llm.chat:invoke"}),
    issuer="https://id.example",
)


def db_config(**overrides: str) -> LlmCenterConfig:
    """A db-mode configuration; the environment values must not be used then."""
    env: dict[str, str] = {
        "LLM_CENTER_CATALOG_MODE": "db",
        "LLM_CENTER_PROVIDER_NAME": "openai",
        "LLM_CENTER_PROVIDER_BASE_URL": "https://api.example.test/v1",
        "LLM_CENTER_PROVIDER_API_KEY": SECRET,
        "LLM_CENTER_MODEL_ID": "gpt-test",
        "LLM_CENTER_UPSTREAM_MODEL": "gpt-test-upstream",
        "LLM_CENTER_MODEL_DISPLAY_NAME": "GPT test",
        "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
        "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    }
    env.update(overrides)
    return LlmCenterConfig.from_env(env)


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    database = tmp_path / "llm.db"
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


class FakeSecretResolver:
    """A secret store double: reference -> material, versions recorded."""

    def __init__(self, secrets: dict[str, str]) -> None:
        self.secrets = secrets
        self.requests: list[tuple[str, str]] = []

    async def resolve(self, reference: str, *, key_version: str) -> SecretStr:
        self.requests.append((reference, key_version))
        material = self.secrets.get(reference)
        if material is None:
            raise ServiceUnavailable(
                "provider secret is not available",
                details={"reason": "provider_secret_missing"},
            )
        return SecretStr(material)


class FakeChatProvider:
    """An async chat provider that answers without any network."""

    def __init__(self) -> None:
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        return self.iter_stream(call)

    async def iter_stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        self.calls.append(call)
        yield ProviderTextDelta(text="hello")
        yield ProviderFinished(
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )


async def seed(storage: LlmStorageModule, config: LlmCenterConfig) -> None:
    await EnvironmentConfigImporter(
        AsyncCatalogRepository(storage),
        AsyncProviderKeyRepository(storage),
        config,
    ).run()


def resolver_for(
    storage: LlmStorageModule,
    config: LlmCenterConfig,
    *,
    secrets: dict[str, str] | None = None,
    ttl_seconds: float = 3600.0,
    clock: Callable[[], float] = time.monotonic,
) -> CatalogResolver:
    return CatalogResolver(
        catalog=AsyncCatalogRepository(storage),
        keys=AsyncProviderKeyRepository(storage),
        secrets=FakeSecretResolver(secrets if secrets is not None else {KEY_REFERENCE: SECRET}),
        config=config,
        ttl_seconds=ttl_seconds,
        clock=clock,
    )


def chat_body() -> dict[str, object]:
    return {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}


async def test_db_mode_resolves_catalog_and_provider(storage: LlmStorageModule) -> None:
    config = db_config()
    await seed(storage, config)
    resolver = resolver_for(storage, config)

    snapshot = await resolver.refresh()

    assert snapshot.provider_name == "openai"
    assert snapshot.protocol == "openai_chat"
    assert snapshot.auth_style == "bearer"
    assert snapshot.base_url == "https://api.example.test/v1"
    assert snapshot.key_version == "1"
    assert [model.id for model in snapshot.catalog.models] == ["gpt-test"]
    assert snapshot.catalog.models[0].price.version == "v1"
    assert snapshot.settings.api_key.get_secret_value() == SECRET
    assert SECRET not in repr(snapshot.settings)
    assert isinstance(snapshot.provider, AsyncOpenAICompatibleProvider)


async def test_db_mode_anthropic_provider_uses_api_key_header(
    storage: LlmStorageModule,
) -> None:
    config = db_config(
        LLM_CENTER_PROVIDER_NAME="anthropic",
        LLM_CENTER_PROVIDER_BASE_URL="https://api.anthropic.com/v1",
        LLM_CENTER_PROVIDER_PROTOCOL="anthropic_messages",
        LLM_CENTER_MODEL_ID="claude-test",
        LLM_CENTER_UPSTREAM_MODEL="claude-test-upstream",
    )
    await seed(storage, config)
    resolver = resolver_for(storage, config)

    snapshot = await resolver.refresh()

    assert snapshot.protocol == "anthropic_messages"
    assert snapshot.auth_style == "x-api-key"
    assert snapshot.settings.anthropic_version == "2023-06-01"
    assert [model.id for model in snapshot.catalog.models] == ["claude-test"]


async def test_db_mode_without_provider_refuses_and_never_falls_back(
    storage: LlmStorageModule,
) -> None:
    # The environment names a perfectly usable provider; db mode ignores it.
    config = db_config(LLM_CENTER_MODEL_ID="env-only-model")
    resolver = resolver_for(storage, config)

    with pytest.raises(ServiceUnavailable) as refused:
        await resolver.refresh()

    assert refused.value.details["reason"] == "no_active_provider"
    assert not resolver.is_fresh()


async def test_db_mode_without_active_key_refuses(storage: LlmStorageModule) -> None:
    config = db_config()
    catalog = AsyncCatalogRepository(storage)
    await catalog.upsert_provider_account(
        EnvironmentConfigImporter(
            catalog,
            AsyncProviderKeyRepository(storage),
            config,
        ).account_input()
    )
    resolver = resolver_for(storage, config)

    with pytest.raises(ServiceUnavailable) as refused:
        await resolver.refresh()

    assert refused.value.details["reason"] == "no_active_key"


async def test_db_mode_without_enabled_model_refuses(storage: LlmStorageModule) -> None:
    config = db_config()
    catalog = AsyncCatalogRepository(storage)
    keys = AsyncProviderKeyRepository(storage)
    importer = EnvironmentConfigImporter(catalog, keys, config)
    account = await catalog.upsert_provider_account(importer.account_input())
    await keys.add(
        account.id,
        importer.key_reference(),
        importer.key_fingerprint(),
        config.provider_key_version,
    )
    resolver = resolver_for(storage, config)

    with pytest.raises(ServiceUnavailable) as refused:
        await resolver.refresh()

    assert refused.value.details["reason"] == "no_enabled_model"


async def test_db_mode_unresolvable_secret_refuses(storage: LlmStorageModule) -> None:
    config = db_config()
    await seed(storage, config)
    resolver = resolver_for(storage, config, secrets={})

    with pytest.raises(ServiceUnavailable) as refused:
        await resolver.refresh()

    assert refused.value.details["reason"] == "provider_secret_missing"


async def test_env_secret_resolver_reads_reference_only() -> None:
    resolver = EnvProviderSecretResolver({"KEY": "material"})

    assert (await resolver.resolve("env:KEY", key_version="1")).get_secret_value() == "material"
    with pytest.raises(ServiceUnavailable) as unsupported:
        await resolver.resolve("kms://llm/key", key_version="1")
    assert unsupported.value.details["reason"] == "unsupported_key_reference"
    with pytest.raises(ServiceUnavailable) as missing:
        await resolver.resolve("env:MISSING", key_version="1")
    assert missing.value.details["reason"] == "provider_secret_missing"


async def test_invalidate_refreshes_the_snapshot(storage: LlmStorageModule) -> None:
    config = db_config()
    await seed(storage, config)
    resolver = resolver_for(storage, config, ttl_seconds=3600.0)
    first = await resolver.refresh()
    assert await resolver.refresh() is first

    extra = config.model_descriptor().model_copy(update={"id": "gpt-extra", "revision": "2"})
    repository = AsyncCatalogRepository(storage)
    await repository.save_model(extra)
    assert [model.id for model in (await resolver.refresh()).catalog.models] == ["gpt-test"]

    resolver.invalidate()
    refreshed = await resolver.refresh()
    assert refreshed is not first
    assert [model.id for model in refreshed.catalog.models] == ["gpt-extra", "gpt-test"]


async def test_ttl_expiry_refreshes_the_snapshot(storage: LlmStorageModule) -> None:
    now = [0.0]
    config = db_config()
    await seed(storage, config)
    resolver = resolver_for(
        storage,
        config,
        ttl_seconds=10.0,
        clock=lambda: now[0],
    )
    first = await resolver.refresh()

    now[0] = 5.0
    assert await resolver.refresh() is first

    now[0] = 11.0
    refreshed = await resolver.refresh()
    assert refreshed is not first


async def test_app_db_mode_serves_models_and_chat(storage: LlmStorageModule) -> None:
    provider = FakeChatProvider()
    app = LlmCenterApp.build(
        config=db_config(),
        storage=storage,
        provider=provider,
        secret_resolver=FakeSecretResolver({KEY_REFERENCE: SECRET}),
    )
    await seed(storage, app.config)

    listed = await app.application.dispatch(
        "models.list",
        ActionContext(input={}, identity=MODELS_READER),
    )
    assert [model.id for model in listed.models] == ["gpt-test"]

    response = await app.application.dispatch(
        "chat.complete",
        ActionContext(input=chat_body(), identity=CHAT_CALLER),
    )
    assert response.binding.model == "gpt-test"
    assert response.binding.provider == "openai"
    assert len(provider.calls) == 1
    assert provider.calls[0].model.id == "gpt-test"


async def test_app_db_mode_without_provider_is_unavailable(
    storage: LlmStorageModule,
) -> None:
    app = LlmCenterApp.build(
        config=db_config(),
        storage=storage,
        provider=FakeChatProvider(),
        secret_resolver=FakeSecretResolver({KEY_REFERENCE: SECRET}),
    )

    with pytest.raises(ServiceUnavailable) as refused:
        await app.application.dispatch(
            "models.list",
            ActionContext(input={}, identity=MODELS_READER),
        )

    assert refused.value.details["reason"] == "no_active_provider"
    assert status_for(refused.value) == 503


async def test_manifest_reports_the_resolved_db_catalog(
    storage: LlmStorageModule,
) -> None:
    # The environment names an embeddings model; db mode must not advertise it
    # before (or instead of) the resolved storage catalog.
    app = LlmCenterApp.build(
        config=db_config(LLM_CENTER_MODEL_ID="env-model", LLM_CENTER_EMBEDDINGS="true"),
        storage=storage,
        provider=FakeChatProvider(),
        secret_resolver=FakeSecretResolver({KEY_REFERENCE: SECRET}),
    )
    await seed(
        storage,
        db_config(LLM_CENTER_MODEL_ID="db-model", LLM_CENTER_EMBEDDINGS="true"),
    )

    assert app.manifest.capabilities["embeddings"]["models"] == []
    runtime = await app.runtime_manifest()
    assert runtime.capabilities["embeddings"]["models"] == ["db-model"]


async def test_app_db_mode_requires_storage() -> None:
    with pytest.raises(ServiceUnavailable) as refused:
        LlmCenterApp.build(config=db_config())

    assert refused.value.details["reason"] == "catalog_storage_missing"


async def test_env_mode_keeps_the_environment_catalog() -> None:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_MODEL_ID": "env-model",
            "LLM_CENTER_UPSTREAM_MODEL": "env-upstream",
        }
    )
    app = LlmCenterApp.build(config=config, provider=FakeChatProvider())

    assert config.catalog_mode == "env"
    assert app.catalog_resolver is None
    assert [model.id for model in app.catalog.models] == ["env-model"]


def test_catalog_mode_parsing() -> None:
    assert LlmCenterConfig.from_env({}).catalog_mode == "env"
    assert LlmCenterConfig.from_env({"LLM_CENTER_CATALOG_MODE": " DB "}).catalog_mode == "db"
    assert LlmCenterConfig.from_env({"LLM_CENTER_CATALOG_MODE": ""}).catalog_mode == "env"


async def test_import_env_is_idempotent_and_stores_no_secret(
    storage: LlmStorageModule,
) -> None:
    config = db_config()
    catalog = AsyncCatalogRepository(storage)
    keys = AsyncProviderKeyRepository(storage)
    importer = EnvironmentConfigImporter(catalog, keys, config)

    first = await importer.run()
    second = await importer.run()

    assert first.account_id == second.account_id
    assert first.key_added is True
    assert second.key_added is False
    accounts = await catalog.list_provider_accounts()
    assert accounts.total == 1
    assert accounts.accounts[0].provider == "openai"
    active = await keys.active_for(first.account_id)
    assert active is not None
    assert active.key_version == "1"
    versions = await keys.list_versions(first.account_id)
    assert len(versions.keys) == 1
    listed = await catalog.list_models()
    assert [model.id for model in listed.models] == ["gpt-test"]

    async with storage.connection():
        account_rows = await AsyncProviderAccountRecord.query().all()
        key_rows = await AsyncProviderKeyVersionRecord.query().all()
        model_rows = await AsyncModelVersionRecord.query().all()
        price_rows = await AsyncPriceVersionRecord.query().all()
    assert len(price_rows) == 1
    for row in (*account_rows, *key_rows, *model_rows):
        assert SECRET not in row.model_dump_json()
    assert all(row.key_reference == KEY_REFERENCE for row in account_rows)
    assert all(row.key_reference == KEY_REFERENCE for row in key_rows)


async def test_database_cli_imports_environment_idempotently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("LLM_CENTER_DB_SCHEMA", "main")
    monkeypatch.setenv("LLM_CENTER_PROVIDER_NAME", "openai")
    monkeypatch.setenv("LLM_CENTER_PROVIDER_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("LLM_CENTER_PROVIDER_API_KEY", SECRET)
    monkeypatch.setenv("LLM_CENTER_MODEL_ID", "cli-model")
    monkeypatch.setenv("LLM_CENTER_UPSTREAM_MODEL", "cli-upstream")
    bootstrap = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema="main",
    )
    try:
        await SchemaApplier.provision_module(bootstrap, schema="main")
    finally:
        await bootstrap.close()
    cli = DatabaseCli(
        backend_factory=lambda settings: AsyncSQLiteBackend(
            SQLiteConnectionConfig(database=str(database))
        )
    )
    parser = cli.build_parser()
    assert parser.parse_args(["config", "import-env"]).config_command == "import-env"
    assert await cli.run(parser.parse_args(["config", "import-env"])) == 0
    assert await cli.run(parser.parse_args(["config", "import-env"])) == 0

    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database))),
        schema="main",
    )
    try:
        catalog = AsyncCatalogRepository(module)
        accounts = await catalog.list_provider_accounts()
        assert accounts.total == 1
        assert [model.id for model in (await catalog.list_models()).models] == ["cli-model"]
        keys = AsyncProviderKeyRepository(module)
        assert len((await keys.list_versions(accounts.accounts[0].id)).keys) == 1
    finally:
        await module.close()
