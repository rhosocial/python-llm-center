# tests/test_byok_quota.py

"""BYOK key versions and principal/client quota policies on in-process SQLite."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import NotFound, PermissionDenied, ServiceUnavailable
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.admin import (
    ProviderKeyAddInput,
    ProviderKeyListInput,
    ProviderKeyStatusInput,
    ProviderKeyVersionView,
    QuotaPolicyDisableInput,
    QuotaPolicyQuery,
    QuotaPolicyUpsertInput,
)
from rhosocial.llm_center.contracts.errors import InvalidRequest, QuotaExceeded
from rhosocial.llm_center.contracts.models import ChatRequest
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.quota import QuotaPolicy
from rhosocial.llm_center.models import (
    AsyncProviderAccountRecord,
    AsyncProviderKeyVersionRecord,
    AsyncQuotaPolicyRecord,
)
from rhosocial.llm_center.services.accounting import AsyncRequestAccounting
from rhosocial.llm_center.storage import (
    AsyncCatalogRepository,
    AsyncIdempotencyRepository,
    AsyncProviderKeyRepository,
    AsyncQuotaPolicyRepository,
    AsyncQuotaRepository,
    AsyncUsageRepository,
    LlmStorageModule,
    QuotaPolicyResolver,
)

CONFIG = LlmCenterConfig.from_env({})
PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1", client_id="console")
ADMIN = Principal(
    "admin",
    frozenset({"llm.providers:admin", "llm.usage:read", "llm.quota:admin"}),
    issuer="https://id.example",
)
READER = Principal("reader", frozenset({"llm.usage:read"}), issuer="https://id.example")
PLAIN = Principal("plain", frozenset({"llm.chat:invoke"}), issuer="https://id.example")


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


def chat_request() -> ChatRequest:
    return ChatRequest.from_protocol_data(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    )


async def provider_account(storage: LlmStorageModule) -> int:
    from rhosocial.llm_center.app.actions import ProviderAccountInput

    view = await AsyncCatalogRepository(storage).upsert_provider_account(
        ProviderAccountInput(
            provider="openai",
            protocol="openai_chat",
            base_url="https://api.example/v1",
            key_reference="kms://llm/openai/primary",
            key_fingerprint="sha256:primary",
            key_version="1",
        )
    )
    return view.id


async def test_key_version_lifecycle_and_rotation_invariant(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncProviderKeyRepository(storage)
    account_id = await provider_account(storage)

    first = await repository.add(account_id, "kms://llm/openai/v1", "sha256:v1", "1")
    assert first.status == "active"
    second = await repository.add(account_id, "kms://llm/openai/v2", "sha256:v2", "2")
    assert second.status == "active"

    async with storage.connection():
        rows = await AsyncProviderKeyVersionRecord.query().all()
        account = await AsyncProviderAccountRecord.query().one()
    assert sum(1 for row in rows if row.status == "active") == 1
    assert {row.key_version: row.status for row in rows} == {"1": "retired", "2": "active"}
    assert account is not None
    assert account.key_version == "2"
    assert account.key_reference == "kms://llm/openai/v2"

    selected = await repository.active_for(account_id)
    assert selected is not None
    assert selected.key_version == "2"

    activated = await repository.activate(account_id, "1")
    assert activated.status == "active"
    async with storage.connection():
        rows = await AsyncProviderKeyVersionRecord.query().all()
    assert {row.key_version: row.status for row in rows} == {"1": "active", "2": "retired"}

    retired = await repository.retire(account_id, "1")
    assert retired.status == "retired"
    assert await repository.active_for(account_id) is None
    async with storage.connection():
        account = await AsyncProviderAccountRecord.query().one()
    assert account is not None
    assert account.key_reference == ""
    assert account.key_version == ""

    staged = await repository.add(
        account_id,
        "kms://llm/openai/v3",
        "sha256:v3",
        "3",
        activate=False,
    )
    assert staged.status == "retired"
    assert await repository.active_for(account_id) is None
    assert (await repository.activate(account_id, "3")).status == "active"


async def test_key_version_outputs_never_carry_the_reference(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncProviderKeyRepository(storage)
    account_id = await provider_account(storage)
    reference = "kms://very-secret-location/llm/openai"
    added = await repository.add(account_id, reference, "sha256:abc", "1")
    listed = await repository.list_versions(account_id)
    for payload in (added.model_dump_json(), listed.model_dump_json()):
        assert "kms://" not in payload
        assert "very-secret-location" not in payload
    assert set(ProviderKeyVersionView.model_fields) == {
        "id",
        "account_id",
        "key_version",
        "key_fingerprint",
        "status",
        "weight",
        "created_at",
    }
    assert [key.key_version for key in listed.keys] == ["1"]


async def test_key_version_guards(storage: LlmStorageModule) -> None:
    repository = AsyncProviderKeyRepository(storage)
    account_id = await provider_account(storage)
    with pytest.raises(NotFound):
        await repository.add(999, "kms://llm/openai/v1", "sha256:v1", "1")
    await repository.add(account_id, "kms://llm/openai/v1", "sha256:v1", "1")
    with pytest.raises(InvalidRequest):
        await repository.add(account_id, "kms://llm/openai/v1b", "sha256:v1b", "1")
    await repository.revoke(account_id, "1")
    with pytest.raises(InvalidRequest):
        await repository.activate(account_id, "1")
    with pytest.raises(NotFound):
        await repository.retire(account_id, "missing")
    with pytest.raises(NotFound):
        await repository.list_versions(999)


async def test_quota_policy_resolution_precedence(storage: LlmStorageModule) -> None:
    repository = AsyncQuotaPolicyRepository(storage)
    default = QuotaPolicy(window_kind="minute", window_tokens=7)
    resolver = QuotaPolicyResolver(repository, default)
    principal = PrincipalKey(
        issuer="https://id.example",
        subject="user-1",
        client_id="console",
    )

    def upsert(**overrides: object) -> QuotaPolicyUpsertInput:
        data: dict[str, object] = {
            "issuer": "https://id.example",
            "limit_tokens": 10,
        }
        data.update(overrides)
        return QuotaPolicyUpsertInput.model_validate(data)

    await repository.upsert(upsert(limit_tokens=11))
    await repository.upsert(upsert(client_id="console", limit_tokens=22))
    await repository.upsert(upsert(subject="user-1", limit_tokens=33))
    await repository.upsert(upsert(subject="user-1", client_id="console", limit_tokens=44))

    assert (await resolver.resolve(principal)).window_tokens == 44
    await repository.disable(
        QuotaPolicyDisableInput(issuer="https://id.example", subject="user-1", client_id="console")
    )
    assert (await resolver.resolve(principal)).window_tokens == 33
    await repository.disable(QuotaPolicyDisableInput(issuer="https://id.example", subject="user-1"))
    assert (await resolver.resolve(principal)).window_tokens == 22
    await repository.disable(
        QuotaPolicyDisableInput(issuer="https://id.example", client_id="console")
    )
    assert (await resolver.resolve(principal)).window_tokens == 11
    await repository.disable(QuotaPolicyDisableInput(issuer="https://id.example"))
    assert (await resolver.resolve(principal)).window_tokens == 7

    other_issuer = PrincipalKey(issuer="https://other.example", subject="user-1")
    assert (await resolver.resolve(other_issuer)).window_tokens == 7


async def test_quota_policy_upsert_updates_one_scope(storage: LlmStorageModule) -> None:
    repository = AsyncQuotaPolicyRepository(storage)
    first = await repository.upsert(
        QuotaPolicyUpsertInput(issuer="https://id.example", limit_tokens=10)
    )
    second = await repository.upsert(
        QuotaPolicyUpsertInput(issuer="https://id.example", limit_tokens=20, priority=3)
    )
    assert first.id == second.id
    assert second.limit_tokens == 20
    assert second.priority == 3
    listed = await repository.list(QuotaPolicyQuery())
    assert len(listed.policies) == 1


async def test_quota_priority_breaks_legacy_duplicate_wildcards(
    storage: LlmStorageModule,
) -> None:
    repository = AsyncQuotaPolicyRepository(storage)
    resolver = QuotaPolicyResolver(repository, QuotaPolicy(window_tokens=1))
    async with storage.connection():
        await AsyncQuotaPolicyRecord(
            issuer="https://id.example",
            subject=None,
            client_id=None,
            window_kind="minute",
            limit_tokens=5,
            priority=1,
        ).save()
        await AsyncQuotaPolicyRecord(
            issuer="https://id.example",
            subject=None,
            client_id=None,
            window_kind="minute",
            limit_tokens=9,
            priority=9,
        ).save()
    principal = PrincipalKey(issuer="https://id.example", subject="user-1")
    assert (await resolver.resolve(principal)).window_tokens == 9


async def test_quota_enforcement_per_principal_and_client(
    storage: LlmStorageModule,
) -> None:
    policies = AsyncQuotaPolicyRepository(storage)
    default = QuotaPolicy(window_kind="minute", window_tokens=1000)
    resolver = QuotaPolicyResolver(policies, default)
    quota = AsyncQuotaRepository(storage)
    await policies.upsert(
        QuotaPolicyUpsertInput(
            issuer="https://id.example",
            subject="limited",
            client_id="cli-a",
            window_kind="minute",
            limit_tokens=5,
        )
    )
    limited = PrincipalKey(issuer="https://id.example", subject="limited", client_id="cli-a")
    other = PrincipalKey(issuer="https://id.example", subject="other", client_id="cli-b")

    limited_policy = await resolver.resolve(limited)
    assert limited_policy.window_tokens == 5
    assert (await quota.reserve(limited, 5, "v1", limited_policy)).active
    with pytest.raises(QuotaExceeded) as caught:
        await quota.reserve(limited, 1, "v1", limited_policy)
    assert caught.value.retry_after is not None
    assert caught.value.retry_after > 0

    other_policy = await resolver.resolve(other)
    assert other_policy.window_tokens == 1000
    assert (await quota.reserve(other, 100, "v1", other_policy)).active


async def test_accounting_uses_the_resolved_policy(storage: LlmStorageModule) -> None:
    policies = AsyncQuotaPolicyRepository(storage)
    await policies.upsert(
        QuotaPolicyUpsertInput(
            issuer="https://id.example",
            subject="user-1",
            limit_tokens=1,
        )
    )
    resolver = QuotaPolicyResolver(policies, QuotaPolicy(window_tokens=0))
    accounting = AsyncRequestAccounting(
        AsyncUsageRepository(storage),
        AsyncIdempotencyRepository(storage),
        quota=AsyncQuotaRepository(storage),
        policy=QuotaPolicy(window_tokens=0),
        policy_resolver=resolver,
    )
    selection = CONFIG.catalog().select(chat_request())
    with pytest.raises(QuotaExceeded):
        await accounting.begin(chat_request(), selection, PRINCIPAL)
    # Another principal falls back to the disabled default: no reservation.
    other = PrincipalKey(issuer="https://id.example", subject="unlimited")
    claim = await accounting.begin(chat_request(), selection, other)
    assert claim.reservation.active is False


async def test_admin_actions_for_keys_and_policies(storage: LlmStorageModule) -> None:
    app = LlmCenterApp.build(config=CONFIG, storage=storage)
    account_id = await provider_account(storage)

    added = await app.application.dispatch(
        "providers.keys.add",
        ActionContext(
            input=ProviderKeyAddInput(
                account_id=account_id,
                key_reference="kms://llm/openai/v1",
                key_fingerprint="sha256:v1",
                key_version="1",
            ),
            identity=ADMIN,
        ),
    )
    assert added.status == "active"
    assert "kms://" not in added.model_dump_json()

    listed = await app.application.dispatch(
        "providers.keys.list",
        ActionContext(input=ProviderKeyListInput(account_id=account_id), identity=ADMIN),
    )
    assert [key.key_version for key in listed.keys] == ["1"]

    activated = await app.application.dispatch(
        "providers.keys.activate",
        ActionContext(
            input=ProviderKeyStatusInput(account_id=account_id, key_version="1"),
            identity=ADMIN,
        ),
    )
    assert activated.status == "active"
    retired = await app.application.dispatch(
        "providers.keys.retire",
        ActionContext(
            input=ProviderKeyStatusInput(account_id=account_id, key_version="1"),
            identity=ADMIN,
        ),
    )
    assert retired.status == "retired"

    policy = await app.application.dispatch(
        "quota.policies.upsert",
        ActionContext(
            input=QuotaPolicyUpsertInput(issuer="https://id.example", limit_tokens=50),
            identity=ADMIN,
        ),
    )
    assert policy.limit_tokens == 50
    policies = await app.application.dispatch(
        "quota.policies.list", ActionContext(input=QuotaPolicyQuery(), identity=READER)
    )
    assert [item.id for item in policies.policies] == [policy.id]
    disabled = await app.application.dispatch(
        "quota.policies.disable",
        ActionContext(
            input=QuotaPolicyDisableInput(issuer="https://id.example"),
            identity=ADMIN,
        ),
    )
    assert disabled.is_active is False
    active = await app.application.dispatch(
        "quota.policies.list", ActionContext(input=QuotaPolicyQuery(), identity=READER)
    )
    assert active.policies == ()
    everything = await app.application.dispatch(
        "quota.policies.list",
        ActionContext(input=QuotaPolicyQuery(include_inactive=True), identity=READER),
    )
    assert len(everything.policies) == 1


async def test_admin_action_scopes(storage: LlmStorageModule) -> None:
    app = LlmCenterApp.build(config=CONFIG, storage=storage)
    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "quota.policies.upsert",
            ActionContext(
                input=QuotaPolicyUpsertInput(issuer="https://id.example", limit_tokens=1),
                identity=READER,
            ),
        )
    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "quota.policies.list", ActionContext(input=QuotaPolicyQuery(), identity=PLAIN)
        )
    with pytest.raises(PermissionDenied):
        await app.application.dispatch(
            "providers.keys.list",
            ActionContext(input=ProviderKeyListInput(account_id=1), identity=READER),
        )


async def test_admin_actions_without_storage_fail_closed() -> None:
    app = LlmCenterApp.build(config=CONFIG)
    with pytest.raises(ServiceUnavailable):
        await app.application.dispatch(
            "providers.keys.list",
            ActionContext(input=ProviderKeyListInput(account_id=1), identity=ADMIN),
        )
    with pytest.raises(ServiceUnavailable):
        await app.application.dispatch(
            "quota.policies.list", ActionContext(input=QuotaPolicyQuery(), identity=ADMIN)
        )
