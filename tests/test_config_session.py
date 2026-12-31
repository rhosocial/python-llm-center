# tests/test_config_session.py

"""Stored settings, the settings cipher and the CLI-started Web configuration session."""

from __future__ import annotations

import asyncio
import io
import re
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.errors import ServiceUnavailable
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.cli.lightweight import LightweightCli
from rhosocial.llm_center.contracts.config import (
    ConfigAuditAction,
    ConfigSessionCode,
    ConfigSessionStatus,
    IpAllowlist,
    SettingRegistry,
    StoredSettings,
)
from rhosocial.llm_center.contracts.errors import InvalidRequest
from rhosocial.llm_center.contracts.models import AssistantMessage, TextPart, Usage
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.models import AsyncConfigSessionRecord, AsyncSystemSettingRecord
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.storage import (
    AsyncConfigSessionRepository,
    AsyncSettingsRepository,
    LlmStorageModule,
    SettingsCipher,
)
from rhosocial.llm_center.web.config_session import ConfigSessionCookieCodec
from rhosocial.llm_center.web.session import SignedCookie

MASTER_KEY = "test-master-key-0123456789abcdef01234567"
WEB_KEY = "test-web-session-key-0123456789abcdef"
ACTOR = PrincipalKey(issuer="local", subject="cli")
MOMENT = datetime(2026, 12, 18, 9, 0, 5, tzinfo=timezone.utc)


class FakeChatProvider:
    """A provider that answers deterministically; the Web pages never call it here."""

    async def complete(self, call: ProviderCall) -> ProviderReply:
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="ok"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=1, output_tokens=1, source="provider"),
        )

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        yield ProviderTextDelta(text="ok")
        yield ProviderFinished(finish_reason="stop")


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "config.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


@pytest.fixture
def cipher() -> SettingsCipher:
    return SettingsCipher(SecretStr(MASTER_KEY))


def make_config(**overrides: str) -> LlmCenterConfig:
    values = {
        "LLM_CENTER_WEB_ENABLED": "true",
        "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
        "LLM_CENTER_PUBLIC_BASE_URL": "https://llm.example.test",
        "LLM_CENTER_MASTER_KEY": MASTER_KEY,
        "LLM_CENTER_PROVIDER_BASE_URL": "https://env.example/v1",
    }
    values.update(overrides)
    return LlmCenterConfig.from_env(values)


def make_app(storage: LlmStorageModule, config: LlmCenterConfig | None = None) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=config or make_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        storage=storage,
    )


def web_client(
    app: LlmCenterApp,
    *,
    host: str = "127.0.0.1",
    https: bool = True,
) -> TestClient:
    return TestClient(
        app.fastapi(),
        base_url="https://testserver" if https else "http://testserver",
        client=(host, 50000),
    )


def code_for(secret: str, moment: datetime | None = None) -> str:
    return ConfigSessionCode.code(secret, moment or datetime.now(timezone.utc))


def csrf_from(html: str) -> str:
    match = re.search(r'name="csrf_token" value="([^"]+)"', html)
    assert match is not None
    return match.group(1)


# ---- the rotating code ------------------------------------------------------


def test_hotp_accepts_the_current_and_previous_window() -> None:
    secret = "0123456789abcdef0123456789abcdef01234567"
    code = ConfigSessionCode.code(secret, MOMENT)
    assert len(code) == 6 and code.isdigit()
    assert ConfigSessionCode.matches(secret, code, MOMENT)
    # One window later the printed code is the previous window's: still accepted.
    assert ConfigSessionCode.matches(secret, code, MOMENT + timedelta(seconds=30))
    # Two windows later it is stale.
    assert not ConfigSessionCode.matches(secret, code, MOMENT + timedelta(seconds=60))
    # A code from a future window is never accepted early.
    assert not ConfigSessionCode.matches(secret, code, MOMENT - timedelta(seconds=30))


def test_hotp_rejects_malformed_and_wrong_codes() -> None:
    secret = "0123456789abcdef0123456789abcdef01234567"
    code = ConfigSessionCode.code(secret, MOMENT)
    wrong = f"{(int(code) + 1) % 1_000_000:06d}"
    assert not ConfigSessionCode.matches(secret, wrong, MOMENT)
    assert not ConfigSessionCode.matches(secret, "12345", MOMENT)
    assert not ConfigSessionCode.matches(secret, "abcdef", MOMENT)
    assert not ConfigSessionCode.matches(secret, "", MOMENT)
    with pytest.raises(ValueError):
        ConfigSessionCode.code("", MOMENT)


def test_hotp_rotates_between_windows() -> None:
    secret = "0123456789abcdef0123456789abcdef01234567"
    assert ConfigSessionCode.code(secret, MOMENT) != ConfigSessionCode.code(
        secret, MOMENT + timedelta(seconds=30)
    )


# ---- IP allowlist -----------------------------------------------------------


def test_ip_allowlist_defaults_to_loopback() -> None:
    allowlist = IpAllowlist.parse(None)
    assert allowlist.allows("127.0.0.1")
    assert allowlist.allows("::1")
    assert not allowlist.allows("10.1.2.3")
    assert not allowlist.allows(None)
    assert not allowlist.allows("not-an-ip")


def test_ip_allowlist_accepts_cidr_and_rejects_garbage() -> None:
    allowlist = IpAllowlist.parse(["10.0.0.0/8", "192.168.1.0/24"])
    assert allowlist.allows("10.1.2.3")
    assert allowlist.allows("192.168.1.7")
    assert not allowlist.allows("192.168.2.7")
    assert allowlist.serialize() == "10.0.0.0/8,192.168.1.0/24"
    assert IpAllowlist.parse("10.0.0.0/8, 192.168.1.0/24") == allowlist
    assert IpAllowlist.parse(allowlist.serialize()) == allowlist
    with pytest.raises(ValueError):
        IpAllowlist.parse(["999.0.0.0/8"])


# ---- the typed registry -----------------------------------------------------


def test_registry_is_unique_and_complete() -> None:
    keys = SettingRegistry.keys()
    assert len(keys) == len(set(keys))
    assert all(SettingRegistry.get(key) is not None for key in keys)
    assert SettingRegistry.is_secret("provider_api_key")
    assert not SettingRegistry.is_secret("provider_base_url")
    with pytest.raises(ValueError):
        SettingRegistry.require("not_a_setting")


def test_stored_settings_parse_and_refuse_unknown_keys() -> None:
    stored = StoredSettings.from_stored(
        {
            "provider_base_url": "https://api.example/v1/",
            "provider_api_key": "sk-stored",
            "provider_protocol": "openai_chat",
            "quota_window_kind": "hour",
            "quota_window_tokens": "1000",
            "content_retention": "response",
            "metrics_enabled": "true",
        }
    )
    assert stored.provider_base_url == "https://api.example/v1"
    assert stored.provider_api_key is not None
    assert stored.provider_api_key.get_secret_value() == "sk-stored"
    assert stored.quota_window_tokens == 1000
    assert stored.metrics_enabled is True
    assert stored.content_retention == "response"
    with pytest.raises(ValueError):
        StoredSettings.from_stored({"unknown_key": "x"})
    with pytest.raises(ValueError):
        StoredSettings.from_stored({"provider_base_url": "ftp://bad"})
    with pytest.raises(ValueError):
        StoredSettings.from_stored({"provider_protocol": "graphql"})
    with pytest.raises(ValueError):
        StoredSettings.from_stored({"quota_window_tokens": "-1"})
    with pytest.raises(ValueError):
        StoredSettings.validate_one("unknown_key", "x")


def test_stored_settings_config_updates_skip_unset_fields() -> None:
    stored = StoredSettings.from_stored({"model_id": "m1", "metrics_enabled": "false"})
    assert stored.config_updates() == {"model_id": "m1", "metrics_enabled": False}
    assert StoredSettings.from_stored({}).config_updates() == {}


# ---- settings cipher --------------------------------------------------------


def test_settings_cipher_round_trip_and_aad_binding(cipher: SettingsCipher) -> None:
    token = cipher.encrypt("sk-secret-value", setting_key="provider_api_key")
    assert token.startswith("v1:")
    assert "sk-secret-value" not in token
    assert cipher.decrypt(token, setting_key="provider_api_key") == "sk-secret-value"
    with pytest.raises(ServiceUnavailable):
        cipher.decrypt(token, setting_key="model_id")
    with pytest.raises(ServiceUnavailable):
        cipher.decrypt("v1:not-base64", setting_key="provider_api_key")
    with pytest.raises(ServiceUnavailable):
        cipher.decrypt("v2:abc", setting_key="provider_api_key")


def test_settings_cipher_requires_a_real_master_key() -> None:
    with pytest.raises(ValueError):
        SettingsCipher(SecretStr("too-short"))
    assert SettingsCipher.from_secret(SecretStr("")) is None
    first = SettingsCipher(SecretStr(MASTER_KEY))
    second = SettingsCipher(SecretStr(MASTER_KEY + "-other"))
    token = first.encrypt("value", setting_key="model_id")
    with pytest.raises(ServiceUnavailable):
        second.decrypt(token, setting_key="model_id")


# ---- stored settings --------------------------------------------------------


async def test_secret_is_encrypted_at_rest(
    storage: LlmStorageModule, cipher: SettingsCipher
) -> None:
    repository = AsyncSettingsRepository(storage, cipher)
    await repository.set("provider_api_key", "sk-super-secret", actor=ACTOR)
    async with storage.connection():
        rows = await AsyncSystemSettingRecord.query().all()
    assert len(rows) == 1
    assert rows[0].is_secret is True
    assert "sk-super-secret" not in rows[0].value
    assert MASTER_KEY not in rows[0].value

    stored = await repository.read_all()
    assert stored.provider_api_key is not None
    assert stored.provider_api_key.get_secret_value() == "sk-super-secret"
    assert "sk-super-secret" not in repr(stored)

    audit = await repository.audit_entries()
    assert audit[0].action is ConfigAuditAction.SET
    assert audit[0].setting_key == "provider_api_key"
    assert audit[0].detail == "secret"
    assert all("sk-super-secret" not in entry.detail for entry in audit)


async def test_secret_needs_a_master_key(storage: LlmStorageModule, cipher: SettingsCipher) -> None:
    without = AsyncSettingsRepository(storage)
    with pytest.raises(ServiceUnavailable):
        await without.set("provider_api_key", "sk-x", actor=ACTOR)
    await without.set("model_id", "m1", actor=ACTOR)
    await AsyncSettingsRepository(storage, cipher).set("provider_api_key", "sk-x", actor=ACTOR)
    with pytest.raises(ServiceUnavailable):
        await without.read_all()
    with pytest.raises(ServiceUnavailable):
        await without.get("provider_api_key")


async def test_set_and_unset_are_audited(storage: LlmStorageModule, cipher: SettingsCipher) -> None:
    repository = AsyncSettingsRepository(storage, cipher)
    await repository.set("model_id", "m1", actor=ACTOR)
    await repository.set("model_id", "m2", actor=ACTOR)
    assert await repository.unset("model_id", actor=ACTOR) is True
    assert await repository.unset("model_id", actor=ACTOR) is False
    entries = await repository.audit_entries()
    assert [(entry.action, entry.setting_key) for entry in entries] == [
        (ConfigAuditAction.UNSET, "model_id"),
        (ConfigAuditAction.UNSET, "model_id"),
        (ConfigAuditAction.SET, "model_id"),
        (ConfigAuditAction.SET, "model_id"),
    ]
    assert entries[2].detail == "m2"
    assert (await repository.read_all()).model_id is None
    with pytest.raises(InvalidRequest):
        await repository.set("not_a_setting", "x", actor=ACTOR)
    with pytest.raises(InvalidRequest):
        await repository.set("provider_base_url", "ftp://bad", actor=ACTOR)


# ---- configuration overlay --------------------------------------------------


async def test_app_reads_stored_settings_for_the_overlay(
    storage: LlmStorageModule, cipher: SettingsCipher
) -> None:
    await AsyncSettingsRepository(storage, cipher).set(
        "provider_base_url", "https://db.example/v1", actor=ACTOR
    )
    stored = await LlmCenterApp.stored_settings(storage, SecretStr(MASTER_KEY))
    assert stored.provider_base_url == "https://db.example/v1"
    empty = await LlmCenterApp.stored_settings(storage, SecretStr(""))
    assert empty.provider_base_url is None


async def test_read_all_refuses_unknown_rows(
    storage: LlmStorageModule, cipher: SettingsCipher
) -> None:
    async with storage.connection():
        await AsyncSystemSettingRecord(key="rogue_key", value="x").save()
    with pytest.raises(ServiceUnavailable):
        await AsyncSettingsRepository(storage, cipher).read_all()


def test_config_with_overrides_applies_stored_settings() -> None:
    config = make_config()
    overridden = config.with_overrides(
        {
            "provider_base_url": "https://db.example/v1",
            "provider_api_key": "sk-db",
            "metrics_enabled": "true",
        }
    )
    assert overridden.base_url == "https://db.example/v1"
    assert overridden.api_key.get_secret_value() == "sk-db"
    assert overridden.metrics_enabled is True
    # The receiver is untouched and unstored keys keep the environment value.
    assert config.base_url == "https://env.example/v1"
    assert overridden.upstream_model == config.upstream_model
    assert config.with_overrides({}) == config
    with pytest.raises(ValueError):
        config.with_overrides({"not_a_setting": "1"})


def test_app_build_overlays_settings_over_the_environment() -> None:
    app = LlmCenterApp.build(
        config=make_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
        settings_overrides={"provider_base_url": "https://db.example/v1"},
    )
    assert app.config.base_url == "https://db.example/v1"
    assert app.config.upstream_model == "gpt-4o-mini"


# ---- configuration sessions -------------------------------------------------


async def test_config_session_accepts_only_the_skew_windows(
    storage: LlmStorageModule, cipher: SettingsCipher
) -> None:
    sessions = AsyncConfigSessionRepository(storage, cipher)
    started = await sessions.create(ip_allowlist=IpAllowlist(), ttl_seconds=600, now=MOMENT)
    secret = started.code_secret.get_secret_value()
    code = ConfigSessionCode.code(secret, MOMENT)
    assert (await sessions.verify_code(started.session.id, code, now=MOMENT)).granted
    assert (
        await sessions.verify_code(started.session.id, code, now=MOMENT + timedelta(seconds=30))
    ).granted
    late = await sessions.verify_code(started.session.id, code, now=MOMENT + timedelta(seconds=60))
    assert late.granted is False
    assert late.outcome == "invalid_code"
    unknown = await sessions.verify_code("missing-session", code, now=MOMENT)
    assert unknown.outcome == "unknown"


async def test_config_session_expires(storage: LlmStorageModule, cipher: SettingsCipher) -> None:
    sessions = AsyncConfigSessionRepository(storage, cipher)
    started = await sessions.create(ip_allowlist=IpAllowlist(), ttl_seconds=60, now=MOMENT)
    assert started.session.status is ConfigSessionStatus.ACTIVE
    assert started.session.remaining_seconds == 60
    code = ConfigSessionCode.code(started.code_secret.get_secret_value(), MOMENT)
    later = MOMENT + timedelta(seconds=61)
    assert (await sessions.verify_code(started.session.id, code, now=later)).outcome == "expired"
    assert await sessions.status(started.session.id, now=later) is ConfigSessionStatus.EXPIRED
    completed = await sessions.complete(started.session.id, now=later)
    assert completed is not None
    assert completed.status is ConfigSessionStatus.EXPIRED


async def test_config_session_completion_is_idempotent(
    storage: LlmStorageModule, cipher: SettingsCipher
) -> None:
    sessions = AsyncConfigSessionRepository(storage, cipher)
    started = await sessions.create(ip_allowlist=IpAllowlist(), ttl_seconds=600, now=MOMENT)
    first = await sessions.complete(started.session.id, now=MOMENT)
    second = await sessions.complete(started.session.id, now=MOMENT)
    assert first is not None and second is not None
    assert first.status is ConfigSessionStatus.COMPLETED
    assert second.completed_at == first.completed_at
    async with storage.connection():
        from rhosocial.llm_center.models import AsyncConfigAuditRecord

        rows = await AsyncConfigAuditRecord.query().all()
    completed_events = [row for row in rows if row.action == "session_completed"]
    assert len(completed_events) == 1


# ---- Web gate ---------------------------------------------------------------


async def test_web_config_gate_save_and_finish(storage: LlmStorageModule) -> None:
    app = make_app(storage)
    assert app.config_sessions is not None
    assert app.settings_repository is not None
    started = await app.config_sessions.create(ip_allowlist=IpAllowlist(), ttl_seconds=600)
    secret = started.code_secret.get_secret_value()
    session_id = started.session.id
    client = web_client(app)

    code_page = client.get(f"/config?session={session_id}")
    assert code_page.status_code == 200
    assert "Enter the code shown by the CLI." in code_page.text

    wrong = client.post(
        "/config/verify",
        data={
            "session_id": session_id,
            "code": "000000" if code_for(secret) != "000000" else "111111",
        },
    )
    assert wrong.status_code == 403
    assert "The code is not valid" in wrong.text

    verified = client.post(
        "/config/verify",
        data={"session_id": session_id, "code": code_for(secret)},
        follow_redirects=False,
    )
    assert verified.status_code == 303
    assert any(
        ConfigSessionCookieCodec.NAME in value for value in verified.headers.get_list("set-cookie")
    )

    settings_page = client.get(f"/config?session={session_id}")
    assert settings_page.status_code == 200
    assert "Provider base URL" in settings_page.text
    assert "Finish session" in settings_page.text
    csrf = csrf_from(settings_page.text)

    rejected = client.post(
        "/config/save",
        data={
            "session_id": session_id,
            "csrf_token": "x" * 32,
            "provider_base_url": "https://db.example/v1",
        },
    )
    assert rejected.status_code == 403
    assert "csrf_rejected" in rejected.text

    saved = client.post(
        "/config/save",
        data={
            "session_id": session_id,
            "csrf_token": csrf,
            "provider_base_url": "https://db.example/v1",
            "provider_api_key": "sk-db-secret",
            "metrics_enabled": "true",
        },
        follow_redirects=False,
    )
    assert saved.status_code == 303
    stored = await app.settings_repository.read_all()
    assert stored.provider_base_url == "https://db.example/v1"
    assert stored.provider_api_key is not None
    assert stored.provider_api_key.get_secret_value() == "sk-db-secret"
    assert stored.metrics_enabled is True
    entries = await app.settings_repository.audit_entries()
    assert {"provider_base_url", "provider_api_key", "metrics_enabled"} <= {
        entry.setting_key for entry in entries
    }

    # A second save that leaves the secret blank keeps the stored one.
    refreshed = client.get(f"/config?session={session_id}")
    csrf = csrf_from(refreshed.text)
    client.post(
        "/config/save",
        data={"session_id": session_id, "csrf_token": csrf, "model_id": "m-1"},
    )
    again = await app.settings_repository.read_all()
    assert again.provider_api_key is not None
    assert again.provider_api_key.get_secret_value() == "sk-db-secret"
    assert again.model_id == "m-1"

    finished = client.post(
        "/config/finish",
        data={"session_id": session_id, "csrf_token": csrf},
        follow_redirects=False,
    )
    assert finished.status_code == 303
    assert await app.config_sessions.status(session_id) is ConfigSessionStatus.COMPLETED
    terminal = client.get(f"/config?session={session_id}")
    assert terminal.status_code == 410
    assert "already completed" in terminal.text


async def test_web_config_denies_a_source_outside_the_allowlist(
    storage: LlmStorageModule,
) -> None:
    app = make_app(storage)
    assert app.config_sessions is not None
    started = await app.config_sessions.create(
        ip_allowlist=IpAllowlist(networks=("10.0.0.0/8",)), ttl_seconds=600
    )
    denied = web_client(app, host="127.0.0.1").get(f"/config?session={started.session.id}")
    assert denied.status_code == 403
    assert "not allowed" in denied.text
    allowed = web_client(app, host="10.1.2.3").get(f"/config?session={started.session.id}")
    assert allowed.status_code == 200
    assert "Enter the code shown by the CLI." in allowed.text


async def test_web_config_expired_session_is_terminal(storage: LlmStorageModule) -> None:
    app = make_app(storage)
    assert app.config_sessions is not None
    started = await app.config_sessions.create(ip_allowlist=IpAllowlist(), ttl_seconds=600)
    # Force expiry by rewriting the stored expiry into the past.
    async with storage.connection():
        record = await AsyncConfigSessionRecord.find_one(
            AsyncConfigSessionRecord.c.id == started.session.id
        )
        assert record is not None
        record.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await record.save()
    response = web_client(app).get(f"/config?session={started.session.id}")
    assert response.status_code == 410
    assert "expired" in response.text


def test_web_config_without_storage_is_unavailable() -> None:
    app = LlmCenterApp.build(
        config=make_config(),
        provider=FakeChatProvider(),
        resolver=AsyncInMemoryUserDirectory({}),
    )
    response = web_client(app).get("/config?session=whatever")
    assert response.status_code == 503
    assert "service_unavailable" in response.text


def test_config_cookie_flags_and_verification() -> None:
    signer = SignedCookie(SecretStr(WEB_KEY))
    codec = ConfigSessionCookieCodec(signer, secure=True)
    expires = datetime.now(timezone.utc) + timedelta(seconds=600)
    header = codec.issue("session-1", expires_at=expires)
    assert "HttpOnly" in header
    assert "SameSite=Lax" in header
    assert "Secure" in header
    token = header.split(";", 1)[0].split("=", 1)[1]
    payload = codec.verify(token)
    assert payload is not None
    assert payload.session_id == "session-1"
    assert codec.verify("not-a-cookie") is None
    assert codec.verify(None) is None
    other = ConfigSessionCookieCodec(
        SignedCookie(SecretStr("another-web-key-0123456789abcdef")), secure=False
    )
    assert other.verify(token) is None
    plain = ConfigSessionCookieCodec(signer, secure=False).issue("session-2", expires_at=expires)
    assert "Secure" not in plain


# ---- the CLI bootstrap ------------------------------------------------------


async def test_configure_once_prints_one_code(storage: LlmStorageModule) -> None:
    out = io.StringIO()
    err = io.StringIO()
    cli = LightweightCli(
        env={
            "LLM_CENTER_MASTER_KEY": MASTER_KEY,
            "LLM_CENTER_PUBLIC_BASE_URL": "http://127.0.0.1:8000",
        },
        out=out,
        err=err,
        storage=storage,
    )
    args = cli.build_parser().parse_args(["--configure", "--configure-once"])
    assert await cli.configure(args) == 0
    output = out.getvalue()
    match = re.search(r"Code: (\d{6})", output)
    assert match is not None
    assert "Open: http://127.0.0.1:8000/config?session=" in output
    assert "Allowed sources: 127.0.0.0/8,::1/128" in output
    assert err.getvalue() == ""

    async with storage.connection():
        sessions = await AsyncConfigSessionRecord.query().all()
    assert len(sessions) == 1
    secret = SettingsCipher(SecretStr(MASTER_KEY)).decrypt(
        sessions[0].code_secret,
        setting_key=AsyncConfigSessionRepository.CODE_AAD_KEY,
    )
    assert ConfigSessionCode.matches(secret, match.group(1), datetime.now(timezone.utc))


async def test_configure_accepts_repeated_allow_ip_options() -> None:
    parser = LightweightCli(env={}).build_parser()
    args = parser.parse_args(["--configure", "--allow-ip", "10.0.0.0/8", "--allow-ip", "::1"])
    assert args.allow_ip == ["10.0.0.0/8", "::1"]
    assert parser.parse_args(["--configure"]).allow_ip is None


async def test_configure_requires_a_master_key() -> None:
    out = io.StringIO()
    err = io.StringIO()
    cli = LightweightCli(env={}, out=out, err=err)
    args = cli.build_parser().parse_args(["--configure", "--configure-once"])
    assert await cli.configure(args) == 2
    assert "LLM_CENTER_MASTER_KEY" in err.getvalue()


async def test_configure_loop_exits_when_the_session_completes(
    storage: LlmStorageModule, cipher: SettingsCipher
) -> None:
    out = io.StringIO()
    cli = LightweightCli(
        env={"LLM_CENTER_MASTER_KEY": MASTER_KEY},
        out=out,
        err=io.StringIO(),
        storage=storage,
        poll_interval=0.01,
    )
    args = cli.build_parser().parse_args(["--configure"])

    async def finish_later() -> None:
        await asyncio.sleep(0.05)
        async with storage.connection():
            record = await AsyncConfigSessionRecord.query().one()
        assert record is not None
        await AsyncConfigSessionRepository(storage, cipher).complete(record.id)

    task = asyncio.create_task(finish_later())
    assert await cli.configure(args) == 0
    await task
    assert "Configuration session completed." in out.getvalue()
