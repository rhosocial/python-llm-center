# src/rhosocial/llm_center/storage/config.py

"""Stored deployment settings and CLI-started configuration sessions.

Settings live in ``llm_system_settings`` behind a typed registry: ordinary
values are plain text, secret values are AES-256-GCM envelopes produced by
:class:`SettingsCipher` from the deployment master key (a namespace of its own,
deliberately separate from content-retention keys). Without a valid master key
a secret is neither written nor read -- the operation fails closed instead of
storing credentials in the clear. Every write also appends an audit row that
never carries a secret value.

A configuration session is the only way to change settings from the Web page:
the CLI creates it, prints a rotating HOTP code derived from a random secret,
and the Web page verifies that code before it may show the settings form. The
secret is stored encrypted and the plaintext never leaves the CLI process.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from pydantic import SecretStr, ValidationError
from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.config import (
    ConfigAuditAction,
    ConfigAuditView,
    ConfigSessionCode,
    ConfigSessionStarted,
    ConfigSessionStatus,
    ConfigSessionVerification,
    ConfigSessionView,
    IpAllowlist,
    SettingDefinition,
    SettingRegistry,
    StoredSettings,
)
from ..contracts.errors import InvalidRequest
from ..contracts.principal import PrincipalKey
from ..models.records import (
    AsyncConfigAuditRecord,
    AsyncConfigSessionRecord,
    AsyncSystemSettingRecord,
)
from .module import LlmStorageModule
from .repositories import AsyncRepository

#: AES-256 needs exactly this many key bytes.
KEY_BYTES = 32
#: GCM standard nonce length.
NONCE_BYTES = 12


class SettingsCipher:
    """AES-256-GCM for stored secrets, derived from the deployment master key.

    The master key is a ``SecretStr`` of at least 32 characters. The AES key is
    ``SHA-256(namespace || master key)``, a one-way derivation with its own
    namespace: content-retention keys can never decrypt settings and vice
    versa. Each envelope is ``v1:<base64url(nonce || ciphertext)>`` and its AAD
    binds it to the setting key, so a ciphertext cannot be moved to another row.
    """

    NAMESPACE = "llm-center/settings/v1"
    VERSION = "v1"
    MIN_KEY_LENGTH = 32
    SEPARATOR = ":"

    def __init__(self, master_key: SecretStr) -> None:
        material = master_key.get_secret_value().encode("utf-8")
        if len(material) < self.MIN_KEY_LENGTH:
            raise ValueError(f"the master key must be at least {self.MIN_KEY_LENGTH} characters")
        self._key = hashlib.sha256(self.NAMESPACE.encode("ascii") + b"\x00" + material).digest()

    @classmethod
    def from_secret(cls, master_key: SecretStr) -> SettingsCipher | None:
        """The cipher for a configured key, or ``None`` when no key is set.

        An invalid (too short) key raises: a deployment that set a key must
        have set a valid one, and silently ignoring it would store secrets
        unprotected.
        """
        if not master_key.get_secret_value():
            return None
        return cls(master_key)

    @classmethod
    def aad(cls, setting_key: str) -> bytes:
        """Bind an envelope to the row it belongs to."""
        return f"{cls.NAMESPACE}:{setting_key}".encode()

    @staticmethod
    def engine(key: bytes) -> Any:
        """The AEAD implementation; the extra is imported only when used."""
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise RuntimeError(
                "encrypted settings require the 'content' extra (cryptography)"
            ) from exc
        return AESGCM(key)

    def encrypt(self, plaintext: str, *, setting_key: str) -> str:
        """The storable envelope of one secret value."""
        nonce = os.urandom(NONCE_BYTES)
        sealed = self.engine(self._key).encrypt(
            nonce,
            plaintext.encode("utf-8"),
            self.aad(setting_key),
        )
        encoded = base64.urlsafe_b64encode(nonce + sealed).decode("ascii")
        return f"{self.VERSION}{self.SEPARATOR}{encoded}"

    def decrypt(self, token: str, *, setting_key: str) -> str:
        """The plaintext of one envelope; a bad envelope is fail-closed."""
        version, _, encoded = token.partition(self.SEPARATOR)
        if version != self.VERSION or not encoded:
            raise ServiceUnavailable(
                "the stored secret cannot be decrypted",
                details={"reason": "unknown_envelope"},
            )
        try:
            raw = base64.urlsafe_b64decode(encoded.encode("ascii"))
            nonce, sealed = raw[:NONCE_BYTES], raw[NONCE_BYTES:]
            plaintext = self.engine(self._key).decrypt(
                nonce,
                sealed,
                self.aad(setting_key),
            )
        except Exception as exc:  # noqa: BLE001 - every AEAD failure is one class
            raise ServiceUnavailable(
                "the stored secret cannot be decrypted",
                details={"reason": "invalid_ciphertext"},
            ) from exc
        return cast(bytes, plaintext).decode("utf-8")


class AsyncSettingsRepository(AsyncRepository):
    """Read, write and remove stored settings, auditing every change.

    Reads decrypt secret rows; a secret row without a usable master key is
    ``service_unavailable`` instead of an empty value. Writes validate the key
    against :class:`SettingRegistry` and the value against
    :class:`StoredSettings`, encrypt secrets, upsert by key and append the
    audit row in the same transaction. The audit never carries a secret.
    """

    #: Detail recorded for a secret write: that it happened, never the value.
    SECRET_DETAIL = "secret"

    def __init__(
        self,
        storage: LlmStorageModule,
        cipher: SettingsCipher | None = None,
    ) -> None:
        super().__init__(storage)
        self._cipher = cipher

    @property
    def cipher(self) -> SettingsCipher | None:
        return self._cipher

    @classmethod
    def cli_actor(cls) -> PrincipalKey:
        """The audit identity of the local bootstrap CLI (no end user exists)."""
        return PrincipalKey(issuer="local", subject="cli")

    @classmethod
    def session_actor(cls, session_id: str) -> PrincipalKey:
        """The audit identity of one verified configuration session."""
        return PrincipalKey(issuer="local", subject=f"config-session:{session_id}")

    @staticmethod
    def naive_utc(moment: datetime) -> datetime:
        """A moment as naive UTC, the form every stored timestamp uses."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    def require_secret_capability(self, action: str) -> SettingsCipher:
        """The cipher, or the normalized refusal when no key is configured."""
        if self._cipher is None:
            raise ServiceUnavailable(
                f"a master key is required to {action} secret settings",
                details={"reason": "master_key_missing"},
            )
        return self._cipher

    async def read_all(self) -> StoredSettings:
        """Every stored setting, secrets decrypted, validated by the registry."""
        try:
            async with self._storage.connection():
                rows = await AsyncSystemSettingRecord.query().all()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("settings storage unavailable", exc) from exc
        values: dict[str, str] = {}
        for row in rows:
            if row.is_secret:
                cipher = self.require_secret_capability("read")
                values[row.key] = cipher.decrypt(row.value, setting_key=row.key)
            else:
                values[row.key] = row.value
        unknown = sorted(set(values) - set(SettingRegistry.keys()))
        if unknown:
            raise ServiceUnavailable(
                "stored settings contain unknown keys",
                details={"unknown_keys": unknown},
            )
        try:
            return StoredSettings.from_stored(values)
        except ValidationError as exc:
            fields = sorted(
                {".".join(str(part) for part in error["loc"]) for error in exc.errors()}
            )
            raise ServiceUnavailable(
                "stored settings are invalid",
                details={"fields": fields},
            ) from exc

    async def get(self, key: str) -> str | SecretStr | None:
        """One stored value: ``SecretStr`` for a secret, ``str`` otherwise."""
        definition = self.definition(key)
        try:
            async with self._storage.connection():
                record = await AsyncSystemSettingRecord.find_one(
                    AsyncSystemSettingRecord.c.key == key
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("settings storage unavailable", exc) from exc
        if record is None:
            return None
        if not definition.secret:
            return cast(str, record.value)
        cipher = self.require_secret_capability("read")
        return SecretStr(cipher.decrypt(record.value, setting_key=key))

    @staticmethod
    def definition(key: str) -> SettingDefinition:
        """The registry definition of *key*; unknown keys are ``invalid_request``."""
        try:
            return SettingRegistry.require(key)
        except ValueError as exc:
            raise InvalidRequest(
                "the setting key is not in the registry",
                details={"key": key},
            ) from exc

    async def set(
        self,
        key: str,
        value: str,
        *,
        actor: PrincipalKey,
        now: datetime | None = None,
    ) -> None:
        """Validate, encrypt when secret, upsert and audit one setting."""
        definition = self.definition(key)
        try:
            StoredSettings.validate_one(key, value)
        except (ValidationError, ValueError) as exc:
            # The submitted value is deliberately not echoed: it may be a secret.
            raise InvalidRequest(
                "the setting value is invalid",
                details={"key": key},
            ) from exc
        stored = value
        if definition.secret:
            stored = self.require_secret_capability("store").encrypt(value, setting_key=key)
        moment = now or datetime.now(timezone.utc)
        detail = self.SECRET_DETAIL if definition.secret else value[:200]
        try:
            async with self._storage.connection():
                async with AsyncSystemSettingRecord.transaction():
                    record = await self.locked(
                        AsyncSystemSettingRecord.query().where(
                            AsyncSystemSettingRecord.c.key == key
                        )
                    ).one()
                    if record is None:
                        record = AsyncSystemSettingRecord(key=key)
                    record.value = stored
                    record.is_secret = definition.secret
                    record.updated_at = self.naive_utc(moment)
                    await record.save()
                    await self.audit(
                        actor,
                        action=ConfigAuditAction.SET,
                        setting_key=key,
                        detail=detail,
                        now=moment,
                    )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("settings storage unavailable", exc) from exc

    async def unset(
        self,
        key: str,
        *,
        actor: PrincipalKey,
        now: datetime | None = None,
    ) -> bool:
        """Remove one setting; return whether a row existed. Audited either way."""
        self.definition(key)
        moment = now or datetime.now(timezone.utc)
        try:
            async with self._storage.connection():
                async with AsyncSystemSettingRecord.transaction():
                    record = await self.locked(
                        AsyncSystemSettingRecord.query().where(
                            AsyncSystemSettingRecord.c.key == key
                        )
                    ).one()
                    existed = record is not None
                    if record is not None:
                        await record.delete()
                    await self.audit(
                        actor,
                        action=ConfigAuditAction.UNSET,
                        setting_key=key,
                        detail="",
                        now=moment,
                    )
                    return existed
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("settings storage unavailable", exc) from exc

    async def audit(
        self,
        actor: PrincipalKey,
        *,
        action: ConfigAuditAction,
        setting_key: str,
        detail: str,
        now: datetime,
    ) -> None:
        """Append one audit row inside the caller's transaction."""
        await AsyncConfigAuditRecord(
            actor_issuer=actor.issuer,
            actor_subject=actor.subject,
            action=action.value,
            setting_key=setting_key,
            detail=detail,
            created_at=self.naive_utc(now),
        ).save()

    async def audit_entries(self, *, limit: int = 50) -> tuple[ConfigAuditView, ...]:
        """Recent audit rows, newest first -- tests and the Web page."""
        try:
            async with self._storage.connection():
                records = (
                    await AsyncConfigAuditRecord.query()
                    .order_by((AsyncConfigAuditRecord.c.id, "DESC"))
                    .limit(limit)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("settings audit storage unavailable", exc) from exc
        return tuple(self.audit_view(record) for record in records)

    @classmethod
    def audit_view(cls, record: AsyncConfigAuditRecord) -> ConfigAuditView:
        return ConfigAuditView(
            id=int(record.id or 0),
            actor_issuer=record.actor_issuer,
            actor_subject=record.actor_subject,
            action=ConfigAuditAction(record.action),
            setting_key=record.setting_key,
            detail=record.detail,
            created_at=AsyncRepository.as_utc(record.created_at),
        )


class AsyncConfigSessionRepository(AsyncRepository):
    """CLI-started configuration sessions: create, verify, complete, inspect.

    The HOTP secret is generated here, returned once to the caller and stored
    only as a ciphertext. Verification derives the current and previous
    window's codes from the decrypted secret and compares in constant time;
    completion is idempotent and writes one audit row. Expiry is derived from
    ``expires_at`` so no sweep is needed for correctness.
    """

    #: 20 random bytes -> 40 hex characters of HOTP secret.
    CODE_SECRET_BYTES = 20
    #: AAD namespace of the encrypted code secret (not a registry key).
    CODE_AAD_KEY = "config_session_code"

    def __init__(self, storage: LlmStorageModule, cipher: SettingsCipher) -> None:
        super().__init__(storage)
        self._cipher = cipher

    @property
    def cipher(self) -> SettingsCipher:
        return self._cipher

    @classmethod
    def issue_code_secret(cls) -> str:
        return secrets.token_hex(cls.CODE_SECRET_BYTES)

    @classmethod
    def cli_actor(cls) -> PrincipalKey:
        return PrincipalKey(issuer="local", subject="cli")

    @classmethod
    def session_actor(cls, session_id: str) -> PrincipalKey:
        return PrincipalKey(issuer="local", subject=f"config-session:{session_id}")

    @classmethod
    def naive_utc(cls, moment: datetime) -> datetime:
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def view(cls, record: AsyncConfigSessionRecord, moment: datetime) -> ConfigSessionView:
        expires_at = AsyncRepository.as_utc(record.expires_at)
        completed_at = AsyncRepository.as_utc(record.completed_at)
        if expires_at is None:
            expires_at = moment
        if completed_at is not None:
            status = ConfigSessionStatus.COMPLETED
        elif expires_at <= moment:
            status = ConfigSessionStatus.EXPIRED
        else:
            status = ConfigSessionStatus.ACTIVE
        remaining = (
            max(0, int((expires_at - moment).total_seconds()))
            if status is ConfigSessionStatus.ACTIVE
            else 0
        )
        return ConfigSessionView(
            id=record.id,
            ip_allowlist=record.ip_allowlist,
            expires_at=expires_at,
            completed_at=completed_at,
            created_at=AsyncRepository.as_utc(record.created_at),
            status=status,
            remaining_seconds=remaining,
        )

    async def find(self, session_id: str) -> AsyncConfigSessionRecord | None:
        """One session row by id, or ``None``."""
        try:
            async with self._storage.connection():
                return cast(
                    AsyncConfigSessionRecord | None,
                    await AsyncConfigSessionRecord.find_one(
                        AsyncConfigSessionRecord.c.id == session_id
                    ),
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("configuration session storage unavailable", exc) from exc

    async def create(
        self,
        *,
        ip_allowlist: IpAllowlist,
        ttl_seconds: int = 600,
        now: datetime | None = None,
    ) -> ConfigSessionStarted:
        """Store one session and return it with its code secret, exactly once."""
        moment = now or datetime.now(timezone.utc)
        session_id = str(uuid.uuid4())
        code_secret = self.issue_code_secret()
        record = AsyncConfigSessionRecord(
            id=session_id,
            code_secret=self._cipher.encrypt(code_secret, setting_key=self.CODE_AAD_KEY),
            ip_allowlist=ip_allowlist.serialize(),
            expires_at=self.naive_utc(moment + timedelta(seconds=ttl_seconds)),
            created_at=self.naive_utc(moment),
        )
        try:
            async with self._storage.connection():
                async with AsyncConfigSessionRecord.transaction():
                    await record.save()
                    await self.audit(
                        self.cli_actor(),
                        action=ConfigAuditAction.SESSION_STARTED,
                        session_id=session_id,
                        now=moment,
                    )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("configuration session storage unavailable", exc) from exc
        return ConfigSessionStarted(
            session=self.view(record, moment),
            code_secret=SecretStr(code_secret),
        )

    async def status(
        self,
        session_id: str,
        *,
        now: datetime | None = None,
    ) -> ConfigSessionStatus | None:
        """The derived lifecycle state, or ``None`` for an unknown session."""
        record = await self.find(session_id)
        if record is None:
            return None
        return self.view(record, now or datetime.now(timezone.utc)).status

    async def verify_code(
        self,
        session_id: str,
        code: str,
        *,
        now: datetime | None = None,
    ) -> ConfigSessionVerification:
        """Check one presented code against the current and previous window."""
        moment = now or datetime.now(timezone.utc)
        record = await self.find(session_id)
        if record is None:
            return ConfigSessionVerification(granted=False, outcome="unknown")
        view = self.view(record, moment)
        if view.status is ConfigSessionStatus.COMPLETED:
            return ConfigSessionVerification(granted=False, outcome="completed")
        if view.status is ConfigSessionStatus.EXPIRED:
            return ConfigSessionVerification(granted=False, outcome="expired")
        secret = self._cipher.decrypt(record.code_secret, setting_key=self.CODE_AAD_KEY)
        if not ConfigSessionCode.matches(secret, code, moment):
            return ConfigSessionVerification(granted=False, outcome="invalid_code")
        return ConfigSessionVerification(granted=True, outcome="ok")

    async def complete(
        self,
        session_id: str,
        *,
        actor: PrincipalKey | None = None,
        now: datetime | None = None,
    ) -> ConfigSessionView | None:
        """Mark one active session completed; idempotent, audited once."""
        moment = now or datetime.now(timezone.utc)
        try:
            async with self._storage.connection():
                async with AsyncConfigSessionRecord.transaction():
                    record = await self.locked(
                        AsyncConfigSessionRecord.query().where(
                            AsyncConfigSessionRecord.c.id == session_id
                        )
                    ).one()
                    if record is None:
                        return None
                    view = self.view(record, moment)
                    if view.status is ConfigSessionStatus.COMPLETED:
                        return view
                    if view.status is ConfigSessionStatus.EXPIRED:
                        return view
                    record.completed_at = self.naive_utc(moment)
                    await record.save()
                    await self.audit(
                        actor or self.session_actor(session_id),
                        action=ConfigAuditAction.SESSION_COMPLETED,
                        session_id=session_id,
                        now=moment,
                    )
                    return self.view(record, moment)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("configuration session storage unavailable", exc) from exc

    async def audit(
        self,
        actor: PrincipalKey,
        *,
        action: ConfigAuditAction,
        session_id: str,
        now: datetime,
    ) -> None:
        """Append one session event; the session id is the whole detail."""
        await AsyncConfigAuditRecord(
            actor_issuer=actor.issuer,
            actor_subject=actor.subject,
            action=action.value,
            setting_key="",
            detail=f"session={session_id}",
            created_at=self.naive_utc(now),
        ).save()
