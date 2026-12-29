# src/rhosocial/llm_center/contracts/config.py

"""Typed settings registry and configuration-session value objects.

The registry is the single source of truth about what may be stored in
``llm_system_settings``: one :class:`SettingDefinition` per accepted key,
grouped for the Web form, with the secret flag that decides whether the value is
encrypted before it reaches the database. :class:`StoredSettings` is the typed
projection of those rows: it refuses unknown keys, validates each value with the
same vocabulary the deployment configuration uses, and turns a subset back into
``LlmCenterConfig`` field overrides (the environment stays the fallback for
every key that is not stored).

:class:`ConfigSessionCode` is the rotating code of a CLI-started configuration
session (HOTP over 30-second windows; the current and the previous window are
accepted for clock skew) and :class:`IpAllowlist` is the CIDR gate of the
configuration page. Both are pure value objects shared by the CLI and the Web
adapter, so the two ends cannot disagree about what a code or an allowed source
is.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from .content import RetentionMode
from .providers import ProviderProtocol, ProviderProtocols
from .quota import WindowKind


class SettingGroup:
    """Stable group ids of the settings form, in display order."""

    PROVIDER = "provider"
    MODEL = "model"
    QUOTA = "quota"
    CONTENT = "content"
    METRICS = "metrics"

    ALL: tuple[str, ...] = (PROVIDER, MODEL, QUOTA, CONTENT, METRICS)


class SettingFieldKind(str, Enum):
    """How one setting is edited and stored."""

    TEXT = "text"
    SECRET = "secret"
    NUMBER = "number"
    BOOLEAN = "boolean"
    CHOICE = "choice"


class SettingKey(str, Enum):
    """Every key the registry accepts; nothing else may be stored."""

    PROVIDER_BASE_URL = "provider_base_url"
    PROVIDER_API_KEY = "provider_api_key"
    PROVIDER_PROTOCOL = "provider_protocol"
    MODEL_ID = "model_id"
    UPSTREAM_MODEL = "upstream_model"
    QUOTA_WINDOW_KIND = "quota_window_kind"
    QUOTA_WINDOW_TOKENS = "quota_window_tokens"
    CONTENT_RETENTION = "content_retention"
    METRICS_ENABLED = "metrics_enabled"


class SettingDefinition(BaseModel):
    """One accepted setting: where it is shown, how it is edited and stored."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: SettingKey
    group: str = Field(min_length=1, max_length=32)
    #: English msgid; the Web layer translates it into the request language.
    label: str = Field(min_length=1, max_length=200)
    kind: SettingFieldKind
    choices: tuple[str, ...] = ()
    min_value: int | None = None
    max_value: int | None = None

    @property
    def secret(self) -> bool:
        return self.kind is SettingFieldKind.SECRET


class SettingRegistry:
    """The accepted settings as data: a fixed tuple, looked up without a cache."""

    DEFINITIONS: tuple[SettingDefinition, ...] = (
        SettingDefinition(
            key=SettingKey.PROVIDER_BASE_URL,
            group=SettingGroup.PROVIDER,
            label="Provider base URL",
            kind=SettingFieldKind.TEXT,
        ),
        SettingDefinition(
            key=SettingKey.PROVIDER_API_KEY,
            group=SettingGroup.PROVIDER,
            label="Provider API key",
            kind=SettingFieldKind.SECRET,
        ),
        SettingDefinition(
            key=SettingKey.PROVIDER_PROTOCOL,
            group=SettingGroup.PROVIDER,
            label="Provider protocol",
            kind=SettingFieldKind.CHOICE,
            choices=ProviderProtocols.ALL,
        ),
        SettingDefinition(
            key=SettingKey.MODEL_ID,
            group=SettingGroup.MODEL,
            label="Model id",
            kind=SettingFieldKind.TEXT,
        ),
        SettingDefinition(
            key=SettingKey.UPSTREAM_MODEL,
            group=SettingGroup.MODEL,
            label="Upstream model",
            kind=SettingFieldKind.TEXT,
        ),
        SettingDefinition(
            key=SettingKey.QUOTA_WINDOW_KIND,
            group=SettingGroup.QUOTA,
            label="Quota window",
            kind=SettingFieldKind.CHOICE,
            choices=("minute", "hour", "day"),
        ),
        SettingDefinition(
            key=SettingKey.QUOTA_WINDOW_TOKENS,
            group=SettingGroup.QUOTA,
            label="Quota window tokens",
            kind=SettingFieldKind.NUMBER,
            min_value=0,
        ),
        SettingDefinition(
            key=SettingKey.CONTENT_RETENTION,
            group=SettingGroup.CONTENT,
            label="Content retention",
            kind=SettingFieldKind.CHOICE,
            choices=("off", "response", "both"),
        ),
        SettingDefinition(
            key=SettingKey.METRICS_ENABLED,
            group=SettingGroup.METRICS,
            label="Metrics enabled",
            kind=SettingFieldKind.BOOLEAN,
        ),
    )

    @classmethod
    def all(cls) -> tuple[SettingDefinition, ...]:
        return cls.DEFINITIONS

    @classmethod
    def keys(cls) -> tuple[str, ...]:
        return tuple(definition.key.value for definition in cls.DEFINITIONS)

    @classmethod
    def get(cls, key: str) -> SettingDefinition | None:
        for definition in cls.DEFINITIONS:
            if definition.key.value == key:
                return definition
        return None

    @classmethod
    def require(cls, key: str) -> SettingDefinition:
        """The definition of *key*; an unknown key is a ``ValueError``."""
        definition = cls.get(key)
        if definition is None:
            raise ValueError(f"unknown setting key: {key!r}")
        return definition

    @classmethod
    def is_secret(cls, key: str) -> bool:
        return cls.require(key).secret

    @classmethod
    def grouped(cls) -> tuple[tuple[str, tuple[SettingDefinition, ...]], ...]:
        """Definitions per group, empty groups dropped, in display order."""
        result: list[tuple[str, tuple[SettingDefinition, ...]]] = []
        for group in SettingGroup.ALL:
            members = tuple(
                definition for definition in cls.DEFINITIONS if definition.group == group
            )
            if members:
                result.append((group, members))
        return tuple(result)


class StoredSettings(BaseModel):
    """Validated values of the stored settings; ``None`` means "not stored".

    Field names are the stored keys, so the model is also the registry's
    schema: unknown keys fail validation and every value is checked by the
    same literal/int/secret types the deployment configuration uses. A secret
    field is a ``SecretStr`` -- it never appears in ``repr`` or a JSON dump.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_base_url: str | None = Field(default=None, max_length=500)
    provider_api_key: SecretStr | None = None
    provider_protocol: ProviderProtocol | None = None
    model_id: str | None = Field(default=None, min_length=1, max_length=200)
    upstream_model: str | None = Field(default=None, min_length=1, max_length=200)
    quota_window_kind: WindowKind | None = None
    quota_window_tokens: int | None = Field(default=None, ge=0)
    content_retention: RetentionMode | None = None
    metrics_enabled: bool | None = None

    #: Stored key -> ``LlmCenterConfig`` field.
    CONFIG_FIELDS: ClassVar[dict[str, str]] = {
        "provider_base_url": "base_url",
        "provider_api_key": "api_key",
        "provider_protocol": "provider_protocol",
        "model_id": "model_id",
        "upstream_model": "upstream_model",
        "quota_window_kind": "quota_window_kind",
        "quota_window_tokens": "quota_window_tokens",
        "content_retention": "content_retention",
        "metrics_enabled": "metrics_enabled",
    }

    @field_validator("provider_base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("provider_base_url must start with http:// or https://")
        return normalized

    @classmethod
    def from_stored(cls, values: Mapping[str, str]) -> StoredSettings:
        """Validate stored rows; an unknown key is refused, never ignored."""
        unknown = sorted(set(values) - set(SettingRegistry.keys()))
        if unknown:
            raise ValueError(f"unknown setting keys: {', '.join(unknown)}")
        return cls.model_validate(dict(values))

    @classmethod
    def validate_one(cls, key: str, value: str) -> Any:
        """Validate one submitted value and return its typed form.

        Unknown keys and invalid values raise ``ValueError`` (the Web form and
        the repository both turn that into their normalized error).
        """
        SettingRegistry.require(key)
        probe = cls.model_validate({key: value})
        return probe.value_for(key)

    def value_for(self, key: str) -> Any:
        """The value stored under one registry key; an unknown key is refused.

        Every registry key is a declared field of this frozen model (the model
        *is* the registry's schema, as its docstring says), so one accessor
        reads the declared attribute instead of probing the model at each
        call site.
        """
        SettingRegistry.require(key)
        return getattr(self, key)

    def config_updates(self) -> dict[str, Any]:
        """The ``LlmCenterConfig`` fields these values override (set fields only)."""
        updates: dict[str, Any] = {}
        for stored_key, config_field in self.CONFIG_FIELDS.items():
            value = self.value_for(stored_key)
            if value is None:
                continue
            if isinstance(value, SecretStr) and not value.get_secret_value():
                continue
            updates[config_field] = value
        return updates

    def configured_keys(self) -> tuple[str, ...]:
        """The stored keys that carry a value, in registry order."""
        return tuple(key for key in SettingRegistry.keys() if self.value_for(key) is not None)

    def secret_fingerprints(self) -> dict[str, str]:
        """A short SHA-256 fingerprint per configured secret -- never the value."""
        fingerprints: dict[str, str] = {}
        for definition in SettingRegistry.all():
            if not definition.secret:
                continue
            value = self.value_for(definition.key.value)
            if not isinstance(value, SecretStr):
                continue
            material = value.get_secret_value()
            if material:
                fingerprints[definition.key.value] = hashlib.sha256(
                    material.encode("utf-8")
                ).hexdigest()[:12]
        return fingerprints


class ConfigAuditAction(str, Enum):
    """The audited configuration events; nothing else is written to the log."""

    SET = "set"
    UNSET = "unset"
    SESSION_STARTED = "session_started"
    SESSION_COMPLETED = "session_completed"


class ConfigAuditView(BaseModel):
    """One audit row as the operator (and the Web page) sees it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = 0
    actor_issuer: str = ""
    actor_subject: str = ""
    action: ConfigAuditAction
    setting_key: str = ""
    detail: str = ""
    created_at: datetime | None = None


class ConfigSessionStatus(str, Enum):
    """Lifecycle of one configuration session."""

    ACTIVE = "active"
    COMPLETED = "completed"
    EXPIRED = "expired"


class ConfigSessionView(BaseModel):
    """Safe metadata of one configuration session (never the code secret)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    ip_allowlist: str = ""
    expires_at: datetime
    completed_at: datetime | None = None
    created_at: datetime | None = None
    status: ConfigSessionStatus = ConfigSessionStatus.ACTIVE
    remaining_seconds: int = 0


class ConfigSessionStarted(BaseModel):
    """A just-created session plus the code secret, returned exactly once.

    The secret leaves the creating call only; the database keeps it encrypted
    and every other view omits it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: ConfigSessionView
    code_secret: SecretStr


ConfigSessionOutcome = Literal["ok", "invalid_code", "expired", "completed", "unknown"]


class ConfigSessionVerification(BaseModel):
    """The outcome of presenting a code to a session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    granted: bool
    outcome: ConfigSessionOutcome


class ConfigSessionCode:
    """The rotating six-digit code: HOTP over 30-second windows.

    Both ends derive the code from the same secret and the same window
    counter, so no code is ever transmitted or stored. The current and the
    previous window are accepted (a code printed just before a rotation keeps
    working for one more window); anything older or a future window is
    refused. Comparison is constant time.
    """

    DIGITS = 6
    WINDOW_SECONDS = 30
    MODULUS = 10**DIGITS

    @staticmethod
    def utc(moment: datetime) -> datetime:
        """A naive moment is read as UTC, the convention every stored time uses."""
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)

    @classmethod
    def window(cls, moment: datetime) -> int:
        """The HOTP counter of *moment*."""
        return int(cls.utc(moment).timestamp()) // cls.WINDOW_SECONDS

    @classmethod
    def code(cls, secret: str | bytes, moment: datetime) -> str:
        """The code of the window containing *moment*."""
        material = secret.encode("utf-8") if isinstance(secret, str) else secret
        if not material:
            raise ValueError("a configuration code needs a non-empty secret")
        digest = hmac.new(
            material,
            cls.window(moment).to_bytes(8, "big"),
            hashlib.sha256,
        ).digest()
        offset = digest[-1] & 0x0F
        binary = int.from_bytes(digest[offset : offset + 4], "big") & 0x7FFFFFFF
        return f"{binary % cls.MODULUS:0{cls.DIGITS}d}"

    @classmethod
    def accepted(cls, secret: str | bytes, moment: datetime) -> tuple[str, str]:
        """The current and previous window's codes, newest first."""
        previous = cls.utc(moment) - timedelta(seconds=cls.WINDOW_SECONDS)
        return (cls.code(secret, moment), cls.code(secret, previous))

    @classmethod
    def matches(cls, secret: str | bytes, candidate: str, moment: datetime) -> bool:
        """Whether *candidate* is the current or previous window's code."""
        if len(candidate) != cls.DIGITS or not candidate.isdigit():
            return False
        return any(
            hmac.compare_digest(expected, candidate) for expected in cls.accepted(secret, moment)
        )


class IpAllowlist(BaseModel):
    """The source addresses allowed to open the configuration page.

    Entries are IP addresses or CIDR networks, validated and normalized at
    construction. The default is the loopback range only: a configuration
    session is a local bootstrap step unless the operator widens it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Loopback IPv4 range plus the IPv6 loopback address.
    DEFAULT_NETWORKS: ClassVar[tuple[str, ...]] = ("127.0.0.0/8", "::1/128")

    networks: tuple[str, ...] = DEFAULT_NETWORKS

    @field_validator("networks")
    @classmethod
    def validate_networks(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for entry in value:
            item = entry.strip()
            if not item:
                continue
            try:
                normalized.append(str(ipaddress.ip_network(item, strict=False)))
            except ValueError as exc:
                raise ValueError(f"invalid IP address or network: {entry!r}") from exc
        if not normalized:
            raise ValueError("an IP allowlist needs at least one entry")
        return tuple(normalized)

    @classmethod
    def parse(cls, entries: Sequence[str] | str | None = None) -> IpAllowlist:
        """Build from CLI entries (repeatable CIDR strings) or a stored string."""
        if entries is None:
            return cls()
        if isinstance(entries, str):
            items = tuple(item for item in entries.split(",") if item.strip())
        else:
            items = tuple(entries)
        if not items:
            return cls()
        return cls(networks=items)

    def serialize(self) -> str:
        """The comma-separated stored form (fits the 500-character column)."""
        return ",".join(self.networks)

    def allows(self, host: str | None) -> bool:
        """Whether a request source address falls inside the allowlist."""
        if not host:
            return False
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return False
        return any(address in ipaddress.ip_network(network) for network in self.networks)
