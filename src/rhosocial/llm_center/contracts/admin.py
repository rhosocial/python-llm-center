# src/rhosocial/llm_center/contracts/admin.py

"""Typed inputs and outputs of the administration surface.

Provider *secrets* never cross this boundary: an account is registered with a
reference into the deployment's secret store plus a fingerprint and version.
Every model here validates on its own; actions stay thin.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .inputs import ContractInput
from .models import ModelDescriptor, ModelPrice
from .principal import PrincipalFilter
from .providers import KnownProviderCatalog, ProviderProtocol, ProviderProtocols
from .quota import QuotaPolicyScope, WindowKind

ProviderKeyStatus = Literal["active", "retired", "revoked"]


class SecretReference:
    """A pointer into a secret store -- never the secret material itself.

    Provider keys are registered by reference (``env:NAME``, ``kms://...``,
    ``vault:path``): the center stores where the secret lives plus a
    fingerprint, so a value that does not name a scheme is refused instead of
    being stored as if it were a reference.
    """

    #: Longest reference the storage columns accept.
    MAX_LENGTH = 500
    #: ``scheme:rest`` with no whitespace; the scheme is the operator's store.
    PATTERN = re.compile(r"^[a-z][a-z0-9+.-]*:[^\s]+$")
    #: Openers of well-known raw credentials: even with a colon inside, refuse.
    SECRET_PREFIXES = ("sk-", "ghp_", "github_pat_", "xoxb-", "xoxp-", "akia")

    @classmethod
    def validate(cls, value: str) -> str:
        """Accept one reference shape or explain what a reference looks like."""
        if len(value) > cls.MAX_LENGTH:
            raise ValueError(f"a key reference is at most {cls.MAX_LENGTH} characters")
        if value.lower().startswith(cls.SECRET_PREFIXES) or not cls.PATTERN.match(value):
            raise ValueError(
                "key_reference must name a secret store (for example env:NAME or "
                "kms://path); the secret itself is never accepted"
            )
        return value


class ProviderAccountInput(ContractInput):
    """Register or update one provider account by ``(provider, region)``.

    The provider must be a known catalog id (``custom`` covers operator-defined
    providers) and the protocol must be one that provider supports. A custom
    account additionally needs a display name: it is the only label a
    user-defined provider has. Secrets never cross this boundary.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=64)
    protocol: ProviderProtocol = ProviderProtocols.OPENAI_CHAT
    display_name: str = Field(default="", max_length=200)
    base_url: str = Field(min_length=8, max_length=500)
    key_reference: str = Field(min_length=1, max_length=500)
    key_fingerprint: str = Field(min_length=1, max_length=64)
    key_version: str = Field(min_length=1, max_length=64)
    region: str = Field(default="", max_length=64)

    @field_validator("key_reference")
    @classmethod
    def reference_only(cls, value: str) -> str:
        return SecretReference.validate(value)

    @model_validator(mode="after")
    def validate_known_provider(self) -> ProviderAccountInput:
        known = KnownProviderCatalog.get(self.provider)
        if known is None:
            raise ValueError(
                f"unknown provider {self.provider!r}; known providers: "
                + ", ".join(KnownProviderCatalog.ids())
            )
        if not known.supports(self.protocol):
            raise ValueError(
                f"provider {self.provider!r} does not support protocol {self.protocol!r}"
            )
        if known.is_custom and not self.display_name:
            raise ValueError("the custom provider requires a display name")
        return self


class ProviderAccountIdInput(ContractInput):
    """Identify one provider account by its stored id."""

    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(gt=0)


class ProviderAccountListInput(ContractInput):
    """Offset pagination over the registered accounts; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=100_000)


class ProviderAccountView(BaseModel):
    """What the center echoes about an account -- never the secret."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    provider: str
    protocol: str
    display_name: str
    region: str
    base_url: str
    key_reference: str
    key_fingerprint: str
    key_version: str
    is_active: bool = True


class ProviderAccountListResponse(BaseModel):
    """One page of registered provider accounts, references only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accounts: tuple[ProviderAccountView, ...]
    limit: int = 50
    offset: int = 0
    #: Rows matching the filter, independent of the page.
    total: int = 0


class ProviderAccountDeleteView(BaseModel):
    """The outcome of a delete: the account id and whether a row was removed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    account_id: int
    deleted: bool = True


class ProviderKeyListInput(ContractInput):
    """List the key versions of one provider account."""

    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(ge=1)


class ProviderKeyAddInput(ContractInput):
    """Add one key version (a reference, never the key) to an account.

    ``activate`` makes the new version the account's active one in the same
    transaction, retiring the previous active version: that is the rotation
    operation. With ``activate=False`` the version is staged as ``retired``
    until it is activated explicitly.
    """

    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(ge=1)
    key_reference: str = Field(min_length=1, max_length=500)
    key_fingerprint: str = Field(min_length=1, max_length=64)
    key_version: str = Field(min_length=1, max_length=64)
    weight: int = Field(default=100, ge=0)
    activate: bool = True

    @field_validator("key_reference")
    @classmethod
    def reference_only(cls, value: str) -> str:
        return SecretReference.validate(value)


class ProviderKeyStatusInput(ContractInput):
    """Name one key version of an account for a status change."""

    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(ge=1)
    key_version: str = Field(min_length=1, max_length=64)


class ProviderKeyVersionView(BaseModel):
    """One stored key version -- the reference and the secret never appear."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    account_id: int
    key_version: str
    key_fingerprint: str
    status: ProviderKeyStatus
    weight: int
    created_at: datetime | None = None


class ProviderKeyVersionList(BaseModel):
    """Every key version of one account, without references or secrets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    account_id: int
    keys: tuple[ProviderKeyVersionView, ...] = ()


class QuotaPolicyQuery(ContractInput):
    """Filters of the quota-policy listing."""

    model_config = ConfigDict(extra="forbid")

    issuer: str | None = Field(default=None, max_length=200)
    include_inactive: bool = False


class QuotaPolicyUpsertInput(ContractInput):
    """Create or update the one policy of a scope tuple."""

    model_config = ConfigDict(extra="forbid")

    issuer: str = Field(min_length=1, max_length=200)
    subject: str | None = Field(default=None, max_length=200)
    client_id: str | None = Field(default=None, max_length=200)
    window_kind: WindowKind = "minute"
    limit_tokens: int = Field(ge=0)
    priority: int = 0
    is_active: bool = True

    @field_validator("subject", "client_id")
    @classmethod
    def empty_is_wildcard(cls, value: str | None) -> str | None:
        return value or None

    def scope(self) -> QuotaPolicyScope:
        return QuotaPolicyScope(
            issuer=self.issuer,
            subject=self.subject,
            client_id=self.client_id,
        )


class QuotaPolicyDisableInput(ContractInput):
    """Deactivate the policy of one scope tuple."""

    model_config = ConfigDict(extra="forbid")

    issuer: str = Field(min_length=1, max_length=200)
    subject: str | None = Field(default=None, max_length=200)
    client_id: str | None = Field(default=None, max_length=200)

    @field_validator("subject", "client_id")
    @classmethod
    def empty_is_wildcard(cls, value: str | None) -> str | None:
        return value or None

    def scope(self) -> QuotaPolicyScope:
        return QuotaPolicyScope(
            issuer=self.issuer,
            subject=self.subject,
            client_id=self.client_id,
        )


class QuotaPolicyView(BaseModel):
    """One stored policy row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    issuer: str
    subject: str | None = None
    client_id: str | None = None
    window_kind: WindowKind
    limit_tokens: int
    priority: int
    is_active: bool
    created_at: datetime | None = None


class QuotaPolicyList(BaseModel):
    """Policy rows matching one listing query."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policies: tuple[QuotaPolicyView, ...] = ()


class ModelUpsertInput(ContractInput):
    """Register or update one model version and the price it uses."""

    model_config = ConfigDict(extra="forbid")

    model: ModelDescriptor
    price: ModelPrice
    effective_from: datetime | None = None


class ModelVersionView(BaseModel):
    """The stored model version plus the rows that back it.

    ``is_active`` is false for a version a disable took out of the runtime
    catalog; an upsert always stores it active.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    price_id: int
    model: ModelDescriptor
    is_active: bool = True


class ModelVersionIdInput(ContractInput):
    """Name one stored model version by ``(model_id, revision)``."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=200)
    revision: str = Field(min_length=1, max_length=64)


class ModelVersionListInput(ContractInput):
    """Offset pagination over the stored model versions.

    ``include_inactive`` defaults to true: the operator listing exists to see
    what a disable left behind, unlike the runtime catalog which only serves
    active versions.
    """

    model_config = ConfigDict(extra="forbid")

    include_inactive: bool = True
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=100_000)


class ModelVersionListResponse(BaseModel):
    """One page of stored model versions with their price rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    versions: tuple[ModelVersionView, ...] = ()
    limit: int = 50
    offset: int = 0
    #: Rows matching the filter, independent of the page.
    total: int = 0


class PriceUpsertInput(ContractInput):
    """Capture one immutable price version."""

    model_config = ConfigDict(extra="forbid")

    price: ModelPrice
    effective_from: datetime | None = None


class PriceView(BaseModel):
    """The stored price version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    price: ModelPrice


class UsageQuery(ContractInput):
    """Filters of the usage summary; every field narrows the ledger.

    ``principal_issuer`` / ``principal_subject`` are exact matches against
    the stored opaque key (no wildcard), and the surface that reaches this
    query already requires ``llm.usage:read``: a caller without that scope
    is refused, never silently narrowed.
    """

    model_config = ConfigDict(extra="forbid")

    principal_issuer: str | None = Field(default=None, min_length=1, max_length=200)
    principal_subject: str | None = Field(default=None, min_length=1, max_length=200)
    since: datetime | None = None
    until: datetime | None = None

    @field_validator("principal_issuer", "principal_subject")
    @classmethod
    def exact_principal_filter(cls, value: str | None) -> str | None:
        return PrincipalFilter.exact_value(value)


class UsageSummary(BaseModel):
    """Token and cost totals over the matching request rows.

    ``average_ttft_ms`` is averaged over the rows that measured a first
    output only (``ttft_ms`` is optional), and ``fallback_total`` sums the
    pre-output fallback attempts recorded with each request. Both are
    additive fields with defaults, so older consumers keep working.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    requests: int = 0
    succeeded: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cache_write_tokens: int = 0
    cost_total: Decimal = Decimal("0")
    cost_currency: str = "USD"
    latency_ms_total: int = 0
    average_latency_ms: Decimal = Decimal("0")
    ttft_ms_total: int = 0
    average_ttft_ms: Decimal = Decimal("0")
    fallback_total: int = 0

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
