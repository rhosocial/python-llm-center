# src/rhosocial/llm_center/contracts/admin.py

"""Typed inputs and outputs of the administration surface.

Provider *secrets* never cross this boundary: an account is registered with a
reference into the deployment's secret store plus a fingerprint and version.
Every model here validates on its own; actions stay thin.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .inputs import ContractInput
from .models import ModelDescriptor, ModelPrice
from .providers import KnownProviderCatalog, ProviderProtocol, ProviderProtocols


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
    """No filters yet; unknown parameters are rejected."""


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
    """Every registered provider account, references only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accounts: tuple[ProviderAccountView, ...]


class ProviderAccountDeleteView(BaseModel):
    """The outcome of a delete: the account id and whether a row was removed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    account_id: int
    deleted: bool = True


class ModelUpsertInput(ContractInput):
    """Register or update one model version and the price it uses."""

    model_config = ConfigDict(extra="forbid")

    model: ModelDescriptor
    price: ModelPrice
    effective_from: datetime | None = None


class ModelVersionView(BaseModel):
    """The stored model version plus the rows that back it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    price_id: int
    model: ModelDescriptor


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
    """Filters of the usage summary; every field narrows the ledger."""

    model_config = ConfigDict(extra="forbid")

    principal_issuer: str | None = Field(default=None, max_length=200)
    principal_subject: str | None = Field(default=None, max_length=200)
    since: datetime | None = None
    until: datetime | None = None


class UsageSummary(BaseModel):
    """Token and cost totals over the matching request rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requests: int = 0
    succeeded: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_total: Decimal = Decimal("0")
    cost_currency: str = "USD"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
