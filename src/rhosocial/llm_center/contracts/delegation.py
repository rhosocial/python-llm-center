# src/rhosocial/llm_center/contracts/delegation.py

"""Typed contracts of delegated access links.

A delegated link is a one-time (or bounded-use), short-lived credential that
the administration surface issues for one principal, so that principal can
read their own usage information on Web, REST or MCP without an account in the
center. The plaintext token exists only in the creation answer and in the URL
the person opens; the center stores its SHA-256 hash and nothing else.

Views of a link are metadata only: the token and its hash never appear in a
listing or in any error. Scopes are restricted to a deliberate allowlist that
excludes every ``llm.content:*`` scope and ``llm.delegated:create`` itself, so
a delegated credential can neither read retained content nor mint another
delegated link.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import ClassVar, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .admin import UsageSummary
from .inputs import ContractInput
from .observability import RequestLogPage
from .principal import PrincipalKey
from .scopes import Scopes

#: Where a delegated token was redeemed; one value per protocol surface.
DelegatedChannel: TypeAlias = Literal["web", "rest", "mcp"]
#: Stored lifecycle of a link. Expiry is computed from ``expires_at``, not stored.
DelegatedLinkState: TypeAlias = Literal["active", "revoked", "exhausted"]
#: Why one redemption attempt ended; recorded in the append-only use audit.
DelegatedUseOutcome: TypeAlias = Literal["ok", "invalid", "expired", "revoked", "exhausted"]


class DelegatedScopePolicy:
    """Which scopes a delegated link may carry, and which never.

    The allowlist stays narrow on purpose. Every ``llm.content:*`` scope is
    excluded because retained content is the most sensitive data the center
    holds, and ``llm.delegated:create`` is excluded because a delegated
    credential must never be able to mint another delegated credential.
    """

    ALLOWED: ClassVar[frozenset[str]] = frozenset({Scopes.USAGE_READ, Scopes.MODELS_READ})
    CONTENT_PREFIX: ClassVar[str] = "llm.content:"
    #: The one scope the delegated usage view needs from its link.
    USAGE: ClassVar[str] = Scopes.USAGE_READ

    @classmethod
    def allowed(cls, scope: str) -> bool:
        return scope in cls.ALLOWED

    @classmethod
    def is_content(cls, scope: str) -> bool:
        return scope.startswith(cls.CONTENT_PREFIX)

    @classmethod
    def grants_usage(cls, scopes: Sequence[str]) -> bool:
        """Whether a link's scope subset allows the usage view at all."""
        return cls.USAGE in scopes


class DelegatedLinkCreateInput(ContractInput):
    """Ask the center for one delegated link.

    ``principal`` is the caller the link speaks for; ``scopes`` is the subset
    of :class:`DelegatedScopePolicy` the link may exercise; ``ttl_seconds``
    keeps the link short-lived and ``max_uses`` bounds how often it may be
    redeemed (one by default).
    """

    model_config = ConfigDict(extra="forbid")

    principal: PrincipalKey
    scopes: tuple[str, ...] = Field(min_length=1, max_length=10)
    purpose: str = Field(min_length=1, max_length=200)
    ttl_seconds: int = Field(default=600, ge=60, le=3600)
    max_uses: int = Field(default=1, ge=1, le=10)

    @field_validator("purpose")
    @classmethod
    def strip_purpose(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("purpose must not be blank")
        return normalized

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("scopes must not contain duplicates")
        for scope in value:
            if DelegatedScopePolicy.is_content(scope):
                raise ValueError(f"scope {scope!r} cannot be delegated")
            if not DelegatedScopePolicy.allowed(scope):
                raise ValueError(
                    f"scope {scope!r} is not delegated; allowed: "
                    + ", ".join(sorted(DelegatedScopePolicy.ALLOWED))
                )
        return value

    @model_validator(mode="after")
    def require_known_principal(self) -> DelegatedLinkCreateInput:
        if not self.principal.issuer or not self.principal.subject:
            raise ValueError("principal issuer and subject are required")
        return self


class DelegatedLinkQuery(ContractInput):
    """Offset pagination of the delegated-link listing."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=100_000)


class DelegatedLinkRevokeInput(ContractInput):
    """Name one link for revocation."""

    model_config = ConfigDict(extra="forbid")

    link_id: int = Field(ge=1)


class DelegatedTokenInput(ContractInput):
    """Present the delegated token itself.

    It is a credential, so it is never echoed: minimum length rejects obvious
    junk before any storage lookup, and the value is hashed before comparison.
    """

    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=20, max_length=200)

    @field_validator("token")
    @classmethod
    def strip_token(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 20:
            raise ValueError("token is too short")
        return normalized


class DelegatedLinkView(BaseModel):
    """One stored link: metadata only, never the token or its hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = Field(ge=0)
    principal: PrincipalKey
    scopes: tuple[str, ...] = ()
    purpose: str = ""
    state: DelegatedLinkState = "active"
    max_uses: int = 1
    used_count: int = 0
    expires_at: datetime
    created_at: datetime | None = None

    def remaining_uses(self) -> int:
        """Uses left before the link is exhausted (never negative)."""
        return max(0, self.max_uses - self.used_count)


class DelegatedLinkIssued(BaseModel):
    """The storage answer to a creation: the view plus the plaintext token.

    This is the only shape that carries the token; the repository returns it
    exactly once and never stores it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str = Field(min_length=1)
    link: DelegatedLinkView


class DelegatedLinkCreated(DelegatedLinkIssued):
    """The protocol answer to a creation: the token, the view and the Web URL.

    The URL is the ready-to-share entry point of the Web surface; it embeds
    the one-time token, so this whole model is shown once and never listed.
    """

    web_url: str = ""

    @classmethod
    def from_issue(
        cls, issued: DelegatedLinkIssued, *, web_base_url: str | None
    ) -> DelegatedLinkCreated:
        """Attach the Web URL built from the deployment's public base URL."""
        base = (web_base_url or "").rstrip("/")
        return cls(
            token=issued.token,
            link=issued.link,
            web_url=f"{base}/delegated/{issued.token}",
        )


class DelegatedLinkList(BaseModel):
    """One offset page of links, newest first, metadata only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    links: tuple[DelegatedLinkView, ...] = ()
    limit: int = 50
    offset: int = 0
    total: int = 0


class DelegatedRedemption(BaseModel):
    """The normalized answer of one redemption attempt.

    ``granted`` is true only when a use was actually counted; ``outcome`` says
    why otherwise, and no link metadata is returned on a refusal.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    granted: bool
    outcome: DelegatedUseOutcome
    link: DelegatedLinkView | None = None


class DelegatedUsageView(BaseModel):
    """What a delegated token may show: one principal's usage, nothing else."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: PrincipalKey
    usage: UsageSummary
    requests: RequestLogPage
