# src/rhosocial/llm_center/contracts/quota.py

"""Quota window policy: fixed UTC windows and the retry hint they imply."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .principal import PrincipalKey

WindowKind = Literal["minute", "hour", "day"]

#: Seconds per supported window kind.
WINDOW_SECONDS: dict[str, int] = {"minute": 60, "hour": 3600, "day": 86400}

#: Resolution ranks of one stored scope against a principal. Higher wins.
SCOPE_RANK_ISSUER = 1
SCOPE_RANK_CLIENT = 2
SCOPE_RANK_SUBJECT = 3
SCOPE_RANK_EXACT = 4
SCOPE_RANK_NONE = 0


class QuotaPolicyScope(BaseModel):
    """The principal dimensions one stored quota policy applies to.

    ``None`` is the wildcard. Precedence when resolving a principal is fixed
    and documented: exact ``(issuer, subject, client_id)`` > subject
    ``(issuer, subject, *)`` > client ``(issuer, *, client_id)`` > issuer-wide
    ``(issuer, *, *)`` > the global default from configuration. A subject
    match deliberately outranks a client match: the person is the principal,
    the client is audit metadata.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    issuer: str = Field(min_length=1, max_length=200)
    subject: str | None = Field(default=None, max_length=200)
    client_id: str | None = Field(default=None, max_length=200)

    @field_validator("subject", "client_id")
    @classmethod
    def empty_is_wildcard(cls, value: str | None) -> str | None:
        """An empty string means "no constraint", exactly like ``None``."""
        return value or None

    def specificity(self, principal: PrincipalKey) -> int:
        """How specifically this scope names *principal* (0 means no match)."""
        if self.issuer != principal.issuer:
            return SCOPE_RANK_NONE
        if self.subject is not None and self.subject != principal.subject:
            return SCOPE_RANK_NONE
        if self.client_id is not None and self.client_id != principal.client_id:
            return SCOPE_RANK_NONE
        named_subject = self.subject is not None
        named_client = self.client_id is not None
        if named_subject and named_client:
            return SCOPE_RANK_EXACT
        if named_subject:
            return SCOPE_RANK_SUBJECT
        if named_client:
            return SCOPE_RANK_CLIENT
        return SCOPE_RANK_ISSUER


class QuotaPolicy(BaseModel):
    """Per-principal token allowance over one fixed window.

    ``window_tokens == 0`` disables quota enforcement (usage is still
    recorded). Windows are UTC-aligned and fixed, so the retry hint is simply
    the time left in the current window.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_kind: WindowKind = "minute"
    window_tokens: int = Field(default=0, ge=0)

    @property
    def enabled(self) -> bool:
        return self.window_tokens > 0

    def window_seconds(self) -> int:
        return WINDOW_SECONDS[self.window_kind]

    def window_start(self, moment: datetime) -> datetime:
        """Floor a moment to the start of its window, as naive UTC."""
        current = moment.astimezone(timezone.utc).replace(tzinfo=None)
        if self.window_kind == "minute":
            return current.replace(second=0, microsecond=0)
        if self.window_kind == "hour":
            return current.replace(minute=0, second=0, microsecond=0)
        return current.replace(hour=0, minute=0, second=0, microsecond=0)

    def window_end(self, window_start: datetime) -> datetime:
        return window_start + timedelta(seconds=self.window_seconds())

    def retry_after(self, moment: datetime) -> float:
        """Seconds until the current window rolls over."""
        aware = moment.astimezone(timezone.utc)
        end = self.window_end(self.window_start(aware)).replace(tzinfo=timezone.utc)
        return max(0.0, (end - aware).total_seconds())


class QuotaReservation(BaseModel):
    """What a quota reservation remembers until it is settled or released."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: PrincipalKey | None = None
    window_id: int | None = None
    window_kind: str = ""
    window_start: datetime | None = None
    tokens: int = 0
    price_version: str = ""

    @property
    def active(self) -> bool:
        """Whether a real window was reserved."""
        return self.window_id is not None and self.tokens > 0


class QuotaWindowUsage(BaseModel):
    """A read-only snapshot of one principal's window counter.

    Distinct from :class:`QuotaReservation`, which is a hold on behalf of an
    in-flight call: this answers "how much of my allowance is already spent",
    creates no row, locks nothing and never refuses.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_kind: str = ""
    window_start: datetime | None = None
    limit_tokens: int = 0
    used_tokens: int = 0
    reserved_tokens: int = 0

    @property
    def remaining_tokens(self) -> int:
        """The allowance left in this window, never below zero."""
        return max(0, self.limit_tokens - self.used_tokens - self.reserved_tokens)
