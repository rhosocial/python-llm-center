# src/rhosocial/llm_center/contracts/self_service.py

"""The signed-in caller's own view: usage, limits and quota status.

These models are the whole input of the self-service surface, and none of them
has a principal field. A caller asks about *itself*: the identity comes from the
verified credential, never from the arguments, so there is no shape in which one
caller could ask about another. That is the difference from the administration
contracts, which accept an exact principal filter and require a scope to use it.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from .admin import UsageQuery
from .inputs import ContractInput
from .principal import PrincipalKey
from .quota import WindowKind


class SelfUsageQuery(ContractInput):
    """What a caller may ask about its own usage: a time window, nothing else."""

    since: datetime | None = None
    until: datetime | None = None

    def for_principal(self, principal: PrincipalKey) -> UsageQuery:
        """The ledger query this self-service read becomes, owned by *principal*."""
        return UsageQuery(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            since=self.since,
            until=self.until,
        )


class LimitsStatusInput(ContractInput):
    """No arguments: the status is always the caller's own."""


class RateLimitStatus(BaseModel):
    """The fixed-window request allowance applied to this caller.

    ``used`` and ``remaining`` count this process's own window, because the
    limiter is in-memory; a multi-process deployment sees one process's share.
    All three are ``None`` when the deployment configured no rate limit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int | None = None
    window_seconds: float | None = None
    used: int | None = None
    remaining: int | None = None


class QuotaStatus(BaseModel):
    """The effective token allowance for this caller's current window.

    A window that has not started yet is reported as zero used, never as missing
    storage; ``used_tokens`` is ``None`` only when the deployment has no
    operational storage at all.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    window_kind: WindowKind
    window_seconds: int
    window_start: datetime
    window_end: datetime
    limit_tokens: int = 0
    used_tokens: int | None = None
    reserved_tokens: int | None = None
    remaining_tokens: int | None = None


class LimitsStatus(BaseModel):
    """The caller's own rate and quota status, plus the principal behind it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: PrincipalKey = Field(description="The opaque key this report is about.")
    rate: RateLimitStatus
    quota: QuotaStatus
