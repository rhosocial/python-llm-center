# src/rhosocial/llm_center/contracts/identity.py

"""The local user identity the center keeps for one opaque principal key.

A local user is only an identifier: the stored key ``(issuer, subject,
principal_type)`` plus the audit metadata ``client_id``. Names, emails, roles
and groups are never stored here -- authorization stays with the platform, and
the center owns no user profile.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .inputs import ContractInput
from .principal import PrincipalType

LocalUserStatus = Literal["active", "disabled"]
LocalUserAuditAction = Literal["provisioned", "seen", "disabled"]


class LocalUserView(BaseModel):
    """One local user row as the request path and operators see it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = Field(ge=0)
    issuer: str = ""
    subject: str = ""
    principal_type: PrincipalType = "user"
    client_id: str = ""
    status: LocalUserStatus = "active"
    created_at: datetime | None = None
    last_seen_at: datetime | None = None

    @property
    def disabled(self) -> bool:
        """Whether this user is refused on the request path."""
        return self.status == "disabled"


class LocalUserIdInput(ContractInput):
    """Identify one local user by its stored row id."""

    model_config = ConfigDict(extra="forbid")

    user_id: int = Field(ge=1)


class LocalUserListInput(ContractInput):
    """Offset pagination over local users, optionally one status only."""

    model_config = ConfigDict(extra="forbid")

    status: LocalUserStatus | None = None
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=100_000)


class LocalUserListResponse(BaseModel):
    """One page of local user identifiers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    users: tuple[LocalUserView, ...] = ()
    limit: int = 50
    offset: int = 0
    #: Rows matching the filter, independent of the page.
    total: int = 0
