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
