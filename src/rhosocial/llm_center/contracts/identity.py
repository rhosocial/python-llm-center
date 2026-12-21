# src/rhosocial/llm_center/contracts/identity.py

"""Identity values shared by the request path and the Web adapter.

Two identity systems can be selected at deployment, never per request:

* ``local`` -- the bundled rhosocial-user application issues opaque browser
  sessions and access tokens; this center only validates them through that
  application's public helpers.
* ``agentplane`` -- Keycloak issues JWTs that the agentplane security core
  verifies locally against the issuer's JWKS.

A local user of the center is only an identifier: the stored key
``(issuer, subject, principal_type)`` plus the audit metadata ``client_id``.
Names, emails, roles and groups are never stored here -- authorization stays
with the identity system, and the center owns no user profile.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .principal import PrincipalType

IdentitySystem = Literal["local", "agentplane"]

#: Issuer of every principal authenticated by the local identity system.
#: It is a fixed namespace (``local:<app id>``), never an HTTP origin: the
#: local system is not an OAuth authorization server. Existing principal rows
#: keep their shape -- only ``issuer``/``subject`` values differ per mode.
LOCAL_IDENTITY_ISSUER = "local:llm"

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


class LocalSessionIdentity(BaseModel):
    """One validated rhosocial-user browser session, reduced to what we use.

    The raw session cookie never leaves the identity adapter; only the owning
    account id, the stored session facts and the CSRF digest travel onward.
    ``elevated_until`` is the identity system's step-up deadline.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: int = Field(ge=0)
    session_id: int = Field(ge=0)
    created_at: datetime | None = None
    expires_at: datetime | None = None
    elevated_until: datetime | None = None
    #: SHA-256 hex digest of the session's CSRF token, as the identity app stores it.
    csrf_hash: str = ""

    def csrf_matches(self, presented: str) -> bool:
        """Whether *presented* hashes to this session's stored CSRF digest.

        The digest algorithm is the identity application's documented one
        (SHA-256 hex); no CSRF secret is stored by the center itself.
        """
        if not presented or not self.csrf_hash:
            return False
        digest = hashlib.sha256(presented.encode("utf-8")).hexdigest()
        return hmac.compare_digest(self.csrf_hash, digest)


class LocalTokenIdentity(BaseModel):
    """One validated rhosocial-user access token.

    ``scopes`` is the token's own grant (the identity application stores it as
    a space-separated string); the center never invents or widens it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: int = Field(ge=0)
    token_id: int = Field(ge=0)
    scopes: frozenset[str] = frozenset()
    expires_at: datetime | None = None


class LocalIdentityProvider(Protocol):
    """The local identity seam: rhosocial-user in production, a fake in tests.

    Every method is read-only over the identity application's data. Browser
    sessions and machine tokens are separate credential shapes of the same
    identity system, and ``scopes_for_user`` projects that system's grants onto
    the Web session -- the center never defines a second role model.
    """

    async def authenticate_session(self, raw_token: str) -> LocalSessionIdentity | None: ...

    async def authenticate_access_token(self, raw_token: str) -> LocalTokenIdentity | None: ...

    async def scopes_for_user(self, user_id: int) -> frozenset[str]: ...
