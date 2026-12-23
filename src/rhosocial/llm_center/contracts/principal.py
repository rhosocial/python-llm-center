# src/rhosocial/llm_center/contracts/principal.py

"""The opaque caller key the center stores, without any user profile.

A user principal is ``(issuer, subject)``; a service principal is
``(issuer, client_id)`` stored as the subject. The center never stores names,
roles, groups or credentials -- only this key and the principal type.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PrincipalType = Literal["user", "service"]


class PrincipalKey(BaseModel):
    """One authenticated caller, reduced to what the center may persist."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    issuer: str = Field(min_length=1, max_length=200)
    subject: str = Field(min_length=1, max_length=200)
    principal_type: PrincipalType = "user"
    #: OAuth client that presented the credential; audit metadata, never access.
    client_id: str = Field(default="", max_length=200)

    def same_identity(self, other: PrincipalKey) -> bool:
        """Whether two keys name the same principal (client id is metadata)."""
        return (
            self.issuer == other.issuer
            and self.subject == other.subject
            and self.principal_type == other.principal_type
        )

    @classmethod
    def from_identity(cls, identity: Any) -> PrincipalKey:
        """Project an agentplane principal onto the opaque stored key.

        ``issuer`` is the credential issuer; ``subject`` is the token's
        ``sub`` (for service accounts Keycloak sets it to the service account
        user, while ``client_id`` names the client). The principal type comes
        from an explicit ``principal_type`` claim when the issuer provides one
        and defaults to ``user``.
        """
        claims = dict(getattr(identity, "claims", {}) or {})
        declared = claims.get("principal_type")
        principal_type: PrincipalType = "service" if declared == "service" else "user"
        subject = str(getattr(identity, "subject", "") or "")
        if principal_type == "service":
            # A service principal is keyed by its client, not by the service
            # account's user id that Keycloak puts in ``sub``.
            subject = str(getattr(identity, "client_id", "") or "") or subject
        return cls(
            issuer=str(getattr(identity, "issuer", "") or claims.get("iss", "") or "unknown"),
            subject=subject,
            principal_type=principal_type,
            client_id=str(getattr(identity, "client_id", "") or "")[:200],
        )


class PrincipalFilter(BaseModel):
    """An exact, bounded principal narrowing shared by read-only queries.

    Each present half is compared with equality against the stored opaque key
    columns -- there is no wildcard or pattern syntax -- and the length bound
    matches those columns (200). The filter selects rows; it never grants
    access, so carrying a principal here is not an authorization decision.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Longest accepted value; the stored principal columns are VARCHAR(200).
    MAX_LENGTH: ClassVar[int] = 200

    issuer: str | None = Field(default=None, min_length=1, max_length=200)
    subject: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("issuer", "subject")
    @classmethod
    def exact(cls, value: str | None) -> str | None:
        return cls.exact_value(value)

    @staticmethod
    def exact_value(value: str | None) -> str | None:
        """Validate one optional half of a flat query field (``None`` passes).

        An empty value or a wildcard would silently match nothing, so both are
        refused as client errors instead of being ignored.
        """
        if value is None:
            return None
        if not value:
            raise ValueError("a principal filter value cannot be empty")
        if len(value) > PrincipalFilter.MAX_LENGTH:
            raise ValueError("a principal filter value is at most 200 characters")
        if "*" in value:
            raise ValueError("principal filters match exactly; wildcards are not supported")
        return value

    @property
    def is_empty(self) -> bool:
        return self.issuer is None and self.subject is None

    def matches(self, principal: PrincipalKey) -> bool:
        """Whether *principal* satisfies every present half (client id ignored)."""
        if self.issuer is not None and principal.issuer != self.issuer:
            return False
        if self.subject is not None and principal.subject != self.subject:
            return False
        return True
