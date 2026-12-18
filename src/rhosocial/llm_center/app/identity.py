# src/rhosocial/llm_center/app/identity.py

"""Admission of one caller through its local user row.

The gate is the request path's only use of local identity: it provisions the
caller (just in time, idempotently) and refuses a disabled user. Without
storage it admits everyone -- there is nothing to provision or refuse, exactly
like the no-database deployment of the rest of the center.
"""

from __future__ import annotations

from ..contracts.errors import NotEntitled
from ..contracts.identity import LocalUserView
from ..contracts.principal import PrincipalKey
from ..storage.users import AsyncUserRepository


class LocalUserGate:
    """Provision the caller's local user and refuse a disabled one."""

    def __init__(self, users: AsyncUserRepository | None = None) -> None:
        self._users = users

    @property
    def users(self) -> AsyncUserRepository | None:
        return self._users

    async def admit(self, principal: PrincipalKey) -> LocalUserView | None:
        """The caller's local user, or ``None`` when storage is not configured.

        A disabled user is refused with ``not_entitled`` (details
        ``reason=user_disabled``) and is never re-enabled by this call.
        """
        if self._users is None:
            return None
        view = await self._users.provision(principal)
        if view.disabled:
            raise NotEntitled(
                "the local user is disabled",
                details={"reason": "user_disabled"},
            )
        return view
