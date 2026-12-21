# src/rhosocial/llm_center/app/local_identity.py

"""The ``local`` identity adapter: rhosocial-user behind one dedicated connection.

The identity application owns its account, profile, session and access-token
tables. This module never re-implements their checks -- it binds exactly the
models those public helpers read (``AsyncUser``, ``AsyncUserInfo``,
``AsyncUserSession``, ``AsyncUserAccessToken``) to a connection pool of the
identity database and calls ``rhosocial.user.app.local.auth``:

* a browser presents the ``RHOSOCIAL_SESSION`` cookie, validated by
  ``authenticate_session_async`` (only token digests are stored, revoked
  sessions and disabled accounts are refused);
* a machine caller presents an opaque ``Authorization: Bearer`` access token,
  validated by ``authenticate_access_token_async``; its scopes are the token's
  own.

The resulting principal uses the fixed local issuer and the string form of the
local user id as subject, so every stored principal row keeps its shape across
identity systems. No credential is stored here and no second user system is
defined.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from rhosocial.activerecord.connection.pool import AsyncBackendPool, PoolConfig
from rhosocial.agentplane.errors import ServiceUnavailable
from rhosocial.agentplane.security.base import Principal

from ..contracts.identity import (
    LOCAL_IDENTITY_ISSUER,
    LocalIdentityProvider,
    LocalSessionIdentity,
    LocalTokenIdentity,
)
from ..storage.settings import IdentityDatabaseSettings

__all__ = [
    "LocalAccessTokenResolver",
    "LocalIdentityConnection",
    "RhosocialUserIdentityProvider",
]


class LocalIdentityConnection:
    """A pool over the identity database that binds only the models we read.

    The pool is created lazily on first use (the application is assembled
    synchronously, its connections are not), and ``connection()`` publishes one
    pooled backend to the identity models exactly like the center's own
    storage does. The identity application's tables are never created,
    migrated or written by this class.
    """

    def __init__(self, backend_factory: Callable[[], Any]) -> None:
        self._backend_factory = backend_factory
        self._pool: AsyncBackendPool | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_settings(cls, database: IdentityDatabaseSettings) -> LocalIdentityConnection:
        """The production connection over the configured identity coordinates."""
        return cls(cls.backend_factory(database))

    @staticmethod
    def backend_factory(database: IdentityDatabaseSettings) -> Callable[[], Any]:
        """One backend per pooled connection for the resolved identity config."""
        connection_config = database.connection_config()
        module = type(connection_config).__module__
        if module.startswith("rhosocial.activerecord.backend.impl.postgres"):
            from rhosocial.activerecord.backend.impl.postgres.backend import (
                AsyncPostgresBackend,
            )

            return lambda: AsyncPostgresBackend(connection_config=connection_config)
        if module.startswith("rhosocial.activerecord.backend.impl.sqlite"):
            from rhosocial.activerecord.backend.impl.sqlite.backend import (
                AsyncSQLiteBackend,
            )

            return lambda: AsyncSQLiteBackend(connection_config=connection_config)
        raise ValueError(f"unsupported identity database backend: {module!r}")

    @staticmethod
    def models() -> tuple[type[Any], ...]:
        """The identity models the public helpers read; imported only in local mode."""
        from rhosocial.user.app.local.auth import AsyncUserAccessToken, AsyncUserSession
        from rhosocial.user.app.local.profile import AsyncUserInfo
        from rhosocial.user.identity.models import AsyncUser

        return (AsyncUser, AsyncUserInfo, AsyncUserSession, AsyncUserAccessToken)

    @property
    def pool(self) -> AsyncBackendPool | None:
        return self._pool

    async def ensure(self) -> AsyncBackendPool:
        """The pool, created once under a lock on first use."""
        if self._pool is None:
            async with self._lock:
                if self._pool is None:
                    self._pool = await AsyncBackendPool.create(
                        PoolConfig(backend_factory=self._backend_factory)
                    )
        return self._pool

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        """One pooled identity connection with the four models bound to it."""
        pool = await self.ensure()
        async with pool.connection() as backend:
            models = self.models()
            previous = [(model, model.__backend__) for model in models]
            for model in models:
                model.__backend__ = backend
            try:
                yield backend
            finally:
                for model, prior in previous:
                    model.__backend__ = prior

    async def close(self) -> None:
        """Close the pool and every connection in it."""
        if self._pool is not None and not self._pool.is_closed:
            await self._pool.close()


class RhosocialUserIdentityProvider:
    """Validate local browser sessions and opaque access tokens.

    All work happens inside one identity connection scope per call; the raw
    credential is handed to rhosocial-user's helper and never stored.
    """

    def __init__(self, connection: LocalIdentityConnection) -> None:
        self._connection = connection

    @property
    def connection(self) -> LocalIdentityConnection:
        return self._connection

    @staticmethod
    def aware(value: datetime | None) -> datetime | None:
        """A stored timestamp as aware UTC (the identity app stores naive UTC)."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    async def authenticate_session(self, raw_token: str) -> LocalSessionIdentity | None:
        """The session behind the cookie, or ``None`` when it is not usable."""
        if not raw_token:
            return None
        from rhosocial.user.app.local.auth import authenticate_session_async

        try:
            async with self._connection.connection():
                authenticated = await authenticate_session_async(raw_token)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise ServiceUnavailable("the identity database is unavailable") from exc
        if authenticated is None:
            return None
        row = authenticated.session
        return LocalSessionIdentity(
            user_id=int(authenticated.user.id or 0),
            session_id=int(row.id or 0),
            created_at=self.aware(row.created_at),
            expires_at=self.aware(row.expires_at),
            elevated_until=self.aware(row.elevated_until),
            csrf_hash=row.csrf_hash or "",
        )

    async def authenticate_access_token(self, raw_token: str) -> LocalTokenIdentity | None:
        """The token behind the bearer credential, or ``None`` when it is not usable."""
        if not raw_token:
            return None
        from rhosocial.user.app.local.auth import (
            authenticate_access_token_async,
            split_scopes,
        )

        try:
            async with self._connection.connection():
                authenticated = await authenticate_access_token_async(raw_token)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise ServiceUnavailable("the identity database is unavailable") from exc
        if authenticated is None:
            return None
        row = authenticated.token
        return LocalTokenIdentity(
            user_id=int(authenticated.user.id or 0),
            token_id=int(row.id or 0),
            scopes=frozenset(split_scopes(row.scopes)),
            expires_at=self.aware(row.expires_at),
        )

    async def scopes_for_user(self, user_id: int) -> frozenset[str]:
        """The llm.* scopes this user holds, as carried by its access tokens.

        A browser session has no scope list of its own in the identity system;
        the access token is where that system carries ``llm.*`` grants. The Web
        adapter therefore projects the user's live tokens onto the session --
        one grant vocabulary, not a second RBAC. Role-to-scope mapping stays in
        the identity system / management plane.
        """
        from rhosocial.user.app.local.auth import (
            list_user_access_tokens_async,
            split_scopes,
        )

        try:
            async with self._connection.connection():
                tokens = await list_user_access_tokens_async(user_id)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise ServiceUnavailable("the identity database is unavailable") from exc
        return frozenset(scope for token in tokens for scope in split_scopes(token.scopes))


class LocalAccessTokenResolver:
    """Present the local identity system as an agentplane principal resolver.

    This is the same seam ``AsyncKeycloakResolver`` fills in ``agentplane``
    mode: REST, MCP and SSE all ask this object to turn a bearer credential
    into a :class:`Principal`, so no surface knows which identity system runs.
    """

    def __init__(
        self,
        provider: LocalIdentityProvider,
        *,
        issuer: str = LOCAL_IDENTITY_ISSUER,
    ) -> None:
        self._provider = provider
        self._issuer = issuer

    @property
    def provider(self) -> LocalIdentityProvider:
        return self._provider

    @property
    def issuer(self) -> str:
        return self._issuer

    async def resolve(self, token: str) -> Principal | None:
        """The principal of one opaque access token, or ``None`` when invalid."""
        identity = await self._provider.authenticate_access_token(token)
        if identity is None:
            return None
        return Principal(
            str(identity.user_id),
            identity.scopes,
            issuer=self._issuer,
            expires_at=(int(identity.expires_at.timestamp()) if identity.expires_at else None),
            token_id=str(identity.token_id),
            claims={"principal_type": "user"},
        )
