# src/rhosocial/llm_center/app/local_identity.py

"""The standalone (``local``) identity system of one deployment.

``local`` means there is no authorization server: accounts live in this
deployment's own database, browsers sign in with a username and a password, and
API callers present an opaque token this deployment issued. The account model,
the login profile, the credential storage, the signed session cookie and the
opaque token are the ``rhosocial.user`` library's; what this module adds is the
one thing the library cannot know -- *where* those rows live (this application's
pooled connection) and *what a local caller may do* (this application's closed
scope vocabulary).

One object answers "who presented this credential" for every surface of a local
deployment: the REST shell resolves through
:meth:`LocalTokenCredentialSource.resolve`, the two MCP transports verify through
:meth:`~LocalTokenCredentialSource.verify` and its SDK projection, and the Web
surface's browser session is a second, separate credential (a signed cookie)
verified against the same account row. That is the local counterpart of the
single JWKS verifier of ``agentplane`` mode.

Three library facts shape this module:

* the sign-in name is the profile's ``username``. The minimal identity row
  (``users``) carries only an id and its session epoch, so the human-readable
  half of an identity lives in the library's optional profile table
  (``user_infos``: ``username``, ``email``, ``display_name``, ``status``), which
  this deployment provisions and resolves through the library's own
  ``LocalProfileUsernameLookup``. Nothing here signs anyone in by a numeric id.
* the account's state is that profile's ``status``. ``AsyncUserAccountSource``
  is built over the profile model, so a ``disabled`` row stops a sign-in, a
  browser session and an API token in the same read the library performs --
  ``session_epoch`` and row deletion remain the other revocation switches.
* the ``resource`` identifier belongs to the verifier. ``AsyncLocalTokenVerifier``
  stamps it on the principal and on the SDK-shaped access token, which is what
  the MCP transport compares; this module therefore never rewrites it.

Async only, for the same reason the rest of the storage seam is: every consumer
is an ASGI coroutine, and the library's verifiers are the async twins.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from mcp.server.auth.provider import AccessToken
from rhosocial.agentplane.errors import ServiceUnavailable
from rhosocial.agentplane.security.base import Principal
from rhosocial.user.models.identity.password import check_password_async, verify_secret
from rhosocial.user.models.identity.profile import AsyncUserInfo
from rhosocial.user.identity.session import AccountState, AsyncUserAccountSource
from rhosocial.user.models.identity.token import (
    LOCAL_ISSUER,
    SELF_ISSUED,
    AsyncLocalTokenVerifier,
)
from rhosocial.user.identity.web.seams import (
    UNKNOWN_USER_HASH,
    LocalProfileUsernameLookup,
)

from ..contracts.principal import PrincipalKey
from ..contracts.scopes import Scopes
from ..storage.module import LlmStorageModule

logger = logging.getLogger(__name__)


class LocalAccountSeams:
    """The three database answers the library's login surface and verifiers ask.

    Every answer runs inside one pooled connection, because the library's models
    read their backend from the connection context the storage module publishes;
    called outside that scope they would fall back to a class-level backend this
    application never configures. An answer asked *from inside* an existing
    scope (the token verifier, which already holds one) reuses it instead of
    acquiring a second one, so one credential check never costs two pooled
    connections.

    The class serves all three seams the library declares (``UsernameLookup``,
    ``PasswordCheck`` and ``AsyncSessionAccountSource``) over the same rows, so
    the surface, the cookie verifier and the token verifier cannot ask three
    different questions of the same account. The username answer delegates to
    the library's ``LocalProfileUsernameLookup`` (``user_infos.username`` →
    ``users``); the account state reads ``user_infos.status`` through
    ``AsyncUserAccountSource``. What this class adds to both is only the
    connection scope around them.
    """

    def __init__(self, storage: LlmStorageModule) -> None:
        self._storage = storage
        self._usernames = LocalProfileUsernameLookup()
        self._accounts = AsyncUserAccountSource(status_model=AsyncUserInfo)

    @property
    def storage(self) -> LlmStorageModule:
        return self._storage

    @property
    def usernames(self) -> LocalProfileUsernameLookup:
        """The library's profile-backed login-name lookup."""
        return self._usernames

    @property
    def accounts(self) -> AsyncUserAccountSource:
        """The library's account-state source, reading the profile's status."""
        return self._accounts

    @staticmethod
    def current_backend() -> Any | None:
        """The pooled backend this task is already working on, when there is one."""
        from rhosocial.activerecord.connection.pool import get_current_async_backend

        return get_current_async_backend()

    async def find_user(self, username: str) -> Any | None:
        """The account whose profile carries *username*, or ``None``.

        The login name is ``user_infos.username``: a profile row's ``user_id``
        names the ``users`` row. There is no other spelling -- the numeric id is
        an internal key, not something a browser is asked to type -- and an
        unknown name spends the same verification time as a wrong password
        (the surface calls :meth:`refuse`).
        """
        async with self._storage.connection():
            return await self._usernames.find_user(username)

    async def check(self, user: Any, password: str) -> bool:
        """Whether *password* is the active credential of *user* (scrypt, constant time)."""
        async with self._storage.connection():
            return bool(await check_password_async(user, password))

    async def refuse(self, password: str) -> None:
        """Spend one verification on an unknown username, in a worker thread."""
        await asyncio.to_thread(verify_secret, password, UNKNOWN_USER_HASH)

    async def load(self, subject: str) -> AccountState | None:
        """The account state the session and token verifiers re-read."""
        if self.current_backend() is not None:
            return await self._accounts.load(subject)
        async with self._storage.connection():
            return await self._accounts.load(subject)


class LocalTokenCredentialSource:
    """The one credential verifier REST and both MCP surfaces of ``local`` mode share.

    ``rhosocial.user.models.identity.token.AsyncLocalTokenVerifier`` does the work
    (digest lookup, expiry, revocation, account state); this class supplies the
    pooled connection it needs, projects its answer onto the framework's
    :class:`Principal`, and narrows the token's scopes to this center's closed
    vocabulary. Unknown scopes are dropped rather than refused: a token may be
    issued for several services, and that is not grounds for rejecting it here.

    The verifier is constructed by the composition root with the deployment's
    ``resource`` identifier and stamps it on its own answers (principal and SDK
    access token). This class therefore adds nothing to the resource -- the MCP
    transport compares what the verifier reported -- and its only reason to exist
    is the connection scope plus the framework projection.

    ``metadata()`` answers ``None``: this deployment issues its own credentials
    and there is no authorization server to discover, so the RFC 9728 document
    is a 404 (a fact a client can act on, unlike a document naming a server that
    does not exist).
    """

    def __init__(
        self,
        *,
        storage: LlmStorageModule,
        verifier: AsyncLocalTokenVerifier,
        scopes: frozenset[str],
    ) -> None:
        self._storage = storage
        self._verifier = verifier
        self._scopes = scopes

    @property
    def verifier(self) -> AsyncLocalTokenVerifier:
        """The library verifier; one instance serves every surface."""
        return self._verifier

    @property
    def scopes(self) -> frozenset[str]:
        return self._scopes

    def metadata(self) -> None:
        """No authorization server to advertise (the RFC 9728 document is a 404)."""
        return None

    async def resolve(self, credential: str | None) -> Principal | None:
        """The REST seam's name: the caller a bearer credential names, or ``None``."""
        if not credential:
            return None
        return await self.verify(credential)

    async def verify(self, token: str) -> Principal | None:
        """The principal *token* names, or ``None`` when it is not usable.

        A storage failure is :class:`ServiceUnavailable` (fail-closed), never a
        silent ``None``: an unreachable account table is not the same answer as
        a revoked token.
        """
        if not token:
            return None
        try:
            async with self._storage.connection():
                found = await self._verifier.verify(token)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            logger.warning("local identity storage unavailable", exc_info=exc)
            raise ServiceUnavailable(
                "local identity storage unavailable",
                details={"error": type(exc).__name__},
            ) from exc
        if found is None:
            return None
        return self._principal(found)

    async def verify_token(self, token: str) -> AccessToken | None:
        """The SDK shape of :meth:`verify` (the MCP transport's ``TokenVerifier``)."""
        principal = await self.verify(token)
        if principal is None:
            return None
        return AccessToken(
            token=token,
            client_id=principal.client_id,
            scopes=sorted(principal.scopes),
            expires_at=principal.expires_at,
            resource=principal.resource,
            subject=principal.subject,
            claims=dict(principal.claims),
        )

    def _principal(self, found: Any) -> Principal:
        """Project a library ``LocalTokenPrincipal`` onto the framework principal."""
        granted = frozenset(scope for scope in found.scopes if scope in self._scopes)
        claims: Mapping[str, Any] = {
            "iss": found.issuer,
            "principal_type": "user",
        }
        return Principal(
            subject=found.subject,
            scopes=granted,
            claims=claims,
            client_id=found.client_id,
            issuer=found.issuer,
            resource=found.resource,
            expires_at=found.expires_at,
            token_id=found.token_id,
        )


class LocalIdentity:
    """What ``local`` mode needs beyond configuration: the seams and the verifier.

    ``agentplane`` mode never constructs this object: its one verifier is the
    JWKS-backed :class:`~rhosocial.llm_center.app.verification.LlmCenterVerifier`
    and local token rows are not part of that deployment at all.
    """

    def __init__(
        self,
        *,
        seams: LocalAccountSeams,
        verifier: LocalTokenCredentialSource,
    ) -> None:
        self._seams = seams
        self._verifier = verifier

    @classmethod
    def build(cls, *, storage: LlmStorageModule, config: Any) -> LocalIdentity:
        """The local identity of one deployment over its pooled storage."""
        seams = LocalAccountSeams(storage)
        tokens = AsyncLocalTokenVerifier(seams, resource=config.credential_resource())
        return cls(
            seams=seams,
            verifier=LocalTokenCredentialSource(
                storage=storage,
                verifier=tokens,
                scopes=frozenset(Scopes.ALL),
            ),
        )

    @property
    def seams(self) -> LocalAccountSeams:
        return self._seams

    @property
    def verifier(self) -> LocalTokenCredentialSource:
        """The one verifier REST, the full MCP surface and the self-service one share."""
        return self._verifier

    @classmethod
    def principal_key(cls, subject: str) -> PrincipalKey:
        """The stored opaque key of one local account, shared by cookie and token.

        A browser session and an API token for the same account must name the
        same principal, or a usage row would be attributed to two callers. The
        issuer is the library's non-URL ``local`` name and the client is the
        self-issued marker, exactly what a local token reports.
        """
        return PrincipalKey(issuer=LOCAL_ISSUER, subject=str(subject), client_id=SELF_ISSUED)
