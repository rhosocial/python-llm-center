# src/rhosocial/llm_center/web/local_identity.py

"""Project the local identity application's browser session onto the Web pages.

In ``local`` mode the browser is already signed in at the rhosocial-user
application: the ``RHOSOCIAL_SESSION`` cookie is the credential, and this
adapter validates it through the identity provider's public helper (the same
check the identity application performs itself). There is deliberately no
second login flow here -- llm-center never issues its own browser session in
that mode.

The identity application also owns the CSRF secret: its ``csrf_token`` cookie
is compared against the digest stored on the session row, so the page's forms
keep working without llm-center writing anything to the identity database.
Scopes are the llm.* grants the identity system carries for that user; the
center adds no role model of its own.
"""

from __future__ import annotations

from fastapi import Request

from ..contracts.identity import LOCAL_IDENTITY_ISSUER, LocalIdentityProvider
from ..contracts.principal import PrincipalKey
from .session import Clock, SystemClock, WebSession


class LocalWebIdentity:
    """Resolve the Web session from the local identity application's cookie."""

    SESSION_COOKIE = "RHOSOCIAL_SESSION"
    CSRF_COOKIE = "csrf_token"

    def __init__(
        self,
        provider: LocalIdentityProvider,
        *,
        clock: Clock | None = None,
        session_cookie: str = SESSION_COOKIE,
        csrf_cookie: str = CSRF_COOKIE,
    ) -> None:
        self._provider = provider
        self._clock = clock or SystemClock()
        self._session_cookie = session_cookie
        self._csrf_cookie = csrf_cookie

    @property
    def provider(self) -> LocalIdentityProvider:
        return self._provider

    @property
    def session_cookie(self) -> str:
        return self._session_cookie

    async def session(self, request: Request) -> WebSession | None:
        """The validated session, or ``None`` for an absent/unusable cookie."""
        raw = request.cookies.get(self._session_cookie)
        if not raw:
            return None
        identity = await self._provider.authenticate_session(raw)
        if identity is None:
            return None
        now = self._clock.now()
        presented = request.cookies.get(self._csrf_cookie) or ""
        csrf_token = presented if identity.csrf_matches(presented) else ""
        scopes = await self._provider.scopes_for_user(identity.user_id)
        issued_at = identity.created_at or now
        return WebSession(
            principal=PrincipalKey(
                issuer=LOCAL_IDENTITY_ISSUER,
                subject=str(identity.user_id),
            ),
            scopes=scopes,
            issued_at=issued_at,
            auth_time=issued_at,
            csrf_token=csrf_token,
            elevated_until=identity.elevated_until,
            step_up_source="elevated_until",
        )
