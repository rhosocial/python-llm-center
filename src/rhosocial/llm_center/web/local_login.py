# src/rhosocial/llm_center/web/local_login.py

"""The standalone sign-in and browser session of ``local`` mode.

Two halves meet here:

* the **login surface** is the ``rhosocial.user`` library's mountable router
  (``GET/POST /auth/login``, ``POST /auth/logout``), configured with this
  deployment's cookie names, secret, CSRF cookie, language catalogues and the
  application's own base shell. Nothing about the form is reimplemented, so the
  center serves exactly the page the library ships. The sign-in name is the
  account's profile ``username`` (``user_infos``), resolved through the library's
  own profile-backed lookup; the account state the form re-reads before issuing a
  cookie is that profile's ``status``, so a disabled account is refused.
* the **session gate** verifies the signed cookie the surface writes on every
  request: signature, expiry and -- re-read from the database each time -- the
  account's ``session_epoch`` and state. The library's
  ``AsyncLocalSessionVerifier`` is the verifier; this module supplies the pooled
  connection and projects the verified session onto the Web surface's own
  :class:`~rhosocial.llm_center.web.session.WebSession`, which is what every page
  already consumes.

The projection is deliberately thin. A signed-in local account is the deployment's
owner, so it carries this center's whole closed scope vocabulary (the browser has
no per-surface token to narrow it); ``auth_time`` is the moment the cookie was
issued, which is the sign-in itself; the CSRF token is derived from the cookie
value, so the same browser session presents the same token on every page while
an anonymous visitor can never pass a write.

The cookie *name* is the deployment's Web session cookie name: one browser,
one session cookie, whatever system issued it. The local format (versioned
``LocalSessionCodec``) and the OIDC format of ``agentplane`` mode cannot be
mistaken for each other, and the Web surface verifies whichever one it receives.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from rhosocial.user.identity.session import AsyncLocalSessionVerifier
from rhosocial.user.identity.web import (
    LocalLoginCookie,
    LocalLoginCsrf,
    LocalLoginLocale,
    LocalLoginSurface,
)

from ..app.config import LlmCenterConfig
from ..contracts.scopes import Scopes
from .i18n import WebI18n
from .routes import WebRoutes, WebTemplates
from .session import Clock, SessionCookie, SystemClock, WebSession

logger = logging.getLogger(__name__)


class LocalWebSessions:
    """Verify the local signed cookie and answer the Web's own session object.

    It is the :class:`LocalSessionReader` the pages ask, and an ASGI middleware
    that resolves the cookie once per request: the pages' accessor stays
    synchronous (the session is already verified by the time a handler sees
    the request), and a request without a cookie does no database work at all.

    The verifier re-reads the account row on every call, which is the library's
    revocation design: a password change or a deactivation bumps
    ``session_epoch`` and every cookie issued before it stops matching.
    """

    #: Where the verified session is published on the request scope.
    STATE_ATTRIBUTE = "llm_center_local_session"
    #: Domain separation of the derived CSRF token from the cookie itself.
    CSRF_LABEL = "llm-center-local-session-csrf:"

    def __init__(
        self,
        *,
        verifier: AsyncLocalSessionVerifier,
        csrf_key: str,
        cookie_name: str,
        scopes: frozenset[str],
        clock: Clock | None = None,
        language: Callable[[Any], str] | None = None,
    ) -> None:
        if not csrf_key:
            raise ValueError("the local Web session needs the deployment's session key")
        self._verifier = verifier
        self._csrf_key = csrf_key.encode("utf-8")
        self._cookie_name = cookie_name
        self._scopes = scopes
        self._clock = clock or SystemClock()
        self._language = language

    @property
    def cookie_name(self) -> str:
        return self._cookie_name

    @property
    def scopes(self) -> frozenset[str]:
        return self._scopes

    def read(self, request: Any) -> WebSession | None:
        """The session the middleware verified for this request, or ``None``."""
        return getattr(request.state, self.STATE_ATTRIBUTE, None)

    async def resolve(self, token: str) -> WebSession | None:
        """Verify one cookie value into the Web session it names."""
        if not token:
            return None
        session = await self._verifier.verify(token)
        if session is None:
            return None
        moment = datetime.fromtimestamp(session.issued_at, tz=timezone.utc)
        if (moment - self._clock.now()).total_seconds() > 0:
            return None
        return WebSession(
            principal=self._principal_key(session.subject),
            scopes=self._scopes,
            issued_at=moment,
            auth_time=moment,
            csrf_token=self.csrf_token(token),
        )

    @classmethod
    def _principal_key(cls, subject: str) -> Any:
        from ..app.local_identity import LocalIdentity

        return LocalIdentity.principal_key(subject)

    def csrf_token(self, token: str) -> str:
        """A stable, cookie-bound CSRF token (never the cookie itself)."""
        digest = hmac.new(
            self._csrf_key,
            (self.CSRF_LABEL + token).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return digest[:32]

    async def middleware(self, request: Any, call_next: Any) -> Any:
        """Resolve the local cookie once, then hand the request on."""
        if self._language is not None:
            request.state.locale = self._language(request)
        token = request.cookies.get(self._cookie_name)
        if token:
            try:
                session = await self.resolve(token)
            except Exception as exc:  # noqa: BLE001 - an unavailable account is anonymous
                logger.warning("local Web session could not be verified", exc_info=exc)
                session = None
            if session is not None:
                setattr(request.state, self.STATE_ATTRIBUTE, session)
        return await call_next(request)


class LocalLoginMount:
    """The library's standalone sign-in form, mounted on this Web surface.

    Every deployment value comes from the application's settings: the session
    cookie's name, ``Secure`` flag and lifetime, the CSRF cookie's name, the
    HMAC secret and the base shell the page extends. The library defaults none
    of them, and neither does this class.
    """

    LOGIN_PATH = "/auth/login"
    LOGOUT_PATH = "/auth/logout"

    def __init__(
        self,
        *,
        config: LlmCenterConfig,
        accounts: Any,
        i18n: WebI18n,
    ) -> None:
        self._config = config
        self._accounts = accounts
        self._i18n = i18n
        self._templates = WebTemplates(i18n)
        self._secure = SessionCookie.secure_for(config.public_base_url)
        self._surface: LocalLoginSurface | None = None

    @property
    def login_path(self) -> str:
        return self.LOGIN_PATH

    @property
    def logout_path(self) -> str:
        return self.LOGOUT_PATH

    @property
    def surface(self) -> LocalLoginSurface:
        """The assembled router holder (built once, on first use)."""
        if self._surface is None:
            self._surface = self.build()
        return self._surface

    def build(self) -> LocalLoginSurface:
        """Assemble the library surface from this deployment's values.

        ``usernames`` is this application's seam rather than the library's
        default: both resolve ``user_infos.username``, but the surface calls a
        seam outside any connection scope, so the deployment's pooled connection
        has to be opened around the lookup (that is what
        :class:`~rhosocial.llm_center.app.local_identity.LocalAccountSeams` adds).
        """
        return LocalLoginSurface(
            usernames=self._accounts,
            passwords=self._accounts,
            accounts=self._accounts,
            secret=self._config.web_session_key.get_secret_value(),
            cookie=LocalLoginCookie(
                name=self._config.web_session_cookie,
                secure=self._secure,
                samesite="lax",
                path="/",
                max_age=self._config.web_session_max_age_seconds,
            ),
            csrf=LocalLoginCsrf(
                cookie_name=self._config.web_login_cookie,
                form_field="csrf_token",
                same_site="lax",
                secure=self._secure,
            ),
            templates=self.templates,
            base_template="base.html",
            locale=LocalLoginLocale(cookie_name=WebI18n.LANGUAGE_COOKIE),
            login_path=self.LOGIN_PATH,
            logout_path=self.LOGOUT_PATH,
            logout_redirect="/",
            extra_to_clear=(),
        )

    def templates(self, locale: str) -> Jinja2Templates:
        """One Jinja environment for one library locale, over the host shell."""
        tag = self._i18n.match(locale) or "en"
        return Jinja2Templates(
            env=self._templates.environment(tag),
            context_processors=[self.page_context],
        )

    def page_context(self, request: Any) -> dict[str, Any]:
        """The variables the host base shell needs and the form does not supply.

        The login page extends ``base.html``, which expects the top bar's
        application name, the language switcher, the stylesheet mounts and the
        ``session``/``csrf`` slots. None of them is part of the form, and a
        missing iterable (``languages``) would fail the render rather than
        degrade, so they are provided here.
        """
        tag = self._i18n.resolve(
            cookie=request.cookies.get(WebI18n.LANGUAGE_COOKIE),
            accept_language=request.headers.get("accept-language"),
        )
        attributes = self._i18n.html(tag)
        return {
            "app_name": self._config.name,
            "lang": attributes["lang"],
            "languages": self._i18n.languages(),
            "session": None,
            "csrf_token": "",
            "path": request.url.path,
            "static_prefix": WebRoutes.STATIC_PREFIX,
            "webui_base": self._config.web_asset_base_url or WebRoutes.WEBUI_PREFIX,
            "admin_scopes": WebRoutes.ADMIN_SCOPES,
            "delegated_page": False,
        }

    def mount(self, app: FastAPI) -> None:
        """Mount the stylesheets the page links and the three login routes."""
        surface = self.surface
        surface.mount_assets(app)
        app.include_router(surface.router)

    def sessions(self, i18n: WebI18n) -> LocalWebSessions:
        """The request gate over the surface's own cookie and verifier.

        Built from the surface rather than from the configuration a second
        time, so the cookie the form writes and the cookie the gate reads are
        one value, and both perform the same account check (same secret, same
        epoch rule).
        """
        return LocalWebSessions(
            verifier=self.surface.verifier,
            csrf_key=self._config.web_session_key.get_secret_value(),
            cookie_name=self._config.web_session_cookie,
            scopes=frozenset(Scopes.ALL),
            language=lambda request: i18n.resolve(
                cookie=request.cookies.get(WebI18n.LANGUAGE_COOKIE),
                accept_language=request.headers.get("accept-language"),
            ),
        )
