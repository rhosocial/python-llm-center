# src/rhosocial/llm_center/web/config_session.py

"""The Web configuration page: code gate, settings form and session cookie.

A configuration change always starts at the CLI (``--configure``): it creates
a session row and prints a rotating code. This adapter is the other end -- it
verifies that code against the encrypted secret, checks the request source
against the session's IP allowlist, and only then shows the grouped settings
form. The proof of verification is one short-lived signed cookie carrying the
session id and a CSRF token; the settings and finish forms are CSRF-checked.
Every save goes through :class:`AsyncSettingsRepository`, which writes the
database row and its audit entry.
"""

from __future__ import annotations

import hmac
import secrets
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..app.config import LlmCenterConfig
from ..contracts.config import (
    ConfigSessionStatus,
    ConfigSessionView,
    IpAllowlist,
    SettingDefinition,
    SettingFieldKind,
    SettingRegistry,
    StoredSettings,
)
from ..contracts.principal import PrincipalKey
from ..storage.config import AsyncConfigSessionRepository, AsyncSettingsRepository
from .csrf import CsrfProtector, CsrfRejectedError
from .routes import PageError, WebRoutes
from .session import Clock, SessionCookie, SignedCookie, SystemClock


class ConfigSessionCookie(BaseModel):
    """What the verified-configuration cookie carries; nothing secret."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str = Field(min_length=1, max_length=64)
    csrf_token: str = Field(min_length=16, max_length=256)
    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("the configuration session expiry must be timezone-aware")
        return value.astimezone(timezone.utc)


class ConfigSessionCookieCodec:
    """Issue and verify the short-lived configuration cookie.

    The cookie is signed with the Web session key (one deployment key protects
    every Web envelope), is HttpOnly, ``SameSite=Lax`` and ``Secure`` when the
    public base URL is https. It expires with the configuration session, never
    later. ``name`` is the deployment's ``LLM_CENTER_WEB_CONFIG_SESSION_COOKIE``;
    :attr:`NAME` is the shipped default.
    """

    NAME = "LLM_CENTER_CONFIG_SESSION"
    MAX_AGE_SECONDS = 3_600

    def __init__(
        self,
        signer: SignedCookie,
        *,
        secure: bool,
        name: str = NAME,
        clock: Clock | None = None,
    ) -> None:
        self._signer = signer
        self._secure = secure
        self._name = name
        self._clock = clock or signer.clock

    @property
    def name(self) -> str:
        """The cookie name this deployment reads and sets."""
        return self._name

    @property
    def secure(self) -> bool:
        return self._secure

    @property
    def clock(self) -> Clock:
        return self._clock

    def issue(
        self,
        session_id: str,
        *,
        expires_at: datetime,
        csrf_token: str | None = None,
    ) -> str:
        """The ``Set-Cookie`` header value of a freshly verified session."""
        payload = ConfigSessionCookie(
            session_id=session_id,
            csrf_token=csrf_token or secrets.token_urlsafe(32),
            expires_at=expires_at,
        )
        max_age = max(1, min(self.MAX_AGE_SECONDS, int(self.remaining(payload))))
        return self.header(self._signer.sign(payload.model_dump_json().encode("utf-8")), max_age)

    def verify(self, token: str | None) -> ConfigSessionCookie | None:
        """The cookie payload, or ``None`` when missing/tampered/expired."""
        raw = self._signer.verify(token, max_age_seconds=self.MAX_AGE_SECONDS)
        if raw is None:
            return None
        try:
            payload = ConfigSessionCookie.model_validate_json(raw)
        except ValueError:
            return None
        if self.remaining(payload) <= 0:
            return None
        return payload

    def remaining(self, payload: ConfigSessionCookie) -> float:
        return (payload.expires_at - self._clock.now()).total_seconds()

    def clear_header(self) -> str:
        return self.header("", 0)

    def header(self, value: str, max_age: int) -> str:
        parts = [
            f"{self._name}={value}",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
            f"Max-Age={max_age}",
        ]
        if self._secure:
            parts.append("Secure")
        return "; ".join(parts)


class ConfigField(BaseModel):
    """One rendered settings input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    label: str
    kind: SettingFieldKind
    value: str = ""
    choices: tuple[str, ...] = ()
    secret: bool = False
    fingerprint: str = ""
    min_value: int | None = None
    max_value: int | None = None
    checked: bool = False


class ConfigGroup(BaseModel):
    """One fieldset of the settings form."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: str
    fields: tuple[ConfigField, ...]


class ConfigSessionRoutes:
    """The ``/config`` pages of the Web surface, mounted beside the portal."""

    SESSION_FIELD = "session_id"
    CODE_FIELD = "code"

    #: English msgids of the group headings, translated per request.
    GROUP_TITLES: dict[str, str] = {
        "provider": "Provider",
        "model": "Model",
        "quota": "Quota",
        "content": "Content retention",
        "metrics": "Metrics",
    }

    def __init__(
        self,
        *,
        config: LlmCenterConfig,
        web: WebRoutes,
        settings: AsyncSettingsRepository | None = None,
        sessions: AsyncConfigSessionRepository | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._web = web
        self._settings = settings
        self._sessions = sessions
        self._clock = clock or SystemClock()
        self._cookie = ConfigSessionCookieCodec(
            SignedCookie(config.web_session_key, clock=self._clock),
            secure=SessionCookie.secure_for(config.public_base_url),
            name=config.web_config_session_cookie,
            clock=self._clock,
        )

    # ---- assembly ----------------------------------------------------------

    def mount(self, app: FastAPI) -> None:
        """Register the configuration pages on the shared FastAPI app."""
        for path, endpoint, methods in (
            ("/config", self.page, ["GET"]),
            ("/config/verify", self.verify, ["POST"]),
            ("/config/save", self.save, ["POST"]),
            ("/config/finish", self.finish, ["POST"]),
        ):
            app.add_api_route(path, endpoint, methods=methods, include_in_schema=False)

    # ---- pages -------------------------------------------------------------

    async def page(self, request: Request) -> Response:
        """The code form, the settings form, or a terminal message."""
        cookie = self.cookie(request)
        session_id = request.query_params.get("session") or (
            cookie.session_id if cookie is not None else ""
        )
        if not session_id:
            return self.message(
                request,
                status=400,
                code="config_session_missing",
                message="No configuration session was requested. Run the CLI with --configure.",
            )
        unavailable = self.unavailable(request)
        if unavailable is not None:
            return unavailable
        session = await self.session_view(session_id)
        if session is None:
            return self.message(
                request,
                status=404,
                code="config_session_missing",
                message="No configuration session was requested. Run the CLI with --configure.",
            )
        if not self.allowed(request, session):
            return self.denied(request)
        if session.status is ConfigSessionStatus.COMPLETED:
            return self.message(
                request,
                status=410,
                code="config_session_completed",
                message="This configuration session was already completed.",
            )
        if session.status is ConfigSessionStatus.EXPIRED:
            return self.message(
                request,
                status=410,
                code="config_session_expired",
                message="This configuration session has expired. Start a new one from the CLI.",
            )
        if cookie is None or cookie.session_id != session.id:
            return self.code_page(request, session)
        return await self.settings_page(
            request,
            session,
            cookie,
            notice="Saved." if request.query_params.get("saved") else None,
        )

    async def verify(self, request: Request) -> Response:
        """Check the presented code and open the short-lived cookie on success."""
        form = await request.form()
        session_id = self.web_value(form, self.SESSION_FIELD) or ""
        code = (self.web_value(form, self.CODE_FIELD) or "").strip()
        unavailable = self.unavailable(request)
        if unavailable is not None:
            return unavailable
        session = await self.session_view(session_id)
        if session is None:
            return self.message(
                request,
                status=404,
                code="config_session_missing",
                message="No configuration session was requested. Run the CLI with --configure.",
            )
        if not self.allowed(request, session):
            return self.denied(request)
        assert self._sessions is not None
        result = await self._sessions.verify_code(session_id, code, now=self._clock.now())
        if not result.granted:
            return self.code_page(
                request,
                session,
                error=self.outcome_message(result.outcome),
                status=403,
            )
        response = RedirectResponse(f"/config?session={quote(session.id)}", status_code=303)
        response.headers.append(
            "set-cookie",
            self._cookie.issue(session.id, expires_at=session.expires_at),
        )
        return response

    async def save(self, request: Request) -> Response:
        """Validate every submitted field, then write each change with its audit."""
        form = await request.form()
        resolved = await self.verified(request, form)
        if isinstance(resolved, Response):
            return resolved
        session, cookie = resolved
        self.require_csrf(cookie, form, request)
        assert self._settings is not None
        submitted = self.submitted(form)
        errors = self.validate(submitted)
        if errors:
            detail = " ".join(
                self._web.translate(request, "Invalid value for: %(key)s", key=key)
                for key in errors
            )
            return await self.settings_page(
                request,
                session,
                cookie,
                values=submitted,
                error=PageError(code="invalid_request", message=detail),
                status=422,
            )
        actor = PrincipalKey(issuer="local", subject=f"config-session:{session.id}")
        for key in SettingRegistry.keys():
            definition = SettingRegistry.require(key)
            value = submitted.get(key, "").strip()
            if definition.secret and not value:
                continue
            if (
                not definition.secret
                and definition.kind is not SettingFieldKind.BOOLEAN
                and not value
            ):
                await self._settings.unset(key, actor=actor, now=self._clock.now())
                continue
            await self._settings.set(key, value, actor=actor, now=self._clock.now())
        response = RedirectResponse(
            f"/config?session={quote(session.id)}&saved=1",
            status_code=303,
        )
        return response

    async def finish(self, request: Request) -> Response:
        """Complete the session so the CLI loop exits and the cookie is spent."""
        form = await request.form()
        resolved = await self.verified(request, form)
        if isinstance(resolved, Response):
            return resolved
        session, cookie = resolved
        self.require_csrf(cookie, form, request)
        assert self._sessions is not None
        await self._sessions.complete(
            session.id,
            actor=PrincipalKey(issuer="local", subject=f"config-session:{session.id}"),
            now=self._clock.now(),
        )
        response = RedirectResponse(f"/config?session={quote(session.id)}", status_code=303)
        response.headers.append("set-cookie", self._cookie.clear_header())
        return response

    # ---- forms -------------------------------------------------------------

    def submitted(self, form: Any) -> dict[str, str]:
        """What the settings form sent, one string per registered key."""
        values: dict[str, str] = {}
        for key in SettingRegistry.keys():
            definition = SettingRegistry.require(key)
            raw = self.web_value(form, key)
            if definition.kind is SettingFieldKind.BOOLEAN:
                values[key] = "true" if raw else "false"
            else:
                values[key] = (raw or "").strip()
        return values

    @staticmethod
    def validate(submitted: dict[str, str]) -> list[str]:
        """Validate the whole submission before anything is written.

        Returns the offending keys; the values themselves are never echoed
        (one of them may be a secret).
        """
        errors: list[str] = []
        for key, value in submitted.items():
            definition = SettingRegistry.require(key)
            if definition.secret and not value:
                continue
            if (
                not definition.secret
                and definition.kind is not SettingFieldKind.BOOLEAN
                and not value
            ):
                continue
            try:
                StoredSettings.validate_one(key, value)
            except ValueError:
                errors.append(key)
        return errors

    def require_csrf(self, cookie: ConfigSessionCookie, form: Any, request: Request) -> None:
        presented = self.web_value(form, CsrfProtector.FIELD) or request.headers.get(
            CsrfProtector.HEADER
        )
        if not presented or not hmac.compare_digest(cookie.csrf_token, presented):
            raise CsrfRejectedError()

    # ---- gate --------------------------------------------------------------

    async def verified(
        self,
        request: Request,
        form: Any,
    ) -> tuple[ConfigSessionView, ConfigSessionCookie] | Response:
        """The active session and its cookie, or the page explaining the refusal."""
        unavailable = self.unavailable(request)
        if unavailable is not None:
            return unavailable
        session_id = self.web_value(form, self.SESSION_FIELD) or ""
        cookie = self.cookie(request)
        if cookie is None or cookie.session_id != session_id:
            return self.message(
                request,
                status=403,
                code="config_session_unverified",
                message="Verify the code from the CLI before changing settings.",
            )
        session = await self.session_view(session_id)
        if session is None:
            return self.message(
                request,
                status=404,
                code="config_session_missing",
                message="No configuration session was requested. Run the CLI with --configure.",
            )
        if not self.allowed(request, session):
            return self.denied(request)
        if session.status is ConfigSessionStatus.COMPLETED:
            return self.message(
                request,
                status=410,
                code="config_session_completed",
                message="This configuration session was already completed.",
            )
        if session.status is ConfigSessionStatus.EXPIRED:
            return self.message(
                request,
                status=410,
                code="config_session_expired",
                message="This configuration session has expired. Start a new one from the CLI.",
            )
        return session, cookie

    def cookie(self, request: Request) -> ConfigSessionCookie | None:
        return self._cookie.verify(request.cookies.get(self._cookie.name))

    def allowed(self, request: Request, session: ConfigSessionView) -> bool:
        """Whether this request's source address is inside the session allowlist."""
        host = request.client.host if request.client is not None else None
        try:
            allowlist = IpAllowlist.parse(session.ip_allowlist)
        except ValueError:
            return False
        return allowlist.allows(host)

    def unavailable(self, request: Request) -> Response | None:
        """The 503 page when the settings or session repository is not wired."""
        if self._settings is not None and self._sessions is not None:
            return None
        return self.message(
            request,
            status=503,
            code="service_unavailable",
            message="Configuration is unavailable: operational storage is not configured.",
        )

    async def session_view(self, session_id: str) -> ConfigSessionView | None:
        assert self._sessions is not None
        record = await self._sessions.find(session_id)
        if record is None:
            return None
        return AsyncConfigSessionRepository.view(record, self._clock.now())

    # ---- rendering ---------------------------------------------------------

    def code_page(
        self,
        request: Request,
        session: ConfigSessionView,
        *,
        error: str | None = None,
        status: int = 200,
    ) -> Response:
        return self._web.render(
            request,
            "config.html",
            status=status,
            session=None,
            stage="code",
            config_session=session,
            error=(
                PageError(
                    code="invalid_code",
                    message=self._web.translate(request, error),
                )
                if error
                else None
            ),
        )

    async def settings_page(
        self,
        request: Request,
        session: ConfigSessionView,
        cookie: ConfigSessionCookie,
        *,
        values: dict[str, str] | None = None,
        error: PageError | None = None,
        notice: str | None = None,
        status: int = 200,
    ) -> Response:
        assert self._settings is not None
        stored = await self._settings.read_all()
        audit = await self._settings.audit_entries(limit=10)
        return self._web.render(
            request,
            "config.html",
            status=status,
            session=None,
            stage="settings",
            config_session=session,
            groups=self.groups(request, stored, values or self.display_values(stored)),
            fingerprints=stored.secret_fingerprints(),
            audit=audit,
            config_csrf=cookie.csrf_token,
            error=(
                PageError(
                    code=error.code,
                    message=self._web.translate(request, error.message),
                )
                if error is not None
                else None
            ),
            notice=self._web.translate(request, notice) if notice else None,
        )

    def groups(
        self,
        request: Request,
        stored: StoredSettings,
        values: dict[str, str],
    ) -> tuple[ConfigGroup, ...]:
        """Definitions grouped for the form, with translated labels."""
        fingerprints = stored.secret_fingerprints()
        result: list[ConfigGroup] = []
        for group_id, definitions in SettingRegistry.grouped():
            fields = tuple(
                self.field(request, definition, values, fingerprints) for definition in definitions
            )
            result.append(
                ConfigGroup(
                    id=group_id,
                    title=self._web.translate(
                        request,
                        self.GROUP_TITLES.get(group_id, group_id),
                    ),
                    fields=fields,
                )
            )
        return tuple(result)

    def field(
        self,
        request: Request,
        definition: SettingDefinition,
        values: dict[str, str],
        fingerprints: dict[str, str],
    ) -> ConfigField:
        key = definition.key.value
        value = values.get(key, "")
        return ConfigField(
            key=key,
            label=self._web.translate(request, definition.label),
            kind=definition.kind,
            value="" if definition.secret else value,
            choices=definition.choices,
            secret=definition.secret,
            fingerprint=fingerprints.get(key, ""),
            min_value=definition.min_value,
            max_value=definition.max_value,
            checked=value == "true",
        )

    @staticmethod
    def display_values(stored: StoredSettings) -> dict[str, str]:
        """Stored values as form strings; secrets are never displayed."""
        values: dict[str, str] = {}
        for key in SettingRegistry.keys():
            definition = SettingRegistry.require(key)
            if definition.secret:
                values[key] = ""
                continue
            value = stored.value_for(key)
            if value is None:
                values[key] = ""
            elif isinstance(value, bool):
                values[key] = "true" if value else "false"
            else:
                values[key] = str(value)
        return values

    def message(
        self,
        request: Request,
        *,
        status: int,
        code: str,
        message: str,
    ) -> Response:
        return self._web.error_page(
            request,
            status=status,
            code=code,
            message=self._web.translate(request, message),
        )

    def denied(self, request: Request) -> Response:
        return self.message(
            request,
            status=403,
            code="ip_not_allowed",
            message="This address is not allowed to open the configuration page.",
        )

    @staticmethod
    def outcome_message(outcome: str) -> str:
        if outcome == "expired":
            return "This configuration session has expired. Start a new one from the CLI."
        if outcome == "completed":
            return "This configuration session was already completed."
        if outcome == "unknown":
            return "No configuration session was requested. Run the CLI with --configure."
        return "The code is not valid. Check the CLI for the current code."

    @staticmethod
    def web_value(form: Any, name: str) -> str | None:
        value = form.get(name)
        return None if value is None else str(value)
