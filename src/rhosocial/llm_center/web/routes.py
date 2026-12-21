# src/rhosocial/llm_center/web/routes.py

"""The Web surface: developer portal and administration console.

Every page is server-rendered from a Jinja template and reads through the
application's own services and repositories in-process -- a page never calls
the REST surface over HTTP. Authorization is enforced here, on the server:
each page declares the scope it needs, developers only ever see their own
data, administration pages need the administration scopes, and retained
content additionally needs a fresh authentication (step-up) and is audited by
the same ``ReadContentAction`` the REST surface uses.

The surface is optional (``LLM_CENTER_WEB_ENABLED``) and mounted on the same
FastAPI application as REST; it never changes the REST or MCP behavior.
"""

from __future__ import annotations

import hmac
import logging
import secrets
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote, urlencode, urlsplit

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment
from pydantic import BaseModel, ConfigDict
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import AgentplaneError, NotFound, ServiceUnavailable
from rhosocial.agentplane.shell.rest.errors import status_for
from rhosocial.agentplane.shell.web.base import Page, environment, render_page
from rhosocial.webui import WebUIAssets

from ..app.actions import ReadContentAction
from ..app.config import LlmCenterConfig
from ..contracts.admin import UsageQuery
from ..contracts.attempts import ProviderHealthQuery
from ..contracts.content import ContentReadInput
from ..contracts.errors import InvalidRequest, NotEntitled
from ..contracts.identity import LocalIdentityProvider
from ..contracts.models import ChatRequest, ChatResponse, Message, TextPart
from ..contracts.observability import (
    RequestLogEntry,
    RequestLogQuery,
    UsageBucketQuery,
)
from ..contracts.scopes import Scopes
from ..services.async_ import AsyncChatService
from ..services.delegation import AsyncDelegatedAccessService
from ..storage.content import AsyncContentRepository
from ..storage.repositories import AsyncCatalogRepository, AsyncUsageRepository
from .charts import UsageCharts
from .csrf import CsrfProtector, CsrfRejectedError
from .i18n import WebI18n
from .identity import IdentityError, IdentityProvider, LoginTransaction, Pkce, WebIdentity
from .local_identity import LocalWebIdentity
from .session import Clock, SessionCodec, SessionCookie, SignedCookie, SystemClock, WebSession

logger = logging.getLogger(__name__)


class LoginRequiredError(Exception):
    """The visitor has no session; send them to the identity provider."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class ForbiddenPageError(Exception):
    """The session exists but lacks the scope of this page."""

    def __init__(self, required: str) -> None:
        super().__init__(required)
        self.required = required


class StepUpRequiredError(Exception):
    """A sensitive page needs a fresh authentication (``auth_time`` too old)."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class PageError(BaseModel):
    """A safe error shown inside a page: a code and a human message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    message: str


class PlaygroundForm(BaseModel):
    """What the playground form last submitted, echoed back."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = ""
    model: str = ""


class AdminSection(BaseModel):
    """One tile of the administration index; labels are gettext msgids."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    description: str
    href: str


class Pagination(BaseModel):
    """Prev/next links of one offset page, the active filters preserved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int
    offset: int
    total: int
    previous_href: str | None = None
    next_href: str | None = None

    @staticmethod
    def href(query: RequestLogQuery, offset: int, path: str) -> str:
        """One page URL: the query as parameters with the offset replaced."""
        params = query.model_dump(mode="json", exclude_none=True)
        params["offset"] = offset
        return f"{path}?{urlencode(params)}"

    @classmethod
    def of(cls, query: RequestLogQuery, total: int, path: str = "/requests") -> Pagination:
        previous = (
            cls.href(query, max(0, query.offset - query.limit), path) if query.offset > 0 else None
        )
        following = (
            cls.href(query, query.offset + query.limit, path)
            if query.offset + query.limit < total
            else None
        )
        return cls(
            limit=query.limit,
            offset=query.offset,
            total=total,
            previous_href=previous,
            next_href=following,
        )


class WebTemplates:
    """Per-language Jinja environments over the real template directory.

    One environment per catalog, built once: installing translations mutates
    the environment, so sharing one across languages would race. Autoescaping
    is always on for HTML -- every user-supplied value is escaped.
    """

    def __init__(self, i18n: WebI18n, directory: Path | None = None) -> None:
        self._i18n = i18n
        self._directory = directory or Path(__file__).resolve().parent / "templates"
        self._environments: dict[str, Environment] = {}

    @property
    def directory(self) -> Path:
        return self._directory

    def environment(self, tag: str) -> Environment:
        code = self._i18n.catalog(tag)
        existing = self._environments.get(code)
        if existing is not None:
            return existing
        created = cast(Environment, environment(self._directory))
        cast(Any, created).install_gettext_translations(self._i18n.translations(tag), newstyle=True)
        self._environments[code] = created
        return created

    def render(
        self,
        tag: str,
        template: str,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        **context: Any,
    ) -> Page:
        return render_page(
            self.environment(tag),
            template,
            status=status,
            headers=headers,
            **context,
        )


class WebRoutes:
    """All Web endpoints of the center, mounted on the shared FastAPI app."""

    LOGIN_COOKIE = "LLM_CENTER_WEB_LOGIN"
    LOGIN_MAX_AGE_SECONDS = 600
    LANGUAGE_MAX_AGE_SECONDS = 31_536_000
    STATIC_PREFIX = "/static/web"
    #: Where the shared rhosocial-webui stylesheets are mounted.
    WEBUI_PREFIX = "/static/webui"
    PLAYGROUND_MAX_OUTPUT_TOKENS = 1024
    #: Query parameters each page understands; its typed model parses them.
    REQUEST_FILTERS = (
        "since",
        "until",
        "model_id",
        "status",
        "principal_issuer",
        "principal_subject",
        "limit",
        "offset",
    )
    USAGE_FILTERS = ("since", "until", "bucket", "principal_issuer", "principal_subject")
    #: Any of these opens the administration index.
    ADMIN_SCOPES = frozenset(
        {
            Scopes.PROVIDERS_READ,
            Scopes.MODELS_ADMIN,
            Scopes.USAGE_READ,
            Scopes.QUOTA_ADMIN,
            Scopes.EVALS_READ,
            Scopes.CONTENT_READ,
        }
    )

    def content_security_policy(self) -> str:
        """The page CSP; a CDN asset base is allowed in ``style-src`` only.

        Stylesheets are the only cross-origin asset the shared design system
        loads, so an explicitly configured origin widens exactly that
        directive. A relative (local) base leaves the policy unchanged.
        """
        origin = self.asset_origin(self._config.web_asset_base_url)
        style_src = "'self'" if origin is None else f"'self' {origin}"
        return (
            f"default-src 'self'; style-src {style_src}; img-src 'self' data:; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
        )

    @staticmethod
    def asset_origin(base: str) -> str | None:
        """``scheme://host[:port]`` of an absolute asset base, else ``None``."""
        if not base.startswith(("http://", "https://")):
            return None
        parts = urlsplit(base)
        if not parts.netloc:
            return None
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def webui_base(self) -> str:
        """Where the shared stylesheets load from: the configured base or the mount."""
        return self._config.web_asset_base_url or self.WEBUI_PREFIX

    def __init__(
        self,
        *,
        config: LlmCenterConfig,
        identity: IdentityProvider | None,
        service: AsyncChatService,
        content: AsyncContentRepository | None = None,
        catalog: AsyncCatalogRepository | None = None,
        usage: AsyncUsageRepository | None = None,
        delegation: AsyncDelegatedAccessService | None = None,
        local_identity: LocalIdentityProvider | None = None,
        i18n: WebI18n | None = None,
        templates: WebTemplates | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._identity = identity
        self._service = service
        self._content = content
        self._catalog = catalog
        self._usage = usage
        self._delegation = delegation
        self._clock = clock or SystemClock()
        self._i18n = i18n or WebI18n.discover()
        self._templates = templates or WebTemplates(self._i18n)
        if config.identity_system == "local":
            if local_identity is None:
                raise ValueError("the local identity system needs a local identity provider")
            self._local_identity: LocalWebIdentity | None = LocalWebIdentity(
                local_identity,
                clock=self._clock,
            )
            # The identity application owns the browser session in local mode;
            # llm-center's own signed cookie and login envelope are not used.
            self._session_codec: SessionCodec | None = None
            self._session_cookie: SessionCookie | None = None
            self._login_signer: SignedCookie | None = None
        else:
            self._local_identity = None
            self._session_codec = SessionCodec(
                config.web_session_key,
                max_age_seconds=config.web_session_max_age_seconds,
                clock=self._clock,
            )
            self._session_cookie = SessionCookie(
                self._session_codec,
                secure=SessionCookie.secure_for(config.public_base_url),
            )
            self._login_signer = SignedCookie(config.web_session_key, clock=self._clock)
        self._secure = SessionCookie.secure_for(config.public_base_url)
        self._read_content = ReadContentAction(content)

    # ---- assembly ----------------------------------------------------------

    def mount(self, app: FastAPI) -> None:
        """Register the static directories, the pages and the page-level handlers."""
        app.mount(
            self.WEBUI_PREFIX,
            StaticFiles(directory=str(WebUIAssets.static_directory())),
            name="llm-center-webui-static",
        )
        app.mount(
            self.STATIC_PREFIX,
            StaticFiles(directory=str(self.static_directory())),
            name="llm-center-web-static",
        )
        routes: tuple[tuple[str, Any, list[str]], ...] = (
            ("/health", self.health, ["GET"]),
            ("/delegated/{token}", self.delegated, ["GET"]),
            ("/login", self.login, ["GET"]),
            ("/callback", self.callback, ["GET"]),
            ("/logout", self.logout, ["POST"]),
            ("/language", self.language, ["GET"]),
            ("/", self.index, ["GET"]),
            ("/models", self.models, ["GET"]),
            ("/docs", self.docs, ["GET"]),
            ("/requests", self.requests, ["GET"]),
            ("/requests/{request_id}", self.request_detail, ["GET"]),
            ("/playground", self.playground, ["GET"]),
            ("/playground/chat", self.playground_chat, ["POST"]),
            ("/admin", self.admin, ["GET"]),
            ("/admin/usage", self.admin_usage, ["GET"]),
            ("/admin/providers", self.admin_providers, ["GET"]),
            ("/admin/content", self.admin_content_lookup, ["GET"]),
            ("/admin/content/{request_id}", self.admin_content, ["GET"]),
        )
        for path, endpoint, methods in routes:
            app.add_api_route(path, endpoint, methods=methods, include_in_schema=False)
        app.add_exception_handler(LoginRequiredError, self.login_required)
        app.add_exception_handler(ForbiddenPageError, self.forbidden)
        app.add_exception_handler(StepUpRequiredError, self.step_up_required)
        app.add_exception_handler(CsrfRejectedError, self.csrf_rejected)
        app.add_exception_handler(IdentityError, self.identity_error)
        app.add_exception_handler(AgentplaneError, self.agentplane_error)

    @staticmethod
    def static_directory() -> Path:
        return Path(__file__).resolve().parent / "static"

    # ---- health ------------------------------------------------------------

    async def health(self) -> dict[str, str]:
        """A plain liveness alias; the REST probes stay authoritative."""
        return {"status": "ok"}

    # ---- delegated access --------------------------------------------------

    async def delegated(self, request: Request, token: str) -> Response:
        """The one-time, read-only usage page opened by a delegated link.

        No login is required or started: the token in the path is the whole
        credential, and one use is consumed on every successful open, so a
        second visit renders the terminal page. The token is never passed to
        the template, an error message or a log line here -- the page only
        receives the redeemed usage view.
        """
        if self._delegation is None:
            raise ServiceUnavailable("operational storage is not configured")
        session = await self.session(request)
        try:
            view = await self._delegation.redeem_usage(
                token,
                channel="web",
                actor=session.principal if session is not None else None,
            )
        except (InvalidRequest, NotEntitled) as exc:
            return self.delegated_invalid(request, exc)
        response = self.render(
            request,
            "delegated_usage.html",
            delegated_page=True,
            path="/",
            view=view,
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def delegated_invalid(self, request: Request, exc: AgentplaneError) -> Response:
        """One terminal page for every unusable link.

        Unknown, expired, revoked and exhausted links answer alike (410, one
        message) so the page is not an existence oracle; the REST and MCP
        surfaces keep their documented error distinction for programmatic
        clients. The exception's own message never carries the token.
        """
        response = self.render(
            request,
            "delegated_invalid.html",
            status=410,
            delegated_page=True,
            path="/",
            code=exc.code,
            message=self.translate(
                request,
                "This link is invalid, expired, revoked or already used.",
            ),
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    # ---- login flow --------------------------------------------------------

    async def login(
        self,
        request: Request,
        next_path: str = Query(default="/", alias="next"),
        max_age: int | None = None,
    ) -> Response:
        """Start the OIDC code flow (``max_age=0`` forces a step-up login).

        In ``local`` mode there is no second login flow: the identity
        application owns sign-in, and this page only explains where to go.
        """
        if self._local_identity is not None:
            return self.local_identity_page(request)
        if self._identity is None:
            return self.error_page(
                request,
                status=503,
                code="service_unavailable",
                message=self.translate(request, "The Web identity provider is not configured."),
            )
        transaction = LoginTransaction(
            state=secrets.token_urlsafe(24),
            nonce=secrets.token_urlsafe(24),
            verifier=Pkce.generate().verifier,
            next_path=self.safe_next(next_path),
            language=self.language_tag(request),
        )
        url = await self._identity.authorization_url(
            state=transaction.state,
            nonce=transaction.nonce,
            code_challenge=Pkce(transaction.verifier).challenge,
            max_age=None if max_age is None else max(0, min(max_age, 86_400)),
        )
        response = RedirectResponse(url, status_code=303)
        assert self._login_signer is not None
        response.headers.append(
            "set-cookie",
            self.cookie(
                self.LOGIN_COOKIE,
                self._login_signer.sign(transaction.model_dump_json().encode("utf-8")),
                max_age=self.LOGIN_MAX_AGE_SECONDS,
            ),
        )
        return response

    def local_identity_page(self, request: Request) -> Response:
        """Explain that the local identity application owns sign-in."""
        return self.render(
            request,
            "error.html",
            status=401,
            code="identity_required",
            message=self.translate(
                request,
                "Sign in through the local identity application.",
            ),
            action_href=self._config.identity_login_url,
            action_label=(
                self.translate(request, "Open the identity application")
                if self._config.identity_login_url
                else None
            ),
        )

    async def callback(
        self,
        request: Request,
        code: str = "",
        state: str = "",
        error: str = "",
    ) -> Response:
        """Verify the login transaction, exchange the code, open the session."""
        if self._local_identity is not None:
            return self.local_identity_page(request)
        transaction = self.login_transaction(request)
        if transaction is None:
            return self.error_page(
                request,
                status=400,
                code="invalid_login",
                message=self.translate(request, "The login could not be completed. Start again."),
            )
        if error or not code or not hmac.compare_digest(state, transaction.state):
            response = self.error_page(
                request,
                status=400,
                code="invalid_login",
                message=self.translate(request, "The login could not be completed. Start again."),
            )
            response.headers.append("set-cookie", self.clear_cookie(self.LOGIN_COOKIE))
            return response
        if self._identity is None:
            return self.error_page(
                request,
                status=503,
                code="service_unavailable",
                message=self.translate(request, "The Web identity provider is not configured."),
            )
        identity = await self._identity.exchange(
            code=code,
            verifier=transaction.verifier,
            nonce=transaction.nonce,
        )
        session = self.new_session(identity, language=self.language_tag(request))
        response = RedirectResponse(transaction.next_path, status_code=303)
        assert self._session_cookie is not None
        response.headers.append("set-cookie", self._session_cookie.set_header(session))
        response.headers.append(
            "set-cookie",
            self.cookie(
                WebI18n.LANGUAGE_COOKIE,
                session.language,
                max_age=self.LANGUAGE_MAX_AGE_SECONDS,
                http_only=False,
            ),
        )
        response.headers.append("set-cookie", self.clear_cookie(self.LOGIN_COOKIE))
        return response

    async def logout(self, request: Request) -> Response:
        """Close the session; every state-changing request checks CSRF first."""
        session = await self.session(request)
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        response = RedirectResponse("/", status_code=303)
        if self._local_identity is not None:
            # The identity application owns the session; llm-center can only
            # clear the shared cookie in the browser. Server-side revocation
            # stays available in the identity application itself.
            response.headers.append(
                "set-cookie",
                self.cookie(self._local_identity.session_cookie, "", max_age=0),
            )
            return response
        assert self._session_cookie is not None
        response.headers.append("set-cookie", self._session_cookie.clear_header())
        return response

    async def language(
        self,
        request: Request,
        lang: str = "en",
        next_path: str = Query(default="/", alias="next"),
    ) -> Response:
        """Persist an interface-language choice and return to the same page."""
        tag = self._i18n.match(lang) or "en"
        response = RedirectResponse(self.safe_next(next_path), status_code=303)
        response.headers.append(
            "set-cookie",
            self.cookie(
                WebI18n.LANGUAGE_COOKIE,
                tag,
                max_age=self.LANGUAGE_MAX_AGE_SECONDS,
                http_only=False,
            ),
        )
        return response

    def new_session(self, identity: WebIdentity, *, language: str) -> WebSession:
        now = self._clock.now()
        return WebSession(
            principal=identity.principal_key(),
            scopes=identity.scopes,
            issued_at=now,
            auth_time=identity.auth_time,
            csrf_token=CsrfProtector.issue(),
            language=language,
        )

    def login_transaction(self, request: Request) -> LoginTransaction | None:
        if self._login_signer is None:
            return None
        raw = self._login_signer.verify(
            request.cookies.get(self.LOGIN_COOKIE),
            max_age_seconds=self.LOGIN_MAX_AGE_SECONDS,
        )
        if raw is None:
            return None
        try:
            return LoginTransaction.model_validate_json(raw)
        except ValueError:
            return None

    # ---- developer pages ---------------------------------------------------

    async def index(self, request: Request) -> Response:
        session = self.require_session(await self.session(request), next_path=request.url.path)
        usage = None
        if self._usage is not None and session.has_scope(Scopes.USAGE_READ):
            usage = await self._usage.summarize(
                UsageQuery(
                    principal_issuer=session.principal.issuer,
                    principal_subject=session.principal.subject,
                )
            )
        return self.render(request, "index.html", session=session, usage=usage)

    async def models(self, request: Request) -> Response:
        session = self.require_scope(
            await self.session(request), Scopes.MODELS_READ, next_path=request.url.path
        )
        listing = self._service.list_models()
        return self.render(request, "models.html", session=session, models=listing.models)

    async def docs(self, request: Request) -> Response:
        session = self.require_session(await self.session(request), next_path=request.url.path)
        return self.render(
            request,
            "docs.html",
            session=session,
            base_url=self._config.public_base_url or "",
        )

    async def requests(self, request: Request) -> Response:
        """The request log: own rows only, unless the caller may read usage."""
        session = self.require_session(await self.session(request), next_path=request.url.path)
        repository = self.require_usage()
        query = RequestLogQuery.from_protocol_data(self.query_values(request, self.REQUEST_FILTERS))
        if not session.has_scope(Scopes.USAGE_READ):
            query = query.model_copy(
                update={
                    "principal_issuer": session.principal.issuer,
                    "principal_subject": session.principal.subject,
                }
            )
        page = await repository.list_requests(query)
        return self.render(
            request,
            "requests.html",
            session=session,
            page=page,
            filters=query,
            pagination=Pagination.of(query, page.total),
            can_filter_principals=session.has_scope(Scopes.USAGE_READ),
        )

    async def request_detail(self, request: Request, request_id: int) -> Response:
        """One request's metadata; a developer only sees their own rows."""
        session = self.require_session(await self.session(request), next_path=request.url.path)
        repository = self.require_usage()
        entry = await repository.get_request(request_id)
        if entry is None:
            raise NotFound("request does not exist", details={"request_id": request_id})
        if not session.has_scope(Scopes.USAGE_READ) and not self.owns(session, entry):
            raise ForbiddenPageError(Scopes.USAGE_READ)
        return self.render(request, "request_detail.html", session=session, entry=entry)

    @staticmethod
    def owns(session: WebSession, entry: RequestLogEntry) -> bool:
        """Whether the entry belongs to the session's own principal."""
        principal = session.principal
        return (
            entry.principal_issuer == principal.issuer
            and entry.principal_subject == principal.subject
            and entry.principal_type == principal.principal_type
        )

    async def playground(self, request: Request) -> Response:
        session = self.require_scope(
            await self.session(request), Scopes.CHAT_INVOKE, next_path=request.url.path
        )
        return self.playground_page(request, session)

    async def playground_chat(self, request: Request) -> Response:
        session = self.require_scope(
            await self.session(request), Scopes.CHAT_INVOKE, next_path="/playground"
        )
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        submitted = PlaygroundForm(
            message=(self.form_value(form, "message") or "").strip(),
            model=(self.form_value(form, "model") or "").strip(),
        )
        if not submitted.message:
            return self.playground_page(
                request,
                session,
                form=submitted,
                error=PageError(code="invalid_request", message="The message is required."),
            )
        chat_request = ChatRequest(
            messages=(
                Message(
                    role="user",
                    content=(TextPart(text=submitted.message),),
                ),
            ),
            model=submitted.model or None,
            max_output_tokens=self.PLAYGROUND_MAX_OUTPUT_TOKENS,
        )
        try:
            response = await self._service.complete(
                chat_request,
                trace_id=request.headers.get("x-request-id", ""),
                principal=session.principal,
            )
        except AgentplaneError as exc:
            return self.playground_page(
                request,
                session,
                form=submitted,
                error=PageError(code=exc.code, message=str(exc)),
            )
        return self.playground_page(request, session, form=submitted, response=response)

    def playground_page(
        self,
        request: Request,
        session: WebSession,
        *,
        form: PlaygroundForm | None = None,
        response: ChatResponse | None = None,
        error: PageError | None = None,
    ) -> Response:
        return self.render(
            request,
            "playground.html",
            session=session,
            models=self._service.list_models().models,
            form=form or PlaygroundForm(),
            response=response,
            error=error,
        )

    # ---- administration ----------------------------------------------------

    async def admin(self, request: Request) -> Response:
        session = self.require_any_scope(
            await self.session(request), self.ADMIN_SCOPES, next_path=request.url.path
        )
        sections: list[AdminSection] = []
        if session.has_scope(Scopes.USAGE_READ):
            sections.append(
                AdminSection(
                    title="Usage",
                    description="Requests, tokens, cost and latency over time.",
                    href="/admin/usage",
                )
            )
        if session.has_scope(Scopes.PROVIDERS_READ):
            sections.append(
                AdminSection(
                    title="Provider accounts",
                    description="Registered provider endpoints, fingerprints and key versions.",
                    href="/admin/providers",
                )
            )
        return self.render(request, "admin.html", session=session, sections=sections)

    async def admin_usage(self, request: Request) -> Response:
        """The usage aggregate: buckets, totals, charts and per-model/status tables."""
        session = self.require_scope(
            await self.session(request), Scopes.USAGE_READ, next_path=request.url.path
        )
        repository = self.require_usage()
        query = UsageBucketQuery.from_protocol_data(self.query_values(request, self.USAGE_FILTERS))
        series = await repository.usage_series(query, now=self._clock.now())
        health = await repository.provider_health(
            ProviderHealthQuery(since=query.since, until=query.until),
            now=self._clock.now(),
        )
        return self.render(
            request,
            "admin_usage.html",
            session=session,
            series=series,
            filters=query,
            charts=UsageCharts.of(series),
            provider_health=health,
        )

    async def admin_providers(self, request: Request) -> Response:
        session = self.require_scope(
            await self.session(request), Scopes.PROVIDERS_READ, next_path=request.url.path
        )
        if self._catalog is None:
            raise ServiceUnavailable("operational storage is not configured")
        accounts = await self._catalog.list_provider_accounts(limit=50, offset=0)
        return self.render(
            request,
            "admin_providers.html",
            session=session,
            accounts=accounts,
        )

    async def admin_content_lookup(self, request: Request, request_id: int) -> Response:
        """Turn the id form into the canonical ``/admin/content/{id}`` path."""
        self.require_scope(
            await self.session(request),
            Scopes.CONTENT_READ,
            next_path="/admin/content",
        )
        return RedirectResponse(f"/admin/content/{request_id}", status_code=303)

    async def admin_content(self, request: Request, request_id: int) -> Response:
        """A step-up, audited content read reusing the REST action and repository."""
        session = self.require_scope(
            await self.session(request),
            Scopes.CONTENT_READ,
            next_path=f"/admin/content/{request_id}",
        )
        if not session.is_fresh(self._clock.now(), self._config.web_step_up_seconds):
            raise StepUpRequiredError(next_path=f"/admin/content/{request_id}")
        context = ActionContext(
            input=ContentReadInput(request_id=request_id),
            identity=session.to_principal(),
            trace_id=request.headers.get("x-request-id", ""),
        )
        content = await self._read_content.run(context)
        return self.render(
            request,
            "admin_content.html",
            session=session,
            content=content,
        )

    # ---- rendering ---------------------------------------------------------

    def render(
        self,
        request: Request,
        template: str,
        *,
        status: int = 200,
        session: WebSession | None = None,
        error: PageError | None = None,
        action_href: str | None = None,
        action_label: str | None = None,
        path: str | None = None,
        **context: Any,
    ) -> Response:
        """Render one real template with the language of this request."""
        tag = self.language_tag(request)
        attributes = self._i18n.html(tag)
        page = self._templates.render(
            tag,
            template,
            status=status,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": self.content_security_policy(),
            },
            app_name=self._config.name,
            lang=attributes["lang"],
            direction=attributes["dir"],
            languages=self._i18n.languages(),
            session=session,
            csrf_token=session.csrf_token if session is not None else "",
            path=path or request.url.path,
            static_prefix=self.STATIC_PREFIX,
            webui_base=self.webui_base,
            admin_scopes=self.ADMIN_SCOPES,
            error=error,
            action_href=action_href,
            action_label=action_label,
            **context,
        )
        return HTMLResponse(
            page.body,
            status_code=page.status,
            headers=dict(page.headers),
            media_type=page.content_type,
        )

    def error_page(
        self,
        request: Request,
        *,
        status: int,
        code: str,
        message: str,
        session: WebSession | None = None,
        action_href: str | None = None,
        action_label: str | None = None,
    ) -> Response:
        """Render the error page; it never resolves a session itself.

        Anonymous errors stay anonymous (no identity lookup, no cookie read),
        and a caller that already holds a session may pass it for the nav.
        """
        return self.render(
            request,
            "error.html",
            status=status,
            session=session,
            code=code,
            message=message,
            action_href=action_href,
            action_label=action_label,
        )

    # ---- page-level handlers ----------------------------------------------

    async def login_required(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, LoginRequiredError)
        return RedirectResponse(
            f"/login?next={quote(exc.next_path, safe='')}",
            status_code=303,
        )

    async def forbidden(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, ForbiddenPageError)
        return self.error_page(
            request,
            status=403,
            code="forbidden",
            message=self.translate(
                request,
                "This page requires the scope: %(scope)s.",
                scope=exc.required,
            ),
        )

    async def step_up_required(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, StepUpRequiredError)
        local = self._local_identity is not None
        return self.error_page(
            request,
            status=403,
            code="step_up_required",
            message=self.translate(request, "Step-up authentication is required for this page."),
            action_href=(
                self._config.identity_login_url
                if local
                else f"/login?max_age=0&next={quote(exc.next_path, safe='')}"
            ),
            action_label=self.translate(request, "Sign in again"),
        )

    async def csrf_rejected(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, CsrfRejectedError)
        return self.error_page(
            request,
            status=403,
            code="csrf_rejected",
            message=self.translate(
                request,
                "The form token is missing or does not match this session.",
            ),
        )

    async def identity_error(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, IdentityError)
        logger.warning("web login failed: %s", exc)
        return self.error_page(
            request,
            status=502,
            code="identity_error",
            message=self.translate(request, "The identity provider could not complete the login."),
        )

    async def agentplane_error(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, AgentplaneError)
        return self.error_page(
            request,
            status=status_for(exc),
            code=exc.code,
            message=str(exc),
        )

    # ---- request helpers ---------------------------------------------------

    async def session(self, request: Request) -> WebSession | None:
        """The browser session of the deployment's one identity system."""
        if self._local_identity is not None:
            return await self._local_identity.session(request)
        assert self._session_codec is not None
        return self._session_codec.verify(request.cookies.get(SessionCookie.NAME))

    def language_tag(self, request: Request) -> str:
        return self._i18n.resolve(
            cookie=request.cookies.get(WebI18n.LANGUAGE_COOKIE),
            accept_language=request.headers.get("accept-language"),
        )

    def translate(self, request: Request, msgid: str, **params: Any) -> str:
        """Translate one interface string into the request's language."""
        text = self._i18n.translations(self.language_tag(request)).gettext(msgid)
        return text % params if params else text

    def require_usage(self) -> AsyncUsageRepository:
        """The usage repository, or the normalized 503 when storage is absent."""
        if self._usage is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._usage

    @staticmethod
    def query_values(request: Request, names: tuple[str, ...]) -> dict[str, str]:
        """The non-empty query parameters among *names*, as raw strings."""
        return {
            name: request.query_params[name] for name in names if request.query_params.get(name)
        }

    def require_session(self, session: WebSession | None, *, next_path: str) -> WebSession:
        if session is None:
            raise LoginRequiredError(next_path)
        return session

    def require_scope(
        self,
        session: WebSession | None,
        scope: str,
        *,
        next_path: str,
    ) -> WebSession:
        resolved = self.require_session(session, next_path=next_path)
        if not resolved.has_scope(scope):
            raise ForbiddenPageError(scope)
        return resolved

    def require_any_scope(
        self,
        session: WebSession | None,
        scopes: frozenset[str],
        *,
        next_path: str,
    ) -> WebSession:
        resolved = self.require_session(session, next_path=next_path)
        if not resolved.has_any_scope(scopes):
            raise ForbiddenPageError(" | ".join(sorted(scopes)))
        return resolved

    def cookie(self, name: str, value: str, *, max_age: int, http_only: bool = True) -> str:
        parts = [f"{name}={value}", "Path=/", "SameSite=Lax", f"Max-Age={max_age}"]
        if http_only:
            parts.append("HttpOnly")
        if self._secure:
            parts.append("Secure")
        return "; ".join(parts)

    def clear_cookie(self, name: str) -> str:
        return self.cookie(name, "", max_age=0)

    @staticmethod
    def form_value(form: Any, name: str) -> str | None:
        value = form.get(name)
        return None if value is None else str(value)

    @staticmethod
    def safe_next(value: str | None) -> str:
        """Only a local absolute path is a valid post-login target."""
        if (
            not value
            or not value.startswith("/")
            or value.startswith("//")
            or value.startswith("/\\")
        ):
            return "/"
        return value[:500]
