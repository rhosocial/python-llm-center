# src/rhosocial/llm_center/client.py

"""Caller-side async client of the LLM center's REST surface.

A domain application (a copilot or a restricted console) uses this client to
call llm-center on behalf of its signed-in user. It speaks the same wire
contracts as the server: :class:`~rhosocial.llm_center.contracts.models.ChatRequest`
goes out, :class:`~rhosocial.llm_center.contracts.models.ChatResponse` (or typed
stream events) comes back, and the center's normalized error envelope is mapped
onto typed exceptions.

Design note
-----------
The client forwards the user's own credential; it never creates a second
identity, never sends a user id as an argument, and never caches the token.
The bearer access token is injected by the caller, held only for the lifetime
of this object, and used verbatim on every request: llm-center derives the
user and the calling application from that principal, so nothing here can
assert a different user. ``X-Request-Id`` carries the copilot session/turn id
so one conversation is traceable as a chain of requests.

``httpx`` is imported directly: it is already a core dependency of this
project (the provider adapters use it), so the client needs no extra.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Mapping
from types import TracebackType
from typing import Any, ClassVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, ValidationError

from .contracts.errors import ErrorBody
from .contracts.models import ChatRequest, ChatResponse, StreamEvent
from .contracts.tracing import TraceContext

__all__ = [
    "AsyncLlmCenterClient",
    "LlmCenterClientError",
    "LlmCenterForbiddenError",
    "LlmCenterHttpError",
    "LlmCenterProtocolError",
    "LlmCenterRateLimitedError",
    "LlmCenterRequestError",
    "LlmCenterServerError",
    "LlmCenterTimeoutError",
    "LlmCenterTransportError",
    "LlmCenterUnauthorizedError",
    "RemoteError",
    "RequestScope",
    "SseDecoder",
]


class RequestScope(BaseModel):
    """The tracing headers of one call in a copilot conversation chain.

    ``request_id`` is the effective ``X-Request-Id``: the explicit session or
    turn id when the caller gave one, a generated id otherwise. ``traceparent``
    is an optional W3C header forwarded verbatim after validation, so the
    center can continue the caller's trace instead of starting one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1, max_length=TraceContext.REQUEST_ID_MAX_LENGTH)
    traceparent: str | None = None

    @classmethod
    def resolve(
        cls,
        request_id: str | None = None,
        traceparent: str | TraceContext | None = None,
    ) -> RequestScope:
        """Build one scope, validating what the server would otherwise drop.

        The server silently replaces an unusable request id and ignores an
        invalid traceparent; a typed client should fail loudly instead, because
        a lost request id breaks the chain and a lost trace is hard to notice.
        """
        if request_id is None:
            effective = uuid.uuid4().hex
        else:
            effective = TraceContext.normalize_request_id(request_id)
            if not effective:
                raise ValueError(
                    "request_id must be printable and at most "
                    f"{TraceContext.REQUEST_ID_MAX_LENGTH} characters"
                )
        header: str | None = None
        if isinstance(traceparent, TraceContext):
            header = traceparent.traceparent()
        elif traceparent is not None:
            if TraceContext.parse_traceparent(traceparent) is None:
                raise ValueError("traceparent is not a valid W3C traceparent")
            header = traceparent.strip()
        return cls(request_id=effective, traceparent=header)

    def headers(self) -> dict[str, str]:
        """The tracing headers as they go on the wire."""
        headers = {"X-Request-Id": self.request_id}
        if self.traceparent is not None:
            headers["traceparent"] = self.traceparent
        return headers


class RemoteError(BaseModel):
    """llm-center's error envelope, projected from the wire ``ErrorBody``.

    Unknown or missing pieces degrade to empty values: an error response from
    a proxy may not carry the center's envelope at all, and that must still
    become a typed HTTP error rather than a parsing failure.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = ""
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    retry_after: float | None = None

    @classmethod
    def parse(cls, payload: Any) -> RemoteError:
        """Read ``{"error": {...}}`` leniently, reusing the wire contract."""
        if not isinstance(payload, Mapping):
            return cls()
        error = payload.get("error")
        if not isinstance(error, Mapping):
            return cls()
        try:
            body = ErrorBody.model_validate(dict(error))
        except ValidationError:
            return cls(
                code=str(error.get("code") or ""),
                message=str(error.get("message") or ""),
            )
        return cls(
            code=body.code,
            message=body.message,
            details=body.details,
            retry_after=body.retry_after,
        )


class LlmCenterClientError(Exception):
    """Base of every caller-side failure.

    ``request_id`` is the request id this call used (or the one echoed back),
    never the credential; the access token never enters an error object.
    """

    def __init__(self, message: str, *, request_id: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.request_id = request_id

    def __str__(self) -> str:
        return self.message


class LlmCenterTransportError(LlmCenterClientError):
    """No HTTP response arrived (connection refused, reset, DNS failure...)."""


class LlmCenterTimeoutError(LlmCenterTransportError):
    """The request or the stream read exceeded the configured timeout."""


class LlmCenterHttpError(LlmCenterClientError):
    """llm-center answered with a non-success HTTP status.

    ``status`` is the HTTP status, ``code`` the center's normalized error code
    when the response carried one, ``details`` its structured details and
    ``retry_after`` the server hint in seconds (from the body or the numeric
    ``Retry-After`` header).
    """

    def __init__(
        self,
        message: str,
        *,
        status: int,
        code: str = "",
        details: Mapping[str, Any] | None = None,
        retry_after: float | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message, request_id=request_id)
        self.status = status
        self.code = code
        self.details: dict[str, Any] = dict(details or {})
        self.retry_after = retry_after

    @staticmethod
    def retry_after_from(headers: Mapping[str, str]) -> float | None:
        """The numeric ``Retry-After`` header; an HTTP date is not interpreted."""
        raw = headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            return None

    @classmethod
    def kind_for(cls, status: int) -> type[LlmCenterHttpError]:
        """The most specific exception class for one HTTP status."""
        if status == 401:
            return LlmCenterUnauthorizedError
        if status == 403:
            return LlmCenterForbiddenError
        if status == 429:
            return LlmCenterRateLimitedError
        if 400 <= status < 500:
            return LlmCenterRequestError
        if 500 <= status < 600:
            return LlmCenterServerError
        return LlmCenterHttpError

    @classmethod
    def from_response(
        cls,
        response: httpx.Response,
        payload: Any,
        *,
        request_id: str | None = None,
    ) -> LlmCenterHttpError:
        """Project one error response onto its typed exception."""
        error = RemoteError.parse(payload)
        status = response.status_code
        retry_after = error.retry_after
        if retry_after is None:
            retry_after = cls.retry_after_from(response.headers)
        return cls.kind_for(status)(
            error.message or f"llm-center answered HTTP {status}",
            status=status,
            code=error.code,
            details=error.details,
            retry_after=retry_after,
            request_id=response.headers.get("x-request-id") or request_id,
        )


class LlmCenterUnauthorizedError(LlmCenterHttpError):
    """HTTP 401: the bearer credential is missing, invalid or expired."""


class LlmCenterForbiddenError(LlmCenterHttpError):
    """HTTP 403: the credential lacks a scope or entitlement."""


class LlmCenterRateLimitedError(LlmCenterHttpError):
    """HTTP 429: rate or quota limit; ``retry_after`` carries the hint."""


class LlmCenterRequestError(LlmCenterHttpError):
    """Another 4xx: the request was refused (invalid input, conflict...)."""


class LlmCenterServerError(LlmCenterHttpError):
    """HTTP 5xx: the center or an upstream failed; retry with backoff."""


class LlmCenterProtocolError(LlmCenterClientError):
    """A 2xx reply whose payload does not satisfy the wire contract."""


class SseDecoder:
    """Incremental parser of llm-center's SSE stream into typed events.

    The server writes one ``event: <type>`` line plus one JSON ``data:`` line
    per event, and ``: keep-alive`` comments while the provider is idle. This
    decoder follows the SSE framing (multi-line data joined with newlines,
    comments ignored) and validates every payload against the contract's
    discriminated ``StreamEvent`` union, also refusing a mismatch between the
    SSE field and the payload's own ``type``.
    """

    EVENT_FIELD: ClassVar[str] = "event"
    DATA_FIELD: ClassVar[str] = "data"

    def __init__(self, *, request_id: str | None = None) -> None:
        self._request_id = request_id
        self._event: str | None = None
        self._data: list[str] = []
        self._adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)

    def feed(self, line: str) -> StreamEvent | None:
        """Consume one SSE line; return the event a blank line completes."""
        if line.endswith("\r"):
            line = line[:-1]
        if not line:
            return self.dispatch()
        if line.startswith(":"):
            return None
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == self.EVENT_FIELD:
            self._event = value
        elif field == self.DATA_FIELD:
            self._data.append(value)
        return None

    def dispatch(self) -> StreamEvent | None:
        """Complete the buffered event, if any, and reset the buffer."""
        if not self._data:
            self._event = None
            return None
        raw = "\n".join(self._data)
        declared = self._event
        self._event = None
        self._data = []
        try:
            payload = json.loads(raw)
        except ValueError as exc:
            raise LlmCenterProtocolError(
                "llm-center stream event is not JSON",
                request_id=self._request_id,
            ) from exc
        try:
            event = self._adapter.validate_python(payload)
        except ValidationError as exc:
            raise LlmCenterProtocolError(
                "llm-center stream event fails the contract",
                request_id=self._request_id,
            ) from exc
        if declared is not None and declared != event.type:
            raise LlmCenterProtocolError(
                f"llm-center stream event {event.type!r} disagrees with "
                f"the SSE field {declared!r}",
                request_id=self._request_id,
            )
        return event

    def finish(self) -> tuple[StreamEvent, ...]:
        """Flush a final event that arrived without its blank separator."""
        event = self.dispatch()
        return () if event is None else (event,)


class AsyncLlmCenterClient:
    """Typed async client for one llm-center deployment.

    The access token is the caller's user token, injected at construction:
    this client never mints, refreshes, persists or logs a credential, and
    ``__repr__`` shows only the endpoint and timeout. The caller may inject an
    ``httpx.AsyncClient`` (tests use one over ``MockTransport``); an injected
    client stays owned by the caller and is not closed by :meth:`aclose`.

    ``request_id`` on each call is the copilot session/turn id put into
    ``X-Request-Id``; llm-center records it as ``parent_request_id`` and
    derives ``caller_app_id`` from the token's principal, which is what makes
    one conversation a traceable chain without sending any user id.
    """

    CHAT_PATH: ClassVar[str] = "/v1/chat"
    STREAM_PATH: ClassVar[str] = "/v1/chat/stream"

    def __init__(
        self,
        base_url: str,
        access_token: str | SecretStr,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float | httpx.Timeout = 30.0,
    ) -> None:
        self._base_url = self.normalize_base_url(base_url)
        token = access_token if isinstance(access_token, SecretStr) else SecretStr(access_token)
        if not token.get_secret_value():
            raise ValueError("access_token must not be empty")
        self._access_token = token
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient()
        self._timeout = timeout

    @staticmethod
    def normalize_base_url(value: str) -> str:
        """Validate one deployment URL; a trailing slash is dropped."""
        candidate = value.strip().rstrip("/")
        parts = urlsplit(candidate)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("base_url must be an absolute http(s) URL")
        if parts.username is not None or parts.password is not None:
            raise ValueError("base_url must not carry userinfo")
        if parts.query or parts.fragment:
            raise ValueError("base_url must not carry a query or fragment")
        return candidate

    @staticmethod
    def new_request_id() -> str:
        """A fresh request id for a caller that wants to own the chain."""
        return uuid.uuid4().hex

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout(self) -> float | httpx.Timeout:
        return self._timeout

    def __repr__(self) -> str:
        return f"AsyncLlmCenterClient(base_url={self._base_url!r}, timeout={self._timeout!r})"

    async def __aenter__(self) -> AsyncLlmCenterClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client only when this object created it."""
        if self._owns_client:
            await self._client.aclose()

    def url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    def request_headers(self, scope: RequestScope, *, accept: str) -> dict[str, str]:
        """One request's headers; the token is read here and nowhere else."""
        return {
            "Authorization": f"Bearer {self._access_token.get_secret_value()}",
            "Accept": accept,
            "Content-Type": "application/json",
            **scope.headers(),
        }

    async def chat(
        self,
        request: ChatRequest,
        *,
        request_id: str | None = None,
        traceparent: str | TraceContext | None = None,
    ) -> ChatResponse:
        """Run one non-streaming completion over ``POST /v1/chat``."""
        if request.stream:
            raise ValueError("stream=true requires chat_stream()")
        scope = RequestScope.resolve(request_id=request_id, traceparent=traceparent)
        response = await self.post(
            self.CHAT_PATH,
            request,
            scope=scope,
            accept="application/json",
        )
        return self.parse_chat_response(response, request_id=scope.request_id)

    async def chat_stream(
        self,
        request: ChatRequest,
        *,
        request_id: str | None = None,
        traceparent: str | TraceContext | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one completion over ``POST /v1/chat/stream`` as typed events.

        ``stream`` is set on the outgoing copy (the endpoint refuses
        ``stream=false``); the caller's request object is not mutated. The
        terminal ``error`` event is yielded like any other typed event, so a
        caller that treats it specially can still see it.
        """
        scope = RequestScope.resolve(request_id=request_id, traceparent=traceparent)
        outgoing = request if request.stream else request.model_copy(update={"stream": True})
        decoder = SseDecoder(request_id=scope.request_id)
        try:
            async with self._client.stream(
                "POST",
                self.url(self.STREAM_PATH),
                content=outgoing.model_dump_json(),
                headers=self.request_headers(scope, accept="text/event-stream"),
                timeout=self._timeout,
            ) as response:
                if not response.is_success:
                    await response.aread()
                    raise self.error_for(response, request_id=scope.request_id)
                async for line in response.aiter_lines():
                    event = decoder.feed(line)
                    if event is not None:
                        yield event
                for event in decoder.finish():
                    yield event
        except httpx.TimeoutException as exc:
            raise LlmCenterTimeoutError(
                "llm-center stream timed out",
                request_id=scope.request_id,
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmCenterTransportError(
                "llm-center transport error",
                request_id=scope.request_id,
            ) from exc

    async def post(
        self,
        path: str,
        body: BaseModel,
        *,
        scope: RequestScope,
        accept: str,
    ) -> httpx.Response:
        """Send one typed JSON body and turn every failure into a typed error."""
        try:
            response = await self._client.post(
                self.url(path),
                content=body.model_dump_json(),
                headers=self.request_headers(scope, accept=accept),
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise LlmCenterTimeoutError(
                "llm-center request timed out",
                request_id=scope.request_id,
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmCenterTransportError(
                "llm-center transport error",
                request_id=scope.request_id,
            ) from exc
        if not response.is_success:
            raise self.error_for(response, request_id=scope.request_id)
        return response

    @staticmethod
    def error_for(response: httpx.Response, *, request_id: str | None = None) -> LlmCenterHttpError:
        """Map one error response, reading its JSON envelope when present."""
        try:
            payload = response.json()
        except ValueError:
            payload = None
        return LlmCenterHttpError.from_response(response, payload, request_id=request_id)

    @staticmethod
    def parse_chat_response(
        response: httpx.Response,
        *,
        request_id: str | None = None,
    ) -> ChatResponse:
        """Validate the body of a successful chat call against the contract."""
        try:
            payload = response.json()
        except ValueError as exc:
            raise LlmCenterProtocolError(
                "llm-center reply is not JSON",
                request_id=response.headers.get("x-request-id") or request_id,
            ) from exc
        try:
            return ChatResponse.model_validate(payload)
        except ValidationError as exc:
            raise LlmCenterProtocolError(
                "llm-center reply fails the chat contract",
                request_id=response.headers.get("x-request-id") or request_id,
            ) from exc
