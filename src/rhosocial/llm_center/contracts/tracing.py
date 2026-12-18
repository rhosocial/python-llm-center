# src/rhosocial/llm_center/contracts/tracing.py

"""W3C trace-context propagation and the call-chain fields of one request.

The center accepts the W3C ``traceparent`` header (version, 32-hex trace id,
16-hex parent span id, flags) and ``X-Request-Id``. A malformed tracing header
is never a request error: an invalid value is ignored and a new context is
generated. One server hop is one new span: an inbound traceparent becomes the
parent span of this request, its trace id is continued, and the ``traceparent``
this service renders carries its own span id.

Generated ids are derived deterministically from the effective request id, so
every layer that parses the same headers (the HTTP middleware that echoes them
and the action that records the request) resolves the same context without
sharing mutable state.

``TraceContext.legacy_trace_id`` keeps the earlier ``trace_id`` semantics of
the center compatible: the W3C trace id when a valid traceparent arrived,
otherwise the inbound ``X-Request-Id``, otherwise the generated request id.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Mapping
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

TRACE_ID_PATTERN = r"^[0-9a-f]{32}$"
SPAN_ID_PATTERN = r"^[0-9a-f]{16}$"
TRACE_FLAGS_PATTERN = r"^[0-9a-f]{2}$"


class Traceparent(BaseModel):
    """One parsed W3C ``traceparent`` value: the remote parent of this hop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str = Field(pattern=TRACE_ID_PATTERN)
    span_id: str = Field(pattern=SPAN_ID_PATTERN)
    trace_flags: str = Field(default="01", pattern=TRACE_FLAGS_PATTERN)


class RequestProvenance(BaseModel):
    """Call-chain facts recorded next to one request row.

    ``caller_app_id`` is the OAuth client that presented the credential, and
    ``parent_request_id`` is the inbound ``X-Request-Id`` (empty when the
    caller sent none). ``local_user_id`` is this center's own user row id --
    an identifier, never a profile.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    local_user_id: int | None = None
    caller_app_id: str = Field(default="", max_length=200)
    parent_request_id: str = Field(default="", max_length=200)


class TraceContext(BaseModel):
    """The trace context of one request and of the calls it makes downstream.

    ``trace_id``, ``span_id``, ``parent_span_id`` and ``trace_flags`` are the
    W3C fields; ``request_id`` is the effective ``X-Request-Id`` of this
    request (inbound when valid, generated otherwise).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: ``version-trace_id-span_id-flags``; a future version may append fields.
    TRACEPARENT_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?P<version>(?!ff)[0-9a-f]{2})-"
        r"(?P<trace_id>[0-9a-f]{32})-"
        r"(?P<span_id>[0-9a-f]{16})-"
        r"(?P<flags>[0-9a-f]{2})"
        r"(?P<rest>(?:-.+)?)$"
    )
    ZERO_TRACE_ID: ClassVar[str] = "0" * 32
    ZERO_SPAN_ID: ClassVar[str] = "0" * 16
    REQUEST_ID_MAX_LENGTH: ClassVar[int] = 128

    trace_id: str = Field(pattern=TRACE_ID_PATTERN)
    span_id: str = Field(pattern=SPAN_ID_PATTERN)
    parent_span_id: str | None = Field(default=None, pattern=SPAN_ID_PATTERN)
    trace_flags: str = Field(default="01", pattern=TRACE_FLAGS_PATTERN)
    request_id: str = Field(min_length=1, max_length=REQUEST_ID_MAX_LENGTH)

    @field_validator("trace_id")
    @classmethod
    def validate_trace_id(cls, value: str) -> str:
        if value == cls.ZERO_TRACE_ID:
            raise ValueError("trace_id must not be all zeros")
        return value

    @field_validator("span_id", "parent_span_id")
    @classmethod
    def validate_span_id(cls, value: str | None) -> str | None:
        if value == cls.ZERO_SPAN_ID:
            raise ValueError("span ids must not be all zeros")
        return value

    @classmethod
    def parse_traceparent(cls, value: str | None) -> Traceparent | None:
        """Parse one ``traceparent`` value; ``None`` for anything invalid.

        Invalid means: not the lowercase W3C shape, version ``ff``, an
        all-zero trace or span id, trailing fields on version ``00``, or a
        value longer than the header limit. An invalid value is ignored by the
        caller, never turned into a request error.
        """
        if not value:
            return None
        match = cls.TRACEPARENT_PATTERN.fullmatch(value.strip())
        if match is None:
            return None
        if match.group("version") == "00" and match.group("rest"):
            return None
        if match.group("trace_id") == cls.ZERO_TRACE_ID:
            return None
        if match.group("span_id") == cls.ZERO_SPAN_ID:
            return None
        return Traceparent(
            trace_id=match.group("trace_id"),
            span_id=match.group("span_id"),
            trace_flags=match.group("flags"),
        )

    @classmethod
    def normalize_request_id(cls, value: str | None) -> str:
        """A usable request id (trimmed, bounded, printable), or ``''``.

        The id is echoed in a response header and stored in a bounded column,
        so control characters and over-long values are rejected instead of
        truncated into a different id.
        """
        if not value:
            return ""
        candidate = value.strip()
        if not candidate or len(candidate) > cls.REQUEST_ID_MAX_LENGTH:
            return ""
        if any(not character.isprintable() for character in candidate):
            return ""
        return candidate

    @classmethod
    def from_headers(
        cls,
        headers: Mapping[str, str] | None = None,
        *,
        request_id: str | None = None,
    ) -> TraceContext:
        """Resolve the context of one request from its headers.

        ``request_id`` overrides the ``X-Request-Id`` lookup; an invalid or
        absent value is replaced by a generated id. A valid ``traceparent``
        continues its trace with a new span whose parent is the inbound span;
        anything else generates a new trace.
        """
        values = {str(key).lower(): str(value) for key, value in (headers or {}).items()}
        effective = cls.normalize_request_id(request_id or values.get("x-request-id"))
        if not effective:
            effective = uuid.uuid4().hex
        parent = cls.parse_traceparent(values.get("traceparent"))
        if parent is not None:
            return cls(
                trace_id=parent.trace_id,
                span_id=cls.derive_span_id(parent.trace_id, effective),
                parent_span_id=parent.span_id,
                trace_flags=parent.trace_flags,
                request_id=effective,
            )
        trace_id = cls.derive_trace_id(effective)
        return cls(
            trace_id=trace_id,
            span_id=cls.derive_span_id(trace_id, effective),
            request_id=effective,
        )

    @classmethod
    def new(cls, request_id: str | None = None) -> TraceContext:
        """A fresh context for a request that carried no tracing headers."""
        return cls.from_headers(None, request_id=request_id)

    @classmethod
    def derive_trace_id(cls, request_id: str) -> str:
        """A stable 32-hex trace id derived from the effective request id."""
        digest = hashlib.sha256(f"llm-trace:{request_id}".encode()).hexdigest()
        return digest[:32]

    @classmethod
    def derive_span_id(cls, trace_id: str, request_id: str) -> str:
        """A stable 16-hex span id derived from the trace and the request id."""
        digest = hashlib.sha256(f"llm-span:{trace_id}:{request_id}".encode()).hexdigest()
        return digest[:16]

    def legacy_trace_id(self) -> str:
        """The request's ``trace_id`` as the earlier slices defined it."""
        return self.trace_id if self.parent_span_id is not None else self.request_id

    def child(self, request_id: str | None = None) -> TraceContext:
        """The context of one downstream call: same trace, new span, parented here."""
        child_request = self.normalize_request_id(request_id) or uuid.uuid4().hex
        return TraceContext(
            trace_id=self.trace_id,
            span_id=self.derive_span_id(self.trace_id, f"{self.span_id}:{child_request}"),
            parent_span_id=self.span_id,
            trace_flags=self.trace_flags,
            request_id=child_request,
        )

    def traceparent(self) -> str:
        """The W3C header value of this hop (version ``00``)."""
        return f"00-{self.trace_id}-{self.span_id}-{self.trace_flags}"
