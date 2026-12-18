# src/rhosocial/llm_center/app/tracing.py

"""The HTTP adapter's view of trace context: read headers, echo them back.

The REST shell builds the ``ActionContext`` transport from the request, so an
action reads the inbound headers from ``ctx.transport["http"]["headers"]``.
When no ``X-Request-Id`` arrived, the HTTP middleware publishes the one it
generated under an internal header, so the middleware that echoes the id and
the action that records it resolve the same value without sharing state.
"""

from __future__ import annotations

from collections.abc import Mapping

from rhosocial.agentplane.context import ActionContext

from ..contracts.tracing import TraceContext


class HttpTrace:
    """Resolve one request's trace context from its HTTP headers."""

    REQUEST_ID_HEADER = "x-request-id"
    GENERATED_REQUEST_ID_HEADER = "x-llm-request-id"

    @classmethod
    def headers(cls, ctx: ActionContext) -> dict[str, str]:
        """The inbound headers of an action, lowercased (empty off HTTP)."""
        http = ctx.transport.get("http")
        if not isinstance(http, dict):
            return {}
        raw = http.get("headers")
        if not isinstance(raw, Mapping):
            return {}
        return {str(key).lower(): str(value) for key, value in raw.items()}

    @classmethod
    def context(cls, headers: Mapping[str, str]) -> TraceContext:
        """The trace context of these headers, generated when absent."""
        request_id = (
            headers.get(cls.REQUEST_ID_HEADER)
            or headers.get(cls.GENERATED_REQUEST_ID_HEADER)
            or None
        )
        return TraceContext.from_headers(headers, request_id=request_id)

    @classmethod
    def parent_request_id(cls, headers: Mapping[str, str]) -> str:
        """The inbound ``X-Request-Id`` only (empty when the caller sent none)."""
        return TraceContext.normalize_request_id(headers.get(cls.REQUEST_ID_HEADER))
