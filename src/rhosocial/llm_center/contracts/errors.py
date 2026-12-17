# src/rhosocial/llm_center/contracts/errors.py

"""Normalized error vocabulary of the LLM center.

Every error carries one stable machine code. The exception classes inherit the
semantic base classes agentplane shells already map to protocol statuses
(validation -> 422, rate limit -> 429, permission -> 403, timeout -> 408,
service unavailable -> 503), so no shell needs an LLM-specific status table.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.agentplane.errors import (
    AgentplaneError,
    PermissionDenied,
    RateLimited,
    RequestTimeout,
    ServiceUnavailable,
    ValidationError,
)

ERROR_CODES = frozenset(
    {
        "invalid_request",
        "context_length_exceeded",
        "rate_limited",
        "upstream_timeout",
        "upstream_unavailable",
        "content_filtered",
        "deadline_exceeded",
        "cancelled",
        "quota_exceeded",
        "not_entitled",
    }
)


class LlmCenterError(AgentplaneError):
    """Common semantic base of every normalized LLM center error."""

    code = "llm_error"


class InvalidRequest(LlmCenterError, ValidationError):
    """The caller's request is malformed or asks for unsupported behavior."""

    code = "invalid_request"


class ContextLengthExceeded(LlmCenterError, ValidationError):
    """The request does not fit the selected model's context window."""

    code = "context_length_exceeded"


class ContentFiltered(LlmCenterError, ValidationError):
    """The provider blocked the request or response by content policy."""

    code = "content_filtered"


class UpstreamTimeout(LlmCenterError, RequestTimeout):
    """The provider did not answer within its budget."""

    code = "upstream_timeout"


class UpstreamUnavailable(LlmCenterError, ServiceUnavailable):
    """The provider is unreachable, errored, or returned a malformed reply."""

    code = "upstream_unavailable"


class DeadlineExceeded(LlmCenterError, RequestTimeout):
    """The caller's end-to-end deadline budget was exhausted."""

    code = "deadline_exceeded"


class Cancelled(LlmCenterError, RequestTimeout):
    """The call was cancelled before completion."""

    code = "cancelled"


class UpstreamRateLimited(LlmCenterError, RateLimited):
    """The provider rate-limited this account."""

    code = "rate_limited"


class QuotaExceeded(LlmCenterError, RateLimited):
    """The caller's center quota is exhausted; may carry ``retry_after``."""

    code = "quota_exceeded"


class NotEntitled(LlmCenterError, PermissionDenied):
    """The caller is not entitled to the requested operation/model."""

    code = "not_entitled"


class ErrorBody(BaseModel):
    """JSON error object used in REST responses and terminal stream events."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)
    retry_after: float | None = None

    @classmethod
    def from_error(cls, exc: AgentplaneError) -> ErrorBody:
        """Project an agentplane error onto the stable wire envelope."""
        return cls(
            code=str(exc.code),
            message=exc.message,
            details=dict(exc.details),
            retry_after=exc.retry_after,
        )
