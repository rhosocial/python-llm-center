# src/rhosocial/llm_center/contracts/observability.py

"""Typed request-log and usage-aggregation contracts of the Web surface.

The request log is metadata only: the same rows the usage ledger already
stores (binding, token counts, cost, latency), never prompt or response
content. The aggregation contract buckets those rows over a bounded UTC
window for the administration charts; bucketing is done in Python so the
same query works on PostgreSQL and on the SQLite test backend.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .admin import UsageSummary
from .errors import InvalidRequest
from .inputs import ContractInput
from .principal import PrincipalFilter

RequestStatus = Literal["succeeded", "failed"]
BucketKind = Literal["hour", "day"]


class RequestLogQuery(ContractInput):
    """Filters and offset pagination of the request log.

    ``since``/``until`` are an inclusive UTC window (a naive value is read as
    UTC), every other filter narrows by equality, and ``limit``/``offset``
    follow the REST list conventions (bounded page size, total returned by
    the repository). The principal halves are exact matches without wildcard;
    only a caller holding ``llm.usage:read`` may set them.
    """

    model_config = ConfigDict(extra="forbid")

    since: datetime | None = None
    until: datetime | None = None
    model_id: str | None = Field(default=None, max_length=200)
    status: RequestStatus | None = None
    principal_issuer: str | None = Field(default=None, min_length=1, max_length=200)
    principal_subject: str | None = Field(default=None, min_length=1, max_length=200)
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=100_000)

    @field_validator("principal_issuer", "principal_subject")
    @classmethod
    def exact_principal_filter(cls, value: str | None) -> str | None:
        return PrincipalFilter.exact_value(value)

    @field_validator("since", "until")
    @classmethod
    def aware_utc(cls, value: datetime | None) -> datetime | None:
        """Read a naive moment as UTC and normalize an aware one to UTC."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def ordered_window(self) -> RequestLogQuery:
        if self.since is not None and self.until is not None and self.since > self.until:
            raise ValueError("since must not be after until")
        return self


class RequestLogEntry(BaseModel):
    """One stored request: every metadata field, and no content at all.

    The principal is the opaque stored key (issuer, subject, type) plus the
    presenting client; the binding fields are what served the request, and
    the usage fields are the counted tokens and the Decimal cost.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: int = Field(ge=0)
    created_at: datetime
    trace_id: str = ""
    principal_issuer: str = ""
    principal_subject: str = ""
    principal_type: str = "user"
    principal_client_id: str = ""
    #: The center's local user row for this principal (None before migration 9).
    local_user_id: int | None = None
    #: The OAuth client that presented the credential.
    caller_app_id: str = ""
    #: The inbound ``X-Request-Id`` of the calling application.
    parent_request_id: str = ""
    model_id: str = ""
    provider: str = ""
    upstream_model: str = ""
    revision: str = ""
    price_version: str = ""
    finish_reason: str = ""
    status: str = "succeeded"
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cache_write_tokens: int = 0
    usage_source: str = "estimated"
    cost_amount: Decimal = Decimal("0")
    cost_currency: str = "USD"
    latency_ms: int = 0
    ttft_ms: int | None = None
    fallback_count: int = 0


class RequestLogPage(BaseModel):
    """One offset page of the request log, newest first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entries: tuple[RequestLogEntry, ...] = ()
    limit: int = 50
    offset: int = 0
    #: Rows matching the filter, independent of the page.
    total: int = 0


class UsageBucketQuery(ContractInput):
    """The bounded UTC window and grouping of the usage aggregation.

    The window defaults to the last seven days and may span at most ninety;
    ``bucket`` picks the width of one aggregate row. The limits live on this
    model so every caller (Web page, future REST action) is bounded alike.
    """

    model_config = ConfigDict(extra="forbid")

    DEFAULT_WINDOW: ClassVar[timedelta] = timedelta(days=7)
    MAX_WINDOW: ClassVar[timedelta] = timedelta(days=90)

    since: datetime | None = None
    until: datetime | None = None
    bucket: BucketKind = "day"
    principal_issuer: str | None = Field(default=None, min_length=1, max_length=200)
    principal_subject: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("principal_issuer", "principal_subject")
    @classmethod
    def exact_principal_filter(cls, value: str | None) -> str | None:
        return PrincipalFilter.exact_value(value)

    @field_validator("since", "until")
    @classmethod
    def aware_utc(cls, value: datetime | None) -> datetime | None:
        """Read a naive moment as UTC and normalize an aware one to UTC."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def ordered_window(self) -> UsageBucketQuery:
        if self.since is not None and self.until is not None:
            if self.since >= self.until:
                raise ValueError("since must be before until")
            if self.until - self.since > self.MAX_WINDOW:
                raise ValueError("the window is longer than 90 days")
        return self

    def window(self, now: datetime) -> tuple[datetime, datetime]:
        """The effective ``(since, until)`` window, defaults applied.

        A missing ``until`` is *now*, a missing ``since`` is seven days before
        it; an explicit half-open range is completed the same way. The final
        span is re-checked because it may only become known here.
        """
        moment = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
        moment = moment.astimezone(timezone.utc)
        until = self.until or moment
        since = self.since or until - self.DEFAULT_WINDOW
        if since >= until:
            raise InvalidRequest(
                "since must be before until",
                details={"since": since.isoformat(), "until": until.isoformat()},
            )
        if until - since > self.MAX_WINDOW:
            raise InvalidRequest(
                "the usage window is longer than 90 days",
                details={"since": since.isoformat(), "until": until.isoformat()},
            )
        return since, until

    def step(self) -> timedelta:
        """The width of one bucket."""
        return timedelta(hours=1) if self.bucket == "hour" else timedelta(days=1)

    def bucket_start(self, moment: datetime) -> datetime:
        """The UTC floor of *moment* at this query's bucket width."""
        return self.floor(moment, self.bucket)

    @staticmethod
    def floor(moment: datetime, bucket: BucketKind) -> datetime:
        """Floor a moment to its UTC hour or day (no dialect date functions)."""
        normalized = moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
        normalized = normalized.astimezone(timezone.utc)
        if bucket == "hour":
            return normalized.replace(minute=0, second=0, microsecond=0)
        return normalized.replace(hour=0, minute=0, second=0, microsecond=0)


class UsageBucket(UsageSummary):
    """One aggregate row of the usage series."""

    bucket_start: datetime


class UsageGroup(UsageSummary):
    """One aggregate row of a grouping (per model or per status)."""

    key: str


class UsageSeries(BaseModel):
    """Buckets over a bounded window plus totals and two groupings.

    Buckets are gap-filled between the first and last matching bucket so a
    chart line stays continuous; a window without data has no buckets at all.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    since: datetime
    until: datetime
    bucket: BucketKind = "day"
    buckets: tuple[UsageBucket, ...] = ()
    totals: UsageSummary = UsageSummary()
    by_model: tuple[UsageGroup, ...] = ()
    by_status: tuple[UsageGroup, ...] = ()
