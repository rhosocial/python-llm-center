# src/rhosocial/llm_center/contracts/attempts.py

"""Per-attempt facts and the provider-health aggregation derived from them.

One :class:`RequestAttempt` is recorded for every provider attempt of a chat
request -- the attempts that served, the attempts that failed before any output
and were followed by a fallback, and the terminal failure itself. The rows are
facts: success rates, failure rates and latency percentiles are aggregated from
them at query time instead of being counted separately, so any historical
window can be rebuilt from the stored rows.

:class:`ProviderHealthQuery` bounds that window (seven days by default, ninety
at most -- the same convention as the usage aggregation) and
:class:`ProviderHealthEntry` is one aggregated ``(provider, protocol)`` row:
attempts, failures, the failure rate as a ``Decimal`` ratio, the mean latency
and the p95 latency. The aggregation runs in Python so PostgreSQL and the
SQLite test backend behave alike.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import InvalidRequest
from .inputs import ContractInput

AttemptOutcome = Literal["served", "failed"]


class RequestAttempt(BaseModel):
    """One provider attempt of one request: what was tried and how it ended.

    ``attempt_index`` is the zero-based position in the request's attempt
    order (a fallback chain has 0, 1, 2). The binding fields repeat what the
    catalog selection captured, ``protocol`` is the wire protocol of the
    injected provider client (empty when the deployment did not name one),
    ``latency_ms`` is the provider call's own duration and ``ttft_ms`` is the
    time to the attempt's first output event (``None`` before any output, equal
    to the latency for a non-streaming attempt). ``outcome`` is ``served`` only
    for the attempt that answered; ``retryable`` says the normalized error
    belongs to the pre-output fallback set, and ``produced_output`` says the
    attempt had already started emitting output before it ended.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt_index: int = Field(ge=0)
    provider: str = Field(default="", max_length=64)
    protocol: str = Field(default="", max_length=64)
    upstream_model: str = Field(default="", max_length=200)
    revision: str = Field(default="", max_length=64)
    latency_ms: int = Field(default=0, ge=0)
    ttft_ms: int | None = Field(default=None, ge=0)
    outcome: AttemptOutcome
    error_code: str = Field(default="", max_length=32)
    retryable: bool = False
    produced_output: bool = False

    @model_validator(mode="after")
    def validate_outcome(self) -> RequestAttempt:
        if self.outcome == "served" and self.error_code:
            raise ValueError("a served attempt cannot carry an error code")
        if not self.produced_output and self.ttft_ms is not None:
            raise ValueError("ttft_ms requires produced output")
        return self


class ProviderHealthQuery(ContractInput):
    """The bounded UTC window of the provider-health aggregation.

    Same convention as the usage series: the window defaults to the last
    seven days and may span at most ninety, and it is resolved against an
    explicit ``now`` so tests never read the wall clock.
    """

    model_config = ConfigDict(extra="forbid")

    DEFAULT_WINDOW: ClassVar[timedelta] = timedelta(days=7)
    MAX_WINDOW: ClassVar[timedelta] = timedelta(days=90)

    since: datetime | None = None
    until: datetime | None = None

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
    def ordered_window(self) -> ProviderHealthQuery:
        if self.since is not None and self.until is not None:
            if self.since >= self.until:
                raise ValueError("since must be before until")
            if self.until - self.since > self.MAX_WINDOW:
                raise ValueError("the window is longer than 90 days")
        return self

    def window(self, now: datetime) -> tuple[datetime, datetime]:
        """The effective ``(since, until)`` window, defaults applied."""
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
                "the provider-health window is longer than 90 days",
                details={"since": since.isoformat(), "until": until.isoformat()},
            )
        return since, until


class ProviderHealthEntry(BaseModel):
    """One aggregated ``(provider, protocol)`` row of the attempt facts.

    ``failure_rate`` is ``failures / attempts`` as an exact ``Decimal`` ratio
    (six places), ``average_latency_ms`` is the one-decimal mean and
    ``p95_latency_ms`` is the nearest-rank 95th percentile of the attempt
    latencies. ``failure_percent`` is only the display projection.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = ""
    protocol: str = ""
    attempts: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    failure_rate: Decimal = Field(default=Decimal("0"), ge=0, le=1)
    average_latency_ms: Decimal = Field(default=Decimal("0"), ge=0)
    p95_latency_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_failures(self) -> ProviderHealthEntry:
        if self.failures > self.attempts:
            raise ValueError("failures cannot exceed attempts")
        return self

    @property
    def failure_percent(self) -> Decimal:
        """The failure rate in percent, one decimal, for display only."""
        return (self.failure_rate * 100).quantize(Decimal("0.1"))
