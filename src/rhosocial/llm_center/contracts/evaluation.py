# src/rhosocial/llm_center/contracts/evaluation.py

"""Typed inputs and outputs of the evaluation-score administration surface.

An evaluation score is quality feedback about one served request: a named
metric, a Decimal score, and a free-form source (an evaluator, a human review
batch, a test suite). Scores are operational metadata -- they never carry
prompt or response content -- and the summary aggregates them without
rewriting any stored row.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from .inputs import ContractInput


class EvalScoreInput(ContractInput):
    """Record one score for one request and metric."""

    model_config = ConfigDict(extra="forbid")

    request_id: int = Field(ge=1)
    metric_name: str = Field(min_length=1, max_length=100)
    score: Decimal = Field(ge=0, le=1_000_000)
    source: str = Field(default="", max_length=64)


class EvalScoreView(BaseModel):
    """The stored score, echoed back with its row id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    request_id: int
    metric_name: str
    score: Decimal
    source: str


class EvalSummaryQuery(ContractInput):
    """Filters of the evaluation summary; every field narrows the rows."""

    model_config = ConfigDict(extra="forbid")

    request_id: int | None = Field(default=None, ge=1)
    metric_name: str | None = Field(default=None, max_length=100)
    source: str | None = Field(default=None, max_length=64)
    since: datetime | None = None
    until: datetime | None = None


class EvalMetricSummary(BaseModel):
    """Aggregates of one ``(metric, source)`` group; the mean is Decimal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: str
    source: str
    count: int = 0
    mean: Decimal = Decimal("0")
    minimum: Decimal = Decimal("0")
    maximum: Decimal = Decimal("0")


class EvalSummary(BaseModel):
    """Per-group aggregates over the matching score rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total: int = 0
    metrics: tuple[EvalMetricSummary, ...] = ()
