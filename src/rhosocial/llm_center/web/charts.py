# src/rhosocial/llm_center/web/charts.py

"""Server-rendered SVG charts for the usage page: geometry, no JavaScript.

A chart is a small value object: it carries the data it draws (a short label
and a non-negative ``Decimal``), the scaled geometry (bar rectangles or line
vertices) and the axis labels. The template only prints these shapes; every
computation lives here on the class, so the charts are testable without a
browser or a JavaScript runtime.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from ..contracts.observability import UsageSeries


@dataclass(frozen=True)
class ChartDatum:
    """One value to draw: a short label and a non-negative Decimal."""

    label: str
    value: Decimal

    @property
    def text(self) -> str:
        """The value without trailing zeros (``7``, ``12.5``, ``0.000014``)."""
        rendered = format(self.value, "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        return rendered or "0"

    @property
    def title(self) -> str:
        """The tooltip text of this datum."""
        return f"{self.label}: {self.text}"


@dataclass(frozen=True)
class ChartLabel:
    """One axis label placed in SVG user units."""

    x: float
    y: float
    text: str
    anchor: str = "middle"


@dataclass(frozen=True)
class ChartBar:
    """One bar: its datum and the rectangle that draws it."""

    datum: ChartDatum
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class ChartPoint:
    """One line vertex: its datum and the scaled position."""

    datum: ChartDatum
    x: float
    y: float


@dataclass(frozen=True)
class Chart:
    """One SVG chart: scaled bars or a line plus its axis labels.

    The geometry is computed against a fixed view box, so the SVG scales with
    the page while the coordinates stay deterministic for tests.
    """

    kind: str
    width: int
    height: int
    maximum: Decimal
    bars: tuple[ChartBar, ...] = ()
    points: tuple[ChartPoint, ...] = ()
    labels: tuple[ChartLabel, ...] = ()

    MARGIN_LEFT = 8
    MARGIN_RIGHT = 8
    MARGIN_TOP = 8
    MARGIN_BOTTOM = 20

    @property
    def polyline(self) -> str:
        """The line vertices as an SVG ``points`` attribute value."""
        return " ".join(f"{point.x:.1f},{point.y:.1f}" for point in self.points)

    @classmethod
    def bar_chart(
        cls,
        data: Sequence[ChartDatum],
        *,
        width: int = 640,
        height: int = 160,
    ) -> Chart:
        """A bar chart over *data*, one bar per datum."""
        maximum = cls.maximum_of(data)
        step = cls.plot_width_for(width) / len(data) if data else 0.0
        bars = tuple(
            ChartBar(
                datum=datum,
                x=round(float(cls.MARGIN_LEFT) + index * step + step * 0.1, 2),
                y=round(cls.baseline_for(height) - cls.scaled(datum.value, maximum, height), 2),
                width=round(step * 0.8, 2),
                height=round(cls.scaled(datum.value, maximum, height), 2),
            )
            for index, datum in enumerate(data)
        )
        return cls(
            kind="bars",
            width=width,
            height=height,
            maximum=maximum,
            bars=bars,
            labels=cls.axis(data, width=width, height=height),
        )

    @classmethod
    def line_chart(
        cls,
        data: Sequence[ChartDatum],
        *,
        width: int = 640,
        height: int = 160,
    ) -> Chart:
        """A line chart over *data*, one vertex per datum."""
        maximum = cls.maximum_of(data)
        step = cls.plot_width_for(width) / len(data) if data else 0.0
        points = tuple(
            ChartPoint(
                datum=datum,
                x=round(float(cls.MARGIN_LEFT) + (index + 0.5) * step, 2),
                y=round(cls.baseline_for(height) - cls.scaled(datum.value, maximum, height), 2),
            )
            for index, datum in enumerate(data)
        )
        return cls(
            kind="line",
            width=width,
            height=height,
            maximum=maximum,
            points=points,
            labels=cls.axis(data, width=width, height=height),
        )

    @classmethod
    def plot_width_for(cls, width: int) -> float:
        return float(width - cls.MARGIN_LEFT - cls.MARGIN_RIGHT)

    @classmethod
    def plot_height_for(cls, height: int) -> float:
        return float(height - cls.MARGIN_TOP - cls.MARGIN_BOTTOM)

    @classmethod
    def baseline_for(cls, height: int) -> float:
        return float(cls.MARGIN_TOP) + cls.plot_height_for(height)

    @classmethod
    def maximum_of(cls, data: Sequence[ChartDatum]) -> Decimal:
        """The largest value drawn, never negative (an empty chart is flat)."""
        if not data:
            return Decimal("0")
        return max(Decimal("0"), max(datum.value for datum in data))

    @classmethod
    def scaled(cls, value: Decimal, maximum: Decimal, height: int) -> float:
        """The drawing height of *value* against *maximum* (zero stays flat)."""
        if maximum <= 0:
            return 0.0
        return float(value / maximum) * cls.plot_height_for(height)

    @classmethod
    def axis(cls, data: Sequence[ChartDatum], *, width: int, height: int) -> tuple[ChartLabel, ...]:
        """First and last labels under the plot (a single datum is centered)."""
        if not data:
            return ()
        y = float(height) - 4.0
        if len(data) == 1:
            return (ChartLabel(x=round(float(width) / 2, 1), y=y, text=data[0].label),)
        return (
            ChartLabel(
                x=float(cls.MARGIN_LEFT),
                y=y,
                text=data[0].label,
                anchor="start",
            ),
            ChartLabel(
                x=float(width - cls.MARGIN_RIGHT),
                y=y,
                text=data[-1].label,
                anchor="end",
            ),
        )


@dataclass(frozen=True)
class UsageCharts:
    """The four charts of one usage series, built once for the template."""

    requests: Chart
    tokens: Chart
    cost: Chart
    latency: Chart

    @staticmethod
    def label(moment: datetime, bucket: str) -> str:
        """A compact, locale-neutral axis label for one bucket start (UTC)."""
        if bucket == "hour":
            return moment.strftime("%m-%d %H:%M")
        return moment.strftime("%Y-%m-%d")

    @classmethod
    def of(cls, series: UsageSeries) -> UsageCharts:
        """Build the request, token, cost and latency charts of *series*."""
        labels = tuple(cls.label(bucket.bucket_start, series.bucket) for bucket in series.buckets)
        return cls(
            requests=Chart.bar_chart(
                tuple(
                    ChartDatum(label=label, value=Decimal(bucket.requests))
                    for label, bucket in zip(labels, series.buckets, strict=True)
                )
            ),
            tokens=Chart.line_chart(
                tuple(
                    ChartDatum(
                        label=label,
                        value=Decimal(bucket.input_tokens + bucket.output_tokens),
                    )
                    for label, bucket in zip(labels, series.buckets, strict=True)
                )
            ),
            cost=Chart.line_chart(
                tuple(
                    ChartDatum(label=label, value=bucket.cost_total)
                    for label, bucket in zip(labels, series.buckets, strict=True)
                )
            ),
            latency=Chart.line_chart(
                tuple(
                    ChartDatum(label=label, value=bucket.average_latency_ms)
                    for label, bucket in zip(labels, series.buckets, strict=True)
                )
            ),
        )
