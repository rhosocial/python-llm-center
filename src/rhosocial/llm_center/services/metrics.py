# src/rhosocial/llm_center/services/metrics.py

"""Metrics port: counters and observations with no-op and in-memory backends.

The port is deliberately small so a deployment can route it to any collector.
The in-memory backend renders the Prometheus text exposition format without a
third-party dependency, which is what the optional ``GET /metrics`` route
serves.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import ClassVar, Protocol, runtime_checkable

from ..contracts.attempts import RequestAttempt
from ..contracts.models import ModelBinding


class MetricName:
    """Stable metric names in Prometheus naming style."""

    REQUESTS = "llm_requests_total"
    SUCCESSES = "llm_successes_total"
    ERRORS = "llm_errors_total"
    FALLBACKS = "llm_fallbacks_total"
    ATTEMPTS = "llm_attempts_total"
    TTFT = "llm_time_to_first_output_seconds"
    LATENCY = "llm_request_latency_seconds"
    ATTEMPT_LATENCY = "llm_attempt_latency_seconds"


#: Label sets attached to a counter or observation.
Labels = Mapping[str, str]


@runtime_checkable
class MetricsPort(Protocol):
    """Record counters and observations; implementations decide where they go."""

    def count(self, name: str, *, labels: Labels | None = None, amount: int = 1) -> None:
        """Add ``amount`` to the counter ``name``."""
        ...

    def observe(self, name: str, value: float, *, labels: Labels | None = None) -> None:
        """Record one observation of ``name`` (for example a latency in seconds)."""
        ...

    def render(self) -> str:
        """A text snapshot for scraping, or an empty string when unsupported."""
        ...


class NullMetrics:
    """The default: every metric is dropped."""

    def count(self, name: str, *, labels: Labels | None = None, amount: int = 1) -> None:
        return None

    def observe(self, name: str, value: float, *, labels: Labels | None = None) -> None:
        return None

    def render(self) -> str:
        return ""


class InMemoryMetrics:
    """Process-local counters and observations rendered as Prometheus text.

    Counters are exposed as ``name value``; observations as the summary pair
    ``name_sum`` / ``name_count`` (no quantiles are kept).
    """

    HELP: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            MetricName.REQUESTS: "Chat requests accepted by the service.",
            MetricName.SUCCESSES: "Chat requests that completed successfully.",
            MetricName.ERRORS: "Failed chat requests by normalized error code.",
            MetricName.FALLBACKS: "Pre-output fallback attempts between catalog models.",
            MetricName.ATTEMPTS: "Provider attempts by provider, protocol, outcome and error code.",
            MetricName.TTFT: "Seconds from request acceptance to the first output event.",
            MetricName.LATENCY: "Total request latency in seconds.",
            MetricName.ATTEMPT_LATENCY: "Provider attempt latency in seconds.",
        }
    )

    def __init__(self) -> None:
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
        self._observations: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def label_key(labels: Labels | None) -> tuple[tuple[str, str], ...]:
        """A hashable, order-independent label set."""
        return tuple(sorted((labels or {}).items()))

    @staticmethod
    def escape(value: str) -> str:
        """Escape a Prometheus label value."""
        return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

    @classmethod
    def render_labels(cls, labels: tuple[tuple[str, str], ...]) -> str:
        """Render a label set as ``{key="value",...}`` (empty when unlabeled)."""
        if not labels:
            return ""
        rendered = ",".join(f'{key}="{cls.escape(value)}"' for key, value in labels)
        return "{" + rendered + "}"

    @staticmethod
    def format_value(value: float) -> str:
        """A compact, lossless-enough decimal for the text exposition."""
        return f"{value:.9g}"

    def count(self, name: str, *, labels: Labels | None = None, amount: int = 1) -> None:
        key = (name, self.label_key(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + amount

    def observe(self, name: str, value: float, *, labels: Labels | None = None) -> None:
        key = (name, self.label_key(labels))
        with self._lock:
            self._observations.setdefault(key, []).append(value)

    def counter(self, name: str, labels: Labels | None = None) -> int:
        """The current counter value (0 when never recorded)."""
        with self._lock:
            return self._counters.get((name, self.label_key(labels)), 0)

    def observations(self, name: str, labels: Labels | None = None) -> tuple[float, ...]:
        """Every recorded observation for one series, in recording order."""
        with self._lock:
            return tuple(self._observations.get((name, self.label_key(labels)), ()))

    def render(self) -> str:
        """The Prometheus text exposition of everything recorded so far."""
        with self._lock:
            counters = tuple(sorted(self._counters.items()))
            observations = tuple(
                sorted((key, tuple(values)) for key, values in self._observations.items())
            )
        lines: list[str] = []
        for name in sorted({key[0] for key, _ in counters}):
            self.append_header(lines, name, "counter")
            for (metric, labels), value in counters:
                if metric == name:
                    lines.append(f"{metric}{self.render_labels(labels)} {value}")
        for name in sorted({key[0] for key, _ in observations}):
            self.append_header(lines, name, "summary")
            for (metric, labels), values in observations:
                if metric != name or not values:
                    continue
                rendered = self.render_labels(labels)
                total = self.format_value(sum(values))
                lines.append(f"{metric}_sum{rendered} {total}")
                lines.append(f"{metric}_count{rendered} {len(values)}")
        return "\n".join(lines) + ("\n" if lines else "")

    @classmethod
    def append_header(cls, lines: list[str], name: str, kind: str) -> None:
        """Emit the optional HELP line and the required TYPE line for a family."""
        help_text = cls.HELP.get(name)
        if help_text is not None:
            lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")


class RequestMetrics:
    """Domain-level recording on top of a metrics port, shared by both tracks.

    The two chat services use this instead of duplicating metric names and
    label shapes; each owns its own instance, so there is no shared state.
    """

    def __init__(self, port: MetricsPort | None = None) -> None:
        self._port: MetricsPort = port or NullMetrics()

    @property
    def port(self) -> MetricsPort:
        return self._port

    def request(self) -> None:
        self._port.count(MetricName.REQUESTS)

    def fallback(self, fallbacks: Sequence[ModelBinding], next_model: str) -> None:
        """Count a fallback when an attempt starts after a failed one."""
        if not fallbacks:
            return
        self._port.count(
            MetricName.FALLBACKS,
            labels={"from": fallbacks[-1].model, "to": next_model},
        )

    def ttft(self, started_at: float) -> None:
        self._port.observe(MetricName.TTFT, time.monotonic() - started_at)

    def attempt(self, attempt: RequestAttempt) -> None:
        """Count one provider attempt and observe its latency.

        The labels are bounded: provider, protocol, outcome and the normalized
        error code (empty for a served attempt). Principal keys never become
        labels -- they stay in the stored rows.
        """
        self._port.count(
            MetricName.ATTEMPTS,
            labels={
                "provider": attempt.provider,
                "protocol": attempt.protocol,
                "outcome": attempt.outcome,
                "code": attempt.error_code,
            },
        )
        self._port.observe(
            MetricName.ATTEMPT_LATENCY,
            attempt.latency_ms / 1000.0,
            labels={"provider": attempt.provider, "protocol": attempt.protocol},
        )

    def success(self, started_at: float) -> None:
        self._port.count(MetricName.SUCCESSES)
        self._port.observe(MetricName.LATENCY, time.monotonic() - started_at)

    def error(self, code: str, started_at: float | None = None) -> None:
        self._port.count(MetricName.ERRORS, labels={"code": code})
        if started_at is not None:
            self._port.observe(MetricName.LATENCY, time.monotonic() - started_at)
