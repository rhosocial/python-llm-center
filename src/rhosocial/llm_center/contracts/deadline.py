# src/rhosocial/llm_center/contracts/deadline.py

"""End-to-end deadline budget shared by both execution tracks."""

from __future__ import annotations

import time

from .errors import DeadlineExceeded


class Deadline:
    """A monotonic end-to-end budget measured from request acceptance."""

    def __init__(self, budget_ms: int) -> None:
        if budget_ms <= 0:
            raise ValueError("budget_ms must be positive")
        self._budget_ms = budget_ms
        self._started_at = time.monotonic()
        self._expires_at = self._started_at + budget_ms / 1000.0

    @classmethod
    def start(cls, budget_ms: int) -> Deadline:
        """Start a fresh budget; named to make the acceptance point explicit."""
        return cls(budget_ms)

    @property
    def budget_ms(self) -> int:
        return self._budget_ms

    def remaining_seconds(self) -> float:
        return self._expires_at - time.monotonic()

    def expired(self) -> bool:
        return self.remaining_seconds() <= 0.0

    def check(self) -> None:
        """Raise ``deadline_exceeded`` once the budget is exhausted."""
        if self.expired():
            raise DeadlineExceeded(
                "deadline_ms budget is exhausted",
                details={"deadline_ms": self._budget_ms},
            )

    def remaining_for_provider(self) -> float:
        """Remaining seconds to hand to a synchronous/asynchronous provider call."""
        remaining = self.remaining_seconds()
        if remaining <= 0.0:
            raise DeadlineExceeded(
                "deadline_ms budget is exhausted before calling the provider",
                details={"deadline_ms": self._budget_ms},
            )
        return remaining
