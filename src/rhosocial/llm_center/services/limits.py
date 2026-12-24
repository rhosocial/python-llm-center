# src/rhosocial/llm_center/services/limits.py

"""In-process fixed-window rate limiting.

The limiter is one object owned by the composition root: its counters are
instance state, not module globals. One process sees only its own counters, so
a multi-process deployment needs a shared store -- that is a later slice, and
the in-memory limiter is honest about being per process.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from rhosocial.agentplane.security.base import RateLimit


class InMemoryRateLimiter:
    """Fixed-window counters keyed by principal and window index."""

    #: Above this many live slots, expired windows are swept.
    MAX_WINDOWS = 10_000

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._windows: dict[tuple[str, int], int] = {}

    @property
    def windows(self) -> int:
        """Live counter slots (tests and diagnostics)."""
        return len(self._windows)

    async def allow(self, key: str, limit: RateLimit) -> bool:
        """Count one request; false once the window's allowance is spent."""
        slot = (key, int(self._clock() // limit.window_seconds))
        count = self._windows.get(slot, 0) + 1
        self._windows[slot] = count
        if len(self._windows) > self.MAX_WINDOWS:
            self.sweep(slot[1])
        return count <= limit.limit

    def used(self, key: str, limit: RateLimit) -> int:
        """Requests already counted in the current window, without counting one.

        Read-only, so a status report never consumes the allowance it reports.
        Pure bookkeeping on the process's own counters, hence synchronous.
        """
        return self._windows.get((key, int(self._clock() // limit.window_seconds)), 0)

    def sweep(self, current_window: int) -> None:
        """Drop counters of windows older than the current one."""
        for slot in [item for item in self._windows if item[1] < current_window]:
            del self._windows[slot]
