# tests/test_limits.py

"""In-process fixed-window rate limiter tests."""

from __future__ import annotations

from rhosocial.agentplane.security.base import RateLimit

from rhosocial.llm_center.services.limits import InMemoryRateLimiter


async def test_limiter_counts_per_key_and_window() -> None:
    now = [0.0]
    limiter = InMemoryRateLimiter(clock=lambda: now[0])
    limit = RateLimit(limit=2, window_seconds=60)

    assert await limiter.allow("alice", limit) is True
    assert await limiter.allow("alice", limit) is True
    assert await limiter.allow("alice", limit) is False
    # Another principal has its own allowance.
    assert await limiter.allow("bob", limit) is True

    now[0] = 61.0
    assert await limiter.allow("alice", limit) is True


async def test_limiter_sweeps_old_windows() -> None:
    now = [0.0]
    limiter = InMemoryRateLimiter(clock=lambda: now[0])
    limit = RateLimit(limit=5, window_seconds=10)
    await limiter.allow("a", limit)
    await limiter.allow("b", limit)
    assert limiter.windows == 2

    now[0] = 20.0
    await limiter.allow("c", limit)
    limiter.sweep(2)
    assert limiter.windows == 1
