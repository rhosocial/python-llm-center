# src/rhosocial/llm_center/web/turns.py

"""The resumable Server-Sent-Events view of one Playground turn.

A subscriber replays the stored events after its ``Last-Event-ID`` (the last
seq it received), then tails the turn live: an in-process notification wakes
it as soon as the executor stores a batch, and a heartbeat bounds how long it
waits when nothing arrives (another process owns the turn, or the turn is
merely slow). Every event frame carries its seq as the SSE ``id``, so a
reconnect resumes exactly after it and never repeats one.

Several subscribers may tail the same turn: each stream owns its waiter and
its own read position, so one client's disconnect changes nothing for the
others. When the turn is terminal and every stored event has been sent, the
stream emits one terminal ``turn`` event and closes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import UUID

from rhosocial.agentplane.assist import (
    TurnEvent,
    TurnNotFound,
    TurnRecord,
    TurnState,
    TurnStore,
)
from rhosocial.agentplane.errors import AgentplaneError

from ..services.turns import AsyncTurnNotifier

#: Envelope version of the SSE terminal event.
TURN_STREAM_SCHEMA_VERSION = 1


class AsyncTurnEventStream:
    """One subscriber's SSE frames for one turn, from a seq to the terminal state.

    ``after`` is the last seq the client already has (0 for a fresh view).
    ``heartbeat_seconds`` bounds the silence between two frames, ``page_size``
    bounds one stored read, and ``max_idle`` (tests, or a deliberately finite
    tail) stops the stream after that many silent heartbeats instead of
    waiting forever.
    """

    DEFAULT_PAGE_SIZE = 100
    DEFAULT_HEARTBEAT_SECONDS = 15.0
    DEFAULT_RETRY_MS = 2000

    def __init__(
        self,
        store: TurnStore,
        turn_id: UUID,
        *,
        after: int = 0,
        notifier: AsyncTurnNotifier | None = None,
        heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
        page_size: int = DEFAULT_PAGE_SIZE,
        retry_ms: int = DEFAULT_RETRY_MS,
        max_idle: int | None = None,
    ) -> None:
        if after < 0:
            raise ValueError("after must not be negative")
        if heartbeat_seconds <= 0:
            raise ValueError("heartbeat_seconds must be positive")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self._store = store
        self._turn_id = turn_id
        self._after = after
        self._notifier = notifier if notifier is not None else AsyncTurnNotifier()
        self._heartbeat_seconds = heartbeat_seconds
        self._page_size = page_size
        self._retry_ms = retry_ms
        self._max_idle = max_idle

    @property
    def turn_id(self) -> UUID:
        return self._turn_id

    @property
    def after(self) -> int:
        """The last seq this stream has sent."""
        return self._after

    def __aiter__(self) -> AsyncIterator[str]:
        return self.chunks()

    async def chunks(self) -> AsyncIterator[str]:
        """Yield SSE frames until the turn is terminal and fully replayed."""
        yield f"retry: {self._retry_ms}\n\n"
        idle = 0
        while True:
            waiter = self._notifier.watch(self._turn_id)
            try:
                try:
                    record = await self._store.record(self._turn_id)
                    if record is None:
                        yield self.error_frame(TurnNotFound(self._turn_id))
                        return
                    events = await self.events()
                except AgentplaneError as exc:
                    # A storage failure after the response started cannot
                    # become an HTTP error; it becomes one terminal SSE frame.
                    yield self.error_frame(exc)
                    return
                for event in events:
                    self._after = event.seq
                    yield self.frame(event)
                if events:
                    idle = 0
                if self.finished(record) and self._after >= record.last_seq:
                    yield self.terminal_frame(record)
                    return
                try:
                    await asyncio.wait_for(waiter.wait(), timeout=self._heartbeat_seconds)
                except asyncio.TimeoutError:
                    idle += 1
                    if self._max_idle is not None and idle >= self._max_idle:
                        return
                    yield ": keep-alive\n\n"
            finally:
                self._notifier.unwatch(self._turn_id, waiter)

    async def events(self) -> tuple[TurnEvent, ...]:
        """The next stored page after this stream's position."""
        return await self._store.events_after(self._turn_id, self._after, limit=self._page_size)

    @classmethod
    def frame(cls, event: TurnEvent) -> str:
        """One stored assistant event as an SSE frame carrying its seq."""
        kind = str(event.event.get("kind") or "message")
        data = json.dumps(event.event, ensure_ascii=False, separators=(",", ":"))
        return f"id: {event.seq}\nevent: {kind}\ndata: {data}\n\n"

    @classmethod
    def terminal_frame(cls, record: TurnRecord) -> str:
        """The last frame: the turn's state, then the stream closes."""
        payload = {
            "schema_version": TURN_STREAM_SCHEMA_VERSION,
            "turn_id": str(record.turn_id),
            "session_id": str(record.session_id),
            "state": record.state.value,
            "last_seq": record.last_seq,
        }
        return f"event: turn\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    @classmethod
    def error_frame(cls, exc: BaseException) -> str:
        """A terminal error frame instead of a silent close."""
        payload = {
            "schema_version": TURN_STREAM_SCHEMA_VERSION,
            "code": getattr(exc, "code", "error"),
            "message": str(exc) or type(exc).__name__,
        }
        return f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    @classmethod
    def finished(cls, record: TurnRecord) -> bool:
        """Whether the turn accepts no further events."""
        return record.state is not TurnState.RUNNING
