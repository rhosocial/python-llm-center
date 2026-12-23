# src/rhosocial/llm_center/services/turns.py

"""Resumable Playground turns: a detached executor, an event journal and leases.

A turn is one assistant run owned by an executor that outlives the HTTP
connection that started it. The Web request opens the turn, starts an
``asyncio`` task and observes it; if the request goes away the task keeps
running, appending its events to the store, and a later page resumes from the
last seq it saw (SSE ``Last-Event-ID``).

The journal is what gets stored: part-boundary events are written as they
happen, while ``part.updated`` events are merged per part id and flushed at
most once per checkpoint window, so a long text part becomes periodic
checkpoints instead of one row per delta. Every write renews the executor's
lease first; a separate keeper renews it while the model call itself is in
flight.

The turn store is the assist ``TurnStore`` port implemented on SQL by
:class:`~rhosocial.llm_center.storage.playground.AsyncPlaygroundTurnStore`.
This module adds the executor side: starting, waiting, cancelling and
releasing turns, the in-process wake-ups subscribers wait on, and the
startup/shutdown reconciliation (a lapsed or abandoned turn is marked
``interrupted``, never left running with its blocks locked).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable
from uuid import UUID

from rhosocial.agentplane.assist import (
    AssistantEvent,
    Clock,
    ErrorRaised,
    MessagePart,
    PartCreated,
    PartFinished,
    PartUpdated,
    StepFinished,
    StepStarted,
    SystemClock,
    TextPart,
    TurnAppend,
    TurnConflict,
    TurnFinished,
    TurnLeaseExpired,
    TurnNotFound,
    TurnOpen,
    TurnRecord,
    TurnState,
    TurnStore,
)
from rhosocial.agentplane.errors import AgentplaneError, ServiceUnavailable

from ..contracts.playground import (
    PlaygroundMediaRef,
    PlaygroundMessage,
    PlaygroundTurnOutcome,
    ReasoningEffort,
)
from ..contracts.principal import PrincipalKey
from .playground import AsyncPlaygroundService

logger = logging.getLogger(__name__)


@runtime_checkable
class InterruptibleTurnStore(TurnStore, Protocol):
    """A ``TurnStore`` that can release a running turn on shutdown.

    The port decides ``interrupted`` only through :meth:`TurnStore.expire`,
    because a worker that vanished cannot report its own death. A worker that
    is *shutting down* still can: :meth:`interrupt` marks its running turn
    interrupted immediately instead of waiting for the lease to lapse.
    """

    async def interrupt(
        self,
        turn_id: UUID,
        *,
        now: datetime | None = None,
    ) -> TurnRecord: ...


class AsyncTurnNotifier:
    """In-process wake-ups for the subscribers of a turn.

    Each subscriber owns one ``asyncio.Event``; a write sets every event of its
    turn, so several clients tail the same turn independently. This is a
    latency optimization only: a subscriber that misses a notification (another
    process wrote the event) still catches up on its next read after a
    heartbeat.
    """

    def __init__(self) -> None:
        self._waiters: dict[UUID, set[asyncio.Event]] = {}

    def watch(self, turn_id: UUID) -> asyncio.Event:
        """Register one subscriber and return the event it waits on."""
        waiter = asyncio.Event()
        self._waiters.setdefault(turn_id, set()).add(waiter)
        return waiter

    def unwatch(self, turn_id: UUID, waiter: asyncio.Event) -> None:
        """Drop one subscriber; the last one removes the turn entry."""
        waiters = self._waiters.get(turn_id)
        if waiters is None:
            return
        waiters.discard(waiter)
        if not waiters:
            self._waiters.pop(turn_id, None)

    def notify(self, turn_id: UUID) -> None:
        """Wake every subscriber of one turn."""
        for waiter in tuple(self._waiters.get(turn_id, ())):
            waiter.set()

    def watcher_count(self, turn_id: UUID) -> int:
        """How many subscribers currently wait on one turn."""
        return len(self._waiters.get(turn_id, ()))


class AsyncTurnEventJournal:
    """Append one turn's assistant events with per-part checkpoint coalescing.

    ``part.updated`` events are buffered per part id and written at most once
    per ``checkpoint_seconds``; every other event flushes the buffer first so
    the stored order is the fold order. Each write renews the executor's lease
    and then appends at the journal's own last seq, so one executor is the only
    writer of its turn.

    The clock is injected (an assist ``Clock``), so tests advance it instead of
    sleeping: updates inside one window merge into a single stored event, and
    the next window starts a new one.
    """

    DEFAULT_CHECKPOINT_SECONDS = 0.3
    DEFAULT_LEASE_SECONDS = 60.0

    def __init__(
        self,
        store: TurnStore,
        turn_id: UUID,
        *,
        notifier: AsyncTurnNotifier | None = None,
        clock: Clock | None = None,
        checkpoint_seconds: float = DEFAULT_CHECKPOINT_SECONDS,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
    ) -> None:
        if checkpoint_seconds <= 0:
            raise ValueError("checkpoint_seconds must be positive")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self._store = store
        self._turn_id = turn_id
        self._notifier = notifier
        self._clock = SystemClock() if clock is None else clock
        self._checkpoint_seconds = checkpoint_seconds
        self._lease_seconds = lease_seconds
        self._seq = 0
        self._pending: dict[str, AssistantEvent] = {}
        self._last_checkpoint = self.seconds()

    @property
    def turn_id(self) -> UUID:
        return self._turn_id

    @property
    def seq(self) -> int:
        """The last stored seq of this journal (what ``finish`` expects)."""
        return self._seq

    @property
    def pending(self) -> int:
        """How many part updates wait for the next checkpoint."""
        return len(self._pending)

    def seconds(self) -> float:
        """The injected clock in POSIX seconds."""
        moment = self._clock.now(timezone.utc)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()

    async def emit(self, event: AssistantEvent) -> None:
        """Store one event: boundaries immediately, updates at a checkpoint."""
        if isinstance(event, PartUpdated):
            self._pending[event.part.id] = event
            await self.checkpoint()
            return
        await self.flush()
        await self.write((event,))

    async def checkpoint(self, *, force: bool = False) -> None:
        """Write the merged part updates when the checkpoint window elapsed."""
        if not self._pending:
            return
        now = self.seconds()
        if not force and now - self._last_checkpoint < self._checkpoint_seconds:
            return
        batch = tuple(self._pending.values())
        self._pending.clear()
        self._last_checkpoint = now
        await self.write(batch)

    async def flush(self) -> None:
        """Write every pending part update now."""
        await self.checkpoint(force=True)

    async def write(self, events: Sequence[AssistantEvent]) -> TurnRecord:
        """Renew the lease, append one batch and wake the subscribers."""
        if not events:
            raise ValueError("a journal write needs at least one event")
        await self._store.renew(self._turn_id, lease_seconds=self._lease_seconds)
        record = await self._store.append(
            TurnAppend(
                self._turn_id,
                self._seq,
                tuple(event.to_json() for event in events),
            )
        )
        self._seq = record.last_seq
        if self._notifier is not None:
            self._notifier.notify(self._turn_id)
        return record


@dataclass(frozen=True)
class TurnRunResult:
    """What a waited turn ended with: its final record and its error, if any."""

    turn: TurnRecord
    value: PlaygroundTurnOutcome | None = None
    error: BaseException | None = None


@dataclass(frozen=True)
class TurnHandle:
    """One started turn: its record and the task the request observes.

    ``wait`` shields the task: cancelling the waiting request (the browser
    closed the page) never cancels the turn itself.
    """

    record: TurnRecord
    task: asyncio.Task[TurnRunResult]

    @property
    def turn_id(self) -> UUID:
        return self.record.turn_id

    async def wait(self) -> TurnRunResult:
        """Await the task without letting the caller's cancellation reach it."""
        return await asyncio.shield(self.task)


class AsyncPlaygroundTurnExecutor:
    """Run Playground turns detached from the request that started them.

    ``start`` opens a turn in the store and spawns the worker task; the Web
    request may wait on the returned handle or not. The worker holds a lease on
    the turn, renews it while working (a keeper covers the model call, the
    journal covers each write), journals the assistant events and decides the
    terminal state: ``completed`` on success, ``failed`` on an exception and
    ``cancelled`` on an explicit cancel. On process shutdown the executor stops
    accepting turns, cancels its workers and marks their turns ``interrupted``;
    on startup ``recover`` reaps turns whose lease lapsed while the process was
    gone.
    """

    DEFAULT_LEASE_SECONDS = 60.0
    DEFAULT_CHECKPOINT_SECONDS = AsyncTurnEventJournal.DEFAULT_CHECKPOINT_SECONDS
    #: Characters of one text part between two part.updated events.
    CHUNK_CHARS = 200

    def __init__(
        self,
        service: AsyncPlaygroundService,
        store: InterruptibleTurnStore,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        checkpoint_seconds: float = DEFAULT_CHECKPOINT_SECONDS,
        clock: Clock | None = None,
        notifier: AsyncTurnNotifier | None = None,
        owner: str = "",
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if checkpoint_seconds <= 0:
            raise ValueError("checkpoint_seconds must be positive")
        self._service = service
        self._store = store
        self._lease_seconds = lease_seconds
        self._checkpoint_seconds = checkpoint_seconds
        self._clock = SystemClock() if clock is None else clock
        self._notifier = AsyncTurnNotifier() if notifier is None else notifier
        self._owner = owner or f"llm-center:{os.getpid()}"
        self._tasks: dict[UUID, asyncio.Task[TurnRunResult]] = {}
        self._stopping = False

    @property
    def store(self) -> InterruptibleTurnStore:
        return self._store

    @property
    def notifier(self) -> AsyncTurnNotifier:
        return self._notifier

    @property
    def lease_seconds(self) -> float:
        return self._lease_seconds

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def running(self) -> tuple[UUID, ...]:
        """The turns this process is executing right now."""
        return tuple(self._tasks)

    @property
    def stopping(self) -> bool:
        return self._stopping

    # ---- lifecycle ---------------------------------------------------------

    async def start(
        self,
        session_id: str,
        owner: PrincipalKey,
        message: str,
        *,
        media: PlaygroundMediaRef | None = None,
        model: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        scopes: frozenset[str] = frozenset(),
    ) -> TurnHandle:
        """Open a turn and start its worker; the caller decides whether to wait.

        The turn is stored before the task exists, so a crash between the two
        leaves an expired turn the reaper interrupts rather than a lost one.
        """
        if self._stopping:
            raise ServiceUnavailable("the server is shutting down")
        record = await self._store.open(TurnOpen(session_id=UUID(session_id), owner=self._owner))
        task = asyncio.create_task(
            self.run(
                record.turn_id,
                session_id,
                owner,
                message,
                media=media,
                model=model,
                reasoning_effort=reasoning_effort,
                scopes=scopes,
            )
        )
        self._tasks[record.turn_id] = task
        task.add_done_callback(self.settled)
        return TurnHandle(record=record, task=task)

    def settled(self, task: asyncio.Task[TurnRunResult]) -> None:
        """Drop a finished worker from the running set (done-callback)."""
        for turn_id, running in tuple(self._tasks.items()):
            if running is task:
                del self._tasks[turn_id]
                return

    async def cancel(self, turn_id: UUID) -> bool:
        """Cancel one turn; whether a running turn was found.

        A local worker is cancelled and stores ``cancelled`` itself. A turn
        running in another process (or left by a previous one) is finished in
        the store, which is the only lever this process has; its worker's next
        write then fails closed.
        """
        task = self._tasks.get(turn_id)
        if task is not None and not task.done():
            task.cancel()
            return True
        record = await self._store.record(turn_id)
        if record is None or record.state is not TurnState.RUNNING:
            return False
        try:
            await self._store.finish(turn_id, TurnState.CANCELLED, expected_seq=record.last_seq)
        except (TurnConflict, TurnFinished, TurnLeaseExpired, TurnNotFound):
            return False
        else:
            self._notifier.notify(turn_id)
            return True

    async def recover(self, now: datetime | None = None) -> tuple[TurnRecord, ...]:
        """Reap turns whose lease lapsed while no worker was running them."""
        instant = now or self._clock.now(timezone.utc)
        expired = await self._store.expire(instant)
        for record in expired:
            self._notifier.notify(record.turn_id)
            logger.warning("playground turn %s was interrupted: its lease lapsed", record.turn_id)
        return expired

    async def shutdown(self) -> None:
        """Stop accepting turns, cancel the workers and release their turns.

        The workers see the stopping flag and mark their turns ``interrupted``
        (the process is going away, not the user deciding) instead of
        ``cancelled``. Gathering them means no block stays locked after this
        returns.
        """
        self._stopping = True
        tasks = [task for task in self._tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    # ---- the worker --------------------------------------------------------

    async def run(
        self,
        turn_id: UUID,
        session_id: str,
        owner: PrincipalKey,
        message: str,
        *,
        media: PlaygroundMediaRef | None = None,
        model: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        scopes: frozenset[str] = frozenset(),
    ) -> TurnRunResult:
        """Execute one turn and decide its terminal state.

        Every exit is settled: a success finishes ``completed``, an exception
        appends its error event and finishes ``failed``, and a cancellation
        keeps the stored events and finishes ``cancelled`` (``interrupted``
        when the executor itself is shutting down). A settlement that cannot
        write -- an expired lease, a turn already finished elsewhere -- leaves
        the record as found and is never retried into someone else's turn.
        """
        journal = AsyncTurnEventJournal(
            self._store,
            turn_id,
            notifier=self._notifier,
            clock=self._clock,
            checkpoint_seconds=self._checkpoint_seconds,
            lease_seconds=self._lease_seconds,
        )
        keeper = asyncio.create_task(self.keep_lease(turn_id))
        try:
            # One model round: started before the call, finished with its parts,
            # so a cancelled turn still has a stored beginning to replay.
            await journal.emit(StepStarted(index=0))
            outcome = await self._service.send(
                session_id,
                owner,
                message,
                media=media,
                model=model,
                reasoning_effort=reasoning_effort,
                scopes=scopes,
            )
            for message_part in self.outcome_messages(outcome):
                await self.emit_parts(journal, message_part.parts)
            await journal.emit(StepFinished(index=0))
            await journal.flush()
            record = await self._store.finish(
                turn_id, TurnState.COMPLETED, expected_seq=journal.seq
            )
            return TurnRunResult(turn=record, value=outcome)
        except asyncio.CancelledError:
            record = await self.settle_cancelled(turn_id, journal)
            return TurnRunResult(turn=record)
        except Exception as exc:  # noqa: BLE001 - every failure is settled, then reported
            record = await self.settle_failed(turn_id, journal, exc)
            return TurnRunResult(turn=record, error=exc)
        finally:
            keeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await keeper

    async def keep_lease(self, turn_id: UUID) -> None:
        """Renew the lease while the model call runs; stop on any failure."""
        interval = max(self._lease_seconds / 3.0, 0.05)
        while True:
            await asyncio.sleep(interval)
            try:
                await self._store.renew(turn_id, lease_seconds=self._lease_seconds)
            except AgentplaneError:
                return
            except Exception:  # noqa: BLE001 - the keeper never kills its worker
                return

    @classmethod
    def outcome_messages(cls, outcome: PlaygroundTurnOutcome) -> tuple[PlaygroundMessage, ...]:
        """The messages one turn stored, which its event stream replays."""
        return outcome.appended.messages

    async def emit_parts(
        self,
        journal: AsyncTurnEventJournal,
        parts: Sequence[MessagePart],
    ) -> None:
        """Journal one message's parts: created, checkpointed, finished.

        A text part is created empty and grows through ``part.updated`` events,
        chunk by chunk, so the checkpoint window decides how many of those
        survive; every other part is created whole. The fold of the stored
        events reproduces the part exactly.
        """
        for part in parts:
            if isinstance(part, TextPart):
                await journal.emit(PartCreated(part=replace(part, text="", finished=False)))
                text = part.text
                for end in range(self.CHUNK_CHARS, len(text), self.CHUNK_CHARS):
                    await journal.emit(
                        PartUpdated(part=replace(part, text=text[:end], finished=False))
                    )
                if text:
                    await journal.emit(PartUpdated(part=replace(part, finished=False)))
            else:
                await journal.emit(PartCreated(part=part))
            await journal.emit(PartFinished(part_id=part.id))

    async def settle_failed(
        self,
        turn_id: UUID,
        journal: AsyncTurnEventJournal,
        exc: BaseException,
    ) -> TurnRecord:
        """Store the error event and finish ``failed``; never raise over it."""
        code = exc.code if isinstance(exc, AgentplaneError) else ""
        with contextlib.suppress(Exception):
            await journal.emit(ErrorRaised(message=str(exc) or type(exc).__name__, code=code))
            await journal.flush()
        return await self.settle(turn_id, journal, TurnState.FAILED)

    async def settle_cancelled(
        self,
        turn_id: UUID,
        journal: AsyncTurnEventJournal,
    ) -> TurnRecord:
        """Keep what was written and release the turn as cancelled/interrupted."""
        with contextlib.suppress(Exception):
            await journal.flush()
        state = TurnState.INTERRUPTED if self._stopping else TurnState.CANCELLED
        return await self.settle(turn_id, journal, state)

    async def settle(
        self,
        turn_id: UUID,
        journal: AsyncTurnEventJournal,
        state: TurnState,
    ) -> TurnRecord:
        """Decide the terminal state, or return the record another owner left.

        ``interrupted`` is not a state the port's ``finish`` accepts (only the
        store's reaper decides it), so it goes through ``interrupt``.
        """
        try:
            if state is TurnState.INTERRUPTED:
                record = await self._store.interrupt(turn_id)
            else:
                record = await self._store.finish(turn_id, state, expected_seq=journal.seq)
        except (TurnConflict, TurnFinished, TurnLeaseExpired, TurnNotFound):
            found = await self._store.record(turn_id)
            if found is None:
                raise
            record = found
        self._notifier.notify(turn_id)
        return record
