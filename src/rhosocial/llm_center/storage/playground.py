# src/rhosocial/llm_center/storage/playground.py

"""Playground conversations: owner-scoped sessions and revision-locked appends.

A session belongs to one opaque principal ``(issuer, subject)`` and is only
ever read or written through that owner: a foreign id behaves exactly like a
missing one (``None`` / ``NotFound``), so a page is not an existence oracle.
Appends are the one concurrent mutation: the caller states the ``revision`` it
made its turn from, the repository locks the session row (``FOR UPDATE`` on
PostgreSQL), assigns the next message sequences and bumps the revision inside
one transaction. The loser of a race gets ``StateConflict``, never a silent
merge.

The in-process ``asyncio.Lock`` serializes this repository's writers, matching
the existing user repository: SQLite (the local test backend) has no row
locks, so the lock keeps the revision check deterministic there, while the
database row lock remains the cross-process arbiter on PostgreSQL.

Messages are deleted with their session in the same transaction instead of a
database ``ON DELETE CASCADE``: the same code then works on SQLite and
PostgreSQL, and the repository is the only writer of both tables.

Sessions are independent of ``llm_requests``: no foreign key ties a message to
a request row, so the request-copy TTL never touches a conversation. An owner
may delete a session at any time; an operator may purge archived ones older
than a cutoff (an optional TTL, deliberately not scheduled here).

A session also records its ``mode``: a live ``chat`` or one recorded
``simulate`` run of the scripted playground. The simulator therefore reuses
this repository -- a run is created with its messages in one transaction
(:meth:`AsyncPlaygroundRepository.create_run`) and is listed, replayed,
archived and deleted like any conversation.
"""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from rhosocial.agentplane.assist import (
    Clock,
    ReasoningPart,
    Role,
    SystemClock,
    TextPart,
    ToolResultPart,
    TurnAppend,
    TurnConflict,
    TurnEvent,
    TurnFinished,
    TurnLeaseExpired,
    TurnNotFound,
    TurnOpen,
    TurnRecord,
    TurnState,
)
from rhosocial.agentplane.assist.serialization import JsonShape
from rhosocial.agentplane.assist.turns import IsoInstant
from rhosocial.agentplane.errors import NotFound, StateConflict, ValidationError

from ..contracts.mcp import (
    PlaygroundSessionTool,
    PlaygroundSessionToolSet,
    PlaygroundToolKind,
    PlaygroundToolSelection,
)
from ..contracts.models import Cost
from ..contracts.playground import (
    PlaygroundAppended,
    PlaygroundAttachment,
    PlaygroundContextUsage,
    PlaygroundElision,
    PlaygroundMessage,
    PlaygroundMessageDraft,
    PlaygroundParts,
    PlaygroundSession,
    PlaygroundSessionCreate,
    PlaygroundSessionList,
    PlaygroundSessionMode,
    PlaygroundSessionPage,
    PlaygroundSessionQuery,
    PlaygroundSummaryUpdate,
    PlaygroundTitleSource,
    PlaygroundTitleUpdate,
    PlaygroundToolResultChange,
    PlaygroundToolResultDiscard,
    ReasoningEffort,
)
from ..contracts.principal import PrincipalKey
from ..models.records import (
    AsyncPlaygroundAttachmentRecord,
    AsyncPlaygroundMessageRecord,
    AsyncPlaygroundSessionRecord,
    AsyncPlaygroundSessionToolRecord,
    AsyncPlaygroundTurnEventRecord,
    AsyncPlaygroundTurnRecord,
)
from .media import AsyncLocalMediaStore
from .module import LlmStorageModule
from .repositories import AsyncRepository


class AsyncPlaygroundRepository(AsyncRepository):
    """Persist Playground sessions and messages under owner and revision rules."""

    #: Default title cap derived from the first user line.
    TITLE_CHARS = 80

    def __init__(
        self,
        storage: LlmStorageModule,
        *,
        media: AsyncLocalMediaStore | None = None,
    ) -> None:
        super().__init__(storage)
        #: Serializes this process's appends/archives/deletes; the database
        #: row lock remains the cross-process arbiter on PostgreSQL.
        self._write_lock = asyncio.Lock()
        #: The media store whose files attachment rows index; optional so a
        #: deployment without uploads keeps working (rows-only cleanup).
        self._media = media

    @property
    def media(self) -> AsyncLocalMediaStore | None:
        return self._media

    @classmethod
    def naive_utc(cls, moment: datetime) -> datetime:
        """A moment as naive UTC, the form every stored timestamp uses."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def session_view(cls, record: AsyncPlaygroundSessionRecord) -> PlaygroundSession:
        """Project one stored session row onto the domain model."""
        return PlaygroundSession(
            id=record.id,
            owner_issuer=record.owner_issuer,
            owner_subject=record.owner_subject,
            document_id=record.document_id,
            title=record.title,
            title_source=PlaygroundTitleSource(record.title_source or "derived"),
            model=record.model,
            mode=PlaygroundSessionMode(record.mode or PlaygroundSessionMode.CHAT.value),
            context_summary=record.context_summary,
            summarized_through=record.summarized_through,
            revision=int(record.revision or 0),
            created_at=cast(datetime, AsyncRepository.as_utc(record.created_at)),
            updated_at=cast(datetime, AsyncRepository.as_utc(record.updated_at)),
            archived_at=AsyncRepository.as_utc(record.archived_at),
        )

    @classmethod
    def message_view(cls, record: AsyncPlaygroundMessageRecord) -> PlaygroundMessage:
        """Project one stored message row onto the domain model."""
        return PlaygroundMessage(
            id=record.id,
            session_id=record.session_id,
            seq=record.seq,
            role=Role(record.role),
            parts=PlaygroundParts.decode(record.parts),
            model=record.model,
            provider=record.provider,
            upstream_model=record.upstream_model,
            reasoning_effort=(
                ReasoningEffort(record.reasoning_effort) if record.reasoning_effort else None
            ),
            cached_tokens=record.cached_tokens,
            cost=Cost.model_validate_json(record.cost) if record.cost else None,
            context_usage=(
                None
                if record.context_usage is None
                else PlaygroundContextUsage.from_json(record.context_usage)
            ),
            trace_id=record.trace_id,
            token_count=record.token_count,
            pinned=bool(record.pinned),
            created_at=cast(datetime, AsyncRepository.as_utc(record.created_at)),
        )

    @classmethod
    def owned_query(cls, session_id: str, owner: PrincipalKey) -> Any:
        """The owner-scoped session query shared by every read and write."""
        return (
            AsyncPlaygroundSessionRecord.query()
            .where(AsyncPlaygroundSessionRecord.c.id == session_id)
            .where(AsyncPlaygroundSessionRecord.c.owner_issuer == owner.issuer)
            .where(AsyncPlaygroundSessionRecord.c.owner_subject == owner.subject)
        )

    @classmethod
    def title_from(cls, drafts: Sequence[PlaygroundMessageDraft]) -> str:
        """A first title from the first user text, or empty."""
        for draft in drafts:
            if draft.role.value != "user":
                continue
            for part in draft.parts:
                if isinstance(part, (TextPart, ReasoningPart)) and part.text:
                    return " ".join(part.text.split())[: cls.TITLE_CHARS]
        return ""

    async def create(
        self,
        owner: PrincipalKey,
        data: PlaygroundSessionCreate,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Insert one empty session owned by *owner* and return it."""
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        record = self.session_record(owner, data, moment=moment)
        try:
            async with self._storage.connection():
                async with AsyncPlaygroundSessionRecord.transaction():
                    await record.save()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("playground storage unavailable", exc) from exc
        return self.session_view(record)

    @classmethod
    def session_record(
        cls,
        owner: PrincipalKey,
        data: PlaygroundSessionCreate,
        *,
        moment: datetime,
        title: str | None = None,
        revision: int = 0,
    ) -> AsyncPlaygroundSessionRecord:
        """The row of a new session; *title* overrides the submitted one.

        A new session's title is always the ``derived`` fallback -- even a
        title typed into the create form -- so the first exchange may still
        name it; only an explicit rename marks it ``user``.
        """
        return AsyncPlaygroundSessionRecord(
            id=str(uuid.uuid4()),
            owner_issuer=owner.issuer,
            owner_subject=owner.subject,
            document_id=data.document_id,
            title=data.title if title is None else title,
            title_source=PlaygroundTitleSource.DERIVED.value,
            model=data.model,
            mode=data.mode.value,
            context_summary="",
            summarized_through=None,
            revision=revision,
            created_at=moment,
            updated_at=moment,
            archived_at=None,
        )

    @classmethod
    def message_record(
        cls,
        session_id: str,
        seq: int,
        draft: PlaygroundMessageDraft,
        moment: datetime,
    ) -> AsyncPlaygroundMessageRecord:
        """One stored message row of *draft* at *seq*."""
        return AsyncPlaygroundMessageRecord(
            id=str(uuid.uuid4()),
            session_id=session_id,
            seq=seq,
            role=draft.role.value,
            parts=PlaygroundParts.encode(draft.parts),
            model=draft.model,
            provider=draft.provider,
            upstream_model=draft.upstream_model,
            reasoning_effort=draft.stored_reasoning_effort,
            cached_tokens=draft.cached_tokens,
            cost=draft.stored_cost,
            context_usage=draft.stored_context_usage,
            trace_id=draft.trace_id,
            token_count=draft.token_count,
            created_at=moment,
        )

    async def get(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> PlaygroundSession | None:
        """One session of *owner* by id; ``None`` for missing or foreign ids."""
        try:
            async with self._storage.connection():
                record = await self.owned_query(session_id, owner).one()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc
        if record is None:
            return None
        return self.session_view(cast(AsyncPlaygroundSessionRecord, record))

    async def page(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> PlaygroundSessionPage | None:
        """One owner session with all its messages; ``None`` when it is not theirs."""
        try:
            async with self._storage.connection():
                record = await self.owned_query(session_id, owner).one()
                if record is None:
                    return None
                message_records = (
                    await AsyncPlaygroundMessageRecord.query()
                    .where(AsyncPlaygroundMessageRecord.c.session_id == session_id)
                    .order_by((AsyncPlaygroundMessageRecord.c.seq, "ASC"))
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc
        return PlaygroundSessionPage(
            session=self.session_view(cast(AsyncPlaygroundSessionRecord, record)),
            messages=tuple(self.message_view(item) for item in message_records),
        )

    @classmethod
    def listing_query(cls, owner: PrincipalKey, query: PlaygroundSessionQuery) -> Any:
        """The filtered session query shared by one listing and its count."""
        builder = (
            AsyncPlaygroundSessionRecord.query()
            .where(AsyncPlaygroundSessionRecord.c.owner_issuer == owner.issuer)
            .where(AsyncPlaygroundSessionRecord.c.owner_subject == owner.subject)
        )
        if not query.include_archived:
            builder = builder.where(AsyncPlaygroundSessionRecord.c.archived_at.is_null())
        if query.mode is not None:
            builder = builder.where(AsyncPlaygroundSessionRecord.c.mode == query.mode.value)
        return builder

    async def list_sessions(
        self,
        owner: PrincipalKey,
        query: PlaygroundSessionQuery,
    ) -> PlaygroundSessionList:
        """One offset page of *owner*'s sessions, newest activity first."""
        try:
            async with self._storage.connection():
                total = await self.listing_query(owner, query).count()
                records = (
                    await self.listing_query(owner, query)
                    .order_by(
                        (AsyncPlaygroundSessionRecord.c.updated_at, "DESC"),
                        (AsyncPlaygroundSessionRecord.c.id, "DESC"),
                    )
                    .limit(query.limit)
                    .offset(query.offset)
                    .all()
                )
                counts = {
                    record.id: await AsyncPlaygroundMessageRecord.query()
                    .where(AsyncPlaygroundMessageRecord.c.session_id == record.id)
                    .count()
                    for record in records
                }
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc
        sessions = tuple(
            self.session_view(record).model_copy(update={"message_count": int(counts[record.id])})
            for record in records
        )
        return PlaygroundSessionList(
            sessions=sessions,
            limit=query.limit,
            offset=query.offset,
            total=int(total),
        )

    async def append(
        self,
        session_id: str,
        owner: PrincipalKey,
        expected_revision: int,
        drafts: Sequence[PlaygroundMessageDraft],
        *,
        now: datetime | None = None,
    ) -> PlaygroundAppended:
        """Append messages under the session's revision lock.

        The row is loaded owner-scoped and locked, the stated revision must be
        the current one, sequences continue after the last stored message and
        the revision is bumped once for the whole turn. An archived session is
        read-only and refused with ``conflict``.
        """
        if not drafts:
            raise ValueError("an append needs at least one message draft")
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        record = await self.locked(self.owned_query(session_id, owner)).one()
                        if record is None:
                            raise NotFound(
                                "playground session does not exist",
                                details={"session_id": session_id},
                            )
                        stored = cast(AsyncPlaygroundSessionRecord, record)
                        if stored.archived_at is not None:
                            raise StateConflict(
                                "playground session is archived",
                                details={"session_id": session_id, "state": "archived"},
                            )
                        current = int(stored.revision or 0)
                        if current != expected_revision:
                            raise StateConflict(
                                "playground session changed concurrently",
                                details={
                                    "session_id": session_id,
                                    "expected_revision": expected_revision,
                                    "actual_revision": current,
                                },
                            )
                        last = (
                            await AsyncPlaygroundMessageRecord.query()
                            .where(AsyncPlaygroundMessageRecord.c.session_id == session_id)
                            .order_by((AsyncPlaygroundMessageRecord.c.seq, "DESC"))
                            .limit(1)
                            .one()
                        )
                        seq = 0 if last is None else int(last.seq) + 1
                        saved: list[AsyncPlaygroundMessageRecord] = []
                        for draft in drafts:
                            message = self.message_record(session_id, seq, draft, moment)
                            await message.save()
                            saved.append(message)
                            seq += 1
                        stored.revision = current + 1
                        stored.updated_at = moment
                        if not stored.title:
                            stored.title = self.title_from(drafts)
                        await stored.save()
                        return PlaygroundAppended(
                            session=self.session_view(stored),
                            messages=tuple(self.message_view(item) for item in saved),
                        )
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def create_run(
        self,
        owner: PrincipalKey,
        data: PlaygroundSessionCreate,
        drafts: Sequence[PlaygroundMessageDraft],
        *,
        now: datetime | None = None,
    ) -> PlaygroundAppended:
        """Insert one session and its first messages in one transaction.

        This is the recorded-run unit of work: a simulation creates its
        session and stores the user message, the assistant parts (tool events
        included) and the errors together, so a failed write leaves no empty
        session behind. The session starts at revision 1 with the sequences
        assigned here; its title falls back to the first user line.
        """
        if not drafts:
            raise ValueError("a run needs at least one message draft")
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        record = self.session_record(
                            owner,
                            data,
                            moment=moment,
                            title=data.title or self.title_from(drafts),
                            revision=1,
                        )
                        await record.save()
                        saved: list[AsyncPlaygroundMessageRecord] = []
                        for seq, draft in enumerate(drafts):
                            message = self.message_record(record.id, seq, draft, moment)
                            await message.save()
                            saved.append(message)
                        return PlaygroundAppended(
                            session=self.session_view(record),
                            messages=tuple(self.message_view(item) for item in saved),
                        )
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def advance_summary(
        self,
        session_id: str,
        owner: PrincipalKey,
        update: PlaygroundSummaryUpdate,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Move the compressed prefix forward under the revision lock.

        ``summarized_through`` must be a message of this session and must not
        move backwards: the summary only ever covers more, never less.
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        record = await self.locked(self.owned_query(session_id, owner)).one()
                        if record is None:
                            raise NotFound(
                                "playground session does not exist",
                                details={"session_id": session_id},
                            )
                        stored = cast(AsyncPlaygroundSessionRecord, record)
                        current = int(stored.revision or 0)
                        if current != update.expected_revision:
                            raise StateConflict(
                                "playground session changed concurrently",
                                details={
                                    "session_id": session_id,
                                    "expected_revision": update.expected_revision,
                                    "actual_revision": current,
                                },
                            )
                        target = await AsyncPlaygroundMessageRecord.find_one(
                            AsyncPlaygroundMessageRecord.c.id == update.summarized_through
                        )
                        if target is None or target.session_id != session_id:
                            raise NotFound(
                                "message does not exist in this session",
                                details={"session_id": session_id},
                            )
                        if stored.summarized_through:
                            previous = await AsyncPlaygroundMessageRecord.find_one(
                                AsyncPlaygroundMessageRecord.c.id == stored.summarized_through
                            )
                            if previous is not None and int(target.seq) <= int(previous.seq):
                                raise StateConflict(
                                    "the summary cannot move backwards",
                                    details={"session_id": session_id},
                                )
                        stored.context_summary = update.summary
                        stored.summarized_through = update.summarized_through
                        stored.revision = current + 1
                        stored.updated_at = moment
                        await stored.save()
                        return self.session_view(stored)
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def update_title(
        self,
        session_id: str,
        owner: PrincipalKey,
        update: PlaygroundTitleUpdate,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Write one title under the owner and revision rules.

        A title is metadata, not an append: a stated ``expected_revision`` is
        checked (a concurrent append makes the write stale) but the revision
        itself is never bumped, like an archive or a pin. The stored source
        decides what may be overwritten -- a ``generated`` title only replaces
        a ``derived`` one, so a user's edit is never lost, while a user write
        always applies. A foreign session is ``NotFound`` and an archived one
        is read-only (``StateConflict``).
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        stored = await self.writable_session(session_id, owner)
                        current = int(stored.revision or 0)
                        if (
                            update.expected_revision is not None
                            and current != update.expected_revision
                        ):
                            raise StateConflict(
                                "playground session changed concurrently",
                                details={
                                    "session_id": session_id,
                                    "expected_revision": update.expected_revision,
                                    "actual_revision": current,
                                },
                            )
                        source = PlaygroundTitleSource(stored.title_source or "derived")
                        if (
                            update.source is PlaygroundTitleSource.GENERATED
                            and source is not PlaygroundTitleSource.DERIVED
                        ):
                            return self.session_view(stored)
                        stored.title = update.title
                        stored.title_source = update.source.value
                        stored.updated_at = moment
                        await stored.save()
                        return self.session_view(stored)
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def set_pinned(
        self,
        session_id: str,
        owner: PrincipalKey,
        message_id: str,
        pinned: bool,
        *,
        now: datetime | None = None,
    ) -> PlaygroundMessage:
        """Pin or unpin one message of an owner session.

        A pin is a flag, not an append: the session revision stays and only
        ``updated_at`` moves, like an archive. A foreign session or message is
        ``NotFound``; an archived session is read-only (``StateConflict``).
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        record = await self.locked(self.owned_query(session_id, owner)).one()
                        if record is None:
                            raise NotFound(
                                "playground session does not exist",
                                details={"session_id": session_id},
                            )
                        stored = cast(AsyncPlaygroundSessionRecord, record)
                        if stored.archived_at is not None:
                            raise StateConflict(
                                "playground session is archived",
                                details={"session_id": session_id, "state": "archived"},
                            )
                        message = await AsyncPlaygroundMessageRecord.find_one(
                            AsyncPlaygroundMessageRecord.c.id == message_id
                        )
                        if message is None or message.session_id != session_id:
                            raise NotFound(
                                "message does not exist in this session",
                                details={"session_id": session_id},
                            )
                        message.pinned = pinned
                        await message.save()
                        stored.updated_at = moment
                        await stored.save()
                        return self.message_view(message)
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def discard_tool_results(
        self,
        session_id: str,
        owner: PrincipalKey,
        discard: PlaygroundToolResultDiscard,
        *,
        now: datetime | None = None,
    ) -> PlaygroundToolResultChange:
        """Omit the bodies of the selected tool results, recording the originals.

        Only tool result parts are rewritten (see :class:`PlaygroundElision`);
        text, reasoning, tool calls and media stay byte-for-byte as stored.
        The whole change is one unit of work: the session is locked, every
        touched message is saved, and the revision advances once. An archived
        session is read-only and a foreign one is ``NotFound``.
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        stored = await self.writable_session(session_id, owner)
                        records = await self.session_messages(session_id)
                        targets = frozenset(
                            target.part.id
                            for target in discard.targets(
                                tuple(self.message_view(item) for item in records)
                            )
                        )
                        changed_ids: list[str] = []
                        changed = 0
                        for message in records:
                            parts, count = self.elided_parts(
                                PlaygroundParts.decode(message.parts), targets
                            )
                            if count == 0:
                                continue
                            message.parts = PlaygroundParts.encode(parts)
                            await message.save()
                            changed_ids.append(message.id)
                            changed += count
                        if changed:
                            stored.revision = int(stored.revision or 0) + 1
                            stored.updated_at = moment
                            await stored.save()
                        return PlaygroundToolResultChange(
                            session=self.session_view(stored),
                            changed_parts=changed,
                            message_ids=tuple(changed_ids),
                        )
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def restore_tool_results(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> PlaygroundToolResultChange:
        """Undo every elision of a session: restore the recorded original parts."""
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        stored = await self.writable_session(session_id, owner)
                        records = await self.session_messages(session_id)
                        changed_ids: list[str] = []
                        changed = 0
                        for message in records:
                            parts, count = self.restored_parts(
                                PlaygroundParts.decode(message.parts)
                            )
                            if count == 0:
                                continue
                            message.parts = PlaygroundParts.encode(parts)
                            await message.save()
                            changed_ids.append(message.id)
                            changed += count
                        if changed:
                            stored.revision = int(stored.revision or 0) + 1
                            stored.updated_at = moment
                            await stored.save()
                        return PlaygroundToolResultChange(
                            session=self.session_view(stored),
                            changed_parts=changed,
                            message_ids=tuple(changed_ids),
                        )
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    @classmethod
    def elided_parts(
        cls,
        parts: Sequence[Any],
        targets: frozenset[str],
    ) -> tuple[tuple[Any, ...], int]:
        """One message's parts with the targeted tool results elided."""
        rewritten: list[Any] = []
        changed = 0
        for part in parts:
            if isinstance(part, ToolResultPart) and part.id in targets:
                elided = PlaygroundElision.elide(part)
                if elided is not None:
                    rewritten.append(elided)
                    changed += 1
                    continue
            rewritten.append(part)
        return tuple(rewritten), changed

    @classmethod
    def restored_parts(cls, parts: Sequence[Any]) -> tuple[tuple[Any, ...], int]:
        """One message's parts with every recorded original restored."""
        rewritten: list[Any] = []
        changed = 0
        for part in parts:
            if isinstance(part, ToolResultPart):
                restored = PlaygroundElision.restore(part)
                if restored is not None:
                    rewritten.append(restored)
                    changed += 1
                    continue
            rewritten.append(part)
        return tuple(rewritten), changed

    async def writable_session(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> AsyncPlaygroundSessionRecord:
        """The locked, owner-scoped session of a write; foreign is ``NotFound``.

        The caller holds the transaction; an archived session is read-only.
        """
        record = await self.locked(self.owned_query(session_id, owner)).one()
        if record is None:
            raise NotFound(
                "playground session does not exist",
                details={"session_id": session_id},
            )
        stored = cast(AsyncPlaygroundSessionRecord, record)
        if stored.archived_at is not None:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        return stored

    @classmethod
    async def session_messages(cls, session_id: str) -> tuple[AsyncPlaygroundMessageRecord, ...]:
        """Every stored message of one session, oldest first."""
        records = (
            await AsyncPlaygroundMessageRecord.query()
            .where(AsyncPlaygroundMessageRecord.c.session_id == session_id)
            .order_by((AsyncPlaygroundMessageRecord.c.seq, "ASC"))
            .all()
        )
        return tuple(records)

    async def archive(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession | None:
        """Mark one owner session archived; ``None`` when it is not theirs.

        Idempotent: an already archived session keeps its first archived_at.
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        record = await self.locked(self.owned_query(session_id, owner)).one()
                        if record is None:
                            return None
                        stored = cast(AsyncPlaygroundSessionRecord, record)
                        if stored.archived_at is None:
                            stored.archived_at = moment
                            stored.updated_at = moment
                            await stored.save()
                        return self.session_view(stored)
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def delete(self, session_id: str, owner: PrincipalKey) -> bool:
        """Delete one owner session, its messages and its attachments.

        The rows go in one transaction; the media files behind the attachment
        rows are removed afterwards, best effort (an orphaned file is harmless,
        a missing one is the expected state after a manual delete).
        """
        async with self._write_lock:
            keys: list[str] = []
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        record = await self.locked(self.owned_query(session_id, owner)).one()
                        if record is None:
                            return False
                        keys = await self.delete_attachment_rows(session_id)
                        await self.delete_session_tool_rows(session_id)
                        await self.delete_turn_rows(session_id)
                        for message in (
                            await AsyncPlaygroundMessageRecord.query()
                            .where(AsyncPlaygroundMessageRecord.c.session_id == session_id)
                            .all()
                        ):
                            await message.delete()
                        await record.delete()
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc
            await self.release_media(keys)
            return True

    @classmethod
    async def delete_attachment_rows(cls, session_id: str) -> list[str]:
        """Delete the attachment rows of one session; their storage keys."""
        keys: list[str] = []
        for attachment in (
            await AsyncPlaygroundAttachmentRecord.query()
            .where(AsyncPlaygroundAttachmentRecord.c.session_id == session_id)
            .all()
        ):
            keys.append(attachment.storage_key)
            await attachment.delete()
        return keys

    @classmethod
    async def delete_session_tool_rows(cls, session_id: str) -> int:
        """Delete the enabled-tool rows of one session; the count."""
        rows = (
            await AsyncPlaygroundSessionToolRecord.query()
            .where(AsyncPlaygroundSessionToolRecord.c.session_id == session_id)
            .all()
        )
        for row in rows:
            await row.delete()
        return len(rows)

    @classmethod
    async def delete_turn_rows(cls, session_id: str) -> int:
        """Delete the resumable turns of one session and their event streams."""
        for event in (
            await AsyncPlaygroundTurnEventRecord.query()
            .where(AsyncPlaygroundTurnEventRecord.c.session_id == session_id)
            .all()
        ):
            await event.delete()
        turns = (
            await AsyncPlaygroundTurnRecord.query()
            .where(AsyncPlaygroundTurnRecord.c.session_id == session_id)
            .all()
        )
        for turn in turns:
            await turn.delete()
        return len(turns)

    async def release_media(self, keys: Sequence[str]) -> None:
        """Delete media files after their rows are gone; best effort."""
        if self._media is None:
            return
        for key in keys:
            try:
                await self._media.delete(key)
            except OSError:
                continue

    async def purge_expired(self, cutoff: datetime) -> int:
        """Delete sessions archived before *cutoff*; return the count.

        This is the optional Playground TTL: an operator calls it (or schedules
        it); the center itself never sweeps on a request path, and it is
        unrelated to the content-retention TTL of request copies. Attachment
        rows and their files go with the session; no other GC exists.
        """
        moment = self.naive_utc(cutoff)
        async with self._write_lock:
            keys: list[str] = []
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionRecord.transaction():
                        records = (
                            await AsyncPlaygroundSessionRecord.query()
                            .where(AsyncPlaygroundSessionRecord.c.archived_at.is_not_null())
                            .where(AsyncPlaygroundSessionRecord.c.archived_at <= moment)
                            .all()
                        )
                        for record in records:
                            keys.extend(await self.delete_attachment_rows(record.id))
                            await self.delete_session_tool_rows(record.id)
                            await self.delete_turn_rows(record.id)
                            for message in (
                                await AsyncPlaygroundMessageRecord.query()
                                .where(AsyncPlaygroundMessageRecord.c.session_id == record.id)
                                .all()
                            ):
                                await message.delete()
                            await record.delete()
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc
            await self.release_media(keys)
            return len(records)


class AsyncPlaygroundAttachmentRepository(AsyncRepository):
    """Persist stored-media metadata: owner-scoped rows, never bytes.

    The payload is one file in the deployment's media store, addressed by the
    row's ``storage_key``. A row is only read or deleted through its creator's
    opaque principal key, so a foreign id behaves exactly like a missing one.
    """

    @classmethod
    def view(cls, record: AsyncPlaygroundAttachmentRecord) -> PlaygroundAttachment:
        """Project one stored attachment row onto the domain model."""
        return PlaygroundAttachment(
            id=record.id,
            session_id=record.session_id,
            message_id=record.message_id,
            kind="image",
            mime=record.mime,
            byte_size=record.byte_size,
            sha256=record.sha256,
            storage_key=record.storage_key,
            alt=record.alt,
            created_by_issuer=record.created_by_issuer,
            created_by_subject=record.created_by_subject,
            created_at=cast(datetime, AsyncRepository.as_utc(record.created_at)),
        )

    @classmethod
    def owned_query(cls, attachment_id: str, owner: PrincipalKey) -> Any:
        """The owner-scoped attachment query shared by every read and delete."""
        return (
            AsyncPlaygroundAttachmentRecord.query()
            .where(AsyncPlaygroundAttachmentRecord.c.id == attachment_id)
            .where(AsyncPlaygroundAttachmentRecord.c.created_by_issuer == owner.issuer)
            .where(AsyncPlaygroundAttachmentRecord.c.created_by_subject == owner.subject)
        )

    async def create(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        mime: str,
        byte_size: int,
        sha256: str,
        storage_key: str,
        alt: str,
        message_id: str | None = None,
        now: datetime | None = None,
    ) -> PlaygroundAttachment:
        """Insert one attachment row for an already-stored payload."""
        moment = now or datetime.now(timezone.utc)
        if moment.tzinfo is not None:
            moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
        record = AsyncPlaygroundAttachmentRecord(
            id=str(uuid.uuid4()),
            session_id=session_id,
            message_id=message_id,
            kind="image",
            mime=mime,
            byte_size=byte_size,
            sha256=sha256,
            storage_key=storage_key,
            alt=alt,
            created_by_issuer=owner.issuer,
            created_by_subject=owner.subject,
            created_at=moment,
        )
        try:
            async with self._storage.connection():
                async with AsyncPlaygroundAttachmentRecord.transaction():
                    await record.save()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("playground storage unavailable", exc) from exc
        return self.view(record)

    async def get(
        self,
        attachment_id: str,
        owner: PrincipalKey,
    ) -> PlaygroundAttachment | None:
        """One attachment of *owner* by id; ``None`` for missing or foreign ids."""
        try:
            async with self._storage.connection():
                record = await self.owned_query(attachment_id, owner).one()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc
        if record is None:
            return None
        return self.view(cast(AsyncPlaygroundAttachmentRecord, record))

    async def list_for_session(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> tuple[PlaygroundAttachment, ...]:
        """Every attachment of one owner session, oldest first."""
        try:
            async with self._storage.connection():
                records = (
                    await AsyncPlaygroundAttachmentRecord.query()
                    .where(AsyncPlaygroundAttachmentRecord.c.session_id == session_id)
                    .where(AsyncPlaygroundAttachmentRecord.c.created_by_issuer == owner.issuer)
                    .where(AsyncPlaygroundAttachmentRecord.c.created_by_subject == owner.subject)
                    .order_by((AsyncPlaygroundAttachmentRecord.c.created_at, "ASC"))
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc
        return tuple(self.view(record) for record in records)

    async def delete(self, attachment_id: str, owner: PrincipalKey) -> bool:
        """Delete one owner attachment row; whether it existed.

        The media file is not touched here: the caller releases the returned
        row's ``storage_key`` after the row is gone.
        """
        try:
            async with self._storage.connection():
                async with AsyncPlaygroundAttachmentRecord.transaction():
                    record = await self.owned_query(attachment_id, owner).one()
                    if record is None:
                        return False
                    await record.delete()
                    return True
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc


class AsyncPlaygroundSessionToolRepository(AsyncRepository):
    """Persist which tools one Playground session enabled, owner-scoped.

    One row per ``(session, kind, tool_id)``: enabling a server twice keeps a
    single row, and replacing the selection is one transaction that locks the
    session, refuses an archived one and rewrites only the requested kind
    (skills enabled elsewhere survive an MCP save). A foreign session behaves
    exactly like a missing one.
    """

    def __init__(self, storage: LlmStorageModule) -> None:
        super().__init__(storage)
        #: Serializes this process's selection writes; the database row lock
        #: remains the cross-process arbiter on PostgreSQL.
        self._write_lock = asyncio.Lock()

    @classmethod
    def view(cls, record: AsyncPlaygroundSessionToolRecord) -> PlaygroundSessionTool:
        """Project one stored row onto the domain model."""
        return PlaygroundSessionTool(
            session_id=record.session_id,
            kind=PlaygroundToolKind(record.kind),
            tool_id=record.tool_id,
            created_at=cast(datetime, AsyncRepository.as_utc(record.created_at)),
        )

    @classmethod
    def owned_query(cls, session_id: str, owner: PrincipalKey) -> Any:
        """The owner-scoped selection query shared by every read."""
        return (
            AsyncPlaygroundSessionToolRecord.query()
            .where(AsyncPlaygroundSessionToolRecord.c.session_id == session_id)
            .where(AsyncPlaygroundSessionToolRecord.c.owner_issuer == owner.issuer)
            .where(AsyncPlaygroundSessionToolRecord.c.owner_subject == owner.subject)
        )

    async def owned_session(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> AsyncPlaygroundSessionRecord:
        """The locked, owner-scoped session of a write; foreign is ``NotFound``."""
        record = await self.locked(AsyncPlaygroundRepository.owned_query(session_id, owner)).one()
        if record is None:
            raise NotFound(
                "playground session does not exist",
                details={"session_id": session_id},
            )
        return cast(AsyncPlaygroundSessionRecord, record)

    async def list(self, session_id: str, owner: PrincipalKey) -> PlaygroundSessionToolSet:
        """Every tool enabled in one owner session, oldest first."""
        try:
            async with self._storage.connection():
                session = await AsyncPlaygroundRepository.owned_query(session_id, owner).one()
                if session is None:
                    raise NotFound(
                        "playground session does not exist",
                        details={"session_id": session_id},
                    )
                rows = (
                    await self.owned_query(session_id, owner)
                    .order_by(
                        (AsyncPlaygroundSessionToolRecord.c.created_at, "ASC"),
                        (AsyncPlaygroundSessionToolRecord.c.tool_id, "ASC"),
                    )
                    .all()
                )
        except NotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground storage unavailable", exc) from exc
        return PlaygroundSessionToolSet(
            session_id=session_id,
            tools=tuple(self.view(row) for row in rows),
        )

    async def enable(
        self,
        session_id: str,
        owner: PrincipalKey,
        selection: PlaygroundToolSelection,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSessionTool:
        """Enable one tool: an existing row is returned, never duplicated."""
        moment = AsyncPlaygroundRepository.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionToolRecord.transaction():
                        session = await self.owned_session(session_id, owner)
                        self.require_writable(session)
                        existing = await self.selection_query(session_id, owner, selection).one()
                        if existing is not None:
                            return self.view(existing)
                        record = self.tool_record(session_id, owner, selection, moment)
                        await record.save()
                        session.updated_at = moment
                        await session.save()
                        return self.view(record)
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def disable(
        self,
        session_id: str,
        owner: PrincipalKey,
        selection: PlaygroundToolSelection,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Disable one tool; whether a row existed."""
        moment = AsyncPlaygroundRepository.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionToolRecord.transaction():
                        session = await self.owned_session(session_id, owner)
                        self.require_writable(session)
                        record = await self.selection_query(session_id, owner, selection).one()
                        if record is None:
                            return False
                        await record.delete()
                        session.updated_at = moment
                        await session.save()
                        return True
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    async def replace(
        self,
        session_id: str,
        owner: PrincipalKey,
        kind: PlaygroundToolKind,
        tool_ids: Sequence[str],
        *,
        now: datetime | None = None,
    ) -> PlaygroundSessionToolSet:
        """Make *tool_ids* exactly the enabled set of one kind.

        The whole change is one unit of work under the session lock: rows no
        longer selected are deleted, newly selected ones inserted, and the
        returned set is what the session now has.
        """
        wanted = tuple(dict.fromkeys(tool_ids))
        moment = AsyncPlaygroundRepository.naive_utc(now or datetime.now(timezone.utc))
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundSessionToolRecord.transaction():
                        session = await self.owned_session(session_id, owner)
                        self.require_writable(session)
                        rows = (
                            await self.owned_query(session_id, owner)
                            .where(AsyncPlaygroundSessionToolRecord.c.kind == kind.value)
                            .order_by(
                                (AsyncPlaygroundSessionToolRecord.c.created_at, "ASC"),
                                (AsyncPlaygroundSessionToolRecord.c.tool_id, "ASC"),
                            )
                            .all()
                        )
                        kept: dict[str, PlaygroundSessionTool] = {}
                        for row in rows:
                            if row.tool_id in wanted:
                                kept[row.tool_id] = self.view(row)
                            else:
                                await row.delete()
                        for tool_id in wanted:
                            if tool_id in kept:
                                continue
                            record = self.tool_record(
                                session_id,
                                owner,
                                PlaygroundToolSelection(kind=kind, tool_id=tool_id),
                                moment,
                            )
                            await record.save()
                            kept[tool_id] = self.view(record)
                        session.updated_at = moment
                        await session.save()
                        current = (
                            await self.owned_query(session_id, owner)
                            .order_by(
                                (AsyncPlaygroundSessionToolRecord.c.created_at, "ASC"),
                                (AsyncPlaygroundSessionToolRecord.c.tool_id, "ASC"),
                            )
                            .all()
                        )
                        return PlaygroundSessionToolSet(
                            session_id=session_id,
                            tools=tuple(self.view(row) for row in current),
                        )
            except (NotFound, StateConflict):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground storage unavailable", exc) from exc

    @classmethod
    def selection_query(
        cls,
        session_id: str,
        owner: PrincipalKey,
        selection: PlaygroundToolSelection,
    ) -> Any:
        """One exact (session, kind, tool) row of an owner."""
        return (
            cls.owned_query(session_id, owner)
            .where(AsyncPlaygroundSessionToolRecord.c.kind == selection.kind.value)
            .where(AsyncPlaygroundSessionToolRecord.c.tool_id == selection.tool_id)
        )

    @classmethod
    def tool_record(
        cls,
        session_id: str,
        owner: PrincipalKey,
        selection: PlaygroundToolSelection,
        moment: datetime,
    ) -> AsyncPlaygroundSessionToolRecord:
        """The row of one newly enabled tool."""
        return AsyncPlaygroundSessionToolRecord(
            id=str(uuid.uuid4()),
            session_id=session_id,
            kind=selection.kind.value,
            tool_id=selection.tool_id,
            owner_issuer=owner.issuer,
            owner_subject=owner.subject,
            created_at=moment,
        )

    @classmethod
    def require_writable(cls, session: AsyncPlaygroundSessionRecord) -> None:
        """Refuse an archived session: its selection is read-only like its transcript."""
        if session.archived_at is not None:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session.id, "state": "archived"},
            )


class AsyncPlaygroundTurnStore(AsyncRepository):
    """The assist ``TurnStore`` port on the operational database (migration 20).

    A turn is one assistant run that outlives the connection that started it:
    its row holds the executor's opaque ``owner``, the lifecycle ``state``, the
    lease and the last stored event seq; its events live in
    ``llm_playground_turn_events``, one JSONB row per contiguous seq. The port's
    rules are enforced here in SQL, in one transaction per mutation under the
    row lock:

    - ``open`` assigns a random turn id, ``running``, ``last_seq == 0`` and a
      lease of the store's ``lease_seconds`` from its clock;
    - ``append`` stores the batch at the caller's ``expected_seq``, answers a
      verbatim replay with the unchanged record and raises ``TurnConflict``
      otherwise;
    - a terminal turn raises ``TurnFinished`` for appends, finishes and
      renewals, while reads still answer;
    - writes raise ``TurnLeaseExpired`` once the injected clock passed
      ``lease_expires_at``; ``renew`` extends a live lease only;
    - ``expire`` marks running turns whose lease passed as ``interrupted``.

    Timestamps are stored as naive UTC (the operational convention) and
    converted back to aware UTC on the way out. ``interrupt`` is the one
    addition beyond the port: a shutting-down executor must release its turns
    without pretending they failed or that the lease merely lapsed.
    """

    DEFAULT_LEASE_SECONDS = 60.0

    def __init__(
        self,
        storage: LlmStorageModule,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        clock: Clock | None = None,
    ) -> None:
        super().__init__(storage)
        self.require_lease_seconds(lease_seconds)
        self._lease_seconds = float(lease_seconds)
        self._clock = SystemClock() if clock is None else clock
        #: Serializes this process's turn mutations; the database row lock
        #: remains the cross-process arbiter on PostgreSQL.
        self._write_lock = asyncio.Lock()

    @property
    def lease_seconds(self) -> float:
        """The lease a newly opened turn gets, in seconds."""
        return self._lease_seconds

    @property
    def clock(self) -> Clock:
        return self._clock

    # ---- projections -------------------------------------------------------

    @classmethod
    def record_view(cls, row: AsyncPlaygroundTurnRecord) -> TurnRecord:
        """Project one stored turn row onto the assist contract."""
        return TurnRecord(
            turn_id=uuid.UUID(row.turn_id),
            session_id=uuid.UUID(row.session_id),
            owner=row.owner,
            state=TurnState(row.state),
            started_at=cast(datetime, AsyncRepository.as_utc(row.started_at)),
            updated_at=cast(datetime, AsyncRepository.as_utc(row.updated_at)),
            lease_expires_at=cast(datetime, AsyncRepository.as_utc(row.lease_expires_at)),
            last_seq=int(row.last_seq or 0),
        )

    @classmethod
    def event_view(cls, row: AsyncPlaygroundTurnEventRecord) -> TurnEvent:
        """Project one stored event row onto the assist contract."""
        return TurnEvent(
            turn_id=uuid.UUID(row.turn_id),
            seq=int(row.seq),
            event=dict(row.event),
            at=cast(datetime, AsyncRepository.as_utc(row.created_at)),
        )

    @classmethod
    def held_query(cls, turn_id: uuid.UUID) -> Any:
        """The one row of a turn, by its string primary key."""
        return AsyncPlaygroundTurnRecord.query().where(
            AsyncPlaygroundTurnRecord.c.turn_id == str(turn_id)
        )

    # ---- clock and lease rules ---------------------------------------------

    def now(self) -> datetime:
        """The injected clock as an aware UTC instant."""
        instant = self._clock.now(timezone.utc)
        if instant.tzinfo is None:
            return instant.replace(tzinfo=timezone.utc)
        return instant.astimezone(timezone.utc)

    @classmethod
    def stored(cls, moment: datetime) -> datetime:
        """A moment as naive UTC, the form every stored timestamp uses."""
        return AsyncPlaygroundRepository.naive_utc(moment)

    @staticmethod
    def require_lease_seconds(lease_seconds: float) -> None:
        """Refuse a lease that is not a positive finite number of seconds."""
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValidationError("lease_seconds must be a positive finite number")

    @classmethod
    def require_live_lease(cls, record: TurnRecord, now: datetime) -> None:
        """Refuse a write from an executor whose lease already lapsed."""
        if record.lease_expires_at <= now:
            raise TurnLeaseExpired(record.turn_id, lease_expires_at=record.lease_expires_at)

    @classmethod
    def require_running(cls, record: TurnRecord) -> None:
        """Refuse a write to a turn that already ended."""
        if record.state.terminal:
            raise TurnFinished(record.turn_id, record.state)

    # ---- the TurnStore port ------------------------------------------------

    async def open(self, request: TurnOpen) -> TurnRecord:
        """Insert one running turn with a fresh lease; the store assigns its id."""
        if not isinstance(request, TurnOpen):
            raise ValidationError(f"turn store opens TurnOpen, got {request!r}")
        now = self.now()
        row = AsyncPlaygroundTurnRecord(
            turn_id=str(uuid.uuid4()),
            session_id=str(request.session_id),
            owner=request.owner,
            state=TurnState.RUNNING.value,
            started_at=self.stored(now),
            updated_at=self.stored(now),
            lease_expires_at=self.stored(now + timedelta(seconds=self._lease_seconds)),
            last_seq=0,
        )
        try:
            async with self._storage.connection():
                async with AsyncPlaygroundTurnRecord.transaction():
                    await row.save()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("playground turn storage unavailable", exc) from exc
        return self.record_view(row)

    async def append(self, change: TurnAppend) -> TurnRecord:
        """Store one bounded batch at ``expected_seq`` under the turn lock."""
        if not isinstance(change, TurnAppend):
            raise ValidationError(f"turn store appends TurnAppend, got {change!r}")
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundTurnRecord.transaction():
                        row = await self.held(change.turn_id)
                        record = self.record_view(row)
                        self.require_running(record)
                        now = self.now()
                        self.require_live_lease(record, now)
                        current = record.last_seq
                        if change.expected_seq == current:
                            for offset, event in enumerate(change.events, start=1):
                                await AsyncPlaygroundTurnEventRecord(
                                    turn_id=row.turn_id,
                                    session_id=row.session_id,
                                    seq=current + offset,
                                    event=dict(event),
                                    created_at=self.stored(now),
                                ).save()
                            row.last_seq = current + len(change.events)
                            row.updated_at = self.stored(now)
                            await row.save()
                            return self.record_view(row)
                        if change.expected_seq < current and await self.replay(
                            row.session_id, change
                        ):
                            return record
                        raise TurnConflict(
                            change.turn_id,
                            expected_seq=change.expected_seq,
                            actual_seq=current,
                        )
            except (NotFound, StateConflict, ValidationError):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground turn storage unavailable", exc) from exc

    async def record(self, turn_id: uuid.UUID) -> TurnRecord | None:
        """One turn by id, or ``None`` when the id is unknown."""
        try:
            async with self._storage.connection():
                row = await self.held_query(turn_id).one()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground turn storage unavailable", exc) from exc
        if row is None:
            return None
        return self.record_view(cast(AsyncPlaygroundTurnRecord, row))

    async def for_session(
        self,
        session_id: str,
        *,
        limit: int = 50,
    ) -> tuple[TurnRecord, ...]:
        """The newest turns of one session, for the page and its cancel buttons."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValidationError("for_session limit must be positive")
        try:
            async with self._storage.connection():
                rows = (
                    await AsyncPlaygroundTurnRecord.query()
                    .where(AsyncPlaygroundTurnRecord.c.session_id == session_id)
                    .order_by(
                        (AsyncPlaygroundTurnRecord.c.started_at, "DESC"),
                        (AsyncPlaygroundTurnRecord.c.turn_id, "DESC"),
                    )
                    .limit(limit)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground turn storage unavailable", exc) from exc
        return tuple(self.record_view(row) for row in rows)

    async def events_after(
        self,
        turn_id: uuid.UUID,
        seq: int,
        *,
        limit: int,
    ) -> tuple[TurnEvent, ...]:
        """The resume read: stored events after *seq*, in order, at most *limit*."""
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValidationError("events_after seq must not be negative")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValidationError("events_after limit must be positive")
        try:
            async with self._storage.connection():
                row = await self.held_query(turn_id).one()
                if row is None:
                    raise TurnNotFound(turn_id)
                rows = (
                    await AsyncPlaygroundTurnEventRecord.query()
                    .where(AsyncPlaygroundTurnEventRecord.c.turn_id == str(turn_id))
                    .where(AsyncPlaygroundTurnEventRecord.c.seq > seq)
                    .order_by((AsyncPlaygroundTurnEventRecord.c.seq, "ASC"))
                    .limit(limit)
                    .all()
                )
        except TurnNotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("playground turn storage unavailable", exc) from exc
        return tuple(self.event_view(item) for item in rows)

    async def finish(
        self,
        turn_id: uuid.UUID,
        state: TurnState,
        *,
        expected_seq: int,
    ) -> TurnRecord:
        """Decide the turn's terminal state; same-state repeats are idempotent."""
        if not isinstance(state, TurnState):
            raise ValidationError(f"turn finish state must be a TurnState, got {state!r}")
        if state in (TurnState.RUNNING, TurnState.INTERRUPTED):
            raise ValidationError("turn finish takes completed, failed or cancelled")
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundTurnRecord.transaction():
                        row = await self.held(turn_id)
                        record = self.record_view(row)
                        if record.state.terminal:
                            if record.state is state:
                                return record
                            raise TurnFinished(turn_id, record.state)
                        now = self.now()
                        self.require_live_lease(record, now)
                        if expected_seq != record.last_seq:
                            raise TurnConflict(
                                turn_id,
                                expected_seq=expected_seq,
                                actual_seq=record.last_seq,
                            )
                        row.state = state.value
                        row.updated_at = self.stored(now)
                        await row.save()
                        return self.record_view(row)
            except (NotFound, StateConflict, ValidationError):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground turn storage unavailable", exc) from exc

    async def renew(self, turn_id: uuid.UUID, *, lease_seconds: float) -> TurnRecord:
        """Extend a live lease; it never resurrects an expired one."""
        self.require_lease_seconds(lease_seconds)
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundTurnRecord.transaction():
                        row = await self.held(turn_id)
                        record = self.record_view(row)
                        self.require_running(record)
                        now = self.now()
                        self.require_live_lease(record, now)
                        row.lease_expires_at = self.stored(
                            now + timedelta(seconds=float(lease_seconds))
                        )
                        await row.save()
                        return self.record_view(row)
            except (NotFound, StateConflict, ValidationError):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground turn storage unavailable", exc) from exc

    async def expire(self, now: datetime) -> tuple[TurnRecord, ...]:
        """The reaper: mark running turns whose lease passed as interrupted."""
        instant = IsoInstant.normalize(now, where="turn expiry")
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundTurnRecord.transaction():
                        rows = (
                            await AsyncPlaygroundTurnRecord.query()
                            .where(AsyncPlaygroundTurnRecord.c.state == TurnState.RUNNING.value)
                            .where(
                                AsyncPlaygroundTurnRecord.c.lease_expires_at <= self.stored(instant)
                            )
                            .all()
                        )
                        changed: list[TurnRecord] = []
                        for row in rows:
                            row.state = TurnState.INTERRUPTED.value
                            row.updated_at = self.stored(instant)
                            await row.save()
                            changed.append(self.record_view(row))
                        return tuple(sorted(changed, key=lambda item: str(item.turn_id)))
            except ValidationError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground turn storage unavailable", exc) from exc

    async def interrupt(
        self,
        turn_id: uuid.UUID,
        *,
        now: datetime | None = None,
    ) -> TurnRecord:
        """Mark a running turn interrupted on shutdown, regardless of its lease.

        This is the executor's release on the way down: the worker is gone, so
        the turn can neither complete nor fail, and the lease would otherwise
        keep it ``running`` (and its blocks locked) until it lapsed.
        """
        moment = self.now() if now is None else IsoInstant.normalize(now, where="turn interrupt")
        async with self._write_lock:
            try:
                async with self._storage.connection():
                    async with AsyncPlaygroundTurnRecord.transaction():
                        row = await self.held(turn_id)
                        record = self.record_view(row)
                        if record.state.terminal:
                            return record
                        row.state = TurnState.INTERRUPTED.value
                        row.updated_at = self.stored(moment)
                        await row.save()
                        return self.record_view(row)
            except (NotFound, StateConflict, ValidationError):
                raise
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("playground turn storage unavailable", exc) from exc

    # ---- internals ---------------------------------------------------------

    async def held(self, turn_id: uuid.UUID) -> AsyncPlaygroundTurnRecord:
        """The locked row of a turn; unknown ids are ``TurnNotFound``."""
        row = await self.locked(self.held_query(turn_id)).one()
        if row is None:
            raise TurnNotFound(turn_id)
        return cast(AsyncPlaygroundTurnRecord, row)

    @classmethod
    async def replay(cls, session_id: str, change: TurnAppend) -> bool:
        """Whether the batch is already stored verbatim at the same seqs."""
        start = change.expected_seq
        rows = (
            await AsyncPlaygroundTurnEventRecord.query()
            .where(AsyncPlaygroundTurnEventRecord.c.turn_id == str(change.turn_id))
            .where(AsyncPlaygroundTurnEventRecord.c.seq > start)
            .where(AsyncPlaygroundTurnEventRecord.c.seq <= start + len(change.events))
            .order_by((AsyncPlaygroundTurnEventRecord.c.seq, "ASC"))
            .all()
        )
        if len(rows) != len(change.events):
            return False
        for offset, (row, event) in enumerate(zip(rows, change.events, strict=True), start=1):
            if int(row.seq) != start + offset:
                return False
            if JsonShape.canonical(row.event) != JsonShape.canonical(event):
                return False
        return True
