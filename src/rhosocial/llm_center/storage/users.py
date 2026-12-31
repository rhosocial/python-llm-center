# src/rhosocial/llm_center/storage/users.py

"""Local user identity: JIT provisioning, lookup, disabling and its audit.

One row per opaque principal key ``(issuer, subject, principal_type)`` under a
database unique index. Provisioning is idempotent and race-safe: an in-process
lock serializes this repository's writers, and ``find_one_or_create`` recovers
a cross-process unique violation by returning the winner row. A disabled row
is returned as disabled and is never re-enabled by a later call -- enabling is
an operator decision this slice does not expose.

Rows carry no profile: only the principal key, the presenting client id, a
status and two timestamps. Every lifecycle change appends one audit row.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import cast

from ..contracts.identity import (
    LocalUserAuditAction,
    LocalUserListResponse,
    LocalUserStatus,
    LocalUserView,
)
from ..contracts.principal import PrincipalKey, PrincipalType
from ..models.records import AsyncLocalUserAuditRecord, AsyncLocalUserRecord
from .module import LlmStorageModule
from .repositories import AsyncRepository


class AsyncUserRepository(AsyncRepository):
    """JIT-provision local users, read and disable them, keep the audit trail."""

    ACTIVE = "active"
    DISABLED = "disabled"

    def __init__(self, storage: LlmStorageModule) -> None:
        super().__init__(storage)
        #: Serializes this process's provisioning and disabling; the database
        #: unique index remains the arbiter across processes.
        self._identity_lock = asyncio.Lock()

    @staticmethod
    def naive_utc(moment: datetime) -> datetime:
        """A moment as naive UTC, the form every stored timestamp uses."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def view(cls, record: AsyncLocalUserRecord) -> LocalUserView:
        """Project one stored row onto the public view (an identifier only)."""
        return LocalUserView(
            id=int(record.id or 0),
            issuer=record.issuer,
            subject=record.subject,
            principal_type=cast(PrincipalType, record.principal_type or "user"),
            client_id=record.client_id,
            status=cast(LocalUserStatus, record.status or cls.ACTIVE),
            created_at=AsyncRepository.as_utc(record.created_at),
            last_seen_at=AsyncRepository.as_utc(record.last_seen_at),
        )

    async def audit(
        self,
        record: AsyncLocalUserRecord,
        action: LocalUserAuditAction,
        actor: PrincipalKey | None,
        moment: datetime,
    ) -> None:
        """Append one lifecycle row: what happened, to whom, by which actor key."""
        await AsyncLocalUserAuditRecord(
            local_user_id=int(record.id or 0),
            action=action,
            actor_issuer=actor.issuer if actor is not None else "",
            actor_subject=actor.subject if actor is not None else "",
            actor_type=actor.principal_type if actor is not None else "user",
            created_at=moment,
        ).save()

    async def provision(
        self,
        principal: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> LocalUserView:
        """Return this principal's local user, creating it on first sight.

        Idempotent under concurrency: the unique key is the final arbiter and
        ``find_one_or_create`` recovers from a lost race. ``last_seen_at`` is
        touched on every call and the status is never changed here, so a
        disabled user stays disabled.
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._identity_lock:
            try:
                async with self._storage.connection():
                    async with AsyncLocalUserRecord.transaction():
                        found, created = await AsyncLocalUserRecord.find_one_or_create(
                            defaults={
                                "client_id": principal.client_id,
                                "status": self.ACTIVE,
                                "created_at": moment,
                                "last_seen_at": moment,
                            },
                            issuer=principal.issuer,
                            subject=principal.subject,
                            principal_type=principal.principal_type,
                        )
                        record = cast(AsyncLocalUserRecord, found)
                        if principal.client_id:
                            record.client_id = principal.client_id
                        record.last_seen_at = moment
                        await record.save()
                        await self.audit(
                            record,
                            "provisioned" if created else "seen",
                            principal,
                            moment,
                        )
                        return self.view(record)
            except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
                raise self.unavailable("local user storage unavailable", exc) from exc

    async def list_users(
        self,
        *,
        status: LocalUserStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> LocalUserListResponse:
        """One page of local users in stored id order, optionally one status."""
        try:
            async with self._storage.connection():
                count_query = AsyncLocalUserRecord.query()
                page_query = AsyncLocalUserRecord.query()
                if status is not None:
                    count_query = count_query.where(AsyncLocalUserRecord.c.status == status)
                    page_query = page_query.where(AsyncLocalUserRecord.c.status == status)
                total = await count_query.count()
                records = (
                    await page_query.order_by(AsyncLocalUserRecord.c.id)
                    .limit(limit)
                    .offset(offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("local user storage unavailable", exc) from exc
        return LocalUserListResponse(
            users=tuple(self.view(record) for record in records),
            limit=limit,
            offset=offset,
            total=int(total),
        )

    async def get(self, local_user_id: int) -> LocalUserView | None:
        """One local user by row id, or ``None`` when it does not exist."""
        try:
            async with self._storage.connection():
                record = await AsyncLocalUserRecord.find_one(
                    AsyncLocalUserRecord.c.id == local_user_id
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("local user storage unavailable", exc) from exc
        if record is None:
            return None
        return self.view(cast(AsyncLocalUserRecord, record))

    async def disable(
        self,
        local_user_id: int,
        *,
        actor: PrincipalKey | None = None,
        now: datetime | None = None,
    ) -> LocalUserView | None:
        """Disable one local user; ``None`` when it does not exist.

        Idempotent: an already disabled user keeps its state and gets no second
        audit row. This is the only transition that changes a status -- a later
        provision never reverses it.
        """
        moment = self.naive_utc(now or datetime.now(timezone.utc))
        async with self._identity_lock:
            try:
                async with self._storage.connection():
                    async with AsyncLocalUserRecord.transaction():
                        query = AsyncLocalUserRecord.query().where(
                            AsyncLocalUserRecord.c.id == local_user_id
                        )
                        found = await self.locked(query).one()
                        if found is None:
                            return None
                        record = cast(AsyncLocalUserRecord, found)
                        if record.status != self.DISABLED:
                            record.status = self.DISABLED
                            await record.save()
                            await self.audit(record, "disabled", actor, moment)
                        return self.view(record)
            except Exception as exc:  # noqa: BLE001
                raise self.unavailable("local user storage unavailable", exc) from exc
