# src/rhosocial/llm_center/storage/quota.py

"""Quota policies: stored scopes, their administration and their resolution.

A stored policy names a scope tuple ``(issuer, subject, client_id)`` where a
``None`` dimension is a wildcard. Resolution is deterministic and documented:
the most specific *active* policy for the principal wins --

    exact (issuer, subject, client_id)
  > subject (issuer, subject, *)
  > client (issuer, *, client_id)
  > issuer-wide (issuer, *, *)
  > the global default from configuration (no row)

Equal specificity is impossible through the repository (one row per scope
tuple), but the resolver still breaks a legacy duplicate by ``priority`` and
then by the newest row, so a messy database cannot make it non-deterministic.
"""

from __future__ import annotations

from typing import Any, cast

from rhosocial.agentplane.errors import NotFound

from ..contracts.admin import (
    QuotaPolicyDisableInput,
    QuotaPolicyList,
    QuotaPolicyQuery,
    QuotaPolicyUpsertInput,
    QuotaPolicyView,
)
from ..contracts.principal import PrincipalKey
from ..contracts.quota import QuotaPolicy, QuotaPolicyScope, WindowKind
from ..models.records import AsyncQuotaPolicyRecord
from .module import LlmStorageModule
from .repositories import AsyncRepository


class AsyncQuotaPolicyRepository(AsyncRepository):
    """Stored quota policies: one row per scope tuple, upsert and disable."""

    def __init__(self, storage: LlmStorageModule) -> None:
        super().__init__(storage)

    @classmethod
    def view(cls, record: AsyncQuotaPolicyRecord) -> QuotaPolicyView:
        return QuotaPolicyView(
            id=int(record.id or 0),
            issuer=record.issuer,
            subject=record.subject,
            client_id=record.client_id,
            window_kind=cast(WindowKind, record.window_kind),
            limit_tokens=record.limit_tokens,
            priority=record.priority,
            is_active=record.is_active,
            created_at=AsyncRepository.as_utc(record.created_at),
        )

    @classmethod
    def scoped_query(cls, scope: QuotaPolicyScope) -> Any:
        """A query narrowed to exactly one scope tuple, NULLs included."""
        query = AsyncQuotaPolicyRecord.query().where(
            AsyncQuotaPolicyRecord.c.issuer == scope.issuer
        )
        if scope.subject is None:
            query = query.where(AsyncQuotaPolicyRecord.c.subject.is_null())
        else:
            query = query.where(AsyncQuotaPolicyRecord.c.subject == scope.subject)
        if scope.client_id is None:
            query = query.where(AsyncQuotaPolicyRecord.c.client_id.is_null())
        else:
            query = query.where(AsyncQuotaPolicyRecord.c.client_id == scope.client_id)
        return query

    async def find(self, scope: QuotaPolicyScope) -> AsyncQuotaPolicyRecord | None:
        """The one row of a scope tuple, active or not."""
        record = await self.locked(self.scoped_query(scope)).one()
        return cast(AsyncQuotaPolicyRecord | None, record)

    async def upsert(self, data: QuotaPolicyUpsertInput) -> QuotaPolicyView:
        """Create or update the policy of one scope tuple in one transaction."""
        scope = data.scope()
        try:
            async with self._storage.connection():
                async with AsyncQuotaPolicyRecord.transaction():
                    record = await self.find(scope)
                    if record is None:
                        record = AsyncQuotaPolicyRecord(
                            issuer=scope.issuer,
                            subject=scope.subject,
                            client_id=scope.client_id,
                        )
                    record.window_kind = data.window_kind
                    record.limit_tokens = data.limit_tokens
                    record.priority = data.priority
                    record.is_active = data.is_active
                    await record.save()
                    return self.view(record)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("quota policy storage unavailable", exc) from exc

    async def disable(self, data: QuotaPolicyDisableInput) -> QuotaPolicyView:
        """Deactivate the policy of a scope tuple; disabling twice is harmless."""
        scope = data.scope()
        try:
            async with self._storage.connection():
                async with AsyncQuotaPolicyRecord.transaction():
                    record = await self.find(scope)
                    if record is None:
                        raise NotFound(
                            "quota policy does not exist for this scope",
                            details=scope.model_dump(mode="json"),
                        )
                    if record.is_active:
                        record.is_active = False
                        await record.save()
                    return self.view(record)
        except NotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota policy storage unavailable", exc) from exc

    async def list(self, query: QuotaPolicyQuery) -> QuotaPolicyList:
        """Every matching policy row, deterministic order."""
        try:
            async with self._storage.connection():
                builder = AsyncQuotaPolicyRecord.query()
                if query.issuer is not None:
                    builder = builder.where(AsyncQuotaPolicyRecord.c.issuer == query.issuer)
                records = await builder.all()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota policy storage unavailable", exc) from exc
        selected = [record for record in records if query.include_inactive or record.is_active]
        selected.sort(
            key=lambda record: (
                record.issuer,
                record.subject or "",
                record.client_id or "",
                int(record.id or 0),
            )
        )
        return QuotaPolicyList(policies=tuple(self.view(record) for record in selected))

    async def active_for_issuer(self, issuer: str) -> tuple[AsyncQuotaPolicyRecord, ...]:
        """Active policy rows of one issuer; the resolver ranks them."""
        try:
            async with self._storage.connection():
                records = (
                    await AsyncQuotaPolicyRecord.query()
                    .where(AsyncQuotaPolicyRecord.c.issuer == issuer)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota policy storage unavailable", exc) from exc
        return tuple(record for record in records if record.is_active)


class QuotaPolicyResolver:
    """Pick the most specific active stored policy, else the configured default.

    Precedence (documented once, tested level by level): exact > subject >
    client > issuer-wide > default. Within one specificity the highest
    ``priority`` wins, then the newest row.
    """

    def __init__(
        self,
        repository: AsyncQuotaPolicyRepository,
        default: QuotaPolicy,
    ) -> None:
        self._repository = repository
        self._default = default

    @property
    def repository(self) -> AsyncQuotaPolicyRepository:
        return self._repository

    @property
    def default(self) -> QuotaPolicy:
        return self._default

    async def resolve(self, principal: PrincipalKey) -> QuotaPolicy:
        """The effective policy for one principal; never raises for "no row"."""
        records = await self._repository.active_for_issuer(principal.issuer)
        best: AsyncQuotaPolicyRecord | None = None
        best_key: tuple[int, int, int] | None = None
        for record in records:
            scope = QuotaPolicyScope(
                issuer=record.issuer,
                subject=record.subject,
                client_id=record.client_id,
            )
            rank = scope.specificity(principal)
            if rank == 0:
                continue
            key = (rank, record.priority, int(record.id or 0))
            if best_key is None or key > best_key:
                best, best_key = record, key
        if best is None:
            return self._default
        return QuotaPolicy(
            window_kind=cast(WindowKind, best.window_kind),
            window_tokens=best.limit_tokens,
        )
