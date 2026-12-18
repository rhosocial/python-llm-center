# src/rhosocial/llm_center/storage/module.py

"""The agentplane storage seam, backed by an activerecord connection pool.

One pool per process; one pooled connection per scope. The pool publishes the
acquired backend on a ``ContextVar`` that the record classes read, so
concurrent requests cannot overwrite each other's connection.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, cast

from rhosocial.activerecord.connection.pool import AsyncBackendPool, PoolConfig
from rhosocial.agentplane.core.connection.async_ import DEFAULT_ACQUIRE_TIMEOUT_SECONDS
from rhosocial.agentplane.core.storage.async_ import AsyncStorageModule
from rhosocial.agentplane.core.storage.base import SchemaState, TablePrefix

from .migrations import LlmMigrator
from .schema import LlmSchema


class LlmStorageModule(AsyncStorageModule):
    """PostgreSQL operational state behind the agentplane storage contract."""

    def __init__(
        self,
        pool: AsyncBackendPool,
        *,
        schema: str | None = LlmSchema.SCHEMA,
    ) -> None:
        self._pool = pool
        self._schema = schema
        self._schema_state = SchemaState(not_applicable=True)
        self.prefix = TablePrefix("llm_")

    @classmethod
    async def create(
        cls,
        backend_factory: Callable[[], Any],
        *,
        min_size: int = 1,
        max_size: int = 8,
        schema: str | None = LlmSchema.SCHEMA,
    ) -> LlmStorageModule:
        """Build the pool this process will use."""
        pool = await AsyncBackendPool.create(
            PoolConfig(
                min_size=min_size,
                max_size=max_size,
                backend_factory=backend_factory,
            )
        )
        return cls(pool, schema=schema)

    @property
    def pool(self) -> AsyncBackendPool:
        return self._pool

    @property
    def schema(self) -> str | None:
        return self._schema

    def connection(
        self, timeout: float = DEFAULT_ACQUIRE_TIMEOUT_SECONDS
    ) -> AbstractAsyncContextManager[Any]:
        """One pooled connection for the duration of a request or a unit of work."""
        return cast(AbstractAsyncContextManager[Any], self._pool.connection(timeout))

    async def ping(self, timeout_seconds: float = 2.0) -> bool:
        """Answer readiness with one bounded round trip."""
        try:
            await asyncio.wait_for(self._probe(), timeout_seconds)
        except Exception:  # noqa: BLE001 - readiness is a boolean, never a stack trace
            return False
        return True

    async def _probe(self) -> None:
        async with self._pool.connection() as backend:
            await backend.ping()

    def schema_state(self) -> SchemaState:
        """The last inspected schema snapshot (readiness uses it, never creates)."""
        return self._schema_state

    async def inspect_schema(self) -> SchemaState:
        """Check once at startup which tables are missing."""
        async with self._pool.connection() as backend:
            self._schema_state = await LlmSchema.inspect(backend, schema=self._schema)
        return self._schema_state

    async def provision(self, *, create_schema: bool = False) -> None:
        """Create tables and indexes; a deployment step, never a request path."""
        async with self._pool.connection() as backend:
            await LlmSchema.create_all(backend, create_schema=create_schema)
            await LlmSchema.ensure_content_partitions(backend)
            backend.introspector.clear_cache()

    async def migrate(self) -> tuple[int, ...]:
        """Apply pending migrations and refresh the schema snapshot."""
        async with self._pool.connection() as backend:
            applied = await LlmMigrator(backend, schema=self._schema).migrate()
            await LlmSchema.ensure_content_partitions(backend)
            self._schema_state = await LlmSchema.inspect(backend, schema=self._schema)
        return applied

    async def ensure_content_partitions(self, *, months_ahead: int = 1) -> tuple[str, ...]:
        """Pre-create the monthly content partitions around today (PostgreSQL)."""
        async with self._pool.connection() as backend:
            return await LlmSchema.ensure_content_partitions(backend, months_ahead=months_ahead)

    async def drop_expired_content_partitions(self, cutoff: datetime) -> tuple[str, ...]:
        """Drop month partitions entirely older than ``cutoff`` (PostgreSQL)."""
        async with self._pool.connection() as backend:
            return await LlmSchema.drop_expired_content_partitions(backend, cutoff=cutoff)

    async def migration_versions(self) -> set[int]:
        """Versions already recorded in this database's history table."""
        async with self._pool.connection() as backend:
            return await LlmMigrator(backend, schema=self._schema).applied_versions()

    async def drop(self) -> None:
        """Drop every table; tests and deliberate teardown only."""
        async with self._pool.connection() as backend:
            await LlmSchema.drop_all(backend)

    async def close(self) -> None:
        """Close the pool and every connection in it."""
        if not self._pool.is_closed:
            await self._pool.close()
