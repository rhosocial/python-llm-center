# src/rhosocial/llm_center/storage/migrations.py

"""Versioned schema migrations for the ``llm`` operational state.

Each migration is one immutable step: the tables it declares, the indexes that
belong to them and the raw SQL it adds afterwards. The history table is the
only source of truth about what has been applied, so a migration must stay
append-only once deployed -- edit a new migration, never an applied one. (The
current v1 predates its first deployment, so it may still be amended.)

DDL in PostgreSQL is transactional; SQLite commits DDL eagerly, so a failed
migration there can leave a partially created step. Re-running is safe because
table creation is guarded by an existence check and index creation uses
``IF NOT EXISTS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .records import AsyncSchemaMigrationRecord
from .schema import Index, LlmSchema


@dataclass(frozen=True)
class Migration:
    """One append-only schema step."""

    version: int
    name: str
    tables: tuple[Any, ...] = ()
    indexes: tuple[Index, ...] = field(default_factory=tuple)
    statements: tuple[str, ...] = field(default_factory=tuple)


class LlmMigrator:
    """Apply pending migrations and record them in the history table."""

    MIGRATIONS: tuple[Migration, ...] = (
        Migration(
            version=1,
            name="initial operational state",
            tables=LlmSchema.BASE_MODELS,
            indexes=LlmSchema.BASE_INDEXES,
        ),
        Migration(
            version=2,
            name="governed content retention",
            tables=LlmSchema.CONTENT_MODELS,
            indexes=LlmSchema.CONTENT_INDEXES,
        ),
        # Version 3 belongs to the provider-registry line (provider protocol
        # and display name), which is not part of this branch. The history is
        # append-only per version, so this branch applies 1, 2 and 4; a
        # deployment that later merges the registry line applies 3 after.
        Migration(
            version=4,
            name="provider key versions and quota policies",
            tables=LlmSchema.POLICY_MODELS,
            indexes=LlmSchema.POLICY_INDEXES,
        ),
    )

    def __init__(self, backend: Any, *, schema: str | None = LlmSchema.SCHEMA) -> None:
        self._backend = backend
        self._schema = schema

    @property
    def backend(self) -> Any:
        return self._backend

    @property
    def schema(self) -> str | None:
        return self._schema

    def latest_version(self) -> int:
        return max(migration.version for migration in self.MIGRATIONS)

    async def ensure_history(self) -> None:
        """Create the history table when this database has never migrated."""
        record = AsyncSchemaMigrationRecord
        exists = await self._backend.introspector.table_exists(
            record.table_name(), schema=self._schema
        )
        if not exists:
            await record.create_table(backend=self._backend)
            # Our own DDL just invalidated the introspection snapshot.
            self._backend.introspector.clear_cache()

    async def applied_versions(self) -> set[int]:
        await self.ensure_history()
        rows = await AsyncSchemaMigrationRecord.query().all()
        return {int(row.version) for row in rows}

    def pending(self, applied: set[int]) -> tuple[Migration, ...]:
        return tuple(migration for migration in self.MIGRATIONS if migration.version not in applied)

    async def migrate(self) -> tuple[int, ...]:
        """Apply every pending migration in order; return the versions applied."""
        applied = await self.applied_versions()
        applied_now: list[int] = []
        for migration in self.pending(applied):
            await self.apply(migration)
            await AsyncSchemaMigrationRecord(
                version=migration.version,
                name=migration.name,
                applied_at=datetime.now(timezone.utc).replace(tzinfo=None),
            ).save()
            applied_now.append(migration.version)
        return tuple(applied_now)

    async def apply(self, migration: Migration) -> None:
        """Create the step's tables (if absent), then its indexes and statements."""
        for model in migration.tables:
            exists = await self._backend.introspector.table_exists(
                model.table_name(), schema=self._schema
            )
            if not exists:
                await model.create_table(backend=self._backend)
        self._backend.introspector.clear_cache()
        if migration.indexes:
            await LlmSchema.create_indexes(self._backend, migration.indexes)
        for statement in migration.statements:
            await self._backend.execute(statement)
