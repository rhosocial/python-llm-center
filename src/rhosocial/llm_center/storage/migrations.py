# src/rhosocial/llm_center/storage/migrations.py

"""Versioned schema migrations for the ``llm`` operational state.

Each migration is one immutable step: the tables it declares, the columns it
adds to already-created tables, the indexes that belong to them and the raw SQL
it adds afterwards. The history table is the only source of truth about what
has been applied, so a migration must stay append-only once deployed -- edit a
new migration, never an applied one. (The current v1 predates its first
deployment, so it may still be amended.)

Column additions are guarded by the backend introspector: a fresh database
creates its tables from the *current* model (which already declares the new
columns) and then runs every migration, so the same ``ALTER TABLE`` would fail
as a duplicate. The existence check makes the step a no-op on the fresh path
and a plain ``ALTER TABLE ... ADD COLUMN`` on an upgraded one.

DDL in PostgreSQL is transactional; SQLite commits DDL eagerly, so a failed
migration there can leave a partially created step. Re-running is safe because
table creation is guarded by an existence check, column addition by the
introspection check and index creation uses ``IF NOT EXISTS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .records import (
    AsyncPlaygroundAttachmentRecord,
    AsyncPlaygroundMessageRecord,
    AsyncPlaygroundSessionRecord,
    AsyncPlaygroundSessionToolRecord,
    AsyncProviderAccountRecord,
    AsyncRequestRecord,
    AsyncSchemaMigrationRecord,
)
from .schema import Index, LlmSchema


@dataclass(frozen=True)
class Migration:
    """One append-only schema step.

    ``columns`` entries are ``(table, column, SQL definition)`` triples: the
    definition is the exact DDL fragment after ``ADD COLUMN`` and must be
    portable across SQLite and PostgreSQL (for example
    ``VARCHAR(64) NOT NULL DEFAULT ''``).
    """

    version: int
    name: str
    tables: tuple[Any, ...] = ()
    indexes: tuple[Index, ...] = field(default_factory=tuple)
    columns: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)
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
        Migration(
            version=3,
            name="provider protocol and display name",
            columns=(
                (
                    AsyncProviderAccountRecord.table_name(),
                    "protocol",
                    "VARCHAR(64) NOT NULL DEFAULT 'openai_chat'",
                ),
                (
                    AsyncProviderAccountRecord.table_name(),
                    "display_name",
                    "VARCHAR(200) NOT NULL DEFAULT ''",
                ),
            ),
        ),
        Migration(
            version=4,
            name="provider key versions and quota policies",
            tables=LlmSchema.POLICY_MODELS,
            indexes=LlmSchema.POLICY_INDEXES,
        ),
        Migration(
            version=5,
            name="evaluation scores",
            tables=LlmSchema.EVAL_MODELS,
            indexes=LlmSchema.EVAL_INDEXES,
        ),
        Migration(
            version=6,
            name="request fallback count and created index",
            columns=(
                (
                    AsyncRequestRecord.table_name(),
                    "fallback_count",
                    "INTEGER NOT NULL DEFAULT 0",
                ),
            ),
            indexes=(
                (
                    AsyncRequestRecord.table_name(),
                    "ix_llm_requests_created",
                    ("created_at",),
                ),
            ),
        ),
        Migration(
            version=7,
            name="delegated access links and use audit",
            tables=LlmSchema.DELEGATION_MODELS,
            indexes=LlmSchema.DELEGATION_INDEXES,
        ),
        Migration(
            version=8,
            name="per-attempt facts for provider health",
            tables=LlmSchema.ATTEMPT_MODELS,
            indexes=LlmSchema.ATTEMPT_INDEXES,
        ),
        Migration(
            version=9,
            name="local users and call chain",
            tables=LlmSchema.USER_MODELS,
            indexes=LlmSchema.USER_INDEXES,
            columns=(
                (
                    AsyncRequestRecord.table_name(),
                    "local_user_id",
                    "INTEGER",
                ),
                (
                    AsyncRequestRecord.table_name(),
                    "caller_app_id",
                    "VARCHAR(200)",
                ),
                (
                    AsyncRequestRecord.table_name(),
                    "parent_request_id",
                    "VARCHAR(200)",
                ),
            ),
        ),
        Migration(
            version=10,
            name="stored settings, config audit and sessions",
            tables=LlmSchema.SETTINGS_MODELS,
            indexes=LlmSchema.SETTINGS_INDEXES,
        ),
        Migration(
            version=11,
            name="playground sessions and messages",
            tables=LlmSchema.PLAYGROUND_MODELS,
            indexes=LlmSchema.PLAYGROUND_INDEXES,
        ),
        Migration(
            version=12,
            name="playground message turn parameters",
            columns=(
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "provider",
                    "VARCHAR(200) NOT NULL DEFAULT ''",
                ),
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "reasoning_effort",
                    "VARCHAR(20) NOT NULL DEFAULT ''",
                ),
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "cached_tokens",
                    "INTEGER NOT NULL DEFAULT 0",
                ),
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "cost",
                    "VARCHAR(512) NOT NULL DEFAULT ''",
                ),
            ),
        ),
        Migration(
            version=13,
            name="playground message upstream model",
            columns=(
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "upstream_model",
                    "VARCHAR(200) NOT NULL DEFAULT ''",
                ),
            ),
        ),
        Migration(
            version=14,
            name="playground session mode",
            columns=(
                (
                    AsyncPlaygroundSessionRecord.table_name(),
                    "mode",
                    "VARCHAR(20) NOT NULL DEFAULT 'chat' "
                    "CHECK (\"mode\" IN ('chat', 'simulate'))",
                ),
            ),
        ),
        Migration(
            version=15,
            name="playground attachments",
            tables=(AsyncPlaygroundAttachmentRecord,),
            indexes=(
                (
                    "llm_playground_attachments",
                    "ix_llm_playground_attachments_session",
                    ("session_id",),
                ),
                (
                    "llm_playground_attachments",
                    "ix_llm_playground_attachments_owner",
                    ("created_by_issuer", "created_by_subject"),
                ),
            ),
        ),
        Migration(
            version=16,
            name="playground message context usage",
            columns=(
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "context_usage",
                    "JSONB",
                ),
            ),
        ),
        Migration(
            version=17,
            name="playground message pin",
            columns=(
                (
                    AsyncPlaygroundMessageRecord.table_name(),
                    "pinned",
                    "BOOLEAN NOT NULL DEFAULT FALSE",
                ),
            ),
        ),
        Migration(
            version=18,
            name="playground session tools",
            tables=(AsyncPlaygroundSessionToolRecord,),
            indexes=(
                (
                    "llm_playground_session_tools",
                    "uq_llm_playground_session_tools_selection",
                    ("session_id", "kind", "tool_id"),
                ),
                (
                    "llm_playground_session_tools",
                    "ix_llm_playground_session_tools_owner",
                    ("owner_issuer", "owner_subject"),
                ),
            ),
        ),
        Migration(
            version=19,
            name="playground session title source",
            columns=(
                (
                    AsyncPlaygroundSessionRecord.table_name(),
                    "title_source",
                    "VARCHAR(20) NOT NULL DEFAULT 'derived'",
                ),
            ),
        ),
        Migration(
            version=20,
            name="resumable playground turns and their event stream",
            tables=LlmSchema.PLAYGROUND_TURN_MODELS,
            indexes=LlmSchema.PLAYGROUND_TURN_INDEXES,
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
        """Create the step's tables (if absent), then its columns, indexes and statements."""
        for model in migration.tables:
            exists = await self._backend.introspector.table_exists(
                model.table_name(), schema=self._schema
            )
            if not exists:
                await model.create_table(backend=self._backend)
        self._backend.introspector.clear_cache()
        if await self.add_columns(migration.columns):
            # New columns may be indexed below; refresh the cached snapshot.
            self._backend.introspector.clear_cache()
        if migration.indexes:
            await LlmSchema.create_indexes(self._backend, migration.indexes)
        for statement in migration.statements:
            await self._backend.execute(statement)

    async def add_columns(self, columns: tuple[tuple[str, str, str], ...]) -> bool:
        """Add each column the table does not already have; return whether any DDL ran.

        A fresh database already has the columns because its tables were created
        from the current model, so every entry is skipped there. An existing
        database from an earlier version gets one ``ALTER TABLE`` per missing
        column.
        """
        known: dict[str, set[str]] = {}
        added = False
        for table, column, definition in columns:
            if table not in known:
                infos = await self._backend.introspector.list_columns(table, schema=self._schema)
                known[table] = {info.name for info in infos}
            if column in known[table]:
                continue
            await self._backend.execute(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {definition}')
            known[table].add(column)
            added = True
        return added
