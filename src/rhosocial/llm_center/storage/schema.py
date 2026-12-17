# src/rhosocial/llm_center/storage/schema.py

"""Schema provisioning and inspection for the ``llm`` operational state.

The models declare no schema of their own: a PostgreSQL deployment pins
``search_path=llm,public`` on the connection, so unqualified DDL lands in the
application schema while extension objects stay reachable in ``public``.
SQLite ignores the schema entirely, which is what makes the same models
testable locally.

Uniqueness is part of the design, not an optimization: one catalog entry per
``(model_id, revision)``, one price per version, one idempotency key per
principal, one ledger entry per idempotency key.
"""

from __future__ import annotations

from typing import Any

from rhosocial.agentplane.core.storage.base import SchemaState

from .records import (
    AsyncIdempotencyRecord,
    AsyncModelVersionRecord,
    AsyncPriceVersionRecord,
    AsyncProviderAccountRecord,
    AsyncQuotaWindowRecord,
    AsyncRequestRecord,
    AsyncSchemaMigrationRecord,
    AsyncUsageLedgerRecord,
)

#: PostgreSQL schema holding every operational table.
SCHEMA = "llm"


class LlmSchema:
    """Create, drop and inspect the tables this application owns."""

    SCHEMA = SCHEMA

    # The records are dynamic ActiveRecord classes; the seam is their shared methods.
    MODELS: tuple[Any, ...] = (
        AsyncProviderAccountRecord,
        AsyncModelVersionRecord,
        AsyncPriceVersionRecord,
        AsyncRequestRecord,
        AsyncUsageLedgerRecord,
        AsyncQuotaWindowRecord,
        AsyncIdempotencyRecord,
        AsyncSchemaMigrationRecord,
    )

    #: ``(table, index name, columns)`` -- enforced by the database, not by hope.
    UNIQUE_INDEXES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        (
            "llm_provider_accounts",
            "uq_llm_provider_accounts_provider",
            ("provider", "region"),
        ),
        (
            "llm_model_versions",
            "uq_llm_model_versions_model",
            ("model_id", "revision"),
        ),
        ("llm_price_versions", "uq_llm_price_versions_version", ("version",)),
        (
            "llm_idempotency_keys",
            "uq_llm_idempotency_keys_scope",
            (
                "principal_issuer",
                "principal_subject",
                "principal_type",
                "idempotency_key",
            ),
        ),
        (
            "llm_usage_ledger",
            "uq_llm_usage_ledger_idempotency",
            ("idempotency_key",),
        ),
        (
            "llm_quota_windows",
            "uq_llm_quota_windows_scope",
            (
                "principal_issuer",
                "principal_subject",
                "principal_type",
                "window_kind",
                "window_epoch",
            ),
        ),
    )

    #: ``(table, index name, columns)`` for the read paths.
    SECONDARY_INDEXES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("llm_requests", "ix_llm_requests_trace", ("trace_id",)),
        (
            "llm_requests",
            "ix_llm_requests_principal",
            ("principal_issuer", "principal_subject", "created_at"),
        ),
        ("llm_usage_ledger", "ix_llm_usage_ledger_request", ("request_id",)),
    )

    @classmethod
    def table_names(cls) -> tuple[str, ...]:
        """Every table this application owns, in declaration order."""
        return tuple(model.table_name() for model in cls.MODELS)

    @classmethod
    async def create_schema(cls, backend: Any) -> None:
        """Create the application schema (PostgreSQL only; SQLite has none)."""
        await backend.execute(f'CREATE SCHEMA IF NOT EXISTS "{cls.SCHEMA}"')

    @classmethod
    async def create_tables(cls, backend: Any) -> None:
        """Create every table from its model declaration."""
        for model in cls.MODELS:
            await model.create_table(backend=backend)

    @classmethod
    async def create_indexes(cls, backend: Any) -> None:
        """Create the unique and secondary indexes after the tables."""
        for table, name, columns in cls.UNIQUE_INDEXES:
            column_list = ", ".join(f'"{column}"' for column in columns)
            await backend.execute(
                f'CREATE UNIQUE INDEX IF NOT EXISTS "{name}" ON "{table}" ({column_list})'
            )
        for table, name, columns in cls.SECONDARY_INDEXES:
            column_list = ", ".join(f'"{column}"' for column in columns)
            await backend.execute(
                f'CREATE INDEX IF NOT EXISTS "{name}" ON "{table}" ({column_list})'
            )

    @classmethod
    async def create_all(cls, backend: Any, *, create_schema: bool = False) -> None:
        """Provision schema (optional), tables and indexes."""
        if create_schema:
            await cls.create_schema(backend)
        await cls.create_tables(backend)
        await cls.create_indexes(backend)

    @classmethod
    async def drop_all(cls, backend: Any) -> None:
        """Drop every table, indexes included, in reverse declaration order."""
        for model in reversed(cls.MODELS):
            await model.drop_table(if_exists=True, backend=backend)

    @classmethod
    async def inspect(cls, backend: Any, *, schema: str | None = None) -> SchemaState:
        """Snapshot which tables are missing; computed once at startup."""
        missing: list[str] = []
        for table in cls.table_names():
            if not await backend.introspector.table_exists(table, schema=schema):
                missing.append(table)
        return SchemaState(missing_tables=tuple(missing))
