# src/rhosocial/llm_center/storage/schema.py

"""Schema provisioning and inspection for the ``llm`` operational state.

The models declare no schema of their own: a PostgreSQL deployment pins
``search_path=llm,public`` on the connection, so unqualified DDL lands in the
application schema while extension objects stay reachable in ``public``.
SQLite ignores the schema entirely, which is what makes the same models
testable locally.

Tables are grouped by the migration that introduced them: ``BASE_MODELS`` is
the operational state (migration 1) and ``CONTENT_MODELS`` the optional
governed content retention (migration 2). ``MODELS`` is the union used by
bootstrap and tests.

Uniqueness is part of the design, not an optimization: one catalog entry per
``(model_id, revision)``, one price per version, one idempotency key per
principal, one content payload per request and kind.
"""

from __future__ import annotations

from typing import Any

from rhosocial.agentplane.core.storage.base import SchemaState

from .records import (
    AsyncContentAuditRecord,
    AsyncContentRecord,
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

Index = tuple[str, str, tuple[str, ...]]


class LlmSchema:
    """Create, drop and inspect the tables this application owns."""

    SCHEMA = SCHEMA

    #: Migration 1: the operational state.
    BASE_MODELS: tuple[Any, ...] = (
        AsyncProviderAccountRecord,
        AsyncModelVersionRecord,
        AsyncPriceVersionRecord,
        AsyncRequestRecord,
        AsyncUsageLedgerRecord,
        AsyncQuotaWindowRecord,
        AsyncIdempotencyRecord,
        AsyncSchemaMigrationRecord,
    )

    #: Migration 2: governed content retention (off by default).
    CONTENT_MODELS: tuple[Any, ...] = (
        AsyncContentRecord,
        AsyncContentAuditRecord,
    )

    MODELS: tuple[Any, ...] = BASE_MODELS + CONTENT_MODELS

    #: ``(table, index name, columns)`` -- enforced by the database, not by hope.
    BASE_UNIQUE_INDEXES: tuple[Index, ...] = (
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

    BASE_SECONDARY_INDEXES: tuple[Index, ...] = (
        ("llm_requests", "ix_llm_requests_trace", ("trace_id",)),
        (
            "llm_requests",
            "ix_llm_requests_principal",
            ("principal_issuer", "principal_subject", "created_at"),
        ),
        ("llm_usage_ledger", "ix_llm_usage_ledger_request", ("request_id",)),
    )

    CONTENT_UNIQUE_INDEXES: tuple[Index, ...] = (
        (
            "llm_content_records",
            "uq_llm_content_records_request",
            ("request_id", "content_kind"),
        ),
    )

    CONTENT_SECONDARY_INDEXES: tuple[Index, ...] = (
        (
            "llm_content_records",
            "ix_llm_content_records_principal",
            ("principal_issuer", "principal_subject", "principal_type", "created_at"),
        ),
        ("llm_content_records", "ix_llm_content_records_expiry", ("expires_at",)),
        (
            "llm_content_audit",
            "ix_llm_content_audit_request",
            ("request_id", "created_at"),
        ),
    )

    BASE_INDEXES: tuple[Index, ...] = BASE_UNIQUE_INDEXES + BASE_SECONDARY_INDEXES
    CONTENT_INDEXES: tuple[Index, ...] = CONTENT_UNIQUE_INDEXES + CONTENT_SECONDARY_INDEXES
    UNIQUE_INDEXES: tuple[Index, ...] = BASE_UNIQUE_INDEXES + CONTENT_UNIQUE_INDEXES
    SECONDARY_INDEXES: tuple[Index, ...] = BASE_SECONDARY_INDEXES + CONTENT_SECONDARY_INDEXES

    @classmethod
    def table_names(cls) -> tuple[str, ...]:
        """Every table this application owns, in declaration order."""
        return tuple(model.table_name() for model in cls.MODELS)

    @classmethod
    def base_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.BASE_MODELS)

    @classmethod
    def content_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.CONTENT_MODELS)

    @classmethod
    async def create_schema(cls, backend: Any, schema: str | None = None) -> None:
        """Create the application schema (PostgreSQL only; SQLite has none)."""
        target = schema or cls.SCHEMA
        await backend.execute(f'CREATE SCHEMA IF NOT EXISTS "{target}"')

    @classmethod
    async def create_tables(
        cls,
        backend: Any,
        models: tuple[Any, ...] | None = None,
    ) -> None:
        """Create each requested table from its model declaration."""
        for model in models if models is not None else cls.MODELS:
            await model.create_table(backend=backend)

    @classmethod
    async def create_indexes(
        cls,
        backend: Any,
        indexes: tuple[Index, ...] | None = None,
    ) -> None:
        """Create the requested indexes (all of them by default)."""
        selected = indexes if indexes is not None else cls.BASE_INDEXES + cls.CONTENT_INDEXES
        unique = {entry[:2] for entry in cls.UNIQUE_INDEXES}
        for table, name, columns in selected:
            column_list = ", ".join(f'"{column}"' for column in columns)
            keyword = "UNIQUE INDEX" if (table, name) in unique else "INDEX"
            await backend.execute(
                f'CREATE {keyword} IF NOT EXISTS "{name}" ON "{table}" ({column_list})'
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
