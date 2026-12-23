# src/rhosocial/llm_center/storage/schema.py

"""Schema provisioning and inspection for the ``llm`` operational state.

The models declare no schema of their own: a PostgreSQL deployment pins
``search_path=llm,public`` on the connection, so unqualified DDL lands in the
application schema while extension objects stay reachable in ``public``.
SQLite ignores the schema entirely, which is what makes the same models
testable locally.

Tables are grouped by the migration that introduced them: ``BASE_MODELS`` is
the operational state (migration 1), ``CONTENT_MODELS`` the optional governed
content retention (migration 2), ``POLICY_MODELS`` the provider key versions
and quota policies (migration 4), ``EVAL_MODELS`` the evaluation scores
(migration 5), ``DELEGATION_MODELS`` the delegated access links and their
use audit (migration 7), ``ATTEMPT_MODELS`` the per-attempt facts behind
provider health (migration 8), ``USER_MODELS`` the local users with their
lifecycle audit (migration 9), ``SETTINGS_MODELS`` the stored deployment
settings, their audit trail and the CLI-started configuration sessions
(migration 10) and ``PLAYGROUND_MODELS`` the Playground conversations with
their typed messages (migration 11). ``MODELS`` is the union used by bootstrap
and tests.

Uniqueness is part of the design, not an optimization: one catalog entry per
``(model_id, revision)``, one price per version, one idempotency key per
principal, one content payload per request and kind.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from rhosocial.agentplane.core.storage.base import SchemaState

from .records import (
    AsyncConfigAuditRecord,
    AsyncConfigSessionRecord,
    AsyncContentAuditRecord,
    AsyncContentRecord,
    AsyncDelegatedLinkRecord,
    AsyncDelegatedUseRecord,
    AsyncEvalScoreRecord,
    AsyncIdempotencyRecord,
    AsyncLocalUserAuditRecord,
    AsyncLocalUserRecord,
    AsyncModelVersionRecord,
    AsyncPlaygroundAttachmentRecord,
    AsyncPlaygroundMessageRecord,
    AsyncPlaygroundSessionRecord,
    AsyncPlaygroundSessionToolRecord,
    AsyncPlaygroundTurnEventRecord,
    AsyncPlaygroundTurnRecord,
    AsyncPriceVersionRecord,
    AsyncProviderAccountRecord,
    AsyncProviderKeyVersionRecord,
    AsyncQuotaPolicyRecord,
    AsyncQuotaWindowRecord,
    AsyncRequestAttemptRecord,
    AsyncRequestRecord,
    AsyncSchemaMigrationRecord,
    AsyncSystemSettingRecord,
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

    #: Migration 4: provider key versions and quota policies.
    POLICY_MODELS: tuple[Any, ...] = (
        AsyncProviderKeyVersionRecord,
        AsyncQuotaPolicyRecord,
    )

    #: Migration 5: evaluation scores (quality feedback, no content).
    EVAL_MODELS: tuple[Any, ...] = (AsyncEvalScoreRecord,)

    #: Migration 7: delegated access links (hash only) and their use audit.
    DELEGATION_MODELS: tuple[Any, ...] = (
        AsyncDelegatedLinkRecord,
        AsyncDelegatedUseRecord,
    )

    #: Migration 8: per-attempt facts behind provider health.
    ATTEMPT_MODELS: tuple[Any, ...] = (AsyncRequestAttemptRecord,)

    #: Migration 9: local users (opaque identifiers) and their lifecycle audit.
    USER_MODELS: tuple[Any, ...] = (
        AsyncLocalUserRecord,
        AsyncLocalUserAuditRecord,
    )

    #: Migration 10: stored settings, their audit log and configuration sessions.
    SETTINGS_MODELS: tuple[Any, ...] = (
        AsyncSystemSettingRecord,
        AsyncConfigAuditRecord,
        AsyncConfigSessionRecord,
    )

    #: Migration 11: Playground conversations and their typed messages;
    #: migration 15 adds the media attachments (metadata + storage key only)
    #: and migration 18 the per-session tool selections.
    PLAYGROUND_MODELS: tuple[Any, ...] = (
        AsyncPlaygroundSessionRecord,
        AsyncPlaygroundMessageRecord,
        AsyncPlaygroundAttachmentRecord,
        AsyncPlaygroundSessionToolRecord,
    )

    #: Migration 20: resumable turns and their stored event streams.
    PLAYGROUND_TURN_MODELS: tuple[Any, ...] = (
        AsyncPlaygroundTurnRecord,
        AsyncPlaygroundTurnEventRecord,
    )

    MODELS: tuple[Any, ...] = (
        BASE_MODELS
        + CONTENT_MODELS
        + POLICY_MODELS
        + EVAL_MODELS
        + DELEGATION_MODELS
        + ATTEMPT_MODELS
        + USER_MODELS
        + SETTINGS_MODELS
        + PLAYGROUND_MODELS
        + PLAYGROUND_TURN_MODELS
    )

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
        ("llm_requests", "ix_llm_requests_created", ("created_at",)),
        ("llm_usage_ledger", "ix_llm_usage_ledger_request", ("request_id",)),
    )

    CONTENT_UNIQUE_INDEXES: tuple[Index, ...] = (
        (
            "llm_content_records",
            "uq_llm_content_records_request",
            # The partition key must be part of every unique index on a
            # partitioned table; business uniqueness stays application-level.
            ("request_id", "content_kind", "created_at"),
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

    POLICY_UNIQUE_INDEXES: tuple[Index, ...] = (
        (
            "llm_provider_key_versions",
            "uq_llm_provider_key_versions_account",
            ("account_id", "key_version"),
        ),
        (
            "llm_quota_policies",
            "uq_llm_quota_policies_scope",
            # NULLs are distinct in a SQL unique index, so wildcard rows are
            # additionally guarded by the repository; this covers named scopes.
            ("issuer", "subject", "client_id"),
        ),
    )

    POLICY_SECONDARY_INDEXES: tuple[Index, ...] = (
        (
            "llm_provider_key_versions",
            "ix_llm_provider_key_versions_account",
            ("account_id", "status", "weight"),
        ),
        (
            "llm_quota_policies",
            "ix_llm_quota_policies_issuer",
            ("issuer", "is_active"),
        ),
    )

    BASE_INDEXES: tuple[Index, ...] = BASE_UNIQUE_INDEXES + BASE_SECONDARY_INDEXES
    CONTENT_INDEXES: tuple[Index, ...] = CONTENT_UNIQUE_INDEXES + CONTENT_SECONDARY_INDEXES
    POLICY_INDEXES: tuple[Index, ...] = POLICY_UNIQUE_INDEXES + POLICY_SECONDARY_INDEXES
    EVAL_INDEXES: tuple[Index, ...] = (
        (
            "llm_eval_scores",
            "ix_llm_eval_scores_request",
            ("request_id", "created_at"),
        ),
        (
            "llm_eval_scores",
            "ix_llm_eval_scores_metric",
            ("metric_name", "source", "created_at"),
        ),
    )

    DELEGATION_UNIQUE_INDEXES: tuple[Index, ...] = (
        (
            "llm_delegated_links",
            "uq_llm_delegated_links_token",
            ("token_hash",),
        ),
    )

    DELEGATION_SECONDARY_INDEXES: tuple[Index, ...] = (
        (
            "llm_delegated_links",
            "ix_llm_delegated_links_principal",
            ("principal_issuer", "principal_subject", "created_at"),
        ),
        (
            "llm_delegated_uses",
            "ix_llm_delegated_uses_link",
            ("link_id", "created_at"),
        ),
    )

    DELEGATION_INDEXES: tuple[Index, ...] = DELEGATION_UNIQUE_INDEXES + DELEGATION_SECONDARY_INDEXES

    #: Migration 8: one attempt row per request attempt, grouped by provider.
    ATTEMPT_INDEXES: tuple[Index, ...] = (
        (
            "llm_request_attempts",
            "ix_llm_request_attempts_request",
            ("request_id",),
        ),
        (
            "llm_request_attempts",
            "ix_llm_request_attempts_provider",
            ("provider", "protocol", "created_at"),
        ),
    )

    #: Migration 9: one local user per opaque principal key; audit by user.
    USER_UNIQUE_INDEXES: tuple[Index, ...] = (
        (
            "llm_users",
            "uq_llm_users_identity",
            ("issuer", "subject", "principal_type"),
        ),
    )

    USER_SECONDARY_INDEXES: tuple[Index, ...] = (
        (
            "llm_user_audit",
            "ix_llm_user_audit_user",
            ("local_user_id", "created_at"),
        ),
        (
            "llm_users",
            "ix_llm_users_status",
            ("status", "last_seen_at"),
        ),
    )

    USER_INDEXES: tuple[Index, ...] = USER_UNIQUE_INDEXES + USER_SECONDARY_INDEXES

    #: Migration 10: the audit trail over settings and configuration sessions.
    SETTINGS_INDEXES: tuple[Index, ...] = (
        (
            "llm_config_audit",
            "ix_llm_config_audit_created",
            ("created_at",),
        ),
        (
            "llm_config_audit",
            "ix_llm_config_audit_key",
            ("setting_key", "created_at"),
        ),
        (
            "llm_config_sessions",
            "ix_llm_config_sessions_expiry",
            ("expires_at",),
        ),
    )

    #: Migration 11: one sequence per message in a session, owner listings.
    PLAYGROUND_UNIQUE_INDEXES: tuple[Index, ...] = (
        (
            "llm_playground_messages",
            "uq_llm_playground_messages_seq",
            ("session_id", "seq"),
        ),
        (
            "llm_playground_session_tools",
            "uq_llm_playground_session_tools_selection",
            ("session_id", "kind", "tool_id"),
        ),
    )

    PLAYGROUND_SECONDARY_INDEXES: tuple[Index, ...] = (
        (
            "llm_playground_sessions",
            "ix_llm_playground_sessions_owner",
            ("owner_issuer", "owner_subject", "updated_at"),
        ),
        (
            "llm_playground_sessions",
            "ix_llm_playground_sessions_archived",
            ("archived_at",),
        ),
        (
            "llm_playground_messages",
            "ix_llm_playground_messages_session",
            ("session_id", "seq"),
        ),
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
        (
            "llm_playground_session_tools",
            "ix_llm_playground_session_tools_owner",
            ("owner_issuer", "owner_subject"),
        ),
    )

    PLAYGROUND_INDEXES: tuple[Index, ...] = PLAYGROUND_UNIQUE_INDEXES + PLAYGROUND_SECONDARY_INDEXES

    #: Migration 20: turns are read by session (the page) and by lease (reaper).
    PLAYGROUND_TURN_INDEXES: tuple[Index, ...] = (
        (
            "llm_playground_turns",
            "ix_llm_playground_turns_session",
            ("session_id", "started_at"),
        ),
        (
            "llm_playground_turns",
            "ix_llm_playground_turns_lease",
            ("state", "lease_expires_at"),
        ),
        (
            "llm_playground_turn_events",
            "ix_llm_playground_turn_events_session",
            ("session_id", "turn_id", "seq"),
        ),
    )

    UNIQUE_INDEXES: tuple[Index, ...] = (
        BASE_UNIQUE_INDEXES
        + CONTENT_UNIQUE_INDEXES
        + POLICY_UNIQUE_INDEXES
        + DELEGATION_UNIQUE_INDEXES
        + USER_UNIQUE_INDEXES
        + PLAYGROUND_UNIQUE_INDEXES
    )
    SECONDARY_INDEXES: tuple[Index, ...] = (
        BASE_SECONDARY_INDEXES
        + CONTENT_SECONDARY_INDEXES
        + POLICY_SECONDARY_INDEXES
        + EVAL_INDEXES
        + DELEGATION_SECONDARY_INDEXES
        + ATTEMPT_INDEXES
        + USER_SECONDARY_INDEXES
        + PLAYGROUND_SECONDARY_INDEXES
    )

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
    @classmethod
    def policy_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.POLICY_MODELS)

    @classmethod
    def eval_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.EVAL_MODELS)

    @classmethod
    def delegation_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.DELEGATION_MODELS)

    @classmethod
    def attempt_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.ATTEMPT_MODELS)

    @classmethod
    def user_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.USER_MODELS)

    @classmethod
    def settings_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.SETTINGS_MODELS)

    @classmethod
    def playground_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.PLAYGROUND_MODELS)

    @classmethod
    def playground_turn_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.PLAYGROUND_TURN_MODELS)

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
        selected = (
            indexes
            if indexes is not None
            else cls.BASE_INDEXES
            + cls.CONTENT_INDEXES
            + cls.POLICY_INDEXES
            + cls.EVAL_INDEXES
            + cls.DELEGATION_INDEXES
            + cls.ATTEMPT_INDEXES
            + cls.USER_INDEXES
            + cls.SETTINGS_INDEXES
            + cls.PLAYGROUND_INDEXES
            + cls.PLAYGROUND_TURN_INDEXES
        )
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

    # ---- content partitions (PostgreSQL only) ------------------------------

    CONTENT_TABLE = "llm_content_records"

    @classmethod
    def month_start(cls, moment: datetime) -> datetime:
        """Floor a moment to the first instant of its UTC month, naive."""
        utc = moment.astimezone(timezone.utc).replace(tzinfo=None)
        return utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    @classmethod
    def shift_month(cls, month_start: datetime, offset: int) -> datetime:
        """Move a month start by ``offset`` months, keeping the day at 1."""
        index = month_start.year * 12 + (month_start.month - 1) + offset
        return month_start.replace(year=index // 12, month=index % 12 + 1)

    @classmethod
    def content_partition_name(cls, month_start: datetime) -> str:
        return f"{cls.CONTENT_TABLE}_{month_start:%Y_%m}"

    @classmethod
    def content_partition_statement(cls, month_start: datetime) -> str:
        start = month_start.strftime("%Y-%m-%d")
        end = cls.shift_month(month_start, 1).strftime("%Y-%m-%d")
        name = cls.content_partition_name(month_start)
        return (
            f'CREATE TABLE IF NOT EXISTS "{name}" '
            f'PARTITION OF "{cls.CONTENT_TABLE}" '
            f"FOR VALUES FROM ('{start}') TO ('{end}')"
        )

    @classmethod
    def content_default_partition_statement(cls) -> str:
        return (
            f'CREATE TABLE IF NOT EXISTS "{cls.CONTENT_TABLE}_default" '
            f'PARTITION OF "{cls.CONTENT_TABLE}" DEFAULT'
        )

    @classmethod
    async def ensure_content_partitions(
        cls,
        backend: Any,
        *,
        around: datetime | None = None,
        months_back: int = 1,
        months_ahead: int = 1,
    ) -> tuple[str, ...]:
        """Create the monthly partitions around today plus a default one.

        A no-op on dialects without table partitioning (SQLite). The default
        partition is the safety net: an insert never fails because an operator
        forgot to pre-create next month.
        """
        if not backend.dialect.supports_table_partitioning():
            return ()
        first = cls.month_start(around or datetime.now(timezone.utc))
        names: list[str] = []
        for offset in range(-months_back, months_ahead + 1):
            month = cls.shift_month(first, offset)
            await backend.execute(cls.content_partition_statement(month))
            names.append(cls.content_partition_name(month))
        await backend.execute(cls.content_default_partition_statement())
        backend.introspector.clear_cache()
        return tuple(names)

    @classmethod
    async def content_partition_names(cls, backend: Any) -> tuple[str, ...]:
        """Existing child partitions of the content table, from introspection."""
        if not backend.dialect.supports_table_partitioning():
            return ()
        infos = await backend.introspector.list_tables()
        prefix = cls.CONTENT_TABLE + "_"
        return tuple(
            info.name
            for info in infos
            if info.name.startswith(prefix) and info.name != cls.CONTENT_TABLE
        )

    @classmethod
    async def drop_expired_content_partitions(
        cls,
        backend: Any,
        *,
        cutoff: datetime,
    ) -> tuple[str, ...]:
        """Drop month partitions that end at or before ``cutoff``.

        This is the payoff of range partitioning: retention becomes a metadata
        operation instead of a row-by-row delete. The default partition is
        never dropped.
        """
        dropped: list[str] = []
        for name in await cls.content_partition_names(backend):
            suffix = name[len(cls.CONTENT_TABLE) + 1 :]
            if name.endswith("_default") or len(suffix) != 7:
                continue
            try:
                month = datetime.strptime(suffix, "%Y_%m")
            except ValueError:
                continue
            if cls.shift_month(month, 1) <= cls.month_start(cutoff):
                await backend.execute(f'DROP TABLE IF EXISTS "{name}"')
                dropped.append(name)
        if dropped:
            backend.introspector.clear_cache()
        return tuple(dropped)
