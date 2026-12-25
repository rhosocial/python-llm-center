# src/rhosocial/llm_center/storage/schema.py

"""Inspection of the ``llm`` operational state.

The DDL itself is *not* here: the schema is defined as named queries in
:mod:`rhosocial.llm_center.storage.ddl`, because a table's DDL is the backend's
answer -- index spelling, generated keys and partition clauses are dialect
decisions, and ActiveRecord deliberately has no cross-backend ``create_table``
convenience. This module keeps only the read-only half: which tables exist, and
which monthly content partitions a deployment has.

The models declare no schema of their own: a PostgreSQL deployment pins
``search_path=llm,public`` on the connection, so unqualified DDL lands in the
application schema while extension objects stay reachable in ``public``.
SQLite ignores the schema entirely, which is what makes the same models
testable locally. The ``local`` identity tables are the one exception and are
not declared here at all: the ``rhosocial.user`` library's named queries are
called *with* the deployment schema, so their statements name ``llm`` explicitly
(see :class:`~rhosocial.llm_center.storage.ddl.LlmLocalIdentityDdl`).

Tables are grouped by the step that introduced them: ``BASE_MODELS`` is the
operational state, ``CONTENT_MODELS`` the optional governed content retention,
``POLICY_MODELS`` the provider key versions and quota policies,
``EVAL_MODELS`` the evaluation scores, ``DELEGATION_MODELS`` the delegated
access links and their use audit, ``ATTEMPT_MODELS`` the per-attempt facts
behind provider health, ``USER_MODELS`` the local users with their lifecycle
audit, ``SETTINGS_MODELS`` the stored deployment settings, their audit trail and
the CLI-started configuration sessions and ``PLAYGROUND_MODELS`` the Playground
conversations with their typed messages. ``MODELS`` is the union used by
inspection, and ``identity_table_names()`` adds the ``local`` identity tables,
which the ``rhosocial.user`` library declares and this deployment provisions
(``expected_table_names()`` is what readiness checks for).

Uniqueness is part of the design, not an optimization: one catalog entry per
``(model_id, revision)``, one price per version, one idempotency key per
principal, one content payload per request and kind.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from rhosocial.activerecord.backend.named_expression import resolve_named_expression
from rhosocial.agentplane.core.storage.base import SchemaState

from .ddl import CONTENT_TABLE, LOCAL_IDENTITY_TABLES, drop_llm_content_partition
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

    @classmethod
    def table_names(cls) -> tuple[str, ...]:
        """Every table this application owns, in declaration order."""
        return tuple(model.table_name() for model in cls.MODELS)

    @classmethod
    def identity_table_names(cls) -> tuple[str, ...]:
        """The ``local`` identity tables, which this application provisions but does not declare.

        They belong to the ``rhosocial.user`` library (see
        :class:`~rhosocial.llm_center.storage.ddl.LlmLocalIdentityDdl`): the
        account row, its login profile, the password credential and the opaque
        token. They are listed separately so "which tables of ours" keeps one
        answer, while readiness still reports them missing when they were never
        provisioned.
        """
        return LOCAL_IDENTITY_TABLES

    @classmethod
    def expected_table_names(cls) -> tuple[str, ...]:
        """Every table a provisioned deployment carries: ours, then the identity rows."""
        return cls.table_names() + cls.identity_table_names()

    @classmethod
    def base_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.BASE_MODELS)

    @classmethod
    def content_table_names(cls) -> tuple[str, ...]:
        return tuple(model.table_name() for model in cls.CONTENT_MODELS)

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
    async def inspect(cls, backend: Any, *, schema: str | None = None) -> SchemaState:
        """Snapshot which tables are missing; computed once at startup."""
        missing: list[str] = []
        for table in cls.expected_table_names():
            if not await backend.introspector.table_exists(table, schema=schema):
                missing.append(table)
        return SchemaState(missing_tables=tuple(missing))

    # ---- content partitions (PostgreSQL only) ------------------------------

    CONTENT_TABLE = CONTENT_TABLE

    #: The PostgreSQL backend's own named expressions for child partitions.
    POSTGRES_PARTITION_MODULE = (
        "rhosocial.activerecord.backend.impl.postgres.named_expressions.partition"
    )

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
    def content_partition_definition(cls) -> str:
        """The named expression that creates one monthly PostgreSQL child."""
        return f"{cls.POSTGRES_PARTITION_MODULE}.create_range_partition_for_month"

    @classmethod
    def content_default_partition_statement(cls) -> str:
        """``CREATE TABLE ... DEFAULT`` as text.

        This is the one DDL statement of this application that the typed
        surface cannot spell: the PostgreSQL backend's
        ``PostgresCreatePartitionStatement`` has no ``DEFAULT`` form and ships no
        named expression for it, so the catch-all partition keeps its literal
        form until the backend grows one.
        """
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

        A no-op on dialects without table partitioning (SQLite). The monthly
        children come from the PostgreSQL backend's own named expression, so
        this application does not carry a second spelling of that DDL; the
        default partition is the reported gap (see
        ``content_default_partition_statement``). The default partition is the
        safety net: an insert never fails because an operator forgot to
        pre-create next month.
        """
        if not backend.dialect.supports_table_partitioning():
            return ()
        first = cls.month_start(around or datetime.now(timezone.utc))
        names: list[str] = []
        for offset in range(-months_back, months_ahead + 1):
            month = cls.shift_month(first, offset)
            statement = resolve_named_expression(
                cls.content_partition_definition(),
                backend.dialect,
                {
                    "parent_table": cls.CONTENT_TABLE,
                    "year": month.year,
                    "month": month.month,
                    "schema": cls.SCHEMA,
                },
            )
            await backend.execute(*statement.to_sql())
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
                await backend.execute(*drop_llm_content_partition(backend.dialect, name).to_sql())
                dropped.append(name)
        if dropped:
            backend.introspector.clear_cache()
        return tuple(dropped)
