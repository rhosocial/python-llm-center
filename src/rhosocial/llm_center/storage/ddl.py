# src/rhosocial/llm_center/storage/ddl.py

"""The ``llm`` schema as named queries: dialect-bound, typed DDL definitions.

ActiveRecord deliberately has no cross-backend ``create_table`` convenience --
whether indexes are inline, how a generated key is spelled and what a partition
clause may say are the backend's answers, not portable ones. So the schema is
defined here as *named expressions*: plain module-level functions whose first
parameter is the dialect, each returning one typed DDL statement
(``CreateTableStatement``, ``CreateIndexStatement``, ``AlterTableStatement``,
``DropTableStatement``, ``CreateSchemaStatement``) built on that dialect.

Nothing here executes anything, and no runtime code in this application builds
DDL. A deployment applies the definitions with the backend's own CLI:

.. code-block:: bash

    python -m rhosocial.activerecord.backend.impl.postgres named-procedure \
        rhosocial.llm_center.storage.ddl.ProvisionLlmSchema \
        --database llm --named-connection myapp.connections.prod_db

``ProvisionLlmSchema`` (and its asynchronous twin ``AsyncProvisionLlmSchema``)
runs the whole schema in declaration order: schema, tables, column upgrades,
indexes, then the ``local`` identity tables. Each step is idempotent where the
backend supports it (``IF NOT EXISTS``); ``ALTER TABLE ... ADD COLUMN IF NOT
EXISTS`` is emitted only when the dialect advertises it, which is why the applier
used by tests also guards a column upgrade with introspection.
``DropLlmSchema`` / ``AsyncDropLlmSchema`` tear the tables down in reverse order.

The identity tables (``users``, ``user_infos``, ``password_auths``,
``local_tokens``) are the ``rhosocial.user`` library's declarations, applied
through this deployment's provisioning procedure so a ``local`` identity system
has somewhere to store accounts, the login profile, password credentials and
opaque tokens. See :class:`LlmLocalIdentityDdl`: the library's named queries take
``schema``, so these statements name the deployment schema explicitly -- the
table *and* every table its foreign keys reference -- instead of leaving it to
the provisioning connection's ``search_path``.

``named-procedure ... --describe`` shows the procedure and its parameters
without connecting::

    python -m rhosocial.activerecord.backend.impl.postgres named-procedure \
        rhosocial.llm_center.storage.ddl.ProvisionLlmSchema --describe

The single-definition path is the ``named-expression`` command, but the current
backend CLI refuses DDL there: every statement of this module is a typed DDL
expression, and ``named-expression`` only executes expressions that implement
the ``Executable`` protocol (DQL/DML). Applying or inspecting one definition on
its own therefore goes through the procedures, or programmatically through
``resolve_named_expression`` + ``to_sql()`` (what the tests do). This is a
surface gap of the backend CLI, not something this application can paper over.
Tests apply the *same* definitions through ``SchemaApplier``
(``tests/ddl_support.py``), so the schema never has a second definition.

Backend-specific features stay with the backend: monthly content partitions are
PostgreSQL-only and are created from the PostgreSQL backend's own named
expressions (``...impl.postgres.named_expressions.partition``), not from
anything in this module. The catch-all default partition has no typed or named
expression on the current backend surface; that gap is reported in the README
rather than papered over here.

Uniqueness is part of the design, not an optimization: one catalog entry per
``(model_id, revision)``, one price per version, one idempotency key per
principal, one content payload per request and kind.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rhosocial.activerecord.backend.dialect.exceptions import UnsupportedFeatureError
from rhosocial.activerecord.backend.expression.column_types.column import Column
from rhosocial.activerecord.backend.expression.objects import Index as IndexObject
from rhosocial.activerecord.backend.expression.objects import Schema, Table
from rhosocial.activerecord.backend.expression.predicates.predicates import InPredicate
from rhosocial.activerecord.backend.expression.statements import (
    AddColumnAction,
    AlterTableStatement,
    ColumnCheckConstraint,
    ColumnConstraint,
    ColumnDefaultConstraint,
    ColumnDefinition,
    ColumnNotNullConstraint,
    ColumnPrimaryKeyConstraint,
    CreateIndexStatement,
    CreateSchemaStatement,
    CreateTableStatement,
    DropTableStatement,
    TableConstraint,
    TablePrimaryKeyConstraint,
)
from rhosocial.activerecord.backend.expression.statements.ddl_partition import (
    PartitionByRangeClause,
)
from rhosocial.activerecord.backend.expression.types import (
    BigIntType,
    BlobType,
    BooleanType,
    DateTimeType,
    DecimalType,
    IntegerType,
    JsonBType,
    JsonType,
    TextType,
    TimestampType,
    VarCharType,
)
from rhosocial.activerecord.backend.expression.value_types.parameter import Parameter
from rhosocial.activerecord.backend.named_expression import (
    AsyncProcedure,
    AsyncProcedureContext,
    Procedure,
    ProcedureContext,
)
from rhosocial.activerecord.backend.suggestion import (
    GeneratedKeyAction,
    GeneratedKeyRequest,
    resolve_generated_key_suggestion,
)

#: PostgreSQL schema holding every operational table.
SCHEMA = "llm"

#: The partitioned content table; its child partitions are PostgreSQL objects.
CONTENT_TABLE = "llm_content_records"


def _column(
    dialect: Any,
    name: str,
    data_type: Any,
    *,
    not_null: bool = True,
    primary_key: bool = False,
    default: Any = None,
    check: Sequence[Any] | None = None,
) -> ColumnDefinition:
    """One column definition, with the constraints the declaration carries."""
    constraints = []
    if primary_key:
        constraints.append(ColumnConstraint(dialect, branch=ColumnPrimaryKeyConstraint(dialect)))
    if not_null:
        constraints.append(ColumnConstraint(dialect, branch=ColumnNotNullConstraint(dialect)))
    if default is not None:
        constraints.append(
            ColumnConstraint(dialect, branch=ColumnDefaultConstraint(dialect, default))
        )
    if check is not None:
        condition = InPredicate(
            dialect, Column(dialect, name), Parameter(dialect, tuple(check), inline=True)
        )
        constraints.append(
            ColumnConstraint(dialect, branch=ColumnCheckConstraint(dialect, condition))
        )
    return ColumnDefinition(dialect, name=name, data_type=data_type, constraints=constraints)


def _generated_column(dialect: Any, name: str) -> ColumnDefinition:
    """A database-generated key column, as the dialect says it declares one.

    The mechanism is the backend's answer (SQLite's ``AUTOINCREMENT``,
    PostgreSQL's ``SERIAL`` or an identity clause, ...), so this asks the
    dialect's generated-key suggestion instead of choosing a spelling here. A
    sequence-backed answer cannot be honoured by a column definition, so it is
    refused rather than silently dropped.
    """
    resolution = resolve_generated_key_suggestion(
        dialect, GeneratedKeyRequest(default_type=IntegerType(dialect))
    )
    if not resolution.implemented or resolution.answer is None:
        raise UnsupportedFeatureError(
            dialect.name,
            "generated key column",
            "the dialect implements no generated-key suggestion",
        )
    answer = resolution.answer
    if answer.action is GeneratedKeyAction.UNSUPPORTED:
        raise UnsupportedFeatureError(
            dialect.name, "generated key column", answer.reason or "no mechanism offered"
        )
    if answer.sequence is not None:
        raise UnsupportedFeatureError(
            dialect.name,
            "generated key column",
            "the only available mechanism is a SEQUENCE object, which a column "
            "definition cannot create",
        )
    constraints = [
        ColumnConstraint(dialect, branch=ColumnPrimaryKeyConstraint(dialect)),
        ColumnConstraint(dialect, branch=ColumnNotNullConstraint(dialect)),
    ]
    attributes = [answer.clause] if answer.clause is not None else []
    return ColumnDefinition(
        dialect,
        name=name,
        data_type=answer.storage_type or IntegerType(dialect),
        constraints=constraints,
        attributes=attributes,
    )


def _table_primary_key(dialect: Any, columns: Sequence[str]) -> TableConstraint:
    """The table-level primary key a composite-key declaration needs."""
    return TableConstraint(
        dialect, branch=TablePrimaryKeyConstraint(dialect, columns=list(columns))
    )


def _content_partition(dialect: Any) -> PartitionByRangeClause | None:
    """The range partition clause on ``created_at``, where the dialect has one."""
    if not dialect.supports_table_partitioning():
        return None
    return PartitionByRangeClause(dialect, keys=[Column(dialect, "created_at")])


def _index(
    dialect: Any,
    table: str,
    name: str,
    columns: Sequence[str],
    *,
    unique: bool = False,
) -> CreateIndexStatement:
    """One index statement: idempotent, because provisioning asks again."""
    return CreateIndexStatement(
        dialect,
        index=IndexObject(dialect, name),
        table=Table(dialect, table),
        columns=list(columns),
        unique=unique,
        if_not_exists=True,
    )


def create_llm_schema(dialect: Any, name: str = SCHEMA) -> CreateSchemaStatement:
    """Create the application schema (PostgreSQL only; SQLite has none)."""
    return CreateSchemaStatement(dialect, schema=Schema(dialect, name), if_not_exists=True)


def add_column_statement(dialect: Any, table: str, column: ColumnDefinition) -> AlterTableStatement:
    """The one ``ALTER TABLE`` shape every column upgrade of this schema uses."""
    return AlterTableStatement(
        dialect,
        table=Table(dialect, table),
        action=AddColumnAction(
            dialect,
            column=column,
            if_not_exists=dialect.supports_add_column_if_not_exists(),
        ),
    )


def drop_llm_content_partition(dialect: Any, name: str) -> DropTableStatement:
    """Drop one child partition of the content table (retention maintenance)."""
    return DropTableStatement(dialect, table=Table(dialect, name), if_exists=True)


def create_llm_provider_accounts(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_provider_accounts`` table (idempotent).

    ``llm_provider_accounts`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_provider_accounts"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _generated_column(dialect, "id"),
            _column(dialect, "provider", VarCharType(dialect, length=64)),
            _column(dialect, "protocol", VarCharType(dialect, length=64)),
            _column(dialect, "display_name", VarCharType(dialect, length=200)),
            _column(dialect, "base_url", VarCharType(dialect, length=500)),
            _column(dialect, "key_reference", VarCharType(dialect, length=500)),
            _column(dialect, "key_fingerprint", VarCharType(dialect, length=64)),
            _column(dialect, "key_version", VarCharType(dialect, length=64)),
            _column(dialect, "region", VarCharType(dialect, length=64)),
            _column(dialect, "is_active", BooleanType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_model_versions(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_model_versions`` table (idempotent).

    ``llm_model_versions`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_model_versions"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _generated_column(dialect, "id"),
            _column(dialect, "model_id", VarCharType(dialect, length=200)),
            _column(dialect, "provider", VarCharType(dialect, length=64)),
            _column(dialect, "upstream_model", VarCharType(dialect, length=200)),
            _column(dialect, "revision", VarCharType(dialect, length=64)),
            _column(dialect, "display_name", VarCharType(dialect, length=200)),
            _column(dialect, "capabilities", JsonType(dialect)),
            _column(dialect, "price_version", VarCharType(dialect, length=64)),
            _column(dialect, "is_active", BooleanType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_price_versions(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_price_versions`` table (idempotent).

    ``llm_price_versions`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_price_versions"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _generated_column(dialect, "id"),
            _column(dialect, "version", VarCharType(dialect, length=64)),
            _column(dialect, "currency", VarCharType(dialect, length=3)),
            _column(dialect, "input_per_million", DecimalType(dialect, precision=18, scale=6)),
            _column(dialect, "output_per_million", DecimalType(dialect, precision=18, scale=6)),
            _column(
                dialect,
                "cached_input_per_million",
                DecimalType(dialect, precision=18, scale=6),
                not_null=False,
            ),
            _column(dialect, "effective_from", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_requests(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_requests`` table (idempotent).

    ``llm_requests`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_requests"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _column(dialect, "principal_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "principal_subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _generated_column(dialect, "id"),
            _column(dialect, "trace_id", VarCharType(dialect, length=128)),
            _column(dialect, "principal_client_id", VarCharType(dialect, length=200)),
            _column(dialect, "local_user_id", IntegerType(dialect), not_null=False),
            _column(dialect, "caller_app_id", VarCharType(dialect, length=200), not_null=False),
            _column(dialect, "parent_request_id", VarCharType(dialect, length=200), not_null=False),
            _column(dialect, "model_id", VarCharType(dialect, length=200)),
            _column(dialect, "provider", VarCharType(dialect, length=64)),
            _column(dialect, "upstream_model", VarCharType(dialect, length=200)),
            _column(dialect, "revision", VarCharType(dialect, length=64)),
            _column(dialect, "price_version", VarCharType(dialect, length=64)),
            _column(dialect, "finish_reason", VarCharType(dialect, length=32)),
            _column(dialect, "status", VarCharType(dialect, length=16)),
            _column(dialect, "input_tokens", IntegerType(dialect)),
            _column(dialect, "output_tokens", IntegerType(dialect)),
            _column(dialect, "cached_tokens", IntegerType(dialect)),
            _column(dialect, "reasoning_tokens", IntegerType(dialect)),
            _column(dialect, "cache_write_tokens", IntegerType(dialect)),
            _column(dialect, "usage_source", VarCharType(dialect, length=16)),
            _column(dialect, "cost_amount", DecimalType(dialect, precision=18, scale=6)),
            _column(dialect, "cost_currency", VarCharType(dialect, length=3)),
            _column(dialect, "latency_ms", IntegerType(dialect)),
            _column(dialect, "ttft_ms", IntegerType(dialect), not_null=False),
            _column(dialect, "fallback_count", IntegerType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_usage_ledger(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_usage_ledger`` table (idempotent).

    ``llm_usage_ledger`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_usage_ledger"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _column(dialect, "principal_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "principal_subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _generated_column(dialect, "id"),
            _column(dialect, "request_id", IntegerType(dialect), not_null=False),
            _column(dialect, "entry_type", VarCharType(dialect, length=16)),
            _column(dialect, "input_tokens", IntegerType(dialect)),
            _column(dialect, "output_tokens", IntegerType(dialect)),
            _column(dialect, "cost_amount", DecimalType(dialect, precision=18, scale=6)),
            _column(dialect, "cost_currency", VarCharType(dialect, length=3)),
            _column(dialect, "price_version", VarCharType(dialect, length=64)),
            _column(dialect, "idempotency_key", VarCharType(dialect, length=256), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_quota_windows(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_quota_windows`` table (idempotent).

    ``llm_quota_windows`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_quota_windows"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _column(dialect, "principal_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "principal_subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _generated_column(dialect, "id"),
            _column(dialect, "window_kind", VarCharType(dialect, length=16)),
            _column(dialect, "window_epoch", IntegerType(dialect)),
            _column(dialect, "limit_tokens", IntegerType(dialect)),
            _column(dialect, "reserved_tokens", IntegerType(dialect)),
            _column(dialect, "used_tokens", IntegerType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_idempotency_keys(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_idempotency_keys`` table (idempotent).

    ``llm_idempotency_keys`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_idempotency_keys"),
        columns=[
            _column(dialect, "principal_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "principal_subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _generated_column(dialect, "id"),
            _column(dialect, "idempotency_key", VarCharType(dialect, length=256)),
            _column(dialect, "request_fingerprint", VarCharType(dialect, length=64)),
            _column(dialect, "state", VarCharType(dialect, length=16)),
            _column(dialect, "request_id", IntegerType(dialect), not_null=False),
            _column(dialect, "expires_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_schema_migrations(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_schema_migrations`` table (idempotent).

    ``llm_schema_migrations`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_schema_migrations"),
        columns=[
            _column(dialect, "version", IntegerType(dialect), primary_key=True),
            _column(dialect, "name", VarCharType(dialect, length=200)),
            _column(dialect, "applied_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_content_records(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_content_records`` table (idempotent).

    ``llm_content_records`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_content_records"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _column(dialect, "id", VarCharType(dialect, length=36)),
            _column(dialect, "request_id", IntegerType(dialect)),
            _column(dialect, "principal_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "principal_subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _column(dialect, "principal_client_id", VarCharType(dialect, length=200)),
            _column(dialect, "trace_id", VarCharType(dialect, length=128)),
            _column(dialect, "content_kind", VarCharType(dialect, length=16)),
            _column(dialect, "key_version", VarCharType(dialect, length=64)),
            _column(dialect, "nonce", BlobType(dialect)),
            _column(dialect, "ciphertext", BlobType(dialect)),
            _column(dialect, "content_sha256", VarCharType(dialect, length=64)),
            _column(dialect, "size_bytes", IntegerType(dialect)),
            _column(dialect, "expires_at", DateTimeType(dialect), not_null=False),
        ],
        table_constraints=[_table_primary_key(dialect, ["id", "created_at"])],
        partition=_content_partition(dialect),
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_content_audit(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_content_audit`` table (idempotent).

    ``llm_content_audit`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_content_audit"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "actor_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "actor_subject", VarCharType(dialect, length=200)),
            _column(dialect, "actor_type", VarCharType(dialect, length=16)),
            _column(dialect, "action", VarCharType(dialect, length=16)),
            _column(dialect, "request_id", IntegerType(dialect)),
            _column(dialect, "outcome", VarCharType(dialect, length=16)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_provider_key_versions(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_provider_key_versions`` table (idempotent).

    ``llm_provider_key_versions`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_provider_key_versions"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _generated_column(dialect, "id"),
            _column(dialect, "account_id", IntegerType(dialect)),
            _column(dialect, "key_reference", VarCharType(dialect, length=500)),
            _column(dialect, "key_fingerprint", VarCharType(dialect, length=64)),
            _column(dialect, "key_version", VarCharType(dialect, length=64)),
            _column(dialect, "status", VarCharType(dialect, length=16)),
            _column(dialect, "weight", IntegerType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_quota_policies(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_quota_policies`` table (idempotent).

    ``llm_quota_policies`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_quota_policies"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _generated_column(dialect, "id"),
            _column(dialect, "issuer", VarCharType(dialect, length=200)),
            _column(dialect, "subject", VarCharType(dialect, length=200), not_null=False),
            _column(dialect, "client_id", VarCharType(dialect, length=200), not_null=False),
            _column(dialect, "window_kind", VarCharType(dialect, length=16)),
            _column(dialect, "limit_tokens", IntegerType(dialect)),
            _column(dialect, "priority", IntegerType(dialect)),
            _column(dialect, "is_active", BooleanType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_eval_scores(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_eval_scores`` table (idempotent).

    ``llm_eval_scores`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_eval_scores"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "request_id", IntegerType(dialect)),
            _column(dialect, "metric_name", VarCharType(dialect, length=100)),
            _column(dialect, "score", DecimalType(dialect, precision=18, scale=6)),
            _column(dialect, "source", VarCharType(dialect, length=64)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_delegated_links(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_delegated_links`` table (idempotent).

    ``llm_delegated_links`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_delegated_links"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _column(dialect, "principal_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "principal_subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _generated_column(dialect, "id"),
            _column(dialect, "token_hash", VarCharType(dialect, length=64)),
            _column(dialect, "principal_client_id", VarCharType(dialect, length=200)),
            _column(dialect, "scopes", VarCharType(dialect, length=1000)),
            _column(dialect, "purpose", VarCharType(dialect, length=200)),
            _column(dialect, "state", VarCharType(dialect, length=16)),
            _column(dialect, "max_uses", IntegerType(dialect)),
            _column(dialect, "used_count", IntegerType(dialect)),
            _column(dialect, "expires_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_delegated_uses(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_delegated_uses`` table (idempotent).

    ``llm_delegated_uses`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_delegated_uses"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "link_id", IntegerType(dialect), not_null=False),
            _column(dialect, "channel", VarCharType(dialect, length=16)),
            _column(dialect, "outcome", VarCharType(dialect, length=16)),
            _column(dialect, "actor_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "actor_subject", VarCharType(dialect, length=200)),
            _column(dialect, "actor_type", VarCharType(dialect, length=16)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_request_attempts(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_request_attempts`` table (idempotent).

    ``llm_request_attempts`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_request_attempts"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "request_id", IntegerType(dialect)),
            _column(dialect, "attempt_index", IntegerType(dialect)),
            _column(dialect, "provider", VarCharType(dialect, length=64)),
            _column(dialect, "protocol", VarCharType(dialect, length=64)),
            _column(dialect, "upstream_model", VarCharType(dialect, length=200)),
            _column(dialect, "revision", VarCharType(dialect, length=64)),
            _column(dialect, "latency_ms", IntegerType(dialect)),
            _column(dialect, "ttft_ms", IntegerType(dialect), not_null=False),
            _column(dialect, "outcome", VarCharType(dialect, length=16)),
            _column(dialect, "error_code", VarCharType(dialect, length=32)),
            _column(dialect, "retryable", BooleanType(dialect)),
            _column(dialect, "produced_output", BooleanType(dialect)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_users(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_users`` table (idempotent).

    ``llm_users`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_users"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "issuer", VarCharType(dialect, length=200)),
            _column(dialect, "subject", VarCharType(dialect, length=200)),
            _column(dialect, "principal_type", VarCharType(dialect, length=16)),
            _column(dialect, "client_id", VarCharType(dialect, length=200)),
            _column(dialect, "status", VarCharType(dialect, length=16)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
            _column(dialect, "last_seen_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_user_audit(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_user_audit`` table (idempotent).

    ``llm_user_audit`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_user_audit"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "local_user_id", IntegerType(dialect)),
            _column(dialect, "action", VarCharType(dialect, length=16)),
            _column(dialect, "actor_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "actor_subject", VarCharType(dialect, length=200)),
            _column(dialect, "actor_type", VarCharType(dialect, length=16)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_system_settings(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_system_settings`` table (idempotent).

    ``llm_system_settings`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_system_settings"),
        columns=[
            _column(dialect, "key", VarCharType(dialect, length=100), primary_key=True),
            _column(dialect, "value", TextType(dialect)),
            _column(dialect, "is_secret", BooleanType(dialect)),
            _column(dialect, "updated_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_config_audit(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_config_audit`` table (idempotent).

    ``llm_config_audit`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_config_audit"),
        columns=[
            _generated_column(dialect, "id"),
            _column(dialect, "actor_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "actor_subject", VarCharType(dialect, length=200)),
            _column(dialect, "action", VarCharType(dialect, length=32)),
            _column(dialect, "setting_key", VarCharType(dialect, length=100)),
            _column(dialect, "detail", TextType(dialect)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_config_sessions(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_config_sessions`` table (idempotent).

    ``llm_config_sessions`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_config_sessions"),
        columns=[
            _column(dialect, "id", VarCharType(dialect, length=36), primary_key=True),
            _column(dialect, "code_secret", TextType(dialect)),
            _column(dialect, "ip_allowlist", VarCharType(dialect, length=500)),
            _column(dialect, "expires_at", DateTimeType(dialect), not_null=False),
            _column(dialect, "completed_at", DateTimeType(dialect), not_null=False),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_playground_sessions(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_playground_sessions`` table (idempotent).

    ``llm_playground_sessions`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_sessions"),
        columns=[
            _column(dialect, "created_at", TimestampType(dialect, precision=3)),
            _column(dialect, "updated_at", TimestampType(dialect, precision=3)),
            _column(dialect, "id", VarCharType(dialect, length=36), primary_key=True),
            _column(dialect, "owner_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "owner_subject", VarCharType(dialect, length=200)),
            _column(dialect, "document_id", VarCharType(dialect, length=36), not_null=False),
            _column(dialect, "title", VarCharType(dialect, length=200)),
            _column(dialect, "title_source", VarCharType(dialect, length=20)),
            _column(dialect, "model", VarCharType(dialect, length=200)),
            _column(dialect, "mode", VarCharType(dialect, length=20)),
            _column(dialect, "context_summary", TextType(dialect)),
            _column(dialect, "summarized_through", VarCharType(dialect, length=36), not_null=False),
            _column(dialect, "revision", BigIntType(dialect)),
            _column(dialect, "archived_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_playground_messages(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_playground_messages`` table (idempotent).

    ``llm_playground_messages`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_messages"),
        columns=[
            _column(dialect, "id", VarCharType(dialect, length=36), primary_key=True),
            _column(dialect, "session_id", VarCharType(dialect, length=36)),
            _column(dialect, "seq", IntegerType(dialect)),
            _column(dialect, "role", VarCharType(dialect, length=20)),
            _column(dialect, "parts", JsonBType(dialect)),
            _column(dialect, "model", VarCharType(dialect, length=200)),
            _column(dialect, "provider", VarCharType(dialect, length=200)),
            _column(dialect, "upstream_model", VarCharType(dialect, length=200)),
            _column(dialect, "reasoning_effort", VarCharType(dialect, length=20)),
            _column(dialect, "cached_tokens", IntegerType(dialect)),
            _column(dialect, "cost", VarCharType(dialect, length=512)),
            _column(dialect, "context_usage", JsonBType(dialect), not_null=False),
            _column(dialect, "trace_id", VarCharType(dialect, length=100)),
            _column(dialect, "token_count", IntegerType(dialect)),
            _column(dialect, "pinned", BooleanType(dialect)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_playground_attachments(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_playground_attachments`` table (idempotent).

    ``llm_playground_attachments`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_attachments"),
        columns=[
            _column(dialect, "id", VarCharType(dialect, length=36), primary_key=True),
            _column(dialect, "session_id", VarCharType(dialect, length=36)),
            _column(dialect, "message_id", VarCharType(dialect, length=36), not_null=False),
            _column(dialect, "kind", VarCharType(dialect, length=20)),
            _column(dialect, "mime", VarCharType(dialect, length=100)),
            _column(dialect, "byte_size", IntegerType(dialect)),
            _column(dialect, "sha256", VarCharType(dialect, length=64)),
            _column(dialect, "storage_key", VarCharType(dialect, length=100)),
            _column(dialect, "alt", VarCharType(dialect, length=500)),
            _column(dialect, "created_by_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "created_by_subject", VarCharType(dialect, length=200)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_playground_session_tools(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_playground_session_tools`` table (idempotent).

    ``llm_playground_session_tools`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_session_tools"),
        columns=[
            _column(dialect, "id", VarCharType(dialect, length=36), primary_key=True),
            _column(dialect, "session_id", VarCharType(dialect, length=36)),
            _column(dialect, "kind", VarCharType(dialect, length=20)),
            _column(dialect, "tool_id", VarCharType(dialect, length=64)),
            _column(dialect, "owner_issuer", VarCharType(dialect, length=200)),
            _column(dialect, "owner_subject", VarCharType(dialect, length=200)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_playground_turns(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_playground_turns`` table (idempotent).

    ``llm_playground_turns`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_turns"),
        columns=[
            _column(dialect, "turn_id", VarCharType(dialect, length=36), primary_key=True),
            _column(dialect, "session_id", VarCharType(dialect, length=36)),
            _column(dialect, "owner", VarCharType(dialect, length=200)),
            _column(dialect, "state", VarCharType(dialect, length=20)),
            _column(dialect, "started_at", DateTimeType(dialect), not_null=False),
            _column(dialect, "updated_at", DateTimeType(dialect), not_null=False),
            _column(dialect, "lease_expires_at", DateTimeType(dialect), not_null=False),
            _column(dialect, "last_seq", BigIntType(dialect)),
        ],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def create_llm_playground_turn_events(dialect: Any) -> CreateTableStatement:
    """Create the ``llm_playground_turn_events`` table (idempotent).

    ``llm_playground_turn_events`` belongs to this application; the dialect decides how each
    declared column is spelled, so one definition covers whichever backend
    this deployment runs.
    """
    return CreateTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_turn_events"),
        columns=[
            _column(dialect, "turn_id", VarCharType(dialect, length=36)),
            _column(dialect, "session_id", VarCharType(dialect, length=36)),
            _column(dialect, "seq", IntegerType(dialect)),
            _column(dialect, "event", JsonBType(dialect)),
            _column(dialect, "created_at", DateTimeType(dialect), not_null=False),
        ],
        table_constraints=[_table_primary_key(dialect, ["turn_id", "seq"])],
        if_not_exists=dialect.supports_if_not_exists_table(),
    )


def drop_llm_provider_accounts(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_provider_accounts`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_provider_accounts"),
        if_exists=True,
    )


def drop_llm_model_versions(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_model_versions`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_model_versions"),
        if_exists=True,
    )


def drop_llm_price_versions(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_price_versions`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_price_versions"),
        if_exists=True,
    )


def drop_llm_requests(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_requests`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_requests"),
        if_exists=True,
    )


def drop_llm_usage_ledger(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_usage_ledger`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_usage_ledger"),
        if_exists=True,
    )


def drop_llm_quota_windows(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_quota_windows`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_quota_windows"),
        if_exists=True,
    )


def drop_llm_idempotency_keys(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_idempotency_keys`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_idempotency_keys"),
        if_exists=True,
    )


def drop_llm_schema_migrations(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_schema_migrations`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_schema_migrations"),
        if_exists=True,
    )


def drop_llm_content_records(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_content_records`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_content_records"),
        if_exists=True,
    )


def drop_llm_content_audit(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_content_audit`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_content_audit"),
        if_exists=True,
    )


def drop_llm_provider_key_versions(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_provider_key_versions`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_provider_key_versions"),
        if_exists=True,
    )


def drop_llm_quota_policies(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_quota_policies`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_quota_policies"),
        if_exists=True,
    )


def drop_llm_eval_scores(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_eval_scores`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_eval_scores"),
        if_exists=True,
    )


def drop_llm_delegated_links(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_delegated_links`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_delegated_links"),
        if_exists=True,
    )


def drop_llm_delegated_uses(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_delegated_uses`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_delegated_uses"),
        if_exists=True,
    )


def drop_llm_request_attempts(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_request_attempts`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_request_attempts"),
        if_exists=True,
    )


def drop_llm_users(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_users`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_users"),
        if_exists=True,
    )


def drop_llm_user_audit(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_user_audit`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_user_audit"),
        if_exists=True,
    )


def drop_llm_system_settings(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_system_settings`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_system_settings"),
        if_exists=True,
    )


def drop_llm_config_audit(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_config_audit`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_config_audit"),
        if_exists=True,
    )


def drop_llm_config_sessions(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_config_sessions`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_config_sessions"),
        if_exists=True,
    )


def drop_llm_playground_sessions(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_playground_sessions`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_sessions"),
        if_exists=True,
    )


def drop_llm_playground_messages(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_playground_messages`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_messages"),
        if_exists=True,
    )


def drop_llm_playground_attachments(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_playground_attachments`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_attachments"),
        if_exists=True,
    )


def drop_llm_playground_session_tools(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_playground_session_tools`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_session_tools"),
        if_exists=True,
    )


def drop_llm_playground_turns(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_playground_turns`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_turns"),
        if_exists=True,
    )


def drop_llm_playground_turn_events(dialect: Any) -> DropTableStatement:
    """Drop the ``llm_playground_turn_events`` table when it exists."""
    return DropTableStatement(
        dialect,
        table=Table(dialect, "llm_playground_turn_events"),
        if_exists=True,
    )


def create_uq_llm_provider_accounts_provider(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_provider_accounts_provider`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_provider_accounts",
        "uq_llm_provider_accounts_provider",
        ["provider", "region"],
        unique=True,
    )


def create_uq_llm_model_versions_model(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_model_versions_model`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_model_versions",
        "uq_llm_model_versions_model",
        ["model_id", "revision"],
        unique=True,
    )


def create_uq_llm_price_versions_version(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_price_versions_version`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_price_versions",
        "uq_llm_price_versions_version",
        ["version"],
        unique=True,
    )


def create_uq_llm_idempotency_keys_scope(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_idempotency_keys_scope`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_idempotency_keys",
        "uq_llm_idempotency_keys_scope",
        ["principal_issuer", "principal_subject", "principal_type", "idempotency_key"],
        unique=True,
    )


def create_uq_llm_usage_ledger_idempotency(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_usage_ledger_idempotency`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_usage_ledger",
        "uq_llm_usage_ledger_idempotency",
        ["idempotency_key"],
        unique=True,
    )


def create_uq_llm_quota_windows_scope(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_quota_windows_scope`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_quota_windows",
        "uq_llm_quota_windows_scope",
        ["principal_issuer", "principal_subject", "principal_type", "window_kind", "window_epoch"],
        unique=True,
    )


def create_ix_llm_requests_trace(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_requests_trace`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_requests",
        "ix_llm_requests_trace",
        ["trace_id"],
        unique=False,
    )


def create_ix_llm_requests_principal(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_requests_principal`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_requests",
        "ix_llm_requests_principal",
        ["principal_issuer", "principal_subject", "created_at"],
        unique=False,
    )


def create_ix_llm_requests_created(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_requests_created`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_requests",
        "ix_llm_requests_created",
        ["created_at"],
        unique=False,
    )


def create_ix_llm_usage_ledger_request(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_usage_ledger_request`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_usage_ledger",
        "ix_llm_usage_ledger_request",
        ["request_id"],
        unique=False,
    )


def create_uq_llm_content_records_request(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_content_records_request`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_content_records",
        "uq_llm_content_records_request",
        ["request_id", "content_kind", "created_at"],
        unique=True,
    )


def create_ix_llm_content_records_principal(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_content_records_principal`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_content_records",
        "ix_llm_content_records_principal",
        ["principal_issuer", "principal_subject", "principal_type", "created_at"],
        unique=False,
    )


def create_ix_llm_content_records_expiry(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_content_records_expiry`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_content_records",
        "ix_llm_content_records_expiry",
        ["expires_at"],
        unique=False,
    )


def create_ix_llm_content_audit_request(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_content_audit_request`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_content_audit",
        "ix_llm_content_audit_request",
        ["request_id", "created_at"],
        unique=False,
    )


def create_uq_llm_provider_key_versions_account(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_provider_key_versions_account`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_provider_key_versions",
        "uq_llm_provider_key_versions_account",
        ["account_id", "key_version"],
        unique=True,
    )


def create_uq_llm_quota_policies_scope(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_quota_policies_scope`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_quota_policies",
        "uq_llm_quota_policies_scope",
        ["issuer", "subject", "client_id"],
        unique=True,
    )


def create_ix_llm_provider_key_versions_account(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_provider_key_versions_account`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_provider_key_versions",
        "ix_llm_provider_key_versions_account",
        ["account_id", "status", "weight"],
        unique=False,
    )


def create_ix_llm_quota_policies_issuer(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_quota_policies_issuer`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_quota_policies",
        "ix_llm_quota_policies_issuer",
        ["issuer", "is_active"],
        unique=False,
    )


def create_ix_llm_eval_scores_request(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_eval_scores_request`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_eval_scores",
        "ix_llm_eval_scores_request",
        ["request_id", "created_at"],
        unique=False,
    )


def create_ix_llm_eval_scores_metric(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_eval_scores_metric`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_eval_scores",
        "ix_llm_eval_scores_metric",
        ["metric_name", "source", "created_at"],
        unique=False,
    )


def create_uq_llm_delegated_links_token(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_delegated_links_token`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_delegated_links",
        "uq_llm_delegated_links_token",
        ["token_hash"],
        unique=True,
    )


def create_ix_llm_delegated_links_principal(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_delegated_links_principal`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_delegated_links",
        "ix_llm_delegated_links_principal",
        ["principal_issuer", "principal_subject", "created_at"],
        unique=False,
    )


def create_ix_llm_delegated_uses_link(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_delegated_uses_link`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_delegated_uses",
        "ix_llm_delegated_uses_link",
        ["link_id", "created_at"],
        unique=False,
    )


def create_ix_llm_request_attempts_request(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_request_attempts_request`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_request_attempts",
        "ix_llm_request_attempts_request",
        ["request_id"],
        unique=False,
    )


def create_ix_llm_request_attempts_provider(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_request_attempts_provider`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_request_attempts",
        "ix_llm_request_attempts_provider",
        ["provider", "protocol", "created_at"],
        unique=False,
    )


def create_uq_llm_users_identity(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_users_identity`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_users",
        "uq_llm_users_identity",
        ["issuer", "subject", "principal_type"],
        unique=True,
    )


def create_ix_llm_user_audit_user(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_user_audit_user`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_user_audit",
        "ix_llm_user_audit_user",
        ["local_user_id", "created_at"],
        unique=False,
    )


def create_ix_llm_users_status(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_users_status`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_users",
        "ix_llm_users_status",
        ["status", "last_seen_at"],
        unique=False,
    )


def create_ix_llm_config_audit_created(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_config_audit_created`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_config_audit",
        "ix_llm_config_audit_created",
        ["created_at"],
        unique=False,
    )


def create_ix_llm_config_audit_key(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_config_audit_key`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_config_audit",
        "ix_llm_config_audit_key",
        ["setting_key", "created_at"],
        unique=False,
    )


def create_ix_llm_config_sessions_expiry(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_config_sessions_expiry`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_config_sessions",
        "ix_llm_config_sessions_expiry",
        ["expires_at"],
        unique=False,
    )


def create_uq_llm_playground_messages_seq(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_playground_messages_seq`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_messages",
        "uq_llm_playground_messages_seq",
        ["session_id", "seq"],
        unique=True,
    )


def create_uq_llm_playground_session_tools_selection(dialect: Any) -> CreateIndexStatement:
    """Create the ``uq_llm_playground_session_tools_selection`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_session_tools",
        "uq_llm_playground_session_tools_selection",
        ["session_id", "kind", "tool_id"],
        unique=True,
    )


def create_ix_llm_playground_sessions_owner(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_sessions_owner`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_sessions",
        "ix_llm_playground_sessions_owner",
        ["owner_issuer", "owner_subject", "updated_at"],
        unique=False,
    )


def create_ix_llm_playground_sessions_archived(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_sessions_archived`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_sessions",
        "ix_llm_playground_sessions_archived",
        ["archived_at"],
        unique=False,
    )


def create_ix_llm_playground_messages_session(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_messages_session`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_messages",
        "ix_llm_playground_messages_session",
        ["session_id", "seq"],
        unique=False,
    )


def create_ix_llm_playground_attachments_session(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_attachments_session`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_attachments",
        "ix_llm_playground_attachments_session",
        ["session_id"],
        unique=False,
    )


def create_ix_llm_playground_attachments_owner(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_attachments_owner`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_attachments",
        "ix_llm_playground_attachments_owner",
        ["created_by_issuer", "created_by_subject"],
        unique=False,
    )


def create_ix_llm_playground_session_tools_owner(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_session_tools_owner`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_session_tools",
        "ix_llm_playground_session_tools_owner",
        ["owner_issuer", "owner_subject"],
        unique=False,
    )


def create_ix_llm_playground_turns_session(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_turns_session`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_turns",
        "ix_llm_playground_turns_session",
        ["session_id", "started_at"],
        unique=False,
    )


def create_ix_llm_playground_turns_lease(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_turns_lease`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_turns",
        "ix_llm_playground_turns_lease",
        ["state", "lease_expires_at"],
        unique=False,
    )


def create_ix_llm_playground_turn_events_session(dialect: Any) -> CreateIndexStatement:
    """Create the ``ix_llm_playground_turn_events_session`` index on its table (idempotent)."""
    return _index(
        dialect,
        "llm_playground_turn_events",
        "ix_llm_playground_turn_events_session",
        ["session_id", "turn_id", "seq"],
        unique=False,
    )


def add_llm_provider_accounts_protocol(dialect: Any) -> AlterTableStatement:
    """Add the ``protocol`` column to ``llm_provider_accounts``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_provider_accounts",
        _column(
            dialect,
            "protocol",
            VarCharType(dialect, length=64),
            not_null=True,
            default="openai_chat",
        ),
    )


def add_llm_provider_accounts_display_name(dialect: Any) -> AlterTableStatement:
    """Add the ``display_name`` column to ``llm_provider_accounts``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_provider_accounts",
        _column(
            dialect,
            "display_name",
            VarCharType(dialect, length=200),
            not_null=True,
            default="",
        ),
    )


def add_llm_requests_fallback_count(dialect: Any) -> AlterTableStatement:
    """Add the ``fallback_count`` column to ``llm_requests``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_requests",
        _column(
            dialect,
            "fallback_count",
            IntegerType(dialect),
            not_null=True,
            default=0,
        ),
    )


def add_llm_requests_local_user_id(dialect: Any) -> AlterTableStatement:
    """Add the ``local_user_id`` column to ``llm_requests``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_requests",
        _column(
            dialect,
            "local_user_id",
            IntegerType(dialect),
            not_null=False,
        ),
    )


def add_llm_requests_caller_app_id(dialect: Any) -> AlterTableStatement:
    """Add the ``caller_app_id`` column to ``llm_requests``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_requests",
        _column(
            dialect,
            "caller_app_id",
            VarCharType(dialect, length=200),
            not_null=False,
        ),
    )


def add_llm_requests_parent_request_id(dialect: Any) -> AlterTableStatement:
    """Add the ``parent_request_id`` column to ``llm_requests``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_requests",
        _column(
            dialect,
            "parent_request_id",
            VarCharType(dialect, length=200),
            not_null=False,
        ),
    )


def add_llm_playground_messages_provider(dialect: Any) -> AlterTableStatement:
    """Add the ``provider`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "provider",
            VarCharType(dialect, length=200),
            not_null=True,
            default="",
        ),
    )


def add_llm_playground_messages_reasoning_effort(dialect: Any) -> AlterTableStatement:
    """Add the ``reasoning_effort`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "reasoning_effort",
            VarCharType(dialect, length=20),
            not_null=True,
            default="",
        ),
    )


def add_llm_playground_messages_cached_tokens(dialect: Any) -> AlterTableStatement:
    """Add the ``cached_tokens`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "cached_tokens",
            IntegerType(dialect),
            not_null=True,
            default=0,
        ),
    )


def add_llm_playground_messages_cost(dialect: Any) -> AlterTableStatement:
    """Add the ``cost`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "cost",
            VarCharType(dialect, length=512),
            not_null=True,
            default="",
        ),
    )


def add_llm_playground_messages_upstream_model(dialect: Any) -> AlterTableStatement:
    """Add the ``upstream_model`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "upstream_model",
            VarCharType(dialect, length=200),
            not_null=True,
            default="",
        ),
    )


def add_llm_playground_sessions_mode(dialect: Any) -> AlterTableStatement:
    """Add the ``mode`` column to ``llm_playground_sessions``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_sessions",
        _column(
            dialect,
            "mode",
            VarCharType(dialect, length=20),
            not_null=True,
            default="chat",
            check=("chat", "simulate"),
        ),
    )


def add_llm_playground_messages_context_usage(dialect: Any) -> AlterTableStatement:
    """Add the ``context_usage`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "context_usage",
            JsonBType(dialect),
            not_null=False,
        ),
    )


def add_llm_playground_messages_pinned(dialect: Any) -> AlterTableStatement:
    """Add the ``pinned`` column to ``llm_playground_messages``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_messages",
        _column(
            dialect,
            "pinned",
            BooleanType(dialect),
            not_null=True,
            default=False,
        ),
    )


def add_llm_playground_sessions_title_source(dialect: Any) -> AlterTableStatement:
    """Add the ``title_source`` column to ``llm_playground_sessions``.

    ``ALTER TABLE`` is not idempotent on SQLite, so the caller applies this
    only when introspection says the column is missing.
    """
    return add_column_statement(
        dialect,
        "llm_playground_sessions",
        _column(
            dialect,
            "title_source",
            VarCharType(dialect, length=20),
            not_null=True,
            default="derived",
        ),
    )


#: The identity tables of ``local`` mode, defined by the ``rhosocial.user``
#: library's own named queries. They are not this application's declaration:
#: the account row, its profile (the login name and the status), the password
#: credential and the opaque token belong to the identity library, and
#: re-declaring them here would be a second definition that drifts the first
#: time a column changes there. The order is the creation order: ``users`` first,
#: because every other row references it.
LOCAL_IDENTITY_TABLES: tuple[str, ...] = (
    "users",
    "user_infos",
    "password_auths",
    "local_tokens",
)

#: Their declared indexes, as ``(table, index)``; every other uniqueness rule
#: (``uq_local_token_hash``, ``uq_user_infos_username``, ``uq_user_infos_email``)
#: is an inline table constraint of the library's ``CREATE TABLE``.
LOCAL_IDENTITY_INDEXES: tuple[tuple[str, str], ...] = (
    ("local_tokens", "idx_local_tokens_user"),
    ("user_infos", "idx_user_infos_status"),
)

#: The library module whose named queries define those tables.
LOCAL_IDENTITY_QUERIES = "rhosocial.user.ddl.queries"


class LlmLocalIdentityDdl:
    """The standalone identity schema: the library's declarations, this deployment.

    The tables are the library's, so their columns, foreign keys and indexes are
    read from its model declarations (``rhosocial.user.identity``) and rendered
    by its own named queries -- this module only names them and registers them
    with the library's DDL source registry, which happens when the capability
    modules are imported.

    **Schema qualification.** Every statement names the deployment schema, and
    the library's named queries apply it to the table *and* to every table its
    foreign keys reference (``"llm"."user_infos"`` referencing
    ``"llm"."users"``). The identity tables therefore land in this application's
    schema whatever the provisioning connection's ``search_path`` says, and a
    reference can never bind to a table of another schema. A dialect without a
    schema namespace (SQLite, which the tests run on) cannot carry the
    qualification and would refuse the statement; there the name stays
    unqualified and the table lives in that database's single schema, exactly as
    this application's own tables do (see :meth:`qualification`).
    """

    TABLES = LOCAL_IDENTITY_TABLES
    INDEXES = LOCAL_IDENTITY_INDEXES
    QUERIES = LOCAL_IDENTITY_QUERIES

    @classmethod
    def register(cls) -> None:
        """Import the library's capability modules so their DDL sources exist."""
        from rhosocial.user.identity import models, password, profile, token  # noqa: F401

    @classmethod
    def qualification(cls, dialect: Any, schema: str | None) -> str | None:
        """The schema *dialect* can actually qualify names with, or ``None``.

        A backend that declares no schema namespace refuses a qualified name
        outright, so asking for one there is not a stricter statement but an
        impossible one: the name stays unqualified, which is what puts it in
        that backend's single namespace.
        """
        if schema is None or not dialect.supports_schema():
            return None
        return schema

    @classmethod
    def create(
        cls,
        dialect: Any,
        table: str,
        if_not_exists: bool | None = None,
        schema: str | None = None,
    ) -> Any:
        """The library's ``CREATE TABLE`` for one identity table.

        ``if_not_exists=None`` asks the dialect, exactly like every other
        ``create_<table>`` of this module: a backend that advertises the clause
        gets it, one that does not (an unversioned dialect, for instance) keeps
        the plain form and is guarded by the caller's introspection.
        """
        from rhosocial.user.ddl.queries import create_table

        cls.register()
        emit = (
            bool(dialect.supports_if_not_exists_table()) if if_not_exists is None else if_not_exists
        )
        return create_table(
            dialect,
            table,
            if_not_exists=emit,
            schema=cls.qualification(dialect, schema),
        )

    @classmethod
    def create_index(cls, dialect: Any, table: str, index: str, schema: str | None = None) -> Any:
        """The library's ``CREATE INDEX`` for one declared identity index.

        ``IF NOT EXISTS`` is forced: the library leaves the clause to the model's
        index declaration, while this application's provisioning procedure is
        meant to be re-runnable (every other index of the schema is). A dialect
        without the clause refuses the statement instead of silently repeating a
        non-idempotent one.
        """
        from rhosocial.user.ddl.queries import create_index

        cls.register()
        statement = create_index(
            dialect,
            table,
            index,
            schema=cls.qualification(dialect, schema),
        )
        statement.if_not_exists = True
        return statement

    @classmethod
    def drop(cls, dialect: Any, table: str, schema: str | None = None) -> Any:
        """The library's ``DROP TABLE`` for one identity table."""
        from rhosocial.user.ddl.queries import drop_table

        cls.register()
        return drop_table(
            dialect,
            table,
            if_exists=True,
            schema=cls.qualification(dialect, schema),
        )


def create_local_identity_table(
    dialect: Any,
    table: str,
    if_not_exists: bool | None = None,
    schema: str | None = None,
) -> Any:
    """``CREATE TABLE`` for one ``local`` identity table (the library's definition)."""
    return LlmLocalIdentityDdl.create(dialect, table, if_not_exists=if_not_exists, schema=schema)


def create_local_identity_index(
    dialect: Any,
    table: str,
    index: str,
    schema: str | None = None,
) -> Any:
    """``CREATE INDEX`` for one declared index of a ``local`` identity table."""
    return LlmLocalIdentityDdl.create_index(dialect, table, index, schema=schema)


def drop_local_identity_table(dialect: Any, table: str, schema: str | None = None) -> Any:
    """``DROP TABLE`` for one ``local`` identity table (idempotent)."""
    return LlmLocalIdentityDdl.drop(dialect, table, schema=schema)


#: The tables in declaration order; each one is created by ``create_<table>``.
TABLES: tuple[str, ...] = (
    "llm_provider_accounts",
    "llm_model_versions",
    "llm_price_versions",
    "llm_requests",
    "llm_usage_ledger",
    "llm_quota_windows",
    "llm_idempotency_keys",
    "llm_schema_migrations",
    "llm_content_records",
    "llm_content_audit",
    "llm_provider_key_versions",
    "llm_quota_policies",
    "llm_eval_scores",
    "llm_delegated_links",
    "llm_delegated_uses",
    "llm_request_attempts",
    "llm_users",
    "llm_user_audit",
    "llm_system_settings",
    "llm_config_audit",
    "llm_config_sessions",
    "llm_playground_sessions",
    "llm_playground_messages",
    "llm_playground_attachments",
    "llm_playground_session_tools",
    "llm_playground_turns",
    "llm_playground_turn_events",
)

#: Every index definition, applied once every table exists.
INDEXES: tuple[str, ...] = (
    "create_uq_llm_provider_accounts_provider",
    "create_uq_llm_model_versions_model",
    "create_uq_llm_price_versions_version",
    "create_uq_llm_idempotency_keys_scope",
    "create_uq_llm_usage_ledger_idempotency",
    "create_uq_llm_quota_windows_scope",
    "create_ix_llm_requests_trace",
    "create_ix_llm_requests_principal",
    "create_ix_llm_requests_created",
    "create_ix_llm_usage_ledger_request",
    "create_uq_llm_content_records_request",
    "create_ix_llm_content_records_principal",
    "create_ix_llm_content_records_expiry",
    "create_ix_llm_content_audit_request",
    "create_uq_llm_provider_key_versions_account",
    "create_uq_llm_quota_policies_scope",
    "create_ix_llm_provider_key_versions_account",
    "create_ix_llm_quota_policies_issuer",
    "create_ix_llm_eval_scores_request",
    "create_ix_llm_eval_scores_metric",
    "create_uq_llm_delegated_links_token",
    "create_ix_llm_delegated_links_principal",
    "create_ix_llm_delegated_uses_link",
    "create_ix_llm_request_attempts_request",
    "create_ix_llm_request_attempts_provider",
    "create_uq_llm_users_identity",
    "create_ix_llm_user_audit_user",
    "create_ix_llm_users_status",
    "create_ix_llm_config_audit_created",
    "create_ix_llm_config_audit_key",
    "create_ix_llm_config_sessions_expiry",
    "create_uq_llm_playground_messages_seq",
    "create_uq_llm_playground_session_tools_selection",
    "create_ix_llm_playground_sessions_owner",
    "create_ix_llm_playground_sessions_archived",
    "create_ix_llm_playground_messages_session",
    "create_ix_llm_playground_attachments_session",
    "create_ix_llm_playground_attachments_owner",
    "create_ix_llm_playground_session_tools_owner",
    "create_ix_llm_playground_turns_session",
    "create_ix_llm_playground_turns_lease",
    "create_ix_llm_playground_turn_events_session",
)

#: Column upgrades: ``(table, column, definition)``, applied between the two.
COLUMN_UPGRADES: tuple[tuple[str, str, str], ...] = (
    ("llm_provider_accounts", "protocol", "add_llm_provider_accounts_protocol"),
    ("llm_provider_accounts", "display_name", "add_llm_provider_accounts_display_name"),
    ("llm_requests", "fallback_count", "add_llm_requests_fallback_count"),
    ("llm_requests", "local_user_id", "add_llm_requests_local_user_id"),
    ("llm_requests", "caller_app_id", "add_llm_requests_caller_app_id"),
    ("llm_requests", "parent_request_id", "add_llm_requests_parent_request_id"),
    ("llm_playground_messages", "provider", "add_llm_playground_messages_provider"),
    ("llm_playground_messages", "reasoning_effort", "add_llm_playground_messages_reasoning_effort"),
    ("llm_playground_messages", "cached_tokens", "add_llm_playground_messages_cached_tokens"),
    ("llm_playground_messages", "cost", "add_llm_playground_messages_cost"),
    ("llm_playground_messages", "upstream_model", "add_llm_playground_messages_upstream_model"),
    ("llm_playground_sessions", "mode", "add_llm_playground_sessions_mode"),
    ("llm_playground_messages", "context_usage", "add_llm_playground_messages_context_usage"),
    ("llm_playground_messages", "pinned", "add_llm_playground_messages_pinned"),
    ("llm_playground_sessions", "title_source", "add_llm_playground_sessions_title_source"),
)


class LlmSchemaPlan:
    """The order the definitions apply in, as qualified named-expression calls.

    The schema is one value: both provisioning procedures and the test applier
    read the order from here, so the synchronous and asynchronous surfaces
    cannot disagree about what a deployment needs.
    """

    @classmethod
    def qualify(cls, name: str) -> str:
        """The dotted path the resolver and the backend CLI accept."""
        return f"{__name__}.{name}"

    @classmethod
    def provision_steps(cls, *, schema: str) -> tuple[tuple[str, dict[str, Any]], ...]:
        """Schema first, then tables, column upgrades and indexes, then identity.

        ``schema`` is the deployment's schema name; it is a required argument
        because no module may hold a fallback that would silently ignore the
        configured value. The identity tables come last because their rows are
        the ``local`` identity system's, not this application's operational
        state: a deployment that never signs a browser in still owns them, and
        the order keeps a failure of the (library-defined) identity DDL from
        leaving the operational tables uncreated.
        """
        steps: list[tuple[str, dict[str, Any]]] = [
            (cls.qualify("create_llm_schema"), {"name": schema}),
        ]
        steps.extend((cls.qualify(f"create_{table}"), {}) for table in TABLES)
        steps.extend(
            (cls.qualify(definition), {}) for _table, _column, definition in COLUMN_UPGRADES
        )
        steps.extend((cls.qualify(definition), {}) for definition in INDEXES)
        steps.extend(
            (cls.qualify("create_local_identity_table"), {"table": table, "schema": schema})
            for table in LOCAL_IDENTITY_TABLES
        )
        steps.extend(
            (
                cls.qualify("create_local_identity_index"),
                {"table": table, "index": index, "schema": schema},
            )
            for table, index in LOCAL_IDENTITY_INDEXES
        )
        return tuple(steps)

    @classmethod
    def drop_steps(cls, *, schema: str | None = None) -> tuple[tuple[str, dict[str, Any]], ...]:
        """Drop the identity tables (they depend on nothing else), then the rest.

        ``schema`` is the deployment's schema name and qualifies the identity
        drops, exactly like :meth:`provision_steps`; ``None`` leaves them
        unqualified (a backend without a schema namespace, or a caller that
        relies on the connection's own resolution).
        """
        steps: list[tuple[str, dict[str, Any]]] = [
            (cls.qualify("drop_local_identity_table"), {"table": table, "schema": schema})
            for table in reversed(LOCAL_IDENTITY_TABLES)
        ]
        steps.extend((cls.qualify(f"drop_{table}"), {}) for table in reversed(TABLES))
        return tuple(steps)


class ProvisionLlmSchema(Procedure):
    """Apply the whole ``llm`` schema: schema, tables, upgrades and indexes."""

    schema: str = SCHEMA

    def run(self, ctx: ProcedureContext) -> None:
        """Run every provisioning step in declaration order."""
        for definition, params in LlmSchemaPlan.provision_steps(schema=self.schema):
            if definition.endswith(".create_llm_schema") and not ctx.dialect.supports_schema():
                # SQLite has no schemas: the step does not exist for that backend.
                continue
            ctx.execute(definition, params=params)


class AsyncProvisionLlmSchema(AsyncProcedure):
    """Apply the whole ``llm`` schema asynchronously; same steps, same order."""

    schema: str = SCHEMA

    async def run(self, ctx: AsyncProcedureContext) -> None:
        """Run every provisioning step in declaration order."""
        for definition, params in LlmSchemaPlan.provision_steps(schema=self.schema):
            if definition.endswith(".create_llm_schema") and not ctx.dialect.supports_schema():
                # SQLite has no schemas: the step does not exist for that backend.
                continue
            await ctx.execute(definition, params=params)


class DropLlmSchema(Procedure):
    """Drop every operational table, in reverse declaration order."""

    schema: str = SCHEMA

    def run(self, ctx: ProcedureContext) -> None:
        """Drop the tables this application owns."""
        for definition, params in LlmSchemaPlan.drop_steps(schema=self.schema):
            ctx.execute(definition, params=params)


class AsyncDropLlmSchema(AsyncProcedure):
    """Drop every operational table asynchronously; same steps, same order."""

    schema: str = SCHEMA

    async def run(self, ctx: AsyncProcedureContext) -> None:
        """Drop the tables this application owns."""
        for definition, params in LlmSchemaPlan.drop_steps(schema=self.schema):
            await ctx.execute(definition, params=params)
