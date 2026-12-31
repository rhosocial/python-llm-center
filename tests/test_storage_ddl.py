# tests/test_storage_ddl.py

"""The named-query schema definitions: coverage, order and dialect rendering.

These tests never touch a database: a definition is a value, so ``to_sql()`` is
the dry run the backend CLI performs with ``--dry-run``. They keep the single
source honest -- every table, index and column upgrade the application declares
has a definition, and each one renders on both backends a deployment may run.
"""

from __future__ import annotations

import pytest
from rhosocial.activerecord.backend.dialect.exceptions import UnsupportedFeatureError
from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect
from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect
from rhosocial.activerecord.backend.named_expression import (
    list_named_expressions_in_module,
    resolve_named_expression,
)

from rhosocial.llm_center.models import LlmSchema
from rhosocial.llm_center.models.impl.postgres import migration, schema
from rhosocial.llm_center.models.impl.postgres.migration import (
    AsyncProvisionLlmSchema,
    LlmSchemaPlan,
    ProvisionLlmSchema,
)

SQLITE = SQLiteDialect()
POSTGRES = PostgresDialect((14, 0, 0))


def test_every_table_has_a_create_and_a_drop_definition() -> None:
    names = {item["name"] for item in list_named_expressions_in_module(schema.__name__, SQLITE)}
    for table in LlmSchema.table_names():
        assert f"create_{table}" in names
        assert f"drop_{table}" in names
    assert schema.TABLES == LlmSchema.table_names()


def test_every_index_and_column_upgrade_has_a_definition() -> None:
    names = {item["name"] for item in list_named_expressions_in_module(schema.__name__, SQLITE)}
    assert set(schema.INDEXES) <= names
    for _table, _column, definition in schema.COLUMN_UPGRADES:
        assert definition in names


def test_definitions_render_without_parameters_on_both_dialects() -> None:
    for model in LlmSchema.MODELS:
        table = model.table_name()
        for dialect in (SQLITE, POSTGRES):
            create = getattr(schema, f"create_{table}")(dialect)
            sql, params = create.to_sql()
            assert params == ()
            assert sql.startswith("CREATE TABLE")
            drop = getattr(schema, f"drop_{table}")(dialect)
            assert drop.to_sql()[1] == ()
    for definition in schema.INDEXES:
        sql, params = getattr(schema, definition)(SQLITE).to_sql()
        assert params == ()
        assert sql.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX"))


def test_indexes_are_idempotent_and_uniqueness_is_declared() -> None:
    sqlite_sql = {name: getattr(schema, name)(SQLITE).to_sql()[0] for name in schema.INDEXES}
    assert all("IF NOT EXISTS" in sql for sql in sqlite_sql.values())
    unique = [name for name, sql in sqlite_sql.items() if "UNIQUE INDEX" in sql]
    assert unique


def test_plan_order_is_schema_then_tables_then_upgrades_then_indexes() -> None:
    steps = [
        definition for definition, _params in LlmSchemaPlan.provision_steps(schema=schema.SCHEMA)
    ]
    assert steps[0].endswith(".create_llm_schema")
    tables = schema.TABLES
    upgrades = schema.COLUMN_UPGRADES
    table_steps = steps[1 : 1 + len(tables)]
    assert table_steps == [LlmSchemaPlan.qualify(f"create_{table}") for table in tables]
    upgrade_steps = steps[1 + len(tables) : 1 + len(tables) + len(upgrades)]
    assert upgrade_steps == [LlmSchemaPlan.qualify(definition) for _t, _c, definition in upgrades]
    identity_at = (
        len(steps) - len(schema.LOCAL_IDENTITY_TABLES) - len(schema.LOCAL_IDENTITY_INDEXES)
    )
    index_steps = steps[1 + len(tables) + len(upgrades) : identity_at]
    assert index_steps == [LlmSchemaPlan.qualify(definition) for definition in schema.INDEXES]
    assert steps[identity_at : identity_at + len(schema.LOCAL_IDENTITY_TABLES)] == [
        LlmSchemaPlan.qualify("create_local_identity_table")
        for _table in schema.LOCAL_IDENTITY_TABLES
    ]
    assert steps[identity_at + len(schema.LOCAL_IDENTITY_TABLES) :] == [
        LlmSchemaPlan.qualify("create_local_identity_index")
        for _table, _index in schema.LOCAL_IDENTITY_INDEXES
    ]
    drops = [definition for definition, _params in LlmSchemaPlan.drop_steps()]
    assert drops == [
        LlmSchemaPlan.qualify("drop_local_identity_table")
        for _table in reversed(schema.LOCAL_IDENTITY_TABLES)
    ] + [LlmSchemaPlan.qualify(f"drop_{table}") for table in reversed(schema.TABLES)]


def test_every_plan_step_resolves_and_renders() -> None:
    for definition, params in LlmSchemaPlan.provision_steps(schema=schema.SCHEMA):
        if definition.endswith(".create_llm_schema"):
            continue  # SQLite has no schemas; a PostgreSQL deployment owns it.
        statement = resolve_named_expression(definition, SQLITE, params)
        sql, _params = statement.to_sql()
        assert sql


def test_column_upgrades_carry_their_defaults_and_check() -> None:
    mode = resolve_named_expression(
        LlmSchemaPlan.qualify("add_llm_playground_sessions_mode"), SQLITE, {}
    ).to_sql()[0]
    assert "DEFAULT 'chat'" in mode
    assert "CHECK (\"mode\" IN ('chat', 'simulate'))" in mode


def test_postgres_column_upgrades_are_idempotent_for_the_procedure() -> None:
    for _table, _column, definition in schema.COLUMN_UPGRADES:
        sql = getattr(schema, definition)(POSTGRES).to_sql()[0]
        assert "ADD COLUMN IF NOT EXISTS" in sql


def test_provisioning_procedures_share_one_plan() -> None:
    assert ProvisionLlmSchema.schema == AsyncProvisionLlmSchema.schema == schema.SCHEMA
    # The plan resolves every step in the module that declares them.
    assert migration.SCHEMA_MODULE == schema.__name__
    steps = [name for name, _params in LlmSchemaPlan.provision_steps(schema=schema.SCHEMA)]
    assert steps[0].endswith(".create_llm_schema")


def test_schema_definition_refuses_before_sqlite_sees_it() -> None:
    with pytest.raises(UnsupportedFeatureError):
        schema.create_llm_schema(SQLITE).to_sql()
    assert schema.create_llm_schema(POSTGRES).to_sql()[0] == 'CREATE SCHEMA IF NOT EXISTS "llm"'
