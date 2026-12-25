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

from rhosocial.llm_center.storage import ddl
from rhosocial.llm_center.storage.ddl import AsyncProvisionLlmSchema, ProvisionLlmSchema
from rhosocial.llm_center.storage.schema import LlmSchema

SQLITE = SQLiteDialect()
POSTGRES = PostgresDialect((14, 0, 0))


def test_every_table_has_a_create_and_a_drop_definition() -> None:
    names = {
        item["name"]
        for item in list_named_expressions_in_module("rhosocial.llm_center.storage.ddl", SQLITE)
    }
    for table in LlmSchema.table_names():
        assert f"create_{table}" in names
        assert f"drop_{table}" in names
    assert ddl.TABLES == LlmSchema.table_names()


def test_every_index_and_column_upgrade_has_a_definition() -> None:
    names = {
        item["name"]
        for item in list_named_expressions_in_module("rhosocial.llm_center.storage.ddl", SQLITE)
    }
    assert set(ddl.INDEXES) <= names
    for _table, _column, definition in ddl.COLUMN_UPGRADES:
        assert definition in names


def test_definitions_render_without_parameters_on_both_dialects() -> None:
    for model in LlmSchema.MODELS:
        table = model.table_name()
        for dialect in (SQLITE, POSTGRES):
            create = getattr(ddl, f"create_{table}")(dialect)
            sql, params = create.to_sql()
            assert params == ()
            assert sql.startswith("CREATE TABLE")
            drop = getattr(ddl, f"drop_{table}")(dialect)
            assert drop.to_sql()[1] == ()
    for definition in ddl.INDEXES:
        sql, params = getattr(ddl, definition)(SQLITE).to_sql()
        assert params == ()
        assert sql.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX"))


def test_indexes_are_idempotent_and_uniqueness_is_declared() -> None:
    sqlite_sql = {name: getattr(ddl, name)(SQLITE).to_sql()[0] for name in ddl.INDEXES}
    assert all("IF NOT EXISTS" in sql for sql in sqlite_sql.values())
    unique = [name for name, sql in sqlite_sql.items() if "UNIQUE INDEX" in sql]
    assert unique


def test_plan_order_is_schema_then_tables_then_upgrades_then_indexes() -> None:
    steps = [
        definition for definition, _params in ddl.LlmSchemaPlan.provision_steps(schema=ddl.SCHEMA)
    ]
    assert steps[0].endswith(".create_llm_schema")
    table_steps = steps[1 : 1 + len(ddl.TABLES)]
    assert table_steps == [ddl.LlmSchemaPlan.qualify(f"create_{table}") for table in ddl.TABLES]
    upgrade_steps = steps[1 + len(ddl.TABLES) : 1 + len(ddl.TABLES) + len(ddl.COLUMN_UPGRADES)]
    assert upgrade_steps == [
        ddl.LlmSchemaPlan.qualify(definition) for _t, _c, definition in ddl.COLUMN_UPGRADES
    ]
    identity_at = len(steps) - len(ddl.LOCAL_IDENTITY_TABLES) - len(ddl.LOCAL_IDENTITY_INDEXES)
    index_steps = steps[1 + len(ddl.TABLES) + len(ddl.COLUMN_UPGRADES) : identity_at]
    assert index_steps == [ddl.LlmSchemaPlan.qualify(definition) for definition in ddl.INDEXES]
    assert steps[identity_at : identity_at + len(ddl.LOCAL_IDENTITY_TABLES)] == [
        ddl.LlmSchemaPlan.qualify("create_local_identity_table")
        for _table in ddl.LOCAL_IDENTITY_TABLES
    ]
    assert steps[identity_at + len(ddl.LOCAL_IDENTITY_TABLES) :] == [
        ddl.LlmSchemaPlan.qualify("create_local_identity_index")
        for _table, _index in ddl.LOCAL_IDENTITY_INDEXES
    ]
    drops = [definition for definition, _params in ddl.LlmSchemaPlan.drop_steps()]
    assert drops == [
        ddl.LlmSchemaPlan.qualify("drop_local_identity_table")
        for _table in reversed(ddl.LOCAL_IDENTITY_TABLES)
    ] + [ddl.LlmSchemaPlan.qualify(f"drop_{table}") for table in reversed(ddl.TABLES)]


def test_every_plan_step_resolves_and_renders() -> None:
    for definition, params in ddl.LlmSchemaPlan.provision_steps(schema=ddl.SCHEMA):
        if definition.endswith(".create_llm_schema"):
            continue  # SQLite has no schemas; a PostgreSQL deployment owns it.
        statement = resolve_named_expression(definition, SQLITE, params)
        sql, _params = statement.to_sql()
        assert sql


def test_column_upgrades_carry_their_defaults_and_check() -> None:
    mode = resolve_named_expression(
        ddl.LlmSchemaPlan.qualify("add_llm_playground_sessions_mode"), SQLITE, {}
    ).to_sql()[0]
    assert "DEFAULT 'chat'" in mode
    assert "CHECK (\"mode\" IN ('chat', 'simulate'))" in mode


def test_postgres_column_upgrades_are_idempotent_for_the_procedure() -> None:
    for _table, _column, definition in ddl.COLUMN_UPGRADES:
        sql = getattr(ddl, definition)(POSTGRES).to_sql()[0]
        assert "ADD COLUMN IF NOT EXISTS" in sql


def test_provisioning_procedures_share_one_plan() -> None:
    assert ProvisionLlmSchema.schema == AsyncProvisionLlmSchema.schema == ddl.SCHEMA
    assert [name for name, _params in ddl.LlmSchemaPlan.provision_steps(schema=ddl.SCHEMA)][
        0
    ].endswith(".create_llm_schema")


def test_schema_definition_refuses_before_sqlite_sees_it() -> None:
    with pytest.raises(UnsupportedFeatureError):
        ddl.create_llm_schema(SQLITE).to_sql()
    assert ddl.create_llm_schema(POSTGRES).to_sql()[0] == 'CREATE SCHEMA IF NOT EXISTS "llm"'
