# tests/ddl_support.py

"""Apply the named-query schema definitions to a test or bootstrap database.

The definitions in :mod:`rhosocial.llm_center.models.impl.postgres.schema` are
the single source of the schema, and a deployment applies them with the backend's
own CLI (``named-procedure ... ProvisionLlmSchema``). Tests and local bootstrap
apply the *same* definitions programmatically -- ``resolve_named_expression``
plus a backend execute -- so no second copy of the DDL exists. Nothing here is a
request path: it is a fixture, and it runs only where a test asked for a schema.
"""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.named_expression import resolve_named_expression
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from rhosocial.llm_center.models.impl.postgres.migration import LlmSchemaPlan
from rhosocial.llm_center.models.impl.postgres.schema import COLUMN_UPGRADES, SCHEMA
from rhosocial.llm_center.storage.module import LlmStorageModule


class SchemaApplier:
    """Apply the application's named DDL definitions in declaration order.

    ``CREATE TABLE IF NOT EXISTS`` is only emitted where the dialect advertises
    it, so the applier asks the introspector first: a second run adds nothing on
    either backend. ``ALTER TABLE ... ADD COLUMN`` has no portable ``IF NOT
    EXISTS`` at all, which is why every column upgrade is guarded here.
    """

    def __init__(self, backend: Any, *, schema: str | None = None) -> None:
        self._backend = backend
        self._schema = schema

    @classmethod
    async def provision_module(cls, module: LlmStorageModule, *, schema: str | None = None) -> None:
        """Provision the schema through one pooled connection of the module."""
        target = schema if schema is not None else module.schema
        async with module.connection() as backend:
            await cls(backend, schema=target).provision()

    @classmethod
    async def drop_module(cls, module: LlmStorageModule, *, schema: str | None = None) -> None:
        """Drop every operational table through one pooled connection."""
        target = schema if schema is not None else module.schema
        async with module.connection() as backend:
            await cls(backend, schema=target).drop()

    async def provision(self) -> None:
        """Apply schema, tables, column upgrades and indexes."""
        for definition, params in LlmSchemaPlan.provision_steps(schema=self._schema or SCHEMA):
            if await self._applies(definition, params):
                await self._execute(definition, params)

    async def drop(self) -> None:
        """Drop every table this application owns, in reverse order."""
        for definition, params in LlmSchemaPlan.drop_steps(schema=self._schema):
            await self._execute(definition, params)

    async def _applies(self, definition: str, params: dict[str, Any]) -> bool:
        """Whether this step still has work to do on this database."""
        name = definition.rsplit(".", 1)[-1]
        if name == "create_llm_schema":
            return bool(self._backend.dialect.supports_schema())
        if name == "create_local_identity_table":
            # The library's ``CREATE TABLE`` has no introspection of its own;
            # the applier asks the backend, exactly as it does for our tables.
            return not await self._backend.introspector.table_exists(
                params["table"], schema=self._schema
            )
        if name == "create_local_identity_index":
            existing = {
                info.name
                for info in await self._backend.introspector.list_indexes(
                    params["table"], schema=self._schema
                )
            }
            return params["index"] not in existing
        if name.startswith("create_"):
            table = name[len("create_") :]
            return not await self._backend.introspector.table_exists(table, schema=self._schema)
        if name.startswith("add_"):
            table, column = self._upgrade_targets(name)
            return not await self._backend.introspector.column_exists(
                table, column, schema=self._schema
            )
        return True

    def _upgrade_targets(self, definition: str) -> tuple[str, str]:
        """The ``(table, column)`` an upgrade definition adds."""
        return next(
            (table, column) for table, column, name in COLUMN_UPGRADES if name == definition
        )

    async def _execute(self, definition: str, params: dict[str, Any]) -> None:
        """Resolve one definition and execute the statement it produced."""
        statement = resolve_named_expression(definition, self._backend.dialect, params)
        sql, parameters = statement.to_sql()
        await self._backend.execute(
            sql, parameters, options=ExecutionOptions(stmt_type=StatementType.DDL)
        )
        self._backend.introspector.clear_cache()
