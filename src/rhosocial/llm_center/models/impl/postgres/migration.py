# src/rhosocial/llm_center/models/impl/postgres/migration.py

"""The ``llm`` schema's migration list: the order a deployment applies it in.

The definitions themselves are the named queries of
:mod:`rhosocial.llm_center.models.impl.postgres.schema` -- this application keeps
one definition of every table, index and column upgrade, and this module only
orders them. Two surfaces read that order and none may disagree: the
provisioning procedures a deployment runs, and the applier used by tests
(``tests/ddl_support.py``).

A deployment applies the whole schema through the backend's own CLI, which runs
the procedures here -- nothing in this module renders or executes DDL itself:

.. code-block:: bash

    python -m rhosocial.activerecord.backend.impl.postgres named-procedure \
        rhosocial.llm_center.models.impl.postgres.migration.ProvisionLlmSchema \
        --database llm --named-connection myapp.connections.prod_db

``ProvisionLlmSchema`` and its asynchronous twin run schema, tables, column
upgrades, indexes, then the ``local`` identity tables, each step idempotent
where the backend advertises it. ``DropLlmSchema`` / ``AsyncDropLlmSchema`` tear
the tables down in reverse order. ``--describe`` shows the procedure and its
parameters without connecting, and every single statement can be applied or
previewed on its own through ``named-expression`` on the schema module.

The order is the schema itself, applied as a unit: the tables are one
provisioning step, and a change is an edit of a definition in the schema module
plus a column upgrade in the same file -- never a second copy of a statement.
"""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.named_expression import (
    AsyncProcedure,
    AsyncProcedureContext,
    Procedure,
    ProcedureContext,
)

from . import schema as _schema
from .schema import (
    COLUMN_UPGRADES,
    INDEXES,
    LOCAL_IDENTITY_INDEXES,
    LOCAL_IDENTITY_TABLES,
    SCHEMA,
    TABLES,
)

#: The module holding the DDL named queries these steps resolve.
SCHEMA_MODULE = _schema.__name__


class LlmSchemaPlan:
    """The order the definitions apply in, as qualified named-expression calls.

    The schema is one value: both provisioning procedures and the test applier
    read the order from here, so the synchronous and asynchronous surfaces
    cannot disagree about what a deployment needs.
    """

    @classmethod
    def qualify(cls, name: str) -> str:
        """The dotted path the resolver and the backend CLI accept."""
        return f"{SCHEMA_MODULE}.{name}"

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
