# src/rhosocial/llm_center/models/impl/postgres/__init__.py

"""The PostgreSQL declarations of the ``llm`` schema.

``schema`` owns the typed DDL named queries (one function per table, index and
column upgrade) and ``migration`` owns the order a deployment applies them in,
including the provisioning and drop procedures. The records and the table
registry they serve are dialect-neutral and live two levels up; a second
database is a sibling package here and reuses those neutral pieces.
"""

from __future__ import annotations

from .migration import (
    SCHEMA_MODULE,
    AsyncDropLlmSchema,
    AsyncProvisionLlmSchema,
    DropLlmSchema,
    LlmSchemaPlan,
    ProvisionLlmSchema,
)
from .schema import (
    COLUMN_UPGRADES,
    CONTENT_TABLE,
    INDEXES,
    LOCAL_IDENTITY_INDEXES,
    LOCAL_IDENTITY_QUERIES,
    LOCAL_IDENTITY_TABLES,
    SCHEMA,
    TABLES,
    LlmLocalIdentityDdl,
    create_local_identity_index,
    create_local_identity_table,
    drop_local_identity_table,
)

__all__ = [
    "COLUMN_UPGRADES",
    "CONTENT_TABLE",
    "INDEXES",
    "LOCAL_IDENTITY_INDEXES",
    "LOCAL_IDENTITY_QUERIES",
    "LOCAL_IDENTITY_TABLES",
    "SCHEMA",
    "SCHEMA_MODULE",
    "TABLES",
    "AsyncDropLlmSchema",
    "AsyncProvisionLlmSchema",
    "DropLlmSchema",
    "LlmLocalIdentityDdl",
    "LlmSchemaPlan",
    "ProvisionLlmSchema",
    "create_local_identity_index",
    "create_local_identity_table",
    "drop_local_identity_table",
]
