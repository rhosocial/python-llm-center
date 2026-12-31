# src/rhosocial/llm_center/models/__init__.py

"""The llm-center ActiveRecord side: the record declarations and their schema.

The family convention puts everything a database dialect decides in
``models/impl/<vendor>``: here that is the PostgreSQL named-query schema
(:mod:`~rhosocial.llm_center.models.impl.postgres.schema`) and the order a
deployment applies it in
(:mod:`~rhosocial.llm_center.models.impl.postgres.migration`). The records
(:mod:`~rhosocial.llm_center.models.records`) and the ``llm`` table registry
(:class:`LlmSchema`) are dialect-neutral and live here, so a second database
becomes a sibling package under ``impl`` and reuses them.

Nothing in this package is a request path: repositories in
:mod:`rhosocial.llm_center.storage` own the units of work, and the schema is
applied by the backend's own CLI.
"""

from __future__ import annotations

from .impl.postgres import (
    COLUMN_UPGRADES,
    CONTENT_TABLE,
    INDEXES,
    LOCAL_IDENTITY_INDEXES,
    LOCAL_IDENTITY_QUERIES,
    LOCAL_IDENTITY_TABLES,
    SCHEMA,
    TABLES,
    AsyncDropLlmSchema,
    AsyncProvisionLlmSchema,
    DropLlmSchema,
    LlmLocalIdentityDdl,
    LlmSchemaPlan,
    ProvisionLlmSchema,
)
from .records import (
    AsyncConfigAuditRecord,
    AsyncConfigSessionRecord,
    AsyncContentAuditRecord,
    AsyncContentRecord,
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
from .schema import LlmSchema

__all__ = [
    "COLUMN_UPGRADES",
    "CONTENT_TABLE",
    "INDEXES",
    "LOCAL_IDENTITY_INDEXES",
    "LOCAL_IDENTITY_QUERIES",
    "LOCAL_IDENTITY_TABLES",
    "SCHEMA",
    "TABLES",
    "AsyncConfigAuditRecord",
    "AsyncConfigSessionRecord",
    "AsyncContentAuditRecord",
    "AsyncContentRecord",
    "AsyncDropLlmSchema",
    "AsyncEvalScoreRecord",
    "AsyncIdempotencyRecord",
    "AsyncLocalUserAuditRecord",
    "AsyncLocalUserRecord",
    "AsyncModelVersionRecord",
    "AsyncPlaygroundAttachmentRecord",
    "AsyncPlaygroundMessageRecord",
    "AsyncPlaygroundSessionRecord",
    "AsyncPlaygroundSessionToolRecord",
    "AsyncPlaygroundTurnEventRecord",
    "AsyncPlaygroundTurnRecord",
    "AsyncPriceVersionRecord",
    "AsyncProvisionLlmSchema",
    "AsyncProviderAccountRecord",
    "AsyncProviderKeyVersionRecord",
    "AsyncQuotaPolicyRecord",
    "AsyncQuotaWindowRecord",
    "AsyncRequestAttemptRecord",
    "AsyncRequestRecord",
    "AsyncSchemaMigrationRecord",
    "AsyncSystemSettingRecord",
    "AsyncUsageLedgerRecord",
    "DropLlmSchema",
    "LlmLocalIdentityDdl",
    "LlmSchema",
    "LlmSchemaPlan",
    "ProvisionLlmSchema",
]
