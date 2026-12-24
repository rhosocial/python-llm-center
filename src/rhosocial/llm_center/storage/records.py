# src/rhosocial/llm_center/storage/records.py

"""Persistent operational state: accounts, key versions, catalog, requests,
usage, idempotency and quota policies.

Only the async twins are declared. The storage seam is async-only because it is
consumed exclusively by the async agentplane dispatch and the async PostgreSQL
pool; the lightweight CLI has no database at all, so a sync twin would be dead
code. This asymmetry is deliberate and documented in ``AGENTS.md``.

Rows never carry prompt or response content: request metadata, token counts,
costs and hashed idempotency fingerprints only. Provider secrets are not
stored here either -- only the key reference, fingerprint and version a
deployment keeps in its secret store.
"""

from __future__ import annotations

from dataclasses import field
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any, ClassVar

from rhosocial.activerecord.backend.expression.types import (
    BigIntType,
    DateTimeType,
    DecimalType,
    JsonBType,
    JsonType,
    TextType,
    VarCharType,
)
from rhosocial.activerecord.backend.type_adapter import JSONAdapter
from rhosocial.activerecord.base import (
    FieldProxy,
    IdentityAttribute,
    UseColumnAttributes,
    UseSqlType,
)
from rhosocial.activerecord.base.fields import UseAdapter
from rhosocial.activerecord.field import (
    CompositePKMixin,
    DefaultTimestampMixin,
    UtcTimestampMixin,
)
from rhosocial.activerecord.model import AsyncActiveRecord

#: Money columns: exact decimal, never float.
MONEY = DecimalType(precision=18, scale=6)
#: Evaluation scores: exact decimal like money, but not a currency amount.
SCORE = DecimalType(precision=18, scale=6)


class _PrincipalFields:
    """Opaque principal key shared by every row that is scoped to a caller.

    ``user`` principals are keyed by ``(issuer, subject)``; ``service``
    principals by ``(issuer, client_id)`` stored in ``subject``. No tenant
    column exists: the platform premise is single-tenant.
    """

    principal_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"


class AsyncProviderAccountRecord(UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord):
    """One provider account: endpoint plus a *reference* to its secret.

    The API key itself lives in the deployment's KMS/secret store. This row
    keeps only the reference, a fingerprint for rotation checks and a version.
    ``protocol`` names the wire protocol the account speaks (``openai_chat``
    and friends) and ``display_name`` is the operator-facing label.
    """

    __table_name__ = "llm_provider_accounts"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    provider: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    protocol: Annotated[str, UseSqlType(VarCharType(length=64))] = "openai_chat"
    display_name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    base_url: Annotated[str, UseSqlType(VarCharType(length=500))] = ""
    key_reference: Annotated[str, UseSqlType(VarCharType(length=500))] = ""
    key_fingerprint: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    key_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    region: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    is_active: bool = True

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncProviderKeyVersionRecord(UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord):
    """One version of a provider account's key: reference and fingerprint only.

    The secret material lives in the deployment's KMS/secret store; this row
    keeps where to find it (``key_reference``), a fingerprint for rotation
    checks and the version label. At most one row per account is ``active``;
    :class:`~rhosocial.llm_center.storage.repositories.AsyncProviderKeyRepository`
    enforces that invariant because a plain unique index cannot express it.
    """

    __table_name__ = "llm_provider_key_versions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    account_id: int = 0
    key_reference: Annotated[str, UseSqlType(VarCharType(length=500))] = ""
    key_fingerprint: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    key_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    status: Annotated[str, UseSqlType(VarCharType(length=16))] = "active"
    weight: int = 100

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncModelVersionRecord(UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord):
    """One catalog model version with its capability snapshot and price version."""

    __table_name__ = "llm_model_versions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    model_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    provider: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    upstream_model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    revision: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    display_name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    capabilities: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    price_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    is_active: bool = True

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPriceVersionRecord(UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord):
    """One immutable price version; rows are captured, never rewritten in place."""

    __table_name__ = "llm_price_versions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    currency: Annotated[str, UseSqlType(VarCharType(length=3))] = "USD"
    input_per_million: Annotated[Decimal, UseSqlType(MONEY)] = Decimal("0")
    output_per_million: Annotated[Decimal, UseSqlType(MONEY)] = Decimal("0")
    cached_input_per_million: Annotated[Decimal | None, UseSqlType(MONEY)] = None
    effective_from: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncRequestRecord(
    _PrincipalFields, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """Metadata of one served request: binding, usage, cost, outcome. No content."""

    __table_name__ = "llm_requests"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    trace_id: Annotated[str, UseSqlType(VarCharType(length=128))] = ""
    principal_client_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    #: The local user row this principal provisioned to (None before migration 9).
    local_user_id: int | None = None
    #: The OAuth client that presented the credential (call-chain metadata).
    caller_app_id: Annotated[str | None, UseSqlType(VarCharType(length=200))] = None
    #: The inbound ``X-Request-Id`` of the calling application.
    parent_request_id: Annotated[str | None, UseSqlType(VarCharType(length=200))] = None
    model_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    provider: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    upstream_model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    revision: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    price_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    finish_reason: Annotated[str, UseSqlType(VarCharType(length=32))] = ""
    status: Annotated[str, UseSqlType(VarCharType(length=16))] = "succeeded"
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cache_write_tokens: int = 0
    usage_source: Annotated[str, UseSqlType(VarCharType(length=16))] = "estimated"
    cost_amount: Annotated[Decimal, UseSqlType(MONEY)] = Decimal("0")
    cost_currency: Annotated[str, UseSqlType(VarCharType(length=3))] = "USD"
    latency_ms: int = 0
    ttft_ms: int | None = None
    #: Pre-output fallback attempts before the serving binding (0 = first try).
    fallback_count: int = 0

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncRequestAttemptRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One provider attempt of a request: binding, latency, outcome, error code.

    The row repeats the attempted binding (provider, protocol, upstream model,
    revision) so provider health is derivable without joining the catalog, and
    it carries no prompt or response content. ``ttft_ms`` is ``None`` when the
    attempt produced no output; ``retryable`` says the normalized error belongs
    to the pre-output fallback set and ``produced_output`` whether output had
    already started when the attempt ended.
    """

    __table_name__ = "llm_request_attempts"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    request_id: int = 0
    attempt_index: int = 0
    provider: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    protocol: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    upstream_model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    revision: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    latency_ms: int = 0
    ttft_ms: int | None = None
    outcome: Annotated[str, UseSqlType(VarCharType(length=16))] = "failed"
    error_code: Annotated[str, UseSqlType(VarCharType(length=32))] = ""
    retryable: bool = False
    produced_output: bool = False
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncUsageLedgerRecord(
    _PrincipalFields, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """Append-only accounting entries tied to a request and its idempotency key."""

    __table_name__ = "llm_usage_ledger"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    request_id: int | None = None
    entry_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "usage"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_amount: Annotated[Decimal, UseSqlType(MONEY)] = Decimal("0")
    cost_currency: Annotated[str, UseSqlType(VarCharType(length=3))] = "USD"
    price_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    idempotency_key: Annotated[str | None, UseSqlType(VarCharType(length=256))] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncIdempotencyRecord(_PrincipalFields, UtcTimestampMixin, AsyncActiveRecord):
    """One idempotency key per principal, guarding against double execution."""

    __table_name__ = "llm_idempotency_keys"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    idempotency_key: Annotated[str, UseSqlType(VarCharType(length=256))] = ""
    request_fingerprint: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    state: Annotated[str, UseSqlType(VarCharType(length=16))] = "in_progress"
    request_id: int | None = None
    expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncQuotaWindowRecord(
    _PrincipalFields, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """One counter window per principal and window kind, updated transactionally."""

    __table_name__ = "llm_quota_windows"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    window_kind: Annotated[str, UseSqlType(VarCharType(length=16))] = "minute"
    #: Unix seconds (UTC) of the window start: exact in every dialect.
    window_epoch: int = 0
    limit_tokens: int = 0
    reserved_tokens: int = 0
    used_tokens: int = 0

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncQuotaPolicyRecord(UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord):
    """One stored quota policy for a scope tuple; ``None`` columns are wildcards.

    The tuple ``(issuer, subject, client_id)`` is the policy's identity:
    :class:`~rhosocial.llm_center.storage.quota.AsyncQuotaPolicyRepository`
    enforces one row per tuple (SQL unique indexes treat NULLs as distinct, so
    the wildcard rows are guarded by the repository as well).
    """

    __table_name__ = "llm_quota_policies"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    subject: Annotated[str | None, UseSqlType(VarCharType(length=200))] = None
    client_id: Annotated[str | None, UseSqlType(VarCharType(length=200))] = None
    window_kind: Annotated[str, UseSqlType(VarCharType(length=16))] = "minute"
    limit_tokens: int = 0
    priority: int = 0
    is_active: bool = True

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncSchemaMigrationRecord(UtcTimestampMixin, AsyncActiveRecord):
    """The legacy application history: which step once created which object.

    The schema is now a set of named-query definitions applied by the backend
    CLI, so nothing writes this table any more. It stays declared (and stays
    provisioned) because an installation that the earlier migrator had already
    stamped keeps its rows, and dropping it would destroy that record for no
    gain.
    """

    __table_name__ = "llm_schema_migrations"
    __primary_key__ = "version"

    c: ClassVar[FieldProxy] = FieldProxy()

    version: int = 0
    name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    applied_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncContentRecord(
    CompositePKMixin, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """One encrypted content payload: the request or the response of a request.

    The authorization key is copied from the request row so a read can be
    scoped without joining; ``principal_client_id`` and ``trace_id`` are audit
    metadata only. ``ciphertext`` is AES-256-GCM and the AAD binds it to
    ``(request_id, content_kind, issuer, subject)``.

    The primary key is ``(id, created_at)`` because PostgreSQL requires the
    partition key in every unique constraint of a partitioned table. ``id`` is
    an application-generated UUID: SQLite cannot auto-increment a column that
    is only part of a composite key, and a generated surrogate keeps both
    backends on the same model declaration.
    """

    __table_name__ = "llm_content_records"
    __primary_key__ = ("id", "created_at")

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    request_id: int = 0
    principal_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    principal_client_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    trace_id: Annotated[str, UseSqlType(VarCharType(length=128))] = ""
    content_kind: Annotated[str, UseSqlType(VarCharType(length=16))] = "response"
    key_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    nonce: bytes = b""
    ciphertext: bytes = b""
    content_sha256: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    size_bytes: int = 0
    expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__

    @classmethod
    def table_partition(cls) -> Any:
        """Declare monthly range partitions where the dialect supports them.

        SQLite has no table partitioning, so the same model stays a plain table
        there; PostgreSQL gets ``PARTITION BY RANGE (created_at)`` and its child
        partitions are maintained by :class:`LlmSchema`.
        """
        try:
            dialect = cls.backend().dialect
        except Exception:  # noqa: BLE001 - unbound model: no partition clause
            return None
        if not dialect.supports_table_partitioning():
            return None
        from rhosocial.activerecord.backend.expression import Column
        from rhosocial.activerecord.backend.expression.statements.ddl_partition import (
            PartitionClause,
        )

        return PartitionClause(
            dialect,
            method="RANGE",
            keys=[Column(dialect, "created_at")],
        )


class AsyncContentAuditRecord(UtcTimestampMixin, AsyncActiveRecord):
    """Who read or purged which content, and with what outcome. Never content."""

    __table_name__ = "llm_content_audit"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    actor_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    action: Annotated[str, UseSqlType(VarCharType(length=16))] = "read"
    request_id: int = 0
    outcome: Annotated[str, UseSqlType(VarCharType(length=16))] = "ok"
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncEvalScoreRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One evaluation score for one request and metric. Never request content."""

    __table_name__ = "llm_eval_scores"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    request_id: int = 0
    metric_name: Annotated[str, UseSqlType(VarCharType(length=100))] = ""
    score: Annotated[Decimal, UseSqlType(SCORE)] = Decimal("0")
    source: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncDelegatedLinkRecord(
    _PrincipalFields, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """One delegated access link: the SHA-256 of its token, never the token.

    The plaintext token is returned by the creating repository call exactly
    once and is never written anywhere. ``state`` is ``active`` / ``revoked`` /
    ``exhausted``; expiry is read from ``expires_at`` and is not a stored
    state, so no expiry sweep is needed for correctness. The principal fields
    are the caller the link speaks for, and ``scopes`` is the comma-separated
    allowlisted subset it may exercise.
    """

    __table_name__ = "llm_delegated_links"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    token_hash: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    principal_client_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    scopes: Annotated[str, UseSqlType(VarCharType(length=1000))] = ""
    purpose: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    state: Annotated[str, UseSqlType(VarCharType(length=16))] = "active"
    max_uses: int = 1
    used_count: int = 0
    expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncDelegatedUseRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One redemption attempt of a delegated link: an audit row, never a token.

    ``link_id`` is ``None`` when the presented token matched no link at all,
    so even an unrecognized attempt is recorded without inventing an owner.
    The actor fields are the principal that presented the token, when the
    channel had one (MCP clients and signed-in Web visitors do).
    """

    __table_name__ = "llm_delegated_uses"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    link_id: int | None = None
    channel: Annotated[str, UseSqlType(VarCharType(length=16))] = "rest"
    outcome: Annotated[str, UseSqlType(VarCharType(length=16))] = "ok"
    actor_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncLocalUserRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One local user: an opaque principal key plus audit metadata.

    The identity is ``(issuer, subject, principal_type)`` under a database
    unique index; ``client_id`` is the last presenting OAuth client and
    ``status`` is ``active`` / ``disabled``. Nothing here is a profile: no
    name, email, role or group is stored.
    """

    __table_name__ = "llm_users"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    client_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    status: Annotated[str, UseSqlType(VarCharType(length=16))] = "active"
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    last_seen_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncLocalUserAuditRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One local-user lifecycle event: provisioned, seen or disabled.

    The actor is the principal that caused the event (the caller itself on
    provisioning, an operator when one disables a user). Never a profile.
    """

    __table_name__ = "llm_user_audit"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    local_user_id: int = 0
    action: Annotated[str, UseSqlType(VarCharType(length=16))] = "seen"
    actor_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncSystemSettingRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One stored deployment setting; a secret value is encrypted text.

    ``key`` is the registry key and the primary key: one row per setting, so a
    write is an upsert by key. ``value`` is plain text for an ordinary setting
    and an AES-GCM envelope for a secret one (``is_secret`` records which);
    the plaintext of a secret never reaches this table.
    """

    __table_name__ = "llm_system_settings"
    __primary_key__ = "key"

    c: ClassVar[FieldProxy] = FieldProxy()

    key: Annotated[str, UseSqlType(VarCharType(length=100))] = ""
    value: Annotated[str, UseSqlType(TextType())] = ""
    is_secret: bool = False
    updated_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncConfigAuditRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One configuration event: who changed which setting, never its value.

    Secret values are never written here: a ``set`` of a secret records only
    that it happened, and the session events record the session id.
    """

    __table_name__ = "llm_config_audit"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )
    actor_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    actor_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    action: Annotated[str, UseSqlType(VarCharType(length=32))] = "set"
    setting_key: Annotated[str, UseSqlType(VarCharType(length=100))] = ""
    detail: Annotated[str, UseSqlType(TextType())] = ""
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncConfigSessionRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One CLI-started configuration session.

    ``code_secret`` is the encrypted HOTP secret; the plaintext exists only in
    the CLI process that created the session. ``completed_at`` is set when the
    operator finishes from the Web page, ``expires_at`` bounds the session
    regardless. Expiry is derived from the timestamps, not a stored state.
    """

    __table_name__ = "llm_config_sessions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    code_secret: Annotated[str, UseSqlType(TextType())] = ""
    ip_allowlist: Annotated[str, UseSqlType(VarCharType(length=500))] = ""
    expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    completed_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPlaygroundSessionRecord(UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord):
    """One Playground conversation: its owner, summary state and revision.

    The owner is an opaque principal key ``(issuer, subject)`` -- never a
    profile. ``document_id`` is the application's own optional association
    (the center has no documents; the column is part of the agreed shape).
    ``summarized_through`` is the id of the last message the summary covers
    and ``revision`` is the optimistic lock of appends. ``mode`` tells a live
    chat (``chat``) from a recorded simulation run (``simulate``); migration
    14 adds it and carries the database CHECK of those two values.
    ``title_source`` says who owns the title: the derived fallback of the
    first user line (``derived``), the model's generated name (``generated``)
    or the user's own edit (``user``); migration 19 adds it with a
    ``derived`` default, so pre-existing rows upgrade as fallback titles. No
    foreign key ties this table to ``llm_requests``: a session outlives
    request-copy TTLs.
    """

    __table_name__ = "llm_playground_sessions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    owner_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    owner_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    document_id: Annotated[str | None, UseSqlType(VarCharType(length=36))] = None
    title: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    #: Who owns the title: derived | generated | user (migration 19).
    title_source: Annotated[str, UseSqlType(VarCharType(length=20))] = "derived"
    model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    mode: Annotated[str, UseSqlType(VarCharType(length=20))] = "chat"
    context_summary: Annotated[str, UseSqlType(TextType())] = ""
    summarized_through: Annotated[str | None, UseSqlType(VarCharType(length=36))] = None
    revision: Annotated[int, UseSqlType(BigIntType())] = 0
    archived_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPlaygroundMessageRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One Playground turn: server-assigned sequence, role and typed parts.

    ``parts`` is the JSONB array of assist part JSON (each with its
    ``schema_version``); ``token_count`` is what the turn cost or produced.
    ``provider``, ``upstream_model``, ``reasoning_effort``, ``cached_tokens``
    and ``cost`` are the per-turn facts of the answer: the serving provider, the
    provider-side model behind the catalog route, the composer's effort choice
    (recorded, never sent -- the chat contract has no such field), the cached
    input tokens the provider reported and the ``Cost`` JSON.
    ``context_usage`` is the turn's prompt accounting as JSONB (estimated
    composition plus actual usage), nullable because not every message is
    accounted. ``pinned`` marks a message the owner pinned: the context budget
    never trims it (migration 17 adds the column with a ``FALSE`` default).
    ``(session_id, seq)`` is unique, so a duplicated sequence is
    refused by the database even under concurrency. The sequence is assigned
    inside the session's revision-locked append, never by the client.
    """

    __table_name__ = "llm_playground_messages"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    session_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    seq: int = 0
    role: Annotated[str, UseSqlType(VarCharType(length=20))] = "user"
    # The driver must receive JSON text, not a Python list: PostgreSQL's JSONB
    # adapter only claims dicts, so a list would reach psycopg unadapted
    # ("cannot adapt type 'dict'"). JSONAdapter serializes on write and parses
    # back on read, on every backend; the column stays JSONB.
    parts: Annotated[
        list[Any],
        UseAdapter(JSONAdapter(), str),
        UseSqlType(JsonBType()),
    ] = []
    model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    provider: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    upstream_model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    reasoning_effort: Annotated[str, UseSqlType(VarCharType(length=20))] = ""
    cached_tokens: int = 0
    cost: Annotated[str, UseSqlType(VarCharType(length=512))] = ""
    # The turn's context accounting (estimated segments + actual usage), or
    # NULL for a message that was never accounted (older rows, simulations).
    # Same JSON-text-in-JSONB handling as parts: the driver gets text.
    context_usage: Annotated[
        dict[str, Any] | None,
        UseAdapter(JSONAdapter(), str),
        UseSqlType(JsonBType()),
    ] = None
    trace_id: Annotated[str, UseSqlType(VarCharType(length=100))] = ""
    token_count: int = 0
    #: The owner pinned this message: the context budget never trims it.
    pinned: bool = False
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPlaygroundAttachmentRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One stored media attachment: metadata plus the media-store key.

    The bytes never live in this row: ``storage_key`` addresses one file in the
    deployment's local media store, ``sha256`` and ``byte_size`` describe it and
    ``mime`` is the sniffed type. ``session_id`` is the owning session (the
    repository deletes attachment rows with their session, like messages --
    this schema declares no database foreign keys), ``message_id`` is optional
    because a reference is kept in the message parts themselves, and the
    creator's opaque principal key scopes every read. ``alt`` is the required
    accessible description stored with the reference.
    """

    __table_name__ = "llm_playground_attachments"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    session_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    message_id: Annotated[str | None, UseSqlType(VarCharType(length=36))] = None
    kind: Annotated[str, UseSqlType(VarCharType(length=20))] = "image"
    mime: Annotated[str, UseSqlType(VarCharType(length=100))] = ""
    byte_size: int = 0
    sha256: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    storage_key: Annotated[str, UseSqlType(VarCharType(length=100))] = ""
    alt: Annotated[str, UseSqlType(VarCharType(length=500))] = ""
    created_by_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    created_by_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPlaygroundSessionToolRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One tool enabled in one Playground session (migration 18).

    ``kind`` is ``mcp`` (``tool_id`` is a registered MCP server name) or
    ``skill`` (reserved for the skill phase). The owner columns repeat the
    session's owner so every read and write is scoped without a join, and
    ``(session_id, kind, tool_id)`` is unique: enabling a server twice is one
    row, not two. The row is deleted with its session, like its messages and
    attachments.
    """

    __table_name__ = "llm_playground_session_tools"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    session_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    kind: Annotated[str, UseSqlType(VarCharType(length=20))] = "mcp"
    tool_id: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    owner_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    owner_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPlaygroundTurnRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One resumable assistant turn: its executor, lease and last stored seq.

    A turn outlives the HTTP connection that started it: an executor holds it
    with a lease that it renews while working, ``state`` is the lifecycle
    (``running`` until the executor decides ``completed`` / ``failed`` /
    ``cancelled``, or the store reaps a lapsed lease as ``interrupted``) and
    ``last_seq`` is the seq of the last stored event, 0 before the first.
    ``owner`` is the executor's opaque identity, stored verbatim.
    ``session_id`` repeats the owning Playground session so a reader can check
    a turn belongs to the page it was opened from; migration 20 adds both this
    table and the event stream.
    """

    __table_name__ = "llm_playground_turns"
    __primary_key__ = "turn_id"

    c: ClassVar[FieldProxy] = FieldProxy()

    turn_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    session_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    owner: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    state: Annotated[str, UseSqlType(VarCharType(length=20))] = "running"
    started_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    updated_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    lease_expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    last_seq: Annotated[int, UseSqlType(BigIntType())] = 0

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__


class AsyncPlaygroundTurnEventRecord(CompositePKMixin, AsyncActiveRecord):
    """One stored assistant event of a turn (migration 20).

    ``(turn_id, seq)`` is the primary key: seqs are contiguous from 1 per turn
    and assigned by the store, never by a client. ``event`` is the JSONB form
    of an assist ``AssistantEvent`` (kept as data, so a new event kind stays
    readable), and ``session_id`` repeats the owning session for a
    session-scoped read without joining the turn row.
    """

    __table_name__ = "llm_playground_turn_events"
    __primary_key__ = ("turn_id", "seq")

    c: ClassVar[FieldProxy] = FieldProxy()

    turn_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    session_id: Annotated[str, UseSqlType(VarCharType(length=36))] = ""
    seq: int = 0
    # Same JSON-text-in-JSONB handling as the message parts: PostgreSQL's
    # adapter only claims dicts, so JSONAdapter serializes on write.
    event: Annotated[
        dict[str, Any],
        UseAdapter(JSONAdapter(), str),
        UseSqlType(JsonBType()),
    ] = field(default_factory=dict)
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        """The table this model maps (declared on the class)."""
        return cls.__table_name__
