# src/rhosocial/llm_center/storage/repositories.py

"""Typed repositories over the operational-state records.

Each repository owns one unit of work: it borrows one pooled connection, runs
its statements in a transaction when it writes more than one row, and maps
backend failures to the normalized error vocabulary (``service_unavailable``,
fail-closed). Domain errors raised here keep their own codes.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, cast

from rhosocial.agentplane.errors import NotFound, ServiceUnavailable

from ..contracts.admin import (
    ModelVersionListResponse,
    ModelVersionView,
    ProviderAccountInput,
    ProviderAccountListResponse,
    ProviderAccountView,
    ProviderKeyStatus,
    ProviderKeyVersionList,
    ProviderKeyVersionView,
    UsageQuery,
    UsageSummary,
)
from ..contracts.attempts import ProviderHealthEntry, ProviderHealthQuery, RequestAttempt
from ..contracts.delegation import (
    DelegatedChannel,
    DelegatedLinkCreateInput,
    DelegatedLinkIssued,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkState,
    DelegatedLinkView,
    DelegatedRedemption,
    DelegatedUseOutcome,
)
from ..contracts.errors import InvalidRequest, QuotaExceeded
from ..contracts.evaluation import (
    EvalMetricSummary,
    EvalScoreInput,
    EvalScoreView,
    EvalSummary,
    EvalSummaryQuery,
)
from ..contracts.idempotency import IdempotencyClaim
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    Cost,
    EmbeddingsRequest,
    EmbeddingsResponse,
    InputUsage,
    ModelCapabilities,
    ModelCatalogResponse,
    ModelDescriptor,
    ModelPrice,
    ModelSelection,
    Usage,
)
from ..contracts.observability import (
    RequestLogEntry,
    RequestLogPage,
    RequestLogQuery,
    UsageBucket,
    UsageBucketQuery,
    UsageGroup,
    UsageSeries,
)
from ..contracts.principal import PrincipalKey, PrincipalType
from ..contracts.quota import QuotaPolicy, QuotaReservation, QuotaWindowUsage
from ..contracts.tracing import RequestProvenance
from .module import LlmStorageModule
from .records import (
    AsyncDelegatedLinkRecord,
    AsyncDelegatedUseRecord,
    AsyncEvalScoreRecord,
    AsyncIdempotencyRecord,
    AsyncModelVersionRecord,
    AsyncPriceVersionRecord,
    AsyncProviderAccountRecord,
    AsyncProviderKeyVersionRecord,
    AsyncQuotaWindowRecord,
    AsyncRequestAttemptRecord,
    AsyncRequestRecord,
    AsyncUsageLedgerRecord,
)

logger = logging.getLogger(__name__)


class AsyncRepository:
    """Shared plumbing: one storage seam, dialect-aware row locking."""

    def __init__(self, storage: LlmStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> LlmStorageModule:
        return self._storage

    @staticmethod
    def locked(query: Any) -> Any:
        """Add ``FOR UPDATE`` only where the dialect supports row locking.

        PostgreSQL (the deployment backend) takes the lock; SQLite (the local
        test backend) serializes writers another way and refuses the clause.
        """
        if query.backend().dialect.supports_for_update():
            return query.for_update()
        return query

    @staticmethod
    def as_utc(value: datetime | None) -> datetime | None:
        """Normalize what a driver returned to an aware UTC moment."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @staticmethod
    def unavailable(message: str, exc: BaseException) -> ServiceUnavailable:
        """One normalized diagnosis for a failed storage operation.

        The cause is logged with its traceback so an operator can see what the
        typed error hides; the returned error keeps only the exception class
        name, never a driver message that could carry values.
        """
        logger.warning("%s (%s)", message, type(exc).__name__, exc_info=exc)
        return ServiceUnavailable(message, details={"error": type(exc).__name__})


class AsyncCatalogRepository(AsyncRepository):
    """Provider accounts, model versions and immutable price versions."""

    def __init__(self, storage: LlmStorageModule) -> None:
        super().__init__(storage)

    @staticmethod
    def as_utc(value: datetime | None) -> datetime | None:
        """Normalize what a driver returned to an aware UTC moment."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    async def upsert_provider_account(self, account: ProviderAccountInput) -> ProviderAccountView:
        """Upsert one provider account by ``(provider, region)``; return the stored view.

        The account is reactivated on upsert. Only the secret *reference*,
        fingerprint and version are written: the key itself never enters this
        database.
        """
        try:
            async with self._storage.connection():
                async with AsyncProviderAccountRecord.transaction():
                    query = (
                        AsyncProviderAccountRecord.query()
                        .where(AsyncProviderAccountRecord.c.provider == account.provider)
                        .where(AsyncProviderAccountRecord.c.region == account.region)
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        record = AsyncProviderAccountRecord(
                            provider=account.provider,
                            region=account.region,
                        )
                    record.protocol = account.protocol
                    record.display_name = account.display_name
                    record.base_url = account.base_url
                    record.key_reference = account.key_reference
                    record.key_fingerprint = account.key_fingerprint
                    record.key_version = account.key_version
                    record.is_active = True
                    await record.save()
                    return self.provider_view(record)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("catalog storage unavailable", exc) from exc

    async def list_provider_accounts(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> ProviderAccountListResponse:
        """One page of provider accounts in stored id order; references only."""
        try:
            async with self._storage.connection():
                total = await AsyncProviderAccountRecord.query().count()
                records = (
                    await AsyncProviderAccountRecord.query()
                    .order_by(AsyncProviderAccountRecord.c.id)
                    .limit(limit)
                    .offset(offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc
        return ProviderAccountListResponse(
            accounts=tuple(self.provider_view(record) for record in records),
            limit=limit,
            offset=offset,
            total=int(total),
        )

    async def active_provider_accounts(self) -> tuple[ProviderAccountView, ...]:
        """Every active account in stored id order, references only.

        The runtime catalog resolver picks the first entry, so the order is
        part of the contract: the lowest-id active account serves the process.
        """
        try:
            async with self._storage.connection():
                records = (
                    await AsyncProviderAccountRecord.query()
                    .where(
                        AsyncProviderAccountRecord.c.is_active == True  # noqa: E712 - SQL predicate
                    )
                    .order_by(AsyncProviderAccountRecord.c.id)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc
        return tuple(self.provider_view(record) for record in records)

    async def get_provider_account(self, account_id: int) -> ProviderAccountView | None:
        """One account by id, or ``None`` when it does not exist."""
        try:
            async with self._storage.connection():
                record = await AsyncProviderAccountRecord.find_one(
                    AsyncProviderAccountRecord.c.id == account_id
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc
        if record is None:
            return None
        return self.provider_view(record)

    async def disable_provider_account(self, account_id: int) -> ProviderAccountView | None:
        """Mark an account inactive; ``None`` when it does not exist.

        This is a state change only: no secret is read, rotated or removed.
        """
        try:
            async with self._storage.connection():
                async with AsyncProviderAccountRecord.transaction():
                    query = AsyncProviderAccountRecord.query().where(
                        AsyncProviderAccountRecord.c.id == account_id
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        return None
                    record.is_active = False
                    await record.save()
                    return self.provider_view(record)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc

    async def delete_provider_account(self, account_id: int) -> bool:
        """Delete one account row; return whether it existed.

        This is a state change only: the secret reference is discarded with the
        row, but nothing in the secret store is touched.
        """
        try:
            async with self._storage.connection():
                async with AsyncProviderAccountRecord.transaction():
                    query = AsyncProviderAccountRecord.query().where(
                        AsyncProviderAccountRecord.c.id == account_id
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        return False
                    await record.delete()
                    return True
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc

    @staticmethod
    def provider_view(record: AsyncProviderAccountRecord) -> ProviderAccountView:
        """Project a record onto the public view -- never the secret."""
        return ProviderAccountView(
            id=int(record.id or 0),
            provider=record.provider,
            protocol=record.protocol,
            display_name=record.display_name,
            region=record.region,
            base_url=record.base_url,
            key_reference=record.key_reference,
            key_fingerprint=record.key_fingerprint,
            key_version=record.key_version,
            is_active=bool(record.is_active),
        )

    async def save_price(self, price: ModelPrice, *, effective_from: datetime | None = None) -> int:
        """Insert an immutable price version; an existing identical row is reused."""
        try:
            async with self._storage.connection():
                async with AsyncPriceVersionRecord.transaction():
                    query = AsyncPriceVersionRecord.query().where(
                        AsyncPriceVersionRecord.c.version == price.version
                    )
                    record = await self.locked(query).one()
                    if record is not None:
                        if (
                            record.currency != price.currency
                            or record.input_per_million != price.input_per_million
                            or record.output_per_million != price.output_per_million
                            or record.cached_input_per_million != price.cached_input_per_million
                        ):
                            raise InvalidRequest(
                                "price version already exists with different values",
                                details={"price_version": price.version},
                            )
                        return int(record.id or 0)
                    record = AsyncPriceVersionRecord(
                        version=price.version,
                        currency=price.currency,
                        input_per_million=price.input_per_million,
                        output_per_million=price.output_per_million,
                        cached_input_per_million=price.cached_input_per_million,
                        effective_from=effective_from,
                    )
                    await record.save()
                    return int(record.id or 0)
        except InvalidRequest:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc

    async def save_model(self, descriptor: ModelDescriptor) -> int:
        """Upsert one catalog model version by ``(model_id, revision)``."""
        try:
            async with self._storage.connection():
                async with AsyncModelVersionRecord.transaction():
                    query = (
                        AsyncModelVersionRecord.query()
                        .where(AsyncModelVersionRecord.c.model_id == descriptor.id)
                        .where(AsyncModelVersionRecord.c.revision == descriptor.revision)
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        record = AsyncModelVersionRecord(
                            model_id=descriptor.id,
                            revision=descriptor.revision,
                        )
                    record.provider = descriptor.provider
                    record.upstream_model = descriptor.upstream_model
                    record.display_name = descriptor.display_name
                    record.capabilities = descriptor.capabilities.model_dump(mode="json")
                    record.price_version = descriptor.price.version
                    record.is_active = True
                    await record.save()
                    return int(record.id or 0)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc

    async def price_for(self, version: str) -> ModelPrice | None:
        """The captured price version, or ``None`` when it is not registered."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncPriceVersionRecord.query()
                    .where(AsyncPriceVersionRecord.c.version == version)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc
        if record is None:
            return None
        return ModelPrice(
            version=record.version,
            currency=record.currency,
            input_per_million=record.input_per_million,
            output_per_million=record.output_per_million,
            cached_input_per_million=record.cached_input_per_million,
        )

    @classmethod
    def descriptor_for(
        cls,
        record: AsyncModelVersionRecord,
        price: AsyncPriceVersionRecord,
    ) -> ModelDescriptor:
        """Project one stored model row and its price row onto the descriptor."""
        return ModelDescriptor(
            id=record.model_id,
            provider=record.provider,
            upstream_model=record.upstream_model,
            revision=record.revision,
            display_name=record.display_name,
            capabilities=ModelCapabilities.model_validate(record.capabilities),
            price=ModelPrice(
                version=price.version,
                currency=price.currency,
                input_per_million=price.input_per_million,
                output_per_million=price.output_per_million,
                cached_input_per_million=price.cached_input_per_million,
            ),
        )

    @classmethod
    def model_version_view(
        cls,
        record: AsyncModelVersionRecord,
        price: AsyncPriceVersionRecord,
    ) -> ModelVersionView:
        """The stored model version plus the ids of the rows that back it."""
        return ModelVersionView(
            id=int(record.id or 0),
            price_id=int(price.id or 0),
            model=cls.descriptor_for(record, price),
            is_active=bool(record.is_active),
        )

    @classmethod
    def missing_price(cls, record: AsyncModelVersionRecord) -> ServiceUnavailable:
        """One normalized refusal for a model row whose price row vanished."""
        return ServiceUnavailable(
            "catalog model references an unknown price version",
            details={"model_id": record.model_id, "price_version": record.price_version},
        )

    async def list_models(self) -> ModelCatalogResponse:
        """Every active model version, with the price its descriptor captured."""
        try:
            async with self._storage.connection():
                records = (
                    await AsyncModelVersionRecord.query()
                    .where(
                        AsyncModelVersionRecord.c.is_active == True  # noqa: E712 - SQL predicate
                    )
                    .order_by(AsyncModelVersionRecord.c.model_id)
                    .all()
                )
                descriptors: list[ModelDescriptor] = []
                for record in records:
                    price = (
                        await AsyncPriceVersionRecord.query()
                        .where(AsyncPriceVersionRecord.c.version == record.price_version)
                        .one()
                    )
                    if price is None:
                        raise self.missing_price(record)
                    descriptors.append(self.descriptor_for(record, price))
                return ModelCatalogResponse(models=tuple(descriptors))
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc

    async def list_model_versions(
        self,
        *,
        include_inactive: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> ModelVersionListResponse:
        """One page of stored model versions in ``(model_id, revision)`` order.

        Unlike :meth:`list_models` (the runtime catalog) this is the operator
        listing: inactive versions stay visible unless the caller filters them.
        """
        try:
            async with self._storage.connection():
                count_query = AsyncModelVersionRecord.query()
                page_query = AsyncModelVersionRecord.query()
                if not include_inactive:
                    predicate = (
                        AsyncModelVersionRecord.c.is_active == True  # noqa: E712 - SQL predicate
                    )
                    count_query = count_query.where(predicate)
                    page_query = page_query.where(predicate)
                total = await count_query.count()
                records = (
                    await page_query.order_by(
                        AsyncModelVersionRecord.c.model_id,
                        AsyncModelVersionRecord.c.revision,
                    )
                    .limit(limit)
                    .offset(offset)
                    .all()
                )
                versions: list[ModelVersionView] = []
                for record in records:
                    price = (
                        await AsyncPriceVersionRecord.query()
                        .where(AsyncPriceVersionRecord.c.version == record.price_version)
                        .one()
                    )
                    if price is None:
                        raise self.missing_price(record)
                    versions.append(self.model_version_view(record, price))
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc
        return ModelVersionListResponse(
            versions=tuple(versions), limit=limit, offset=offset, total=int(total)
        )

    async def get_model_version(self, model_id: str, revision: str) -> ModelVersionView | None:
        """One stored model version by ``(model_id, revision)``, active or not."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncModelVersionRecord.query()
                    .where(AsyncModelVersionRecord.c.model_id == model_id)
                    .where(AsyncModelVersionRecord.c.revision == revision)
                    .one()
                )
                if record is None:
                    return None
                price = (
                    await AsyncPriceVersionRecord.query()
                    .where(AsyncPriceVersionRecord.c.version == record.price_version)
                    .one()
                )
                if price is None:
                    raise self.missing_price(record)
                return self.model_version_view(record, price)
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc

    async def disable_model_version(
        self,
        model_id: str,
        revision: str,
    ) -> ModelVersionView | None:
        """Mark one model version inactive; ``None`` when it does not exist."""
        try:
            async with self._storage.connection():
                async with AsyncModelVersionRecord.transaction():
                    query = (
                        AsyncModelVersionRecord.query()
                        .where(AsyncModelVersionRecord.c.model_id == model_id)
                        .where(AsyncModelVersionRecord.c.revision == revision)
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        return None
                    record.is_active = False
                    await record.save()
                    price = (
                        await AsyncPriceVersionRecord.query()
                        .where(AsyncPriceVersionRecord.c.version == record.price_version)
                        .one()
                    )
                    if price is None:
                        raise self.missing_price(record)
                    return self.model_version_view(record, price)
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc


class AsyncProviderKeyRepository(AsyncRepository):
    """Key versions of provider accounts, with at most one active per account.

    ``active`` is an invariant, not a suggestion: every operation that makes a
    row active first retires the account's other active rows in the same
    transaction. The provider-account row keeps mirroring the active version
    (reference, fingerprint, label) for consumers that predate versions; when
    no version is active its key fields are cleared.

    Only references and fingerprints are stored or returned. Listing a key
    version never includes the reference at all, and no output ever carries
    secret material.
    """

    ACTIVE = "active"
    RETIRED = "retired"
    REVOKED = "revoked"

    @classmethod
    def status_rank(cls, status: str) -> int:
        """Listing order: active first, then retired, then revoked."""
        if status == cls.ACTIVE:
            return 0
        if status == cls.RETIRED:
            return 1
        return 2

    @classmethod
    def view(cls, record: AsyncProviderKeyVersionRecord) -> ProviderKeyVersionView:
        """Project a stored row onto the public view (no reference)."""
        return ProviderKeyVersionView(
            id=int(record.id or 0),
            account_id=record.account_id,
            key_version=record.key_version,
            key_fingerprint=record.key_fingerprint,
            status=cast(ProviderKeyStatus, record.status),
            weight=record.weight,
            created_at=AsyncRepository.as_utc(record.created_at),
        )

    @classmethod
    def sorted_for_listing(
        cls, records: list[AsyncProviderKeyVersionRecord]
    ) -> list[AsyncProviderKeyVersionRecord]:
        """Active first, then weight (highest first), then newest first."""
        return sorted(
            records,
            key=lambda record: (
                cls.status_rank(record.status),
                -record.weight,
                -int(record.id or 0),
            ),
        )

    async def account(self, account_id: int, *, lock: bool = False) -> AsyncProviderAccountRecord:
        """The account a key version belongs to, or ``not_found``.

        Mutations lock the account row on dialects that support it: every key
        change of one account is then serialized, which is what keeps the
        single-active invariant true under concurrency.
        """
        query = AsyncProviderAccountRecord.query().where(
            AsyncProviderAccountRecord.c.id == account_id
        )
        record = await (self.locked(query) if lock else query).one()
        if record is None:
            raise NotFound(
                "provider account does not exist",
                details={"account_id": account_id},
            )
        return cast(AsyncProviderAccountRecord, record)

    async def active_records(self, account_id: int) -> list[AsyncProviderKeyVersionRecord]:
        """Every ``active`` row of an account, best candidate first."""
        records = (
            await AsyncProviderKeyVersionRecord.query()
            .where(AsyncProviderKeyVersionRecord.c.account_id == account_id)
            .all()
        )
        active = [record for record in records if record.status == self.ACTIVE]
        return sorted(active, key=lambda record: (-record.weight, -int(record.id or 0)))

    async def mirror_account(
        self,
        account: AsyncProviderAccountRecord,
        record: AsyncProviderKeyVersionRecord | None,
    ) -> None:
        """Point the compatibility columns at the active version (or clear)."""
        account.key_reference = record.key_reference if record is not None else ""
        account.key_fingerprint = record.key_fingerprint if record is not None else ""
        account.key_version = record.key_version if record is not None else ""
        await account.save()

    async def retire_other_active(
        self,
        account_id: int,
        keep: str | None = None,
    ) -> None:
        """Retire every active row except *keep*; the invariant's enforcement."""
        for record in await self.active_records(account_id):
            if keep is not None and record.key_version == keep:
                continue
            record.status = self.RETIRED
            await record.save()

    async def add(
        self,
        account_id: int,
        key_reference: str,
        key_fingerprint: str,
        key_version: str,
        *,
        weight: int = 100,
        activate: bool = True,
    ) -> ProviderKeyVersionView:
        """Add a version; activating it rotates the account in one transaction."""
        try:
            async with self._storage.connection():
                async with AsyncProviderKeyVersionRecord.transaction():
                    account = await self.account(account_id, lock=True)
                    existing = (
                        await AsyncProviderKeyVersionRecord.query()
                        .where(AsyncProviderKeyVersionRecord.c.account_id == account_id)
                        .where(AsyncProviderKeyVersionRecord.c.key_version == key_version)
                        .one()
                    )
                    if existing is not None:
                        raise InvalidRequest(
                            "key version already exists for this account",
                            details={"account_id": account_id, "key_version": key_version},
                        )
                    if activate:
                        await self.retire_other_active(account_id)
                    record = AsyncProviderKeyVersionRecord(
                        account_id=account_id,
                        key_reference=key_reference,
                        key_fingerprint=key_fingerprint,
                        key_version=key_version,
                        status=self.ACTIVE if activate else self.RETIRED,
                        weight=weight,
                    )
                    await record.save()
                    if activate:
                        await self.mirror_account(account, record)
                    return self.view(record)
        except (InvalidRequest, NotFound):
            raise
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("provider key storage unavailable", exc) from exc

    async def activate(self, account_id: int, key_version: str) -> ProviderKeyVersionView:
        """Make one version active, retiring the previous one in the transaction."""
        try:
            async with self._storage.connection():
                async with AsyncProviderKeyVersionRecord.transaction():
                    account = await self.account(account_id, lock=True)
                    record = (
                        await AsyncProviderKeyVersionRecord.query()
                        .where(AsyncProviderKeyVersionRecord.c.account_id == account_id)
                        .where(AsyncProviderKeyVersionRecord.c.key_version == key_version)
                        .one()
                    )
                    if record is None:
                        raise NotFound(
                            "key version does not exist for this account",
                            details={"account_id": account_id, "key_version": key_version},
                        )
                    if record.status == self.REVOKED:
                        raise InvalidRequest(
                            "a revoked key version cannot be activated",
                            details={"account_id": account_id, "key_version": key_version},
                        )
                    await self.retire_other_active(account_id, keep=key_version)
                    record.status = self.ACTIVE
                    await record.save()
                    await self.mirror_account(account, record)
                    return self.view(record)
        except (InvalidRequest, NotFound):
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("provider key storage unavailable", exc) from exc

    async def retire(self, account_id: int, key_version: str) -> ProviderKeyVersionView:
        """Take one version out of service; the account mirrors the survivor."""
        try:
            async with self._storage.connection():
                async with AsyncProviderKeyVersionRecord.transaction():
                    account = await self.account(account_id, lock=True)
                    record = (
                        await AsyncProviderKeyVersionRecord.query()
                        .where(AsyncProviderKeyVersionRecord.c.account_id == account_id)
                        .where(AsyncProviderKeyVersionRecord.c.key_version == key_version)
                        .one()
                    )
                    if record is None:
                        raise NotFound(
                            "key version does not exist for this account",
                            details={"account_id": account_id, "key_version": key_version},
                        )
                    record.status = self.RETIRED
                    await record.save()
                    survivors = await self.active_records(account_id)
                    await self.mirror_account(account, survivors[0] if survivors else None)
                    return self.view(record)
        except NotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("provider key storage unavailable", exc) from exc

    async def revoke(self, account_id: int, key_version: str) -> ProviderKeyVersionView:
        """Permanently revoke one version; a revoked version cannot come back."""
        try:
            async with self._storage.connection():
                async with AsyncProviderKeyVersionRecord.transaction():
                    account = await self.account(account_id, lock=True)
                    record = (
                        await AsyncProviderKeyVersionRecord.query()
                        .where(AsyncProviderKeyVersionRecord.c.account_id == account_id)
                        .where(AsyncProviderKeyVersionRecord.c.key_version == key_version)
                        .one()
                    )
                    if record is None:
                        raise NotFound(
                            "key version does not exist for this account",
                            details={"account_id": account_id, "key_version": key_version},
                        )
                    record.status = self.REVOKED
                    await record.save()
                    survivors = await self.active_records(account_id)
                    await self.mirror_account(account, survivors[0] if survivors else None)
                    return self.view(record)
        except NotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("provider key storage unavailable", exc) from exc

    async def active_for(self, account_id: int) -> ProviderKeyVersionView | None:
        """The active version chosen by status, then weight (highest wins)."""
        try:
            async with self._storage.connection():
                active = await self.active_records(account_id)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("provider key storage unavailable", exc) from exc
        return self.view(active[0]) if active else None

    async def list_versions(self, account_id: int) -> ProviderKeyVersionList:
        """Every version of an account: fingerprint, label and status only."""
        try:
            async with self._storage.connection():
                await self.account(account_id)
                records = (
                    await AsyncProviderKeyVersionRecord.query()
                    .where(AsyncProviderKeyVersionRecord.c.account_id == account_id)
                    .all()
                )
        except NotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("provider key storage unavailable", exc) from exc
        return ProviderKeyVersionList(
            account_id=account_id,
            keys=tuple(self.view(record) for record in self.sorted_for_listing(records)),
        )


class AsyncUsageRepository(AsyncRepository):
    """Request metadata and the append-only usage ledger."""

    async def record_request(
        self,
        request: ChatRequest,
        selection: ModelSelection,
        principal: PrincipalKey,
        response: ChatResponse | None,
        *,
        status: str,
        finish_reason: str,
        usage: Usage,
        cost: Cost,
        latency_ms: int,
        trace_id: str = "",
        ttft_ms: int | None = None,
        attempts: tuple[RequestAttempt, ...] = (),
        provenance: RequestProvenance | None = None,
    ) -> int:
        """Append the request row, its ledger entry and its attempt rows in one transaction."""
        binding = selection.binding
        local_user_id: int | None = None
        caller_app_id: str | None = None
        parent_request_id: str | None = None
        if provenance is not None:
            local_user_id = provenance.local_user_id
            caller_app_id = provenance.caller_app_id or None
            parent_request_id = provenance.parent_request_id or None
        record = AsyncRequestRecord(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            principal_type=principal.principal_type,
            principal_client_id=principal.client_id,
            trace_id=trace_id or (response.trace_id if response is not None else ""),
            local_user_id=local_user_id,
            caller_app_id=caller_app_id,
            parent_request_id=parent_request_id,
            model_id=binding.model,
            provider=binding.provider,
            upstream_model=binding.upstream_model,
            revision=binding.revision,
            price_version=cost.price_version,
            finish_reason=finish_reason,
            status=status,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            usage_source=usage.source,
            cost_amount=cost.amount,
            cost_currency=cost.currency,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            # A failed request has no response to read the chain from; the
            # attempt rows are then the source: every attempt after the first
            # one followed a fallback.
            fallback_count=(
                len(response.fallback) if response is not None else max(0, len(attempts) - 1)
            ),
        )
        ledger = AsyncUsageLedgerRecord(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            principal_type=principal.principal_type,
            entry_type="usage" if status == "succeeded" else "aborted",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_amount=cost.amount,
            cost_currency=cost.currency,
            price_version=cost.price_version,
            idempotency_key=request.idempotency_key,
        )
        return await self.save_accounting_rows(record, ledger, attempts)

    async def record_embeddings_request(
        self,
        request: EmbeddingsRequest,
        selection: ModelSelection,
        principal: PrincipalKey,
        response: EmbeddingsResponse,
        *,
        status: str,
        usage: InputUsage,
        cost: Cost,
        latency_ms: int,
        trace_id: str = "",
    ) -> int:
        """Append one embeddings request row and its ledger entry.

        The request table is operation-neutral metadata: an input-only
        operation stores ``output_tokens=0`` because it has no output side,
        never a fabricated count.
        """
        binding = selection.binding
        record = AsyncRequestRecord(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            principal_type=principal.principal_type,
            principal_client_id=principal.client_id,
            trace_id=trace_id or response.trace_id,
            model_id=binding.model,
            provider=binding.provider,
            upstream_model=binding.upstream_model,
            revision=binding.revision,
            price_version=cost.price_version,
            finish_reason="stop",
            status=status,
            input_tokens=usage.input_tokens,
            output_tokens=0,
            cached_tokens=0,
            usage_source=usage.source,
            cost_amount=cost.amount,
            cost_currency=cost.currency,
            latency_ms=latency_ms,
        )
        ledger = AsyncUsageLedgerRecord(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            principal_type=principal.principal_type,
            entry_type="usage" if status == "succeeded" else "aborted",
            input_tokens=usage.input_tokens,
            output_tokens=0,
            cost_amount=cost.amount,
            cost_currency=cost.currency,
            price_version=cost.price_version,
            idempotency_key=request.idempotency_key,
        )
        return await self.save_accounting_rows(record, ledger)

    async def save_accounting_rows(
        self,
        record: AsyncRequestRecord,
        ledger: AsyncUsageLedgerRecord,
        attempts: tuple[RequestAttempt, ...] = (),
    ) -> int:
        """Write one request row, its ledger entry and its attempt rows in one transaction.

        The attempts share the request row's unit of work on purpose: a
        request is never visible without the attempts it was made of, and a
        failure rolls all of them back together.
        """
        try:
            async with self._storage.connection():
                async with AsyncRequestRecord.transaction():
                    await record.save()
                    ledger.request_id = record.id
                    await ledger.save()
                    request_id = int(record.id or 0)
                    for attempt in attempts:
                        await AsyncRequestAttemptRecord(
                            request_id=request_id,
                            attempt_index=attempt.attempt_index,
                            provider=attempt.provider,
                            protocol=attempt.protocol,
                            upstream_model=attempt.upstream_model,
                            revision=attempt.revision,
                            latency_ms=attempt.latency_ms,
                            ttft_ms=attempt.ttft_ms,
                            outcome=attempt.outcome,
                            error_code=attempt.error_code,
                            retryable=attempt.retryable,
                            produced_output=attempt.produced_output,
                            created_at=record.created_at,
                        ).save()
                    return request_id
        except Exception as exc:  # noqa: BLE001
            raise AsyncRepository.unavailable("usage storage unavailable", exc) from exc

    async def summarize(self, query: UsageQuery) -> UsageSummary:
        """Aggregate request metadata over the ledger's filters.

        The aggregation runs in Python over the matching rows: the P0 window is
        operational metadata, and a portable query beats a dialect-specific
        aggregate. A future slice can push it into SQL without changing the
        contract.
        """
        try:
            async with self._storage.connection():
                builder = AsyncRequestRecord.query()
                if query.principal_issuer is not None:
                    builder = builder.where(
                        AsyncRequestRecord.c.principal_issuer == query.principal_issuer
                    )
                if query.principal_subject is not None:
                    builder = builder.where(
                        AsyncRequestRecord.c.principal_subject == query.principal_subject
                    )
                if query.since is not None:
                    builder = builder.where(
                        AsyncRequestRecord.c.created_at >= self.as_utc(query.since)
                    )
                if query.until is not None:
                    builder = builder.where(
                        AsyncRequestRecord.c.created_at <= self.as_utc(query.until)
                    )
                rows = await builder.all()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("usage storage unavailable", exc) from exc
        return self.summary_of(rows)

    async def list_requests(self, query: RequestLogQuery) -> RequestLogPage:
        """One offset page of the request log, newest first, with the total."""
        try:
            async with self._storage.connection():
                total = await self.request_query(query).count()
                records = await (
                    self.request_query(query)
                    .order_by(
                        (AsyncRequestRecord.c.created_at, "DESC"),
                        (AsyncRequestRecord.c.id, "DESC"),
                    )
                    .limit(query.limit)
                    .offset(query.offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("usage storage unavailable", exc) from exc
        return RequestLogPage(
            entries=tuple(self.log_entry(record) for record in records),
            limit=query.limit,
            offset=query.offset,
            total=int(total),
        )

    async def get_request(self, request_id: int) -> RequestLogEntry | None:
        """One request by id, or ``None`` when it does not exist."""
        try:
            async with self._storage.connection():
                record = await AsyncRequestRecord.find_one(AsyncRequestRecord.c.id == request_id)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("usage storage unavailable", exc) from exc
        if record is None:
            return None
        return self.log_entry(record)

    async def usage_series(
        self,
        query: UsageBucketQuery,
        *,
        now: datetime | None = None,
    ) -> UsageSeries:
        """Bucket the matching requests over the query's bounded UTC window.

        ``now`` resolves the window defaults (last seven days); tests pass an
        explicit moment instead of reading the wall clock.
        """
        since, until = query.window(now or datetime.now(timezone.utc))
        try:
            async with self._storage.connection():
                builder = AsyncRequestRecord.query()
                builder = builder.where(AsyncRequestRecord.c.created_at >= self.as_utc(since))
                builder = builder.where(AsyncRequestRecord.c.created_at <= self.as_utc(until))
                if query.principal_issuer is not None:
                    builder = builder.where(
                        AsyncRequestRecord.c.principal_issuer == query.principal_issuer
                    )
                if query.principal_subject is not None:
                    builder = builder.where(
                        AsyncRequestRecord.c.principal_subject == query.principal_subject
                    )
                rows = await builder.all()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("usage storage unavailable", exc) from exc
        return self.series_of(query, since, until, rows)

    async def provider_health(
        self,
        query: ProviderHealthQuery,
        *,
        now: datetime | None = None,
    ) -> tuple[ProviderHealthEntry, ...]:
        """Aggregate the attempt facts of one bounded window by provider and protocol.

        ``now`` resolves the window defaults (last seven days); tests pass an
        explicit moment instead of reading the wall clock. Rows are aggregated
        in Python so the result is identical on PostgreSQL and SQLite.
        """
        since, until = query.window(now or datetime.now(timezone.utc))
        try:
            async with self._storage.connection():
                builder = AsyncRequestAttemptRecord.query()
                builder = builder.where(
                    AsyncRequestAttemptRecord.c.created_at >= self.as_utc(since)
                )
                builder = builder.where(
                    AsyncRequestAttemptRecord.c.created_at <= self.as_utc(until)
                )
                rows = await builder.all()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("usage storage unavailable", exc) from exc
        return self.health_of(rows)

    @classmethod
    def health_of(
        cls,
        rows: Sequence[AsyncRequestAttemptRecord],
    ) -> tuple[ProviderHealthEntry, ...]:
        """Group attempt rows by ``(provider, protocol)``, key-sorted."""
        grouped: dict[tuple[str, str], list[AsyncRequestAttemptRecord]] = {}
        for row in rows:
            grouped.setdefault((row.provider, row.protocol), []).append(row)
        entries: list[ProviderHealthEntry] = []
        for (provider, protocol), group in sorted(grouped.items()):
            attempts = len(group)
            failures = sum(1 for row in group if row.outcome != "served")
            latencies = [row.latency_ms for row in group]
            entries.append(
                ProviderHealthEntry(
                    provider=provider,
                    protocol=protocol,
                    attempts=attempts,
                    failures=failures,
                    failure_rate=cls.rate(failures, attempts),
                    average_latency_ms=cls.average(sum(latencies), attempts),
                    p95_latency_ms=cls.percentile(latencies, 95),
                )
            )
        return tuple(entries)

    @staticmethod
    def rate(numerator: int, denominator: int) -> Decimal:
        """An exact ratio with six decimal places (zero without a denominator)."""
        if denominator <= 0:
            return Decimal("0")
        return (Decimal(numerator) / Decimal(denominator)).quantize(Decimal("0.000001"))

    @staticmethod
    def percentile(values: Sequence[int], rank: int) -> int:
        """Nearest-rank percentile of unsorted values (0 for an empty list)."""
        if not values:
            return 0
        ordered = sorted(values)
        position = max(1, -(-len(ordered) * rank // 100))  # ceil(n * rank / 100)
        return ordered[min(position, len(ordered)) - 1]

    @classmethod
    def request_query(cls, query: RequestLogQuery) -> Any:
        """The filtered request query shared by the listing and its count."""
        builder = AsyncRequestRecord.query()
        if query.principal_issuer is not None:
            builder = builder.where(AsyncRequestRecord.c.principal_issuer == query.principal_issuer)
        if query.principal_subject is not None:
            builder = builder.where(
                AsyncRequestRecord.c.principal_subject == query.principal_subject
            )
        if query.since is not None:
            builder = builder.where(AsyncRequestRecord.c.created_at >= cls.as_utc(query.since))
        if query.until is not None:
            builder = builder.where(AsyncRequestRecord.c.created_at <= cls.as_utc(query.until))
        if query.model_id is not None:
            builder = builder.where(AsyncRequestRecord.c.model_id == query.model_id)
        if query.status is not None:
            builder = builder.where(AsyncRequestRecord.c.status == query.status)
        return builder

    @classmethod
    def log_entry(cls, record: AsyncRequestRecord) -> RequestLogEntry:
        """Project one stored row onto the public log entry (never content)."""
        return RequestLogEntry(
            request_id=int(record.id or 0),
            created_at=cast(datetime, cls.as_utc(record.created_at)),
            trace_id=record.trace_id,
            principal_issuer=record.principal_issuer,
            principal_subject=record.principal_subject,
            principal_type=record.principal_type,
            principal_client_id=record.principal_client_id,
            local_user_id=record.local_user_id,
            caller_app_id=record.caller_app_id or "",
            parent_request_id=record.parent_request_id or "",
            model_id=record.model_id,
            provider=record.provider,
            upstream_model=record.upstream_model,
            revision=record.revision,
            price_version=record.price_version,
            finish_reason=record.finish_reason,
            status=record.status,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            cached_tokens=record.cached_tokens,
            reasoning_tokens=record.reasoning_tokens,
            cache_write_tokens=record.cache_write_tokens,
            usage_source=record.usage_source,
            cost_amount=record.cost_amount,
            cost_currency=record.cost_currency,
            latency_ms=record.latency_ms,
            ttft_ms=record.ttft_ms,
            fallback_count=record.fallback_count,
        )

    @staticmethod
    def average(total: int, count: int) -> Decimal:
        """One-decimal mean, or zero when there is nothing to average."""
        if count <= 0:
            return Decimal("0")
        return (Decimal(total) / Decimal(count)).quantize(Decimal("0.1"))

    @classmethod
    def summary_of(cls, rows: Sequence[AsyncRequestRecord]) -> UsageSummary:
        """Aggregate request rows into the shared usage totals."""
        latency_total = sum(row.latency_ms for row in rows)
        ttft_values = [row.ttft_ms for row in rows if row.ttft_ms is not None]
        ttft_total = sum(ttft_values)
        return UsageSummary(
            requests=len(rows),
            succeeded=sum(1 for row in rows if row.status == "succeeded"),
            failed=sum(1 for row in rows if row.status == "failed"),
            input_tokens=sum(row.input_tokens for row in rows),
            output_tokens=sum(row.output_tokens for row in rows),
            cached_tokens=sum(row.cached_tokens for row in rows),
            reasoning_tokens=sum(row.reasoning_tokens for row in rows),
            cache_write_tokens=sum(row.cache_write_tokens for row in rows),
            cost_total=sum((row.cost_amount for row in rows), Decimal("0")),
            cost_currency=rows[0].cost_currency if rows else "USD",
            latency_ms_total=latency_total,
            average_latency_ms=cls.average(latency_total, len(rows)),
            ttft_ms_total=ttft_total,
            average_ttft_ms=cls.average(ttft_total, len(ttft_values)),
            fallback_total=sum(row.fallback_count for row in rows),
        )

    @classmethod
    def groups_of(
        cls,
        rows: Sequence[AsyncRequestRecord],
        attribute: str,
    ) -> tuple[UsageGroup, ...]:
        """Aggregate rows per value of one stored attribute, key-sorted."""
        grouped: dict[str, list[Any]] = {}
        for row in rows:
            grouped.setdefault(str(getattr(row, attribute) or ""), []).append(row)
        return tuple(
            UsageGroup(key=key, **cls.summary_of(group).model_dump())
            for key, group in sorted(grouped.items())
        )

    @classmethod
    def series_of(
        cls,
        query: UsageBucketQuery,
        since: datetime,
        until: datetime,
        rows: Sequence[AsyncRequestRecord],
    ) -> UsageSeries:
        """Group rows into gap-filled buckets plus totals and groupings."""
        grouped: dict[datetime, list[Any]] = {}
        for row in rows:
            moment = cls.as_utc(row.created_at) or since
            grouped.setdefault(query.bucket_start(moment), []).append(row)
        buckets: list[UsageBucket] = []
        if grouped:
            starts = sorted(grouped)
            cursor = starts[0]
            step = query.step()
            while cursor <= starts[-1]:
                summary = cls.summary_of(grouped.get(cursor, []))
                buckets.append(UsageBucket(bucket_start=cursor, **summary.model_dump()))
                cursor += step
        return UsageSeries(
            since=since,
            until=until,
            bucket=query.bucket,
            buckets=tuple(buckets),
            totals=cls.summary_of(rows),
            by_model=cls.groups_of(rows, "model_id"),
            by_status=cls.groups_of(rows, "status"),
        )


class AsyncIdempotencyRepository(AsyncRepository):
    """One key per principal: refuse concurrent duplicates and payload reuse."""

    def __init__(self, storage: LlmStorageModule, *, ttl_seconds: int = 86_400) -> None:
        super().__init__(storage)
        self._ttl_seconds = ttl_seconds

    @property
    def storage(self) -> LlmStorageModule:
        return self._storage

    @property
    def ttl_seconds(self) -> int:
        return self._ttl_seconds

    async def claim(
        self,
        principal: PrincipalKey,
        key: str,
        fingerprint: str,
    ) -> IdempotencyClaim:
        """Claim a key for this request, or refuse because it was already used.

        Returns the id of the claimed row. A completed or in-flight duplicate
        raises ``conflict`` (409); reusing the key with a different request
        raises ``invalid_request`` (422). An expired claim is recycled.
        """
        now = datetime.now(timezone.utc)
        try:
            async with self._storage.connection():
                async with AsyncIdempotencyRecord.transaction():
                    query = (
                        AsyncIdempotencyRecord.query()
                        .where(AsyncIdempotencyRecord.c.principal_issuer == principal.issuer)
                        .where(AsyncIdempotencyRecord.c.principal_subject == principal.subject)
                        .where(AsyncIdempotencyRecord.c.principal_type == principal.principal_type)
                        .where(AsyncIdempotencyRecord.c.idempotency_key == key)
                    )
                    record = await self.locked(query).one()
                    if record is not None:
                        expires = self.as_utc(record.expires_at)
                        if expires is not None and expires <= now:
                            record.request_fingerprint = fingerprint
                            record.state = "in_progress"
                            record.request_id = None
                            record.expires_at = now + timedelta(seconds=self._ttl_seconds)
                            await record.save()
                            return IdempotencyClaim(claim_id=record.id, state="claimed")
                        if record.request_fingerprint != fingerprint:
                            raise InvalidRequest(
                                "idempotency key reused with a different request",
                                details={"idempotency_key": key},
                            )
                        return IdempotencyClaim(
                            claim_id=record.id,
                            state=record.state,
                            request_id=record.request_id,
                        )
                    record = AsyncIdempotencyRecord(
                        principal_issuer=principal.issuer,
                        principal_subject=principal.subject,
                        principal_type=principal.principal_type,
                        idempotency_key=key,
                        request_fingerprint=fingerprint,
                        state="in_progress",
                        expires_at=now + timedelta(seconds=self._ttl_seconds),
                    )
                    await record.save()
                    return IdempotencyClaim(claim_id=record.id, state="claimed")
        except InvalidRequest:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AsyncRepository.unavailable("idempotency storage unavailable", exc) from exc

    async def complete(self, claim_id: int, request_id: int) -> None:
        """Mark a claim completed and point it at the recorded request."""
        try:
            async with self._storage.connection():
                record = await AsyncIdempotencyRecord.find_one(
                    AsyncIdempotencyRecord.c.id == claim_id
                )
                if record is None:
                    return
                record.state = "completed"
                record.request_id = request_id
                await record.save()
        except Exception as exc:  # noqa: BLE001
            raise AsyncRepository.unavailable("idempotency storage unavailable", exc) from exc

    async def abandon(self, claim_id: int) -> None:
        """Delete an unfinished claim so the caller may retry the key."""
        try:
            async with self._storage.connection():
                record = await AsyncIdempotencyRecord.find_one(
                    AsyncIdempotencyRecord.c.id == claim_id
                )
                if record is not None:
                    await record.delete()
        except Exception as exc:  # noqa: BLE001
            raise AsyncRepository.unavailable("idempotency storage unavailable", exc) from exc


class AsyncQuotaRepository(AsyncRepository):
    """Fixed-window token counters with reserve, settle and release.

    One row per principal, window kind and window start. Reserving locks the row
    (on PostgreSQL), refuses over-limit requests with ``quota_exceeded`` and a
    retry hint, and settles the real usage afterwards. A backend failure is
    ``service_unavailable``: the call is refused rather than silently unmetered.
    """

    async def reserve(
        self,
        principal: PrincipalKey,
        tokens: int,
        price_version: str,
        policy: QuotaPolicy,
        *,
        now: datetime | None = None,
    ) -> QuotaReservation:
        moment = now or datetime.now(timezone.utc)
        window_start = policy.window_start(moment)
        window_epoch = int(window_start.replace(tzinfo=timezone.utc).timestamp())
        try:
            async with self._storage.connection():
                async with AsyncQuotaWindowRecord.transaction():
                    window = await self.locked(
                        AsyncQuotaWindowRecord.query()
                        .where(AsyncQuotaWindowRecord.c.principal_issuer == principal.issuer)
                        .where(AsyncQuotaWindowRecord.c.principal_subject == principal.subject)
                        .where(AsyncQuotaWindowRecord.c.principal_type == principal.principal_type)
                        .where(AsyncQuotaWindowRecord.c.window_kind == policy.window_kind)
                        .where(AsyncQuotaWindowRecord.c.window_epoch == window_epoch)
                    ).one()
                    if window is None:
                        window = AsyncQuotaWindowRecord(
                            principal_issuer=principal.issuer,
                            principal_subject=principal.subject,
                            principal_type=principal.principal_type,
                            window_kind=policy.window_kind,
                            window_epoch=window_epoch,
                            limit_tokens=policy.window_tokens,
                        )
                    elif window.limit_tokens != policy.window_tokens:
                        window.limit_tokens = policy.window_tokens
                    available = window.limit_tokens - window.used_tokens - window.reserved_tokens
                    if tokens > available:
                        raise QuotaExceeded(
                            "quota window is exhausted",
                            details={
                                "window_kind": policy.window_kind,
                                "window_start": window_start.isoformat(),
                                "limit_tokens": window.limit_tokens,
                                "used_tokens": window.used_tokens,
                                "reserved_tokens": window.reserved_tokens,
                                "requested_tokens": tokens,
                            },
                            retry_after=policy.retry_after(moment),
                        )
                    window.reserved_tokens += tokens
                    await window.save()
                    await AsyncUsageLedgerRecord(
                        principal_issuer=principal.issuer,
                        principal_subject=principal.subject,
                        principal_type=principal.principal_type,
                        entry_type="reserve",
                        price_version=price_version,
                    ).save()
                    return QuotaReservation(
                        principal=principal,
                        window_id=window.id,
                        window_kind=policy.window_kind,
                        window_start=window_start,
                        tokens=tokens,
                        price_version=price_version,
                    )
        except QuotaExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota storage unavailable", exc) from exc

    async def settle(
        self,
        reservation: QuotaReservation,
        usage: Usage | InputUsage,
        cost: Cost,
    ) -> None:
        """Release the reservation and charge the real token total."""
        if not reservation.active:
            return
        consumed = usage.input_tokens
        output_tokens = 0
        if isinstance(usage, Usage):
            consumed += usage.output_tokens
            output_tokens = usage.output_tokens
        try:
            async with self._storage.connection():
                async with AsyncQuotaWindowRecord.transaction():
                    window = await self.locked(
                        AsyncQuotaWindowRecord.query().where(
                            AsyncQuotaWindowRecord.c.id == reservation.window_id
                        )
                    ).one()
                    if window is not None:
                        window.reserved_tokens = max(0, window.reserved_tokens - reservation.tokens)
                        window.used_tokens += consumed
                        await window.save()
                    await AsyncUsageLedgerRecord(
                        principal_issuer=(
                            reservation.principal.issuer if reservation.principal else ""
                        ),
                        principal_subject=(
                            reservation.principal.subject if reservation.principal else ""
                        ),
                        principal_type=(
                            reservation.principal.principal_type
                            if reservation.principal
                            else "user"
                        ),
                        entry_type="settle",
                        input_tokens=usage.input_tokens,
                        output_tokens=output_tokens,
                        cost_amount=cost.amount,
                        cost_currency=cost.currency,
                        price_version=cost.price_version,
                    ).save()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota storage unavailable", exc) from exc

    async def release(self, reservation: QuotaReservation) -> None:
        """Give the reserved tokens back without charging anything."""
        if not reservation.active:
            return
        try:
            async with self._storage.connection():
                async with AsyncQuotaWindowRecord.transaction():
                    window = await self.locked(
                        AsyncQuotaWindowRecord.query().where(
                            AsyncQuotaWindowRecord.c.id == reservation.window_id
                        )
                    ).one()
                    if window is not None:
                        window.reserved_tokens = max(0, window.reserved_tokens - reservation.tokens)
                        await window.save()
                    await AsyncUsageLedgerRecord(
                        principal_issuer=(
                            reservation.principal.issuer if reservation.principal else ""
                        ),
                        principal_subject=(
                            reservation.principal.subject if reservation.principal else ""
                        ),
                        principal_type=(
                            reservation.principal.principal_type
                            if reservation.principal
                            else "user"
                        ),
                        entry_type="release",
                        price_version=reservation.price_version,
                    ).save()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota storage unavailable", exc) from exc

    async def window_usage(
        self,
        principal: PrincipalKey,
        policy: QuotaPolicy,
        *,
        now: datetime | None = None,
    ) -> QuotaWindowUsage:
        """How much of *principal*'s current window is already spent.

        Read-only: it creates no row and locks nothing, so answering "what is
        left" never consumes allowance. A window that has not started is all
        zeros, which is the truthful answer rather than a missing one.
        """
        moment = now or datetime.now(timezone.utc)
        window_start = policy.window_start(moment)
        window_epoch = int(window_start.replace(tzinfo=timezone.utc).timestamp())
        try:
            async with self._storage.connection():
                window = await (
                    AsyncQuotaWindowRecord.query()
                    .where(AsyncQuotaWindowRecord.c.principal_issuer == principal.issuer)
                    .where(AsyncQuotaWindowRecord.c.principal_subject == principal.subject)
                    .where(AsyncQuotaWindowRecord.c.principal_type == principal.principal_type)
                    .where(AsyncQuotaWindowRecord.c.window_kind == policy.window_kind)
                    .where(AsyncQuotaWindowRecord.c.window_epoch == window_epoch)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("quota storage unavailable", exc) from exc
        return QuotaWindowUsage(
            window_kind=policy.window_kind,
            window_start=window_start,
            limit_tokens=window.limit_tokens if window is not None else policy.window_tokens,
            used_tokens=window.used_tokens if window is not None else 0,
            reserved_tokens=window.reserved_tokens if window is not None else 0,
        )


class AsyncEvalScoreRepository(AsyncRepository):
    """Evaluation scores: append one score, aggregate rows by metric and source.

    Scores are quality metadata about a served request; they never carry
    prompt or response content and they are never rewritten in place. The
    summary groups in Python over the matching rows so the aggregation stays
    portable between PostgreSQL and the SQLite test backend.
    """

    SUMMARY_SCALE = Decimal("0.000001")

    async def record(self, data: EvalScoreInput) -> EvalScoreView:
        """Append one score row and echo it with its row id."""
        try:
            async with self._storage.connection():
                record = AsyncEvalScoreRecord(
                    request_id=data.request_id,
                    metric_name=data.metric_name,
                    score=data.score,
                    source=data.source,
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                )
                await record.save()
                return EvalScoreView(
                    id=int(record.id or 0),
                    request_id=data.request_id,
                    metric_name=data.metric_name,
                    score=data.score,
                    source=data.source,
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("evaluation storage unavailable", exc) from exc

    async def summarize(self, query: EvalSummaryQuery) -> EvalSummary:
        """Per-``(metric, source)`` count, mean, minimum and maximum."""
        try:
            async with self._storage.connection():
                builder = AsyncEvalScoreRecord.query()
                if query.request_id is not None:
                    builder = builder.where(AsyncEvalScoreRecord.c.request_id == query.request_id)
                if query.metric_name is not None:
                    builder = builder.where(AsyncEvalScoreRecord.c.metric_name == query.metric_name)
                if query.source is not None:
                    builder = builder.where(AsyncEvalScoreRecord.c.source == query.source)
                if query.since is not None:
                    builder = builder.where(
                        AsyncEvalScoreRecord.c.created_at >= self.as_utc(query.since)
                    )
                if query.until is not None:
                    builder = builder.where(
                        AsyncEvalScoreRecord.c.created_at <= self.as_utc(query.until)
                    )
                rows = await builder.all()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("evaluation storage unavailable", exc) from exc
        groups: dict[tuple[str, str], list[Decimal]] = {}
        for row in rows:
            groups.setdefault((row.metric_name, row.source), []).append(row.score)
        metrics = tuple(
            EvalMetricSummary(
                metric_name=metric_name,
                source=source,
                count=len(scores),
                mean=(sum(scores, Decimal("0")) / Decimal(len(scores))).quantize(
                    self.SUMMARY_SCALE
                ),
                minimum=min(scores),
                maximum=max(scores),
            )
            for (metric_name, source), scores in sorted(groups.items())
        )
        return EvalSummary(total=len(rows), metrics=metrics)


class AsyncDelegatedLinkRepository(AsyncRepository):
    """Delegated access links: issue once, redeem atomically, list, revoke.

    The plaintext token leaves :meth:`create` exactly once and is never stored:
    the row keeps only its SHA-256 hex digest (unique). :meth:`redeem` counts a
    use only when the link is active, unexpired and below ``max_uses``, inside
    one transaction that also appends the use audit row -- so a spent token can
    never work twice, and every attempt leaves a trace without the token.
    """

    #: 32 random bytes -> a 43-character URL-safe token (256 bits of entropy).
    TOKEN_BYTES = 32

    STATE_ACTIVE = "active"
    STATE_REVOKED = "revoked"
    STATE_EXHAUSTED = "exhausted"

    @staticmethod
    def issue_token() -> str:
        """A fresh high-entropy token; the only copy is the caller's."""
        return secrets.token_urlsafe(AsyncDelegatedLinkRepository.TOKEN_BYTES)

    @staticmethod
    def hash_token(token: str) -> str:
        """The stored representation: SHA-256 hex, never the token itself."""
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @staticmethod
    def naive_utc(moment: datetime) -> datetime:
        """A moment as naive UTC, the form every stored timestamp uses."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def scopes_text(cls, scopes: Sequence[str]) -> str:
        """The comma-separated stored form of a scope subset."""
        return ",".join(scopes)

    @classmethod
    def scopes_tuple(cls, text: str) -> tuple[str, ...]:
        """Parse the stored scope string back into a tuple."""
        return tuple(item for item in text.split(",") if item)

    @classmethod
    def view(cls, record: AsyncDelegatedLinkRecord) -> DelegatedLinkView:
        """Project a stored row onto the metadata-only view (no token, no hash)."""
        expires_at = AsyncRepository.as_utc(record.expires_at)
        if expires_at is None:
            raise ServiceUnavailable("delegated link is missing its expiry")
        return DelegatedLinkView(
            id=int(record.id or 0),
            principal=PrincipalKey(
                issuer=record.principal_issuer,
                subject=record.principal_subject,
                principal_type=cast(PrincipalType, record.principal_type or "user"),
                client_id=record.principal_client_id,
            ),
            scopes=cls.scopes_tuple(record.scopes),
            purpose=record.purpose,
            state=cast(DelegatedLinkState, record.state),
            max_uses=record.max_uses,
            used_count=record.used_count,
            expires_at=expires_at,
            created_at=AsyncRepository.as_utc(record.created_at),
        )

    async def create(
        self,
        data: DelegatedLinkCreateInput,
        *,
        now: datetime | None = None,
    ) -> DelegatedLinkIssued:
        """Store one link and return it with its plaintext token, exactly once."""
        moment = now or datetime.now(timezone.utc)
        token = self.issue_token()
        record = AsyncDelegatedLinkRecord(
            token_hash=self.hash_token(token),
            principal_issuer=data.principal.issuer,
            principal_subject=data.principal.subject,
            principal_type=data.principal.principal_type,
            principal_client_id=data.principal.client_id,
            scopes=self.scopes_text(data.scopes),
            purpose=data.purpose,
            state=self.STATE_ACTIVE,
            max_uses=data.max_uses,
            used_count=0,
            expires_at=self.naive_utc(moment + timedelta(seconds=data.ttl_seconds)),
        )
        try:
            async with self._storage.connection():
                await record.save()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("delegated link storage unavailable", exc) from exc
        return DelegatedLinkIssued(token=token, link=self.view(record))

    async def redeem(
        self,
        token: str,
        *,
        channel: DelegatedChannel,
        actor: PrincipalKey | None = None,
        now: datetime | None = None,
    ) -> DelegatedRedemption:
        """Count one use of *token* when allowed, auditing every attempt.

        The acceptance decision is made under one transaction: the row is
        locked where the dialect supports it, the state/expiry/use checks run,
        ``used_count`` is incremented and the audit row is written. The hash
        is compared in constant time as well, so the accept path never leaks
        timing about how close a guess was.
        """
        moment = now or datetime.now(timezone.utc)
        token_hash = self.hash_token(token)
        try:
            async with self._storage.connection():
                async with AsyncDelegatedLinkRecord.transaction():
                    query = AsyncDelegatedLinkRecord.query().where(
                        AsyncDelegatedLinkRecord.c.token_hash == token_hash
                    )
                    record = await self.locked(query).one()
                    if record is None or not hmac.compare_digest(record.token_hash, token_hash):
                        await self.audit(
                            None, channel=channel, outcome="invalid", actor=actor, now=moment
                        )
                        return DelegatedRedemption(granted=False, outcome="invalid")
                    refusal = self.refusal(record, moment)
                    if refusal is not None:
                        await self.audit(
                            record, channel=channel, outcome=refusal, actor=actor, now=moment
                        )
                        return DelegatedRedemption(granted=False, outcome=refusal)
                    record.used_count += 1
                    if record.used_count >= record.max_uses:
                        record.state = self.STATE_EXHAUSTED
                    await record.save()
                    await self.audit(record, channel=channel, outcome="ok", actor=actor, now=moment)
                    return DelegatedRedemption(
                        granted=True,
                        outcome="ok",
                        link=self.view(record),
                    )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("delegated link storage unavailable", exc) from exc

    @classmethod
    def refusal(
        cls,
        record: AsyncDelegatedLinkRecord,
        moment: datetime,
    ) -> DelegatedUseOutcome | None:
        """Why this link cannot be redeemed now, or ``None`` when it can."""
        if record.state == cls.STATE_REVOKED:
            return "revoked"
        expires_at = AsyncRepository.as_utc(record.expires_at)
        if expires_at is None or expires_at <= moment:
            return "expired"
        if record.state != cls.STATE_ACTIVE or record.used_count >= record.max_uses:
            return "exhausted"
        return None

    async def audit(
        self,
        record: AsyncDelegatedLinkRecord | None,
        *,
        channel: DelegatedChannel,
        outcome: DelegatedUseOutcome,
        actor: PrincipalKey | None,
        now: datetime,
    ) -> None:
        """Append one use row: what was tried, where, by whom -- never the token."""
        await AsyncDelegatedUseRecord(
            link_id=int(record.id) if record is not None and record.id is not None else None,
            channel=channel,
            outcome=outcome,
            actor_issuer=actor.issuer if actor is not None else "",
            actor_subject=actor.subject if actor is not None else "",
            actor_type=actor.principal_type if actor is not None else "user",
            created_at=self.naive_utc(now),
        ).save()

    async def list(self, query: DelegatedLinkQuery) -> DelegatedLinkList:
        """One offset page of links, newest first; metadata only."""
        try:
            async with self._storage.connection():
                total = await AsyncDelegatedLinkRecord.query().count()
                records = (
                    await AsyncDelegatedLinkRecord.query()
                    .order_by((AsyncDelegatedLinkRecord.c.id, "DESC"))
                    .limit(query.limit)
                    .offset(query.offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("delegated link storage unavailable", exc) from exc
        return DelegatedLinkList(
            links=tuple(self.view(record) for record in records),
            limit=query.limit,
            offset=query.offset,
            total=int(total),
        )

    async def revoke(self, link_id: int) -> DelegatedLinkView:
        """Revoke one link; revoking an already revoked link is idempotent."""
        try:
            async with self._storage.connection():
                async with AsyncDelegatedLinkRecord.transaction():
                    query = AsyncDelegatedLinkRecord.query().where(
                        AsyncDelegatedLinkRecord.c.id == link_id
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        raise NotFound(
                            "delegated link does not exist",
                            details={"link_id": link_id},
                        )
                    record.state = self.STATE_REVOKED
                    await record.save()
                    return self.view(record)
        except NotFound:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("delegated link storage unavailable", exc) from exc
