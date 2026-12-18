# src/rhosocial/llm_center/storage/repositories.py

"""Typed repositories over the operational-state records.

Each repository owns one unit of work: it borrows one pooled connection, runs
its statements in a transaction when it writes more than one row, and maps
backend failures to the normalized error vocabulary (``service_unavailable``,
fail-closed). Domain errors raised here keep their own codes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.admin import UsageQuery, UsageSummary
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
from ..contracts.principal import PrincipalKey
from ..contracts.quota import QuotaPolicy, QuotaReservation
from .module import LlmStorageModule
from .records import (
    AsyncEvalScoreRecord,
    AsyncIdempotencyRecord,
    AsyncModelVersionRecord,
    AsyncPriceVersionRecord,
    AsyncProviderAccountRecord,
    AsyncQuotaWindowRecord,
    AsyncRequestRecord,
    AsyncUsageLedgerRecord,
)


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
        """One normalized diagnosis for a failed storage operation."""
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

    async def save_provider_account(
        self,
        provider: str,
        base_url: str,
        key_reference: str,
        key_fingerprint: str,
        key_version: str,
        *,
        region: str = "",
    ) -> int:
        """Upsert one provider account by ``(provider, region)``; return its id."""
        try:
            async with self._storage.connection():
                async with AsyncProviderAccountRecord.transaction():
                    query = (
                        AsyncProviderAccountRecord.query()
                        .where(AsyncProviderAccountRecord.c.provider == provider)
                        .where(AsyncProviderAccountRecord.c.region == region)
                    )
                    record = await self.locked(query).one()
                    if record is None:
                        record = AsyncProviderAccountRecord(
                            provider=provider,
                            region=region,
                            base_url=base_url,
                            key_reference=key_reference,
                            key_fingerprint=key_fingerprint,
                            key_version=key_version,
                        )
                    else:
                        record.base_url = base_url
                        record.key_reference = key_reference
                        record.key_fingerprint = key_fingerprint
                        record.key_version = key_version
                        record.is_active = True
                    await record.save()
                    return int(record.id or 0)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable("catalog storage unavailable", exc) from exc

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
                        raise ServiceUnavailable(
                            "catalog model references an unknown price version",
                            details={
                                "model_id": record.model_id,
                                "price_version": record.price_version,
                            },
                        )
                    descriptors.append(
                        ModelDescriptor(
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
                    )
                return ModelCatalogResponse(models=tuple(descriptors))
        except ServiceUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("catalog storage unavailable", exc) from exc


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
    ) -> int:
        """Append the request row and its ledger entry in one transaction."""
        binding = selection.binding
        record = AsyncRequestRecord(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            principal_type=principal.principal_type,
            principal_client_id=principal.client_id,
            trace_id=trace_id or (response.trace_id if response is not None else ""),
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
            output_tokens=usage.output_tokens,
            cost_amount=cost.amount,
            cost_currency=cost.currency,
            price_version=cost.price_version,
            idempotency_key=request.idempotency_key,
        )
        return await self.save_accounting_rows(record, ledger)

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
    ) -> int:
        """Write one request row and its ledger entry in one transaction."""
        try:
            async with self._storage.connection():
                async with AsyncRequestRecord.transaction():
                    await record.save()
                    ledger.request_id = record.id
                    await ledger.save()
                    return int(record.id or 0)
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
        return UsageSummary(
            requests=len(rows),
            succeeded=sum(1 for row in rows if row.status == "succeeded"),
            failed=sum(1 for row in rows if row.status == "failed"),
            input_tokens=sum(row.input_tokens for row in rows),
            output_tokens=sum(row.output_tokens for row in rows),
            cost_total=sum((row.cost_amount for row in rows), Decimal("0")),
            cost_currency=rows[0].cost_currency if rows else "USD",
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
