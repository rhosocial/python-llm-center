# src/rhosocial/llm_center/app/actions.py

"""Agentplane actions for the non-streaming REST, MCP and CLI surfaces."""

from __future__ import annotations

from datetime import datetime, timezone

from rhosocial.agentplane.action.async_ import AsyncAction
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import NotFound, PermissionDenied, ServiceUnavailable
from rhosocial.agentplane.security.base import Principal, RateLimit

from ..contracts.admin import (
    ModelUpsertInput,
    ModelVersionIdInput,
    ModelVersionListInput,
    ModelVersionListResponse,
    ModelVersionView,
    PriceUpsertInput,
    PriceView,
    ProviderAccountDeleteView,
    ProviderAccountIdInput,
    ProviderAccountInput,
    ProviderAccountListInput,
    ProviderAccountListResponse,
    ProviderAccountView,
    ProviderKeyAddInput,
    ProviderKeyListInput,
    ProviderKeyStatusInput,
    ProviderKeyVersionList,
    ProviderKeyVersionView,
    QuotaPolicyDisableInput,
    QuotaPolicyList,
    QuotaPolicyQuery,
    QuotaPolicyUpsertInput,
    QuotaPolicyView,
    UsageQuery,
    UsageSummary,
)
from ..contracts.content import ContentReadInput, ContentView
from ..contracts.delegation import (
    DelegatedChannel,
    DelegatedLinkCreated,
    DelegatedLinkCreateInput,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkRevokeInput,
    DelegatedLinkView,
    DelegatedTokenInput,
    DelegatedUsageView,
)
from ..contracts.errors import InvalidRequest
from ..contracts.evaluation import (
    EvalScoreInput,
    EvalScoreView,
    EvalSummary,
    EvalSummaryQuery,
)
from ..contracts.identity import (
    LocalUserIdInput,
    LocalUserListInput,
    LocalUserListResponse,
    LocalUserView,
)
from ..contracts.inputs import ContractInput
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    EmbeddingsRequest,
    EmbeddingsResponse,
    ModelCatalogResponse,
)
from ..contracts.principal import PrincipalKey
from ..contracts.providers import (
    KnownProviderCatalog,
    KnownProviderCatalogResponse,
    KnownProviderListInput,
)
from ..contracts.quota import QuotaPolicy
from ..contracts.scopes import Scopes
from ..contracts.self_service import (
    LimitsStatus,
    QuotaStatus,
    RateLimitStatus,
    SelfUsageQuery,
)
from ..contracts.tracing import RequestProvenance
from ..services.async_ import AsyncChatService
from ..services.delegation import AsyncDelegatedAccessService
from ..services.embeddings_async import AsyncEmbeddingsService
from ..services.limits import InMemoryRateLimiter
from ..services.ports import AsyncCatalogRefresher
from ..storage.content import AsyncContentRepository
from ..storage.quota import AsyncQuotaPolicyRepository, QuotaPolicyResolver
from ..storage.repositories import (
    AsyncCatalogRepository,
    AsyncEvalScoreRepository,
    AsyncProviderKeyRepository,
    AsyncQuotaRepository,
    AsyncUsageRepository,
)
from ..storage.users import AsyncUserRepository
from .identity import LocalUserGate
from .tracing import HttpTrace


class ListModelsInput(ContractInput):
    """No query fields are accepted; unknown parameters are rejected."""


class ListModelsAction(AsyncAction):
    """Return the provider-neutral model catalog."""

    def __init__(
        self,
        service: AsyncChatService,
        refresher: AsyncCatalogRefresher | None = None,
    ) -> None:
        self._service = service
        self._refresher = refresher

    async def run(self, ctx: ActionContext) -> ModelCatalogResponse:
        ctx.require_identity()
        if self._refresher is not None:
            await self._refresher.refresh()
        return self._service.list_models()


class ChatCompleteAction(AsyncAction):
    """Run one non-streaming chat completion and return the normalized response.

    The caller is admitted through its local user row first (when storage is
    configured): a disabled user is refused before the provider path, and the
    row id plus the call-chain fields travel with the request into accounting.
    """

    def __init__(
        self,
        service: AsyncChatService,
        identity: LocalUserGate | None = None,
    ) -> None:
        self._service = service
        self._identity = identity

    async def run(self, ctx: ActionContext) -> ChatResponse:
        identity = ctx.require_identity()
        principal = PrincipalKey.from_identity(identity)
        local_user = await self._identity.admit(principal) if self._identity is not None else None
        request = self.idempotency_from_transport(ctx, ChatRequest.coerce(ctx.input))
        headers = HttpTrace.headers(ctx)
        trace = HttpTrace.context(headers)
        provenance = RequestProvenance(
            local_user_id=local_user.id if local_user is not None else None,
            caller_app_id=principal.client_id,
            parent_request_id=HttpTrace.parent_request_id(headers),
        )
        return await self._service.complete(
            request,
            trace_id=trace.legacy_trace_id(),
            principal=principal,
            provenance=provenance,
        )

    @staticmethod
    def idempotency_from_transport(ctx: ActionContext, request: ChatRequest) -> ChatRequest:
        """Merge an ``Idempotency-Key`` header into the request, refusing conflicts."""
        http = ctx.transport.get("http")
        headers = http.get("headers", {}) if isinstance(http, dict) else {}
        header = headers.get("idempotency-key") if isinstance(headers, dict) else None
        if not header:
            return request
        if request.idempotency_key is not None and request.idempotency_key != header:
            raise InvalidRequest(
                "Idempotency-Key header conflicts with the body idempotency_key",
                details={"field": "idempotency_key"},
            )
        return request.model_copy(update={"idempotency_key": header})


class EmbeddingsInvokeAction(AsyncAction):
    """Run one embeddings batch and return vectors, usage and cost."""

    def __init__(self, service: AsyncEmbeddingsService) -> None:
        self._service = service

    async def run(self, ctx: ActionContext) -> EmbeddingsResponse:
        identity = ctx.require_identity()
        request = EmbeddingsRequest.coerce(ctx.input)
        return await self._service.embed(
            request,
            trace_id=ctx.trace_id,
            principal=PrincipalKey.from_identity(identity),
        )


class StorageBackedAction(AsyncAction):
    """An administration action that refuses when no storage is configured."""

    def __init__(
        self,
        catalog: AsyncCatalogRepository | None = None,
        usage: AsyncUsageRepository | None = None,
        keys: AsyncProviderKeyRepository | None = None,
        policies: AsyncQuotaPolicyRepository | None = None,
        evals: AsyncEvalScoreRepository | None = None,
        users: AsyncUserRepository | None = None,
    ) -> None:
        self._catalog = catalog
        self._usage = usage
        self._keys = keys
        self._policies = policies
        self._evals = evals
        self._users = users

    def require_catalog(self) -> AsyncCatalogRepository:
        if self._catalog is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._catalog

    def require_usage(self) -> AsyncUsageRepository:
        if self._usage is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._usage

    def require_keys(self) -> AsyncProviderKeyRepository:
        if self._keys is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._keys

    def require_policies(self) -> AsyncQuotaPolicyRepository:
        if self._policies is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._policies

    def require_evals(self) -> AsyncEvalScoreRepository:
        if self._evals is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._evals

    def require_users(self) -> AsyncUserRepository:
        if self._users is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._users


class UpsertProviderAccountAction(StorageBackedAction):
    """Register or update a provider account using a secret reference only."""

    async def run(self, ctx: ActionContext) -> ProviderAccountView:
        ctx.require_identity()
        data = ProviderAccountInput.coerce(ctx.input)
        return await self.require_catalog().upsert_provider_account(data)


class ListProviderAccountsAction(StorageBackedAction):
    """List registered provider accounts; references only, never secrets."""

    async def run(self, ctx: ActionContext) -> ProviderAccountListResponse:
        ctx.require_identity()
        query = ProviderAccountListInput.coerce(ctx.input)
        return await self.require_catalog().list_provider_accounts(
            limit=query.limit,
            offset=query.offset,
        )


class GetProviderAccountAction(StorageBackedAction):
    """Fetch one provider account by id."""

    async def run(self, ctx: ActionContext) -> ProviderAccountView:
        ctx.require_identity()
        data = ProviderAccountIdInput.coerce(ctx.input)
        view = await self.require_catalog().get_provider_account(data.account_id)
        if view is None:
            raise NotFound(
                "provider account not found",
                details={"account_id": data.account_id},
            )
        return view


class ListKnownProvidersAction(AsyncAction):
    """Return the built-in provider catalog, the custom entry included.

    This is static contract data, so it answers without storage.
    """

    async def run(self, ctx: ActionContext) -> KnownProviderCatalogResponse:
        ctx.require_identity()
        KnownProviderListInput.coerce(ctx.input)
        return KnownProviderCatalog.response()


class DisableProviderAccountAction(StorageBackedAction):
    """Mark one provider account inactive; never touches the secret itself."""

    async def run(self, ctx: ActionContext) -> ProviderAccountView:
        ctx.require_identity()
        data = ProviderAccountIdInput.coerce(ctx.input)
        view = await self.require_catalog().disable_provider_account(data.account_id)
        if view is None:
            raise NotFound(
                "provider account not found",
                details={"account_id": data.account_id},
            )
        return view


class DeleteProviderAccountAction(StorageBackedAction):
    """Delete one provider account row; never touches the secret itself."""

    async def run(self, ctx: ActionContext) -> ProviderAccountDeleteView:
        ctx.require_identity()
        data = ProviderAccountIdInput.coerce(ctx.input)
        deleted = await self.require_catalog().delete_provider_account(data.account_id)
        if not deleted:
            raise NotFound(
                "provider account not found",
                details={"account_id": data.account_id},
            )
        return ProviderAccountDeleteView(account_id=data.account_id)


class ListProviderKeysAction(StorageBackedAction):
    """List an account's key versions (fingerprint, label, status only)."""

    async def run(self, ctx: ActionContext) -> ProviderKeyVersionList:
        ctx.require_identity()
        data = ProviderKeyListInput.coerce(ctx.input)
        return await self.require_keys().list_versions(data.account_id)


class AddProviderKeyAction(StorageBackedAction):
    """Add a key version; activating it rotates the account atomically."""

    async def run(self, ctx: ActionContext) -> ProviderKeyVersionView:
        ctx.require_identity()
        data = ProviderKeyAddInput.coerce(ctx.input)
        return await self.require_keys().add(
            data.account_id,
            data.key_reference,
            data.key_fingerprint,
            data.key_version,
            weight=data.weight,
            activate=data.activate,
        )


class ActivateProviderKeyAction(StorageBackedAction):
    """Make one key version active, retiring the previous one."""

    async def run(self, ctx: ActionContext) -> ProviderKeyVersionView:
        ctx.require_identity()
        data = ProviderKeyStatusInput.coerce(ctx.input)
        return await self.require_keys().activate(data.account_id, data.key_version)


class RetireProviderKeyAction(StorageBackedAction):
    """Take one key version out of service."""

    async def run(self, ctx: ActionContext) -> ProviderKeyVersionView:
        ctx.require_identity()
        data = ProviderKeyStatusInput.coerce(ctx.input)
        return await self.require_keys().retire(data.account_id, data.key_version)


class UpsertModelAction(StorageBackedAction):
    """Register or update a model version and capture its price."""

    async def run(self, ctx: ActionContext) -> ModelVersionView:
        ctx.require_identity()
        data = ModelUpsertInput.coerce(ctx.input)
        repository = self.require_catalog()
        price_id = await repository.save_price(
            data.price,
            effective_from=data.effective_from,
        )
        model_id = await repository.save_model(data.model)
        return ModelVersionView(id=model_id, price_id=price_id, model=data.model)


class ListModelVersionsAction(StorageBackedAction):
    """List stored model versions for operators, inactive ones included."""

    async def run(self, ctx: ActionContext) -> ModelVersionListResponse:
        ctx.require_identity()
        data = ModelVersionListInput.coerce(ctx.input)
        return await self.require_catalog().list_model_versions(
            include_inactive=data.include_inactive,
            limit=data.limit,
            offset=data.offset,
        )


class GetModelVersionAction(StorageBackedAction):
    """Fetch one stored model version by ``(model_id, revision)``."""

    async def run(self, ctx: ActionContext) -> ModelVersionView:
        ctx.require_identity()
        data = ModelVersionIdInput.coerce(ctx.input)
        view = await self.require_catalog().get_model_version(data.model_id, data.revision)
        if view is None:
            raise NotFound(
                "model version not found",
                details={"model_id": data.model_id, "revision": data.revision},
            )
        return view


class DisableModelVersionAction(StorageBackedAction):
    """Take one stored model version out of the runtime catalog."""

    async def run(self, ctx: ActionContext) -> ModelVersionView:
        ctx.require_identity()
        data = ModelVersionIdInput.coerce(ctx.input)
        view = await self.require_catalog().disable_model_version(data.model_id, data.revision)
        if view is None:
            raise NotFound(
                "model version not found",
                details={"model_id": data.model_id, "revision": data.revision},
            )
        return view


class UpsertPriceAction(StorageBackedAction):
    """Capture one immutable price version."""

    async def run(self, ctx: ActionContext) -> PriceView:
        ctx.require_identity()
        data = PriceUpsertInput.coerce(ctx.input)
        price_id = await self.require_catalog().save_price(
            data.price,
            effective_from=data.effective_from,
        )
        return PriceView(id=price_id, price=data.price)


class UsageSummaryAction(StorageBackedAction):
    """Aggregate request metadata and cost over a filtered window.

    ``self_only`` narrows the read to the caller's own principal and accepts
    only a time window as input. The self-service surface configures it that
    way, so one action class serves both the administration summary and the
    caller's own read; no clause of the aggregation is written twice.
    """

    def __init__(
        self,
        usage: AsyncUsageRepository | None = None,
        *,
        self_only: bool = False,
    ) -> None:
        super().__init__(usage=usage)
        self._self_only = self_only

    async def run(self, ctx: ActionContext) -> UsageSummary:
        identity = ctx.require_identity()
        if self._self_only:
            window = SelfUsageQuery.coerce(ctx.input)
            query = window.for_principal(PrincipalKey.from_identity(identity))
        else:
            query = UsageQuery.coerce(ctx.input)
        return await self.require_usage().summarize(query)


class LimitsStatusAction(AsyncAction):
    """The caller's own rate limit, quota allowance and current-window usage.

    Every input is a dependency, not an argument: the principal comes from the
    verified credential, the allowance from configuration or the stored
    policy for exactly that principal, and the counters from the deployment's
    limiter and quota windows. Answering this question consumes nothing.
    """

    def __init__(
        self,
        *,
        rate_limit: RateLimit | None = None,
        limiter: InMemoryRateLimiter | None = None,
        policy: QuotaPolicyResolver | None = None,
        default_quota: QuotaPolicy | None = None,
        windows: AsyncQuotaRepository | None = None,
    ) -> None:
        self._rate_limit = rate_limit
        self._limiter = limiter
        self._policy = policy
        self._default_quota = default_quota or QuotaPolicy()
        self._windows = windows

    async def run(self, ctx: ActionContext) -> LimitsStatus:
        identity = ctx.require_identity()
        principal = PrincipalKey.from_identity(identity)
        return LimitsStatus(
            principal=principal,
            rate=self.rate_status(identity),
            quota=await self.quota_status(principal),
        )

    def rate_status(self, identity: Principal) -> RateLimitStatus:
        """The fixed-window request allowance and this process's usage of it."""
        limit = self._rate_limit
        if limit is None:
            return RateLimitStatus()
        used = self._limiter.used(identity.subject, limit) if self._limiter else None
        return RateLimitStatus(
            limit=limit.limit,
            window_seconds=limit.window_seconds,
            used=used,
            remaining=None if used is None else max(0, limit.limit - used),
        )

    async def quota_status(self, principal: PrincipalKey) -> QuotaStatus:
        """The effective token allowance and what the current window has spent."""
        policy = self._default_quota
        if self._policy is not None:
            policy = await self._policy.resolve(principal)
        moment = datetime.now(timezone.utc)
        window_start = policy.window_start(moment)
        window_end = policy.window_end(window_start)
        usage = (
            await self._windows.window_usage(principal, policy, now=moment)
            if self._windows is not None
            else None
        )
        return QuotaStatus(
            enabled=policy.enabled,
            window_kind=policy.window_kind,
            window_seconds=policy.window_seconds(),
            window_start=window_start,
            window_end=window_end,
            limit_tokens=policy.window_tokens,
            used_tokens=None if usage is None else usage.used_tokens,
            reserved_tokens=None if usage is None else usage.reserved_tokens,
            remaining_tokens=None if usage is None else usage.remaining_tokens,
        )


class ListQuotaPoliciesAction(StorageBackedAction):
    """List stored quota policies, active only unless asked otherwise."""

    async def run(self, ctx: ActionContext) -> QuotaPolicyList:
        ctx.require_identity()
        query = QuotaPolicyQuery.coerce(ctx.input)
        return await self.require_policies().list(query)


class UpsertQuotaPolicyAction(StorageBackedAction):
    """Create or update the one policy of a scope tuple."""

    async def run(self, ctx: ActionContext) -> QuotaPolicyView:
        ctx.require_identity()
        data = QuotaPolicyUpsertInput.coerce(ctx.input)
        return await self.require_policies().upsert(data)


class DisableQuotaPolicyAction(StorageBackedAction):
    """Deactivate the policy of a scope tuple."""

    async def run(self, ctx: ActionContext) -> QuotaPolicyView:
        ctx.require_identity()
        data = QuotaPolicyDisableInput.coerce(ctx.input)
        return await self.require_policies().disable(data)


class ReadContentAction(AsyncAction):
    """Read retained content: own principal, or an audited admin read."""

    def __init__(self, content: AsyncContentRepository | None) -> None:
        self._content = content

    def require_content(self) -> AsyncContentRepository:
        if self._content is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._content

    async def run(self, ctx: ActionContext) -> ContentView:
        identity = ctx.require_identity()
        data = ContentReadInput.coerce(ctx.input)
        repository = self.require_content()
        principal = PrincipalKey.from_identity(identity)
        requested = data.principal_filter()
        cross_principal = identity.has_scope(Scopes.CONTENT_ADMIN)
        if not requested.is_empty and not requested.matches(principal) and not cross_principal:
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="denied"
            )
            raise PermissionDenied(
                "filtering content by another principal requires llm.content:admin",
                details={
                    "request_id": data.request_id,
                    "required_scope": Scopes.CONTENT_ADMIN,
                },
            )
        owner = await repository.owner_of(data.request_id)
        if owner is None:
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="missing"
            )
            raise NotFound(
                "no retained content for this request",
                details={"request_id": data.request_id},
            )
        if not requested.is_empty and not requested.matches(owner):
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="missing"
            )
            raise NotFound(
                "no retained content for this principal and request",
                details={"request_id": data.request_id},
            )
        if not owner.same_identity(principal) and not cross_principal:
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="denied"
            )
            raise PermissionDenied(
                "content belongs to another principal",
                details={"request_id": data.request_id},
            )
        view = await repository.load(
            data.request_id,
            principal,
            cross_principal=True,
            principal_filter=requested,
        )
        if view is None:
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="expired"
            )
            raise NotFound(
                "no retained content for this request",
                details={"request_id": data.request_id},
            )
        await repository.audit(principal, action="read", request_id=data.request_id, outcome="ok")
        return view


class EvalRecordAction(StorageBackedAction):
    """Append one evaluation score for a served request."""

    async def run(self, ctx: ActionContext) -> EvalScoreView:
        ctx.require_identity()
        data = EvalScoreInput.coerce(ctx.input)
        return await self.require_evals().record(data)


class EvalSummaryAction(StorageBackedAction):
    """Aggregate evaluation scores by metric and source."""

    async def run(self, ctx: ActionContext) -> EvalSummary:
        ctx.require_identity()
        query = EvalSummaryQuery.coerce(ctx.input)
        return await self.require_evals().summarize(query)


class ListLocalUsersAction(StorageBackedAction):
    """List the local user identifiers, optionally one status."""

    async def run(self, ctx: ActionContext) -> LocalUserListResponse:
        data = LocalUserListInput.coerce(ctx.input)
        return await self.require_users().list_users(
            status=data.status,
            limit=data.limit,
            offset=data.offset,
        )


class GetLocalUserAction(StorageBackedAction):
    """Fetch one local user by row id."""

    async def run(self, ctx: ActionContext) -> LocalUserView:
        data = LocalUserIdInput.coerce(ctx.input)
        view = await self.require_users().get(data.user_id)
        if view is None:
            raise NotFound("local user not found", details={"user_id": data.user_id})
        return view


class DisableLocalUserAction(StorageBackedAction):
    """Disable one local user; the actor is recorded when an identity is present.

    The command is local operator access (the deployment CLI runs with the
    database credentials), so no credential is required; an identity passed by
    a richer shell still lands in the audit row.
    """

    async def run(self, ctx: ActionContext) -> LocalUserView:
        data = LocalUserIdInput.coerce(ctx.input)
        actor = PrincipalKey.from_identity(ctx.identity) if ctx.identity is not None else None
        view = await self.require_users().disable(data.user_id, actor=actor)
        if view is None:
            raise NotFound("local user not found", details={"user_id": data.user_id})
        return view


class CreateDelegatedLinkAction(AsyncAction):
    """Issue one delegated link; the answer carries the only copy of the token."""

    def __init__(
        self,
        delegation: AsyncDelegatedAccessService,
        *,
        web_base_url: str | None = None,
    ) -> None:
        self._delegation = delegation
        self._web_base_url = web_base_url

    async def run(self, ctx: ActionContext) -> DelegatedLinkCreated:
        ctx.require_identity()
        data = DelegatedLinkCreateInput.coerce(ctx.input)
        return await self._delegation.create(data, web_base_url=self._web_base_url)


class ListDelegatedLinksAction(AsyncAction):
    """List issued links: metadata only, never a token."""

    def __init__(self, delegation: AsyncDelegatedAccessService) -> None:
        self._delegation = delegation

    async def run(self, ctx: ActionContext) -> DelegatedLinkList:
        ctx.require_identity()
        query = DelegatedLinkQuery.coerce(ctx.input)
        return await self._delegation.list(query)


class RevokeDelegatedLinkAction(AsyncAction):
    """Revoke one delegated link by id."""

    def __init__(self, delegation: AsyncDelegatedAccessService) -> None:
        self._delegation = delegation

    async def run(self, ctx: ActionContext) -> DelegatedLinkView:
        ctx.require_identity()
        data = DelegatedLinkRevokeInput.coerce(ctx.input)
        return await self._delegation.revoke(data.link_id)


class DelegatedUsageAction(AsyncAction):
    """Redeem one delegated token into that principal's usage view.

    The token in the input is the credential, so the action has no identity
    requirement of its own: an MCP client's identity (when present) is only
    recorded as the audit actor, never required and never forwarded.
    """

    def __init__(self, delegation: AsyncDelegatedAccessService) -> None:
        self._delegation = delegation

    async def run(self, ctx: ActionContext) -> DelegatedUsageView:
        data = DelegatedTokenInput.coerce(ctx.input)
        actor = PrincipalKey.from_identity(ctx.identity) if ctx.identity is not None else None
        return await self._delegation.redeem_usage(
            data.token,
            channel=self.channel(ctx),
            actor=actor,
        )

    @staticmethod
    def channel(ctx: ActionContext) -> DelegatedChannel:
        """Which surface redeemed the token, from the transport marker."""
        return "mcp" if str(ctx.transport.get("name") or "") == "mcp" else "rest"
