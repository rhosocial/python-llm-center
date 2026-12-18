# src/rhosocial/llm_center/app/actions.py

"""Agentplane actions for the non-streaming REST, MCP and CLI surfaces."""

from __future__ import annotations

from rhosocial.agentplane.action.async_ import AsyncAction
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import NotFound, PermissionDenied, ServiceUnavailable

from ..contracts.admin import (
    ModelUpsertInput,
    ModelVersionView,
    PriceUpsertInput,
    PriceView,
    ProviderAccountInput,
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
from ..contracts.inputs import ContractInput
from ..contracts.models import ChatRequest, ChatResponse, ModelCatalogResponse
from ..contracts.principal import PrincipalKey
from ..contracts.scopes import Scopes
from ..services.async_ import AsyncChatService
from ..storage.content import AsyncContentRepository
from ..storage.quota import AsyncQuotaPolicyRepository
from ..storage.repositories import (
    AsyncCatalogRepository,
    AsyncProviderKeyRepository,
    AsyncUsageRepository,
)


class ListModelsInput(ContractInput):
    """No query fields are accepted; unknown parameters are rejected."""


class ListModelsAction(AsyncAction):
    """Return the provider-neutral model catalog."""

    def __init__(self, service: AsyncChatService) -> None:
        self._service = service

    async def run(self, ctx: ActionContext) -> ModelCatalogResponse:
        ctx.require_identity()
        return self._service.list_models()


class ChatCompleteAction(AsyncAction):
    """Run one non-streaming chat completion and return the normalized response."""

    def __init__(self, service: AsyncChatService) -> None:
        self._service = service

    async def run(self, ctx: ActionContext) -> ChatResponse:
        identity = ctx.require_identity()
        request = ChatRequest.coerce(ctx.input)
        return await self._service.complete(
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
    ) -> None:
        self._catalog = catalog
        self._usage = usage
        self._keys = keys
        self._policies = policies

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


class UpsertProviderAccountAction(StorageBackedAction):
    """Register or update a provider account using a secret reference only."""

    async def run(self, ctx: ActionContext) -> ProviderAccountView:
        ctx.require_identity()
        data = ProviderAccountInput.coerce(ctx.input)
        account_id = await self.require_catalog().save_provider_account(
            data.provider,
            data.base_url,
            data.key_reference,
            data.key_fingerprint,
            data.key_version,
            region=data.region,
        )
        return ProviderAccountView(
            id=account_id,
            provider=data.provider,
            region=data.region,
            base_url=data.base_url,
            key_reference=data.key_reference,
            key_fingerprint=data.key_fingerprint,
            key_version=data.key_version,
        )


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
    """Aggregate request metadata and cost over a filtered window."""

    async def run(self, ctx: ActionContext) -> UsageSummary:
        ctx.require_identity()
        query = UsageQuery.coerce(ctx.input)
        return await self.require_usage().summarize(query)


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
        owner = await repository.owner_of(data.request_id)
        if owner is None:
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="missing"
            )
            raise NotFound(
                "no retained content for this request",
                details={"request_id": data.request_id},
            )
        cross_principal = identity.has_scope(Scopes.CONTENT_ADMIN)
        if not owner.same_identity(principal) and not cross_principal:
            await repository.audit(
                principal, action="read", request_id=data.request_id, outcome="denied"
            )
            raise PermissionDenied(
                "content belongs to another principal",
                details={"request_id": data.request_id},
            )
        view = await repository.load(data.request_id, principal, cross_principal=True)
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
