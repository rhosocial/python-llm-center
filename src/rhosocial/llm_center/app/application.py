# src/rhosocial/llm_center/app/application.py

"""Agentplane async application, REST + SSE hosting and MCP/CLI mounting."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, TextIO
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import SecretStr
from rhosocial.agentplane import (
    AccessConfig,
    ActionSpec,
    AsyncApplication,
    AsyncCliShell,
    AsyncContainer,
    AsyncMountedAction,
    CliBinding,
    LoggingConfig,
    McpBinding,
    RestBinding,
)
from rhosocial.agentplane.errors import (
    AgentplaneError,
    ConfigurationError,
    PermissionDenied,
    RateLimited,
    ServiceUnavailable,
    Unauthenticated,
)
from rhosocial.agentplane.registry import AppManifest
from rhosocial.agentplane.security.base import Principal, RateLimit
from rhosocial.agentplane.shell.rest.errors import error_payload, headers_for, status_for
from rhosocial.agentplane.surfaces.async_ import acommand_surface, arest_surface

from .. import __version__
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
from ..contracts.catalog import CatalogPort
from ..contracts.config import StoredSettings
from ..contracts.content import ContentReadInput, ContentView
from ..contracts.delegation import (
    DelegatedLinkCreated,
    DelegatedLinkCreateInput,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkRevokeInput,
    DelegatedLinkView,
    DelegatedTokenInput,
    DelegatedUsageView,
)
from ..contracts.errors import InvalidRequest, UpstreamUnavailable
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
from ..contracts.models import (
    ChatRequest,
    ChatResponse,
    EmbeddingsRequest,
    EmbeddingsResponse,
    ModelCatalogResponse,
    StreamEvent,
)
from ..contracts.principal import PrincipalKey
from ..contracts.providers import KnownProviderCatalogResponse, KnownProviderListInput
from ..contracts.scopes import Scopes
from ..contracts.self_service import LimitsStatus, LimitsStatusInput, SelfUsageQuery
from ..contracts.tracing import RequestProvenance
from ..providers.base import AsyncChatProvider, AsyncEmbeddingsProvider
from ..providers.openai.embeddings_async_ import AsyncOpenAICompatibleEmbeddingsProvider
from ..providers.registry import ProviderRegistry
from ..services.accounting import AsyncEmbeddingsAccounting, AsyncRequestAccounting
from ..services.async_ import AsyncChatService
from ..services.delegation import AsyncDelegatedAccessService
from ..services.embeddings_async import AsyncEmbeddingsService
from ..services.limits import InMemoryRateLimiter
from ..services.mcp import AsyncMcpClientFactory, AsyncMcpToolDiscovery, AsyncSdkMcpClientFactory
from ..services.metrics import InMemoryMetrics, MetricsPort, NullMetrics
from ..services.playground import AsyncPlaygroundService
from ..services.turns import AsyncPlaygroundTurnExecutor
from ..storage.config import AsyncConfigSessionRepository, AsyncSettingsRepository, SettingsCipher
from ..storage.content import AsyncContentRepository, ContentCipher, EnvContentKeyProvider
from ..storage.media import AsyncLocalMediaStore, LocalMediaStore
from ..storage.module import LlmStorageModule
from ..storage.playground import (
    AsyncPlaygroundAttachmentRepository,
    AsyncPlaygroundRepository,
    AsyncPlaygroundSessionToolRepository,
    AsyncPlaygroundTurnStore,
)
from ..storage.quota import AsyncQuotaPolicyRepository, QuotaPolicyResolver
from ..storage.repositories import (
    AsyncCatalogRepository,
    AsyncDelegatedLinkRepository,
    AsyncEvalScoreRepository,
    AsyncIdempotencyRepository,
    AsyncProviderKeyRepository,
    AsyncQuotaRepository,
    AsyncUsageRepository,
)
from ..storage.users import AsyncUserRepository
from .actions import (
    ActivateProviderKeyAction,
    AddProviderKeyAction,
    ChatCompleteAction,
    CreateDelegatedLinkAction,
    DelegatedUsageAction,
    DeleteProviderAccountAction,
    DisableLocalUserAction,
    DisableModelVersionAction,
    DisableProviderAccountAction,
    DisableQuotaPolicyAction,
    EmbeddingsInvokeAction,
    EvalRecordAction,
    EvalSummaryAction,
    GetLocalUserAction,
    GetModelVersionAction,
    GetProviderAccountAction,
    LimitsStatusAction,
    ListDelegatedLinksAction,
    ListKnownProvidersAction,
    ListLocalUsersAction,
    ListModelsAction,
    ListModelsInput,
    ListModelVersionsAction,
    ListProviderAccountsAction,
    ListProviderKeysAction,
    ListQuotaPoliciesAction,
    ReadContentAction,
    RetireProviderKeyAction,
    RevokeDelegatedLinkAction,
    UpsertModelAction,
    UpsertPriceAction,
    UpsertProviderAccountAction,
    UpsertQuotaPolicyAction,
    UsageSummaryAction,
)
from .catalog_resolver import (
    CatalogResolver,
    EnvProviderSecretResolver,
    LiveModelCatalog,
    ProviderSecretResolver,
    ResolvingChatProvider,
    ResolvingEmbeddingsProvider,
)
from .config import LlmCenterConfig
from .identity import LocalUserGate
from .local_identity import LocalIdentity
from .manifest import LlmCenterManifest
from .tracing import HttpTrace
from .verification import CredentialSources


class LlmCenterApp:
    """One assembled LLM-center application with its protocol deployment shapes."""

    #: The exact tool set of the self-service surface, by action id. Written down
    #: once so "what does that surface expose" has one answer, and checked against
    #: the assembled specs so it cannot drift.
    SELF_SERVICE_ACTION_IDS = ("models.list", "usage.self", "limits.status")

    def __init__(
        self,
        *,
        config: LlmCenterConfig,
        catalog: CatalogPort,
        provider: AsyncChatProvider,
        service: AsyncChatService,
        embeddings_service: AsyncEmbeddingsService,
        resolver: Any,
        application: AsyncApplication,
        metrics: MetricsPort,
        credential_source: Any = None,
        self_service_application: AsyncApplication | None = None,
        content: AsyncContentRepository | None = None,
        limiter: InMemoryRateLimiter | None = None,
        rate_limit: RateLimit | None = None,
        catalog_repository: AsyncCatalogRepository | None = None,
        usage_repository: AsyncUsageRepository | None = None,
        delegation: AsyncDelegatedAccessService | None = None,
        playground: AsyncPlaygroundService | None = None,
        playground_turns: AsyncPlaygroundTurnExecutor | None = None,
        user_gate: LocalUserGate | None = None,
        web_identity: Any = None,
        settings_repository: AsyncSettingsRepository | None = None,
        config_sessions: AsyncConfigSessionRepository | None = None,
        catalog_resolver: CatalogResolver | None = None,
        local_identity: LocalIdentity | None = None,
    ) -> None:
        self._config = config
        self._catalog = catalog
        self._provider = provider
        self._service = service
        self._embeddings_service = embeddings_service
        self._resolver = resolver
        self._credential_source = credential_source
        self._self_service_application = self_service_application
        self._application = application
        self._metrics = metrics
        self._content = content
        self._limiter = limiter
        self._rate_limit = rate_limit
        self._catalog_repository = catalog_repository
        self._usage_repository = usage_repository
        self._delegation = delegation
        self._playground = playground
        self._playground_turns = playground_turns
        self._user_gate = user_gate or LocalUserGate()
        self._web_identity = web_identity
        self._settings_repository = settings_repository
        self._config_sessions = config_sessions
        self._catalog_resolver = catalog_resolver
        self._local_identity = local_identity
        self._manifest = LlmCenterManifest.build(
            config,
            specs=tuple(mounted.spec for mounted in application.actions),
            # db mode resolves its catalog lazily: claim nothing until it does.
            models=() if config.catalog_mode == "db" else None,
        )

    @property
    def config(self) -> LlmCenterConfig:
        return self._config

    @property
    def catalog(self) -> CatalogPort:
        return self._catalog

    @property
    def provider(self) -> AsyncChatProvider:
        return self._provider

    @property
    def service(self) -> AsyncChatService:
        return self._service

    @property
    def embeddings_service(self) -> AsyncEmbeddingsService:
        return self._embeddings_service

    @property
    def resolver(self) -> Any:
        return self._resolver

    @property
    def credential_source(self) -> Any:
        """The one verifier REST and MCP share; ``None`` when no identity is wired.

        ``None`` is a real answer: a ``local`` deployment without operational
        storage has no account table to verify against, so the MCP assembly
        refuses to start rather than serve every tool to every caller, and the
        REST surface refuses every credential (there is nothing that could
        authenticate one).
        """
        return self._credential_source

    @property
    def local_identity(self) -> LocalIdentity | None:
        """The standalone identity system of this deployment, absent in ``agentplane``."""
        return self._local_identity

    @property
    def application(self) -> AsyncApplication:
        return self._application

    @property
    def self_service_application(self) -> AsyncApplication:
        """The filtered application whose actions the fourth surface exposes."""
        if self._self_service_application is None:
            raise ConfigurationError(
                "this application was assembled without a self-service surface"
            )
        return self._self_service_application

    @property
    def metrics(self) -> MetricsPort:
        return self._metrics

    @property
    def content(self) -> AsyncContentRepository | None:
        return self._content

    @property
    def catalog_repository(self) -> AsyncCatalogRepository | None:
        return self._catalog_repository

    @property
    def usage_repository(self) -> AsyncUsageRepository | None:
        return self._usage_repository

    @property
    def delegation(self) -> AsyncDelegatedAccessService | None:
        return self._delegation

    @property
    def playground(self) -> AsyncPlaygroundService | None:
        return self._playground

    @property
    def playground_turns(self) -> AsyncPlaygroundTurnExecutor | None:
        return self._playground_turns

    @property
    def user_gate(self) -> LocalUserGate:
        return self._user_gate

    @property
    def settings_repository(self) -> AsyncSettingsRepository | None:
        return self._settings_repository

    @property
    def config_sessions(self) -> AsyncConfigSessionRepository | None:
        return self._config_sessions

    @property
    def catalog_resolver(self) -> CatalogResolver | None:
        """The database catalog resolver, present only in ``db`` catalog mode."""
        return self._catalog_resolver

    @property
    def manifest(self) -> Any:
        return self._manifest

    @classmethod
    def default_credential_source(cls, config: LlmCenterConfig, storage: Any = None) -> Any | None:
        """The verifier the identity switch selects, or ``None`` without storage.

        ``agentplane`` mode builds the JWKS verifier and never constructs a
        local verifier. ``local`` mode builds the opaque-token verifier over the
        operational storage it needs -- the identity tables live there -- and
        answers ``None`` when this deployment has no database, because nothing
        could verify an account then.
        """
        if config.identity_enabled():
            return CredentialSources.for_config(config)
        if storage is None:
            return None
        return LocalIdentity.build(storage=storage, config=config).verifier

    @classmethod
    def build(
        cls,
        *,
        config: LlmCenterConfig | None = None,
        catalog: CatalogPort | None = None,
        provider: AsyncChatProvider | None = None,
        embeddings_provider: AsyncEmbeddingsProvider | None = None,
        resolver: Any = None,
        storage: LlmStorageModule | None = None,
        metrics: MetricsPort | None = None,
        web_identity: Any = None,
        settings_overrides: Mapping[str, str] | StoredSettings | None = None,
        mcp_client_factory: AsyncMcpClientFactory | None = None,
        secret_resolver: ProviderSecretResolver | None = None,
        catalog_ttl_seconds: float | None = None,
    ) -> LlmCenterApp:
        """Assemble the application. Sync callers supply their own async provider for tests.

        ``storage`` is optional: without it the center serves requests with no
        persistence, exactly like the standalone CLI. ``metrics`` defaults to an
        in-memory registry when the metrics route is enabled and to a no-op
        port otherwise, so nothing is collected unless a deployment asks.
        ``web_identity`` is the Web OIDC provider; tests inject a fake one.
        ``settings_overrides`` are rows read from ``llm_system_settings`` (the
        caller reads them, see :meth:`stored_settings`): they are validated and
        applied over the environment configuration, which stays the fallback.
        ``mcp_client_factory`` replaces the SDK-backed MCP client in tests; a
        deployment never passes it.

        ``resolver`` is the credential-verification seam: a test or embedder
        injects its own principal resolver, and it becomes the one verifier both
        REST and MCP ask. Without one the identity switch decides — the
        JWKS-backed deployment verifier in ``agentplane`` mode, and the
        opaque-token verifier over ``storage`` in ``local`` mode (``None`` when
        that deployment has no database, in which case no credential exists to
        verify).

        ``secret_resolver`` resolves a stored key reference into secret
        material in ``db`` catalog mode (the environment resolver by default);
        ``catalog_ttl_seconds`` bounds how long a resolved catalog is reused
        before storage is read again.
        """
        settings = config or LlmCenterConfig.from_env()
        if settings_overrides is not None:
            settings = settings.with_overrides(settings_overrides)
        catalog_resolver: CatalogResolver | None = None
        if settings.catalog_mode == "db":
            if storage is None:
                raise ServiceUnavailable(
                    "catalog mode db requires operational storage",
                    details={"reason": "catalog_storage_missing"},
                )
            catalog_resolver = CatalogResolver(
                catalog=AsyncCatalogRepository(storage),
                keys=AsyncProviderKeyRepository(storage),
                secrets=secret_resolver
                or EnvProviderSecretResolver(env=LlmCenterConfig.process_environment()),
                config=settings,
                ttl_seconds=(
                    CatalogResolver.DEFAULT_TTL_SECONDS
                    if catalog_ttl_seconds is None
                    else catalog_ttl_seconds
                ),
            )
        models: CatalogPort
        if catalog is not None:
            models = catalog
        elif catalog_resolver is not None:
            models = LiveModelCatalog(catalog_resolver)
        else:
            models = settings.catalog()
        metrics_port = metrics or (InMemoryMetrics() if settings.metrics_enabled else NullMetrics())
        rate_limit = settings.rate_limit_spec()
        limiter = InMemoryRateLimiter() if rate_limit is not None else None
        chat_provider: AsyncChatProvider = (
            provider
            if provider is not None
            else (
                ResolvingChatProvider(catalog_resolver)
                if catalog_resolver is not None
                else ProviderRegistry.async_provider(
                    settings.provider_protocol,
                    settings.provider_settings(),
                )
            )
        )
        embedding_provider: AsyncEmbeddingsProvider = (
            embeddings_provider
            if embeddings_provider is not None
            else (
                ResolvingEmbeddingsProvider(catalog_resolver)
                if catalog_resolver is not None
                else AsyncOpenAICompatibleEmbeddingsProvider(settings.openai_settings())
            )
        )
        content: AsyncContentRepository | None = None
        content_policy = settings.content_policy()
        if storage is not None and content_policy.enabled:
            content = AsyncContentRepository(
                storage,
                ContentCipher(
                    EnvContentKeyProvider.from_spec(
                        settings.content_keys.get_secret_value(),
                        settings.content_active_key,
                    )
                ),
                content_policy,
            )
        accounting: AsyncRequestAccounting | None = None
        quota_policies: AsyncQuotaPolicyRepository | None = None
        embeddings_accounting: AsyncEmbeddingsAccounting | None = None
        if storage is not None:
            quota_policies = AsyncQuotaPolicyRepository(storage)
            usage_port = AsyncUsageRepository(storage)
            idempotency_port = AsyncIdempotencyRepository(storage)
            quota_port = AsyncQuotaRepository(storage)
            accounting = AsyncRequestAccounting(
                usage_port,
                idempotency_port,
                quota=quota_port,
                policy=settings.quota_policy(),
                policy_resolver=QuotaPolicyResolver(
                    quota_policies,
                    settings.quota_policy(),
                ),
                content=content,
            )
            embeddings_accounting = AsyncEmbeddingsAccounting(
                usage_port,
                idempotency_port,
                quota=quota_port,
                policy=settings.quota_policy(),
            )
        service = AsyncChatService(
            models,
            chat_provider,
            accounting,
            metrics_port,
            protocol=settings.provider_protocol,
            refresher=catalog_resolver,
        )
        playground_media = (
            AsyncLocalMediaStore(LocalMediaStore(settings.playground_media_dir))
            if settings.playground_media_dir
            else None
        )
        mcp_discovery = (
            AsyncMcpToolDiscovery(
                settings.playground_mcp_servers,
                mcp_client_factory
                or AsyncSdkMcpClientFactory(environment=LlmCenterConfig.process_environment()),
            )
            if settings.playground_mcp_servers.servers
            else None
        )
        playground_service = (
            AsyncPlaygroundService(
                AsyncPlaygroundRepository(storage, media=playground_media),
                service,
                attachments=AsyncPlaygroundAttachmentRepository(storage),
                media=playground_media,
                tools=AsyncPlaygroundSessionToolRepository(storage),
                mcp=mcp_discovery,
                skills=settings.playground_skills,
            )
            if storage is not None
            else None
        )
        playground_turns = (
            AsyncPlaygroundTurnExecutor(
                playground_service,
                AsyncPlaygroundTurnStore(storage),
            )
            if playground_service is not None and storage is not None
            else None
        )
        embeddings_service = AsyncEmbeddingsService(
            models,
            embedding_provider,
            embeddings_accounting,
            refresher=catalog_resolver,
        )
        source: Any | None
        # The standalone identity system is built whenever ``local`` mode has
        # storage, even if an embedder injected its own credential resolver: the
        # browser sign-in and its session still need the account table.
        local_identity: LocalIdentity | None = (
            LocalIdentity.build(storage=storage, config=settings)
            if not settings.identity_enabled() and storage is not None
            else None
        )
        if resolver is not None:
            source = resolver
        elif settings.identity_enabled():
            source = cls.default_credential_source(settings)
        else:
            source = local_identity.verifier if local_identity is not None else None
        credential_source = CredentialSources.normalize(source) if source is not None else None
        # One resolver for REST and MCP: the deployment verifier itself. ``None``
        # means no credential can be verified, and the access feature refuses
        # every presented one instead of admitting an unnamed caller.
        principal_resolver = credential_source
        user_repository = AsyncUserRepository(storage) if storage is not None else None
        user_gate = LocalUserGate(user_repository)
        list_models = ListModelsAction(service, catalog_resolver)
        chat_complete = ChatCompleteAction(service, user_gate)
        embeddings_invoke = EmbeddingsInvokeAction(embeddings_service)
        catalog_repository = AsyncCatalogRepository(storage) if storage is not None else None
        usage_repository = AsyncUsageRepository(storage) if storage is not None else None
        settings_repository: AsyncSettingsRepository | None = None
        config_sessions: AsyncConfigSessionRepository | None = None
        if storage is not None:
            settings_cipher = SettingsCipher.from_secret(settings.master_key)
            if settings_cipher is not None:
                settings_repository = AsyncSettingsRepository(storage, settings_cipher)
                config_sessions = AsyncConfigSessionRepository(storage, settings_cipher)
        key_repository = AsyncProviderKeyRepository(storage) if storage is not None else None
        eval_repository = AsyncEvalScoreRepository(storage) if storage is not None else None
        delegated_repository = (
            AsyncDelegatedLinkRepository(storage) if storage is not None else None
        )
        delegated_service = AsyncDelegatedAccessService(delegated_repository, usage_repository)
        upsert_provider = UpsertProviderAccountAction(catalog=catalog_repository)
        list_providers = ListProviderAccountsAction(catalog=catalog_repository)
        get_provider = GetProviderAccountAction(catalog=catalog_repository)
        known_providers = ListKnownProvidersAction()
        disable_provider = DisableProviderAccountAction(catalog=catalog_repository)
        delete_provider = DeleteProviderAccountAction(catalog=catalog_repository)
        upsert_model = UpsertModelAction(catalog=catalog_repository)
        list_model_versions = ListModelVersionsAction(catalog=catalog_repository)
        get_model_version = GetModelVersionAction(catalog=catalog_repository)
        disable_model_version = DisableModelVersionAction(catalog=catalog_repository)
        upsert_price = UpsertPriceAction(catalog=catalog_repository)
        usage_summary = UsageSummaryAction(usage=usage_repository)
        list_keys = ListProviderKeysAction(keys=key_repository)
        add_key = AddProviderKeyAction(keys=key_repository)
        activate_key = ActivateProviderKeyAction(keys=key_repository)
        retire_key = RetireProviderKeyAction(keys=key_repository)
        list_users = ListLocalUsersAction(users=user_repository)
        get_user = GetLocalUserAction(users=user_repository)
        disable_user = DisableLocalUserAction(users=user_repository)
        list_policies = ListQuotaPoliciesAction(policies=quota_policies)
        upsert_policy = UpsertQuotaPolicyAction(policies=quota_policies)
        disable_policy = DisableQuotaPolicyAction(policies=quota_policies)
        eval_record = EvalRecordAction(evals=eval_repository)
        eval_summary = EvalSummaryAction(evals=eval_repository)
        read_content = ReadContentAction(content)
        create_delegated = CreateDelegatedLinkAction(
            delegated_service,
            web_base_url=settings.public_base_url,
        )
        list_delegated = ListDelegatedLinksAction(delegated_service)
        revoke_delegated = RevokeDelegatedLinkAction(delegated_service)
        delegated_usage = DelegatedUsageAction(delegated_service)
        application = AsyncApplication(
            title=settings.name,
            settings=None,
            container=AsyncContainer(),
            actions=(
                AsyncMountedAction(spec=cls.models_spec(list_models), surface="api"),
                AsyncMountedAction(spec=cls.chat_spec(chat_complete), surface="api"),
                AsyncMountedAction(spec=cls.embeddings_spec(embeddings_invoke), surface="api"),
                AsyncMountedAction(spec=cls.provider_account_spec(upsert_provider), surface="api"),
                AsyncMountedAction(spec=cls.provider_list_spec(list_providers), surface="api"),
                AsyncMountedAction(spec=cls.provider_get_spec(get_provider), surface="api"),
                AsyncMountedAction(spec=cls.provider_known_spec(known_providers), surface="api"),
                AsyncMountedAction(spec=cls.provider_disable_spec(disable_provider), surface="api"),
                AsyncMountedAction(spec=cls.provider_delete_spec(delete_provider), surface="api"),
                AsyncMountedAction(spec=cls.provider_key_list_spec(list_keys), surface="api"),
                AsyncMountedAction(spec=cls.provider_key_add_spec(add_key), surface="api"),
                AsyncMountedAction(
                    spec=cls.provider_key_activate_spec(activate_key), surface="api"
                ),
                AsyncMountedAction(spec=cls.provider_key_retire_spec(retire_key), surface="api"),
                AsyncMountedAction(spec=cls.model_spec(upsert_model), surface="api"),
                AsyncMountedAction(spec=cls.price_spec(upsert_price), surface="api"),
                AsyncMountedAction(spec=cls.usage_spec(usage_summary), surface="api"),
                AsyncMountedAction(
                    spec=cls.model_admin_list_spec(list_model_versions), surface="command"
                ),
                AsyncMountedAction(
                    spec=cls.model_admin_get_spec(get_model_version), surface="command"
                ),
                AsyncMountedAction(
                    spec=cls.model_admin_disable_spec(disable_model_version), surface="command"
                ),
                AsyncMountedAction(spec=cls.user_list_spec(list_users), surface="command"),
                AsyncMountedAction(spec=cls.user_get_spec(get_user), surface="command"),
                AsyncMountedAction(spec=cls.user_disable_spec(disable_user), surface="command"),
                AsyncMountedAction(spec=cls.quota_policy_list_spec(list_policies), surface="api"),
                AsyncMountedAction(spec=cls.quota_policy_upsert_spec(upsert_policy), surface="api"),
                AsyncMountedAction(
                    spec=cls.quota_policy_disable_spec(disable_policy), surface="api"
                ),
                AsyncMountedAction(spec=cls.eval_record_spec(eval_record), surface="api"),
                AsyncMountedAction(spec=cls.eval_summary_spec(eval_summary), surface="api"),
                AsyncMountedAction(spec=cls.content_spec(read_content), surface="api"),
                AsyncMountedAction(spec=cls.delegated_create_spec(create_delegated), surface="api"),
                AsyncMountedAction(spec=cls.delegated_list_spec(list_delegated), surface="api"),
                AsyncMountedAction(spec=cls.delegated_revoke_spec(revoke_delegated), surface="api"),
                AsyncMountedAction(spec=cls.delegated_usage_spec(delegated_usage), surface="api"),
            ),
            surfaces={
                "api": arest_surface(
                    access=AccessConfig(
                        resolver=principal_resolver,
                        limiter=limiter,
                        default_rate=rate_limit,
                    ),
                    logging=LoggingConfig(),
                    name="api",
                ),
                # Local operator commands of the deployment CLI: they run with
                # the database credentials already in hand, so no bearer
                # credential is required (the user actions declare it).
                "command": acommand_surface(name="command"),
            },
        )
        self_service_usage = UsageSummaryAction(usage=usage_repository, self_only=True)
        quota_windows = AsyncQuotaRepository(storage) if storage is not None else None
        quota_resolver = (
            QuotaPolicyResolver(quota_policies, settings.quota_policy())
            if quota_policies is not None
            else None
        )
        limits_status = LimitsStatusAction(
            rate_limit=rate_limit,
            limiter=limiter,
            policy=quota_resolver,
            default_quota=settings.quota_policy(),
            windows=quota_windows,
        )
        self_service_specs = cls.self_service_specs(
            mounted={mounted.spec.id: mounted.spec for mounted in application.actions},
            usage=self_service_usage,
            limits=limits_status,
        )
        self_service_application = AsyncApplication(
            title=settings.name,
            settings=None,
            container=AsyncContainer(),
            # A distinct surface name: these tools answer questions about the
            # caller itself, never about the deployment or another principal.
            actions=tuple(
                AsyncMountedAction(spec=spec, surface="self") for spec in self_service_specs
            ),
            surfaces={
                "self": arest_surface(
                    access=AccessConfig(
                        resolver=principal_resolver,
                        limiter=limiter,
                        default_rate=rate_limit,
                    ),
                    logging=LoggingConfig(),
                    name="self",
                ),
            },
        )
        return cls(
            config=settings,
            catalog=models,
            provider=chat_provider,
            service=service,
            embeddings_service=embeddings_service,
            resolver=principal_resolver,
            credential_source=credential_source,
            application=application,
            self_service_application=self_service_application,
            metrics=metrics_port,
            content=content,
            limiter=limiter,
            rate_limit=rate_limit,
            catalog_repository=catalog_repository,
            usage_repository=usage_repository,
            delegation=delegated_service,
            playground=playground_service,
            playground_turns=playground_turns,
            user_gate=user_gate,
            web_identity=web_identity,
            settings_repository=settings_repository,
            config_sessions=config_sessions,
            catalog_resolver=catalog_resolver,
            local_identity=local_identity,
        )

    @classmethod
    def provider_account_spec(cls, action: UpsertProviderAccountAction) -> ActionSpec:
        return ActionSpec(
            id="providers.upsert",
            action=action,
            track="async",
            summary="Register or update a provider account using a secret reference",
            input=ProviderAccountInput,
            output=ProviderAccountView,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/provider-accounts", method="POST"),
            cli=CliBinding(
                command=("providers", "upsert"),
                help="register or update a provider account",
            ),
            mcp=McpBinding(
                tool="llm_providers_upsert",
                title="Register LLM provider account",
                description=(
                    "Register or update a provider account. The secret itself stays in "
                    "the deployment secret store; only its reference, fingerprint and "
                    "version are stored."
                ),
                read_only_hint=False,
            ),
        )

    @classmethod
    def provider_list_spec(cls, action: ListProviderAccountsAction) -> ActionSpec:
        return ActionSpec(
            id="providers.list",
            action=action,
            track="async",
            summary="List registered provider accounts",
            input=ProviderAccountListInput,
            output=ProviderAccountListResponse,
            scopes=frozenset({Scopes.PROVIDERS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/provider-accounts", method="GET"),
            cli=CliBinding(command=("providers", "list"), help="list provider accounts"),
            mcp=McpBinding(
                tool="llm_providers_list",
                title="List LLM provider accounts",
                description=(
                    "List registered provider accounts. Secrets are never returned: "
                    "only the reference, fingerprint and version."
                ),
                read_only_hint=True,
            ),
        )

    @classmethod
    def provider_get_spec(cls, action: GetProviderAccountAction) -> ActionSpec:
        return ActionSpec(
            id="providers.get",
            action=action,
            track="async",
            summary="Read one provider account by id",
            input=ProviderAccountIdInput,
            output=ProviderAccountView,
            scopes=frozenset({Scopes.PROVIDERS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/admin/provider-accounts/{account_id}", method="GET"),
            mcp=McpBinding(
                tool="llm_providers_get",
                title="Read an LLM provider account",
                description="Read one provider account by id; never the secret itself.",
                read_only_hint=True,
            ),
        )

    @classmethod
    def provider_known_spec(cls, action: ListKnownProvidersAction) -> ActionSpec:
        return ActionSpec(
            id="providers.known",
            action=action,
            track="async",
            summary="List the known provider catalog including custom",
            input=KnownProviderListInput,
            output=KnownProviderCatalogResponse,
            scopes=frozenset({Scopes.PROVIDERS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/providers", method="GET"),
            cli=CliBinding(command=("providers", "known"), help="list known providers"),
            mcp=McpBinding(
                tool="llm_providers_known",
                title="List known LLM providers",
                description=(
                    "List the provider catalog the center knows: stable id, display name, "
                    "default base URL and supported protocols, including the custom entry."
                ),
                read_only_hint=True,
            ),
        )

    @classmethod
    def provider_disable_spec(cls, action: DisableProviderAccountAction) -> ActionSpec:
        return ActionSpec(
            id="providers.disable",
            action=action,
            track="async",
            summary="Disable a provider account",
            input=ProviderAccountIdInput,
            output=ProviderAccountView,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(
                path="/v1/admin/provider-accounts/{account_id}/disable", method="POST"
            ),
        )

    @classmethod
    def provider_delete_spec(cls, action: DeleteProviderAccountAction) -> ActionSpec:
        return ActionSpec(
            id="providers.delete",
            action=action,
            track="async",
            summary="Delete a provider account",
            input=ProviderAccountIdInput,
            output=ProviderAccountDeleteView,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/provider-accounts/{account_id}", method="DELETE"),
        )

    @classmethod
    def provider_key_list_spec(cls, action: ListProviderKeysAction) -> ActionSpec:
        return ActionSpec(
            id="providers.keys.list",
            action=action,
            track="async",
            summary="List an account's key versions (fingerprint, label, status)",
            input=ProviderKeyListInput,
            output=ProviderKeyVersionList,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="read",
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/provider-accounts/{account_id}/keys", method="GET"),
        )

    @classmethod
    def provider_key_add_spec(cls, action: AddProviderKeyAction) -> ActionSpec:
        return ActionSpec(
            id="providers.keys.add",
            action=action,
            track="async",
            summary="Add a key version; activating it rotates the account",
            input=ProviderKeyAddInput,
            output=ProviderKeyVersionView,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="write",
            idempotent=False,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/provider-accounts/{account_id}/keys", method="POST"),
        )

    @classmethod
    def provider_key_activate_spec(cls, action: ActivateProviderKeyAction) -> ActionSpec:
        return ActionSpec(
            id="providers.keys.activate",
            action=action,
            track="async",
            summary="Make one key version active and retire the previous one",
            input=ProviderKeyStatusInput,
            output=ProviderKeyVersionView,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(
                path="/v1/admin/provider-accounts/{account_id}/keys/{key_version}/activate",
                method="POST",
            ),
        )

    @classmethod
    def provider_key_retire_spec(cls, action: RetireProviderKeyAction) -> ActionSpec:
        return ActionSpec(
            id="providers.keys.retire",
            action=action,
            track="async",
            summary="Take one key version out of service",
            input=ProviderKeyStatusInput,
            output=ProviderKeyVersionView,
            scopes=frozenset({Scopes.PROVIDERS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(
                path="/v1/admin/provider-accounts/{account_id}/keys/{key_version}/retire",
                method="POST",
            ),
        )

    @classmethod
    def model_spec(cls, action: UpsertModelAction) -> ActionSpec:
        return ActionSpec(
            id="models.upsert",
            action=action,
            track="async",
            summary="Register or update one model version and its price",
            input=ModelUpsertInput,
            output=ModelVersionView,
            scopes=frozenset({Scopes.MODELS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/models", method="POST"),
            cli=CliBinding(command=("models", "upsert"), help="register or update a model"),
            mcp=McpBinding(
                tool="llm_models_upsert",
                title="Register LLM model version",
                description="Register or update a model version with its capabilities and price.",
                read_only_hint=False,
            ),
        )

    @classmethod
    def model_admin_list_spec(cls, action: ListModelVersionsAction) -> ActionSpec:
        return ActionSpec(
            id="models.admin.list",
            action=action,
            track="async",
            summary="List stored model versions, inactive ones included",
            input=ModelVersionListInput,
            output=ModelVersionListResponse,
            scopes=frozenset({Scopes.MODELS_ADMIN}),
            effect="read",
            surfaces=frozenset({"cli"}),
            cli=CliBinding(command=("model", "list"), help="list stored model versions"),
        )

    @classmethod
    def model_admin_get_spec(cls, action: GetModelVersionAction) -> ActionSpec:
        return ActionSpec(
            id="models.get",
            action=action,
            track="async",
            summary="Read one stored model version by (model_id, revision)",
            input=ModelVersionIdInput,
            output=ModelVersionView,
            scopes=frozenset({Scopes.MODELS_ADMIN}),
            effect="read",
            surfaces=frozenset({"cli"}),
            cli=CliBinding(command=("model", "show"), help="show one stored model version"),
        )

    @classmethod
    def model_admin_disable_spec(cls, action: DisableModelVersionAction) -> ActionSpec:
        return ActionSpec(
            id="models.disable",
            action=action,
            track="async",
            summary="Take one stored model version out of the runtime catalog",
            input=ModelVersionIdInput,
            output=ModelVersionView,
            scopes=frozenset({Scopes.MODELS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"cli"}),
            cli=CliBinding(command=("model", "disable"), help="disable one model version"),
        )

    @classmethod
    def price_spec(cls, action: UpsertPriceAction) -> ActionSpec:
        return ActionSpec(
            id="prices.upsert",
            action=action,
            track="async",
            summary="Capture one immutable price version",
            input=PriceUpsertInput,
            output=PriceView,
            scopes=frozenset({Scopes.MODELS_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/prices", method="POST"),
            cli=CliBinding(command=("prices", "upsert"), help="capture a price version"),
            mcp=McpBinding(
                tool="llm_prices_upsert",
                title="Capture LLM price version",
                description="Capture an immutable price version used for cost accounting.",
                read_only_hint=False,
            ),
        )

    @classmethod
    def usage_spec(cls, action: UsageSummaryAction) -> ActionSpec:
        return ActionSpec(
            id="usage.summary",
            action=action,
            track="async",
            summary="Aggregate request metadata, tokens and cost",
            input=UsageQuery,
            output=UsageSummary,
            scopes=frozenset({Scopes.USAGE_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/usage", method="GET"),
            cli=CliBinding(command=("usage", "summary"), help="summarize usage"),
            mcp=McpBinding(
                tool="llm_usage_summary",
                title="Summarize LLM usage",
                description="Aggregate requests, tokens and cost for a principal or time window.",
                read_only_hint=True,
            ),
        )

    @classmethod
    def quota_policy_list_spec(cls, action: ListQuotaPoliciesAction) -> ActionSpec:
        return ActionSpec(
            id="quota.policies.list",
            action=action,
            track="async",
            summary="List stored quota policies",
            input=QuotaPolicyQuery,
            output=QuotaPolicyList,
            scopes=frozenset({Scopes.USAGE_READ}),
            effect="read",
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/quota-policies", method="GET"),
        )

    @classmethod
    def quota_policy_upsert_spec(cls, action: UpsertQuotaPolicyAction) -> ActionSpec:
        return ActionSpec(
            id="quota.policies.upsert",
            action=action,
            track="async",
            summary="Create or update the policy of one scope tuple",
            input=QuotaPolicyUpsertInput,
            output=QuotaPolicyView,
            scopes=frozenset({Scopes.QUOTA_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/quota-policies", method="POST"),
        )

    @classmethod
    def quota_policy_disable_spec(cls, action: DisableQuotaPolicyAction) -> ActionSpec:
        return ActionSpec(
            id="quota.policies.disable",
            action=action,
            track="async",
            summary="Deactivate the policy of one scope tuple",
            input=QuotaPolicyDisableInput,
            output=QuotaPolicyView,
            scopes=frozenset({Scopes.QUOTA_ADMIN}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/quota-policies/disable", method="POST"),
        )

    @classmethod
    def content_spec(cls, action: ReadContentAction) -> ActionSpec:
        return ActionSpec(
            id="content.read",
            action=action,
            track="async",
            summary="Read retained request/response content for one request",
            input=ContentReadInput,
            output=ContentView,
            scopes=frozenset({Scopes.CONTENT_READ}),
            effect="read",
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/content/{request_id}", method="GET"),
        )

    @classmethod
    def delegated_create_spec(cls, action: CreateDelegatedLinkAction) -> ActionSpec:
        return ActionSpec(
            id="delegated.create",
            action=action,
            track="async",
            summary="Issue one short-lived, scope-limited delegated access link",
            input=DelegatedLinkCreateInput,
            output=DelegatedLinkCreated,
            scopes=frozenset({Scopes.DELEGATED_CREATE}),
            effect="write",
            idempotent=False,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/delegated-links", method="POST"),
        )

    @classmethod
    def delegated_list_spec(cls, action: ListDelegatedLinksAction) -> ActionSpec:
        return ActionSpec(
            id="delegated.list",
            action=action,
            track="async",
            summary="List issued delegated links (metadata only, never a token)",
            input=DelegatedLinkQuery,
            output=DelegatedLinkList,
            scopes=frozenset({Scopes.DELEGATED_CREATE}),
            effect="read",
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/delegated-links", method="GET"),
        )

    @classmethod
    def delegated_revoke_spec(cls, action: RevokeDelegatedLinkAction) -> ActionSpec:
        return ActionSpec(
            id="delegated.revoke",
            action=action,
            track="async",
            summary="Revoke one delegated link by id",
            input=DelegatedLinkRevokeInput,
            output=DelegatedLinkView,
            scopes=frozenset({Scopes.DELEGATED_CREATE}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/delegated-links/{link_id}/revoke", method="POST"),
        )

    @classmethod
    def delegated_usage_spec(cls, action: DelegatedUsageAction) -> ActionSpec:
        """The token is the credential (like a password-reset link), not a bearer.

        ``credential="none"`` with no scopes is deliberate: the delegated token
        in the request body is the whole authority, so no end-user credential is
        asked for and none is forwarded anywhere. Every refusal is audited by
        the repository, and a spent token never works twice.
        """
        return ActionSpec(
            id="delegated.usage",
            action=action,
            track="async",
            summary="Show one principal's usage with a delegated access token",
            input=DelegatedTokenInput,
            output=DelegatedUsageView,
            scopes=frozenset(),
            credential="none",
            effect="read",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/delegated/usage", method="POST"),
            mcp=McpBinding(
                tool="llm_delegated_usage",
                title="Read delegated LLM usage",
                description=(
                    "Show one principal's usage summary and recent request metadata "
                    "using a one-time delegated access token. The token is a delegated "
                    "credential, not an end-user credential: pass it in the arguments, "
                    "it carries only the scopes it was issued for, and this call spends it."
                ),
                read_only_hint=True,
                idempotent_hint=False,
            ),
        )

    @classmethod
    def self_service_specs(
        cls,
        *,
        mounted: Mapping[str, ActionSpec],
        usage: UsageSummaryAction,
        limits: LimitsStatusAction,
    ) -> tuple[ActionSpec, ...]:
        """The exact ``ActionSpec`` set of the self-service surface.

        A filter over the application's own declarations, not a second copy of
        them: ``models.list`` is the very spec the administration surface mounts,
        and the two surface-specific specs are declared once, next to the actions
        they drive. Every member is checked to be read-only, so a future edit
        cannot quietly put a write tool on the caller's own surface.
        """
        reused = mounted.get("models.list")
        if reused is None:
            raise ConfigurationError("the models.list spec is not mounted")
        specs = (reused, cls.self_usage_spec(usage), cls.limits_spec(limits))
        for spec in specs:
            if spec.effect != "read" or spec.mcp is None:
                raise ConfigurationError(
                    f"the self-service surface exposes read-only tools only; "
                    f"{spec.id!r} is not one"
                )
        if tuple(spec.id for spec in specs) != cls.SELF_SERVICE_ACTION_IDS:
            raise ConfigurationError(
                "the self-service tool set drifted from its declaration: "
                f"{[spec.id for spec in specs]!r} != {list(cls.SELF_SERVICE_ACTION_IDS)!r}"
            )
        return specs

    @classmethod
    def self_usage_spec(cls, action: UsageSummaryAction) -> ActionSpec:
        """The caller's own usage summary: a time window, never a principal."""
        return ActionSpec(
            id="usage.self",
            action=action,
            track="async",
            summary="Summarize the caller's own request, token and cost totals",
            input=SelfUsageQuery,
            output=UsageSummary,
            scopes=frozenset({Scopes.USAGE_READ}),
            effect="read",
            surfaces=frozenset({"mcp"}),
            mcp=McpBinding(
                tool="llm_usage_summary",
                title="Summarize my LLM usage",
                description=(
                    "Summarize this caller's own requests, tokens and cost over an "
                    "optional time window. There is no principal argument: the answer "
                    "is always about the identity the presented token carries."
                ),
                read_only_hint=True,
            ),
        )

    @classmethod
    def limits_spec(cls, action: LimitsStatusAction) -> ActionSpec:
        """The caller's own rate limit and effective token quota.

        Its scope is ``llm.usage:read`` — the vocabulary the app already declares.
        A second scope (say ``llm.limits:read``) would widen the manifest's
        permission contract for one read-only answer about the same principal.
        """
        return ActionSpec(
            id="limits.status",
            action=action,
            track="async",
            summary="Report the caller's own rate limit and quota status",
            input=LimitsStatusInput,
            output=LimitsStatus,
            scopes=frozenset({Scopes.USAGE_READ}),
            effect="read",
            surfaces=frozenset({"mcp"}),
            mcp=McpBinding(
                tool="llm_limits_status",
                title="My LLM rate limit and quota status",
                description=(
                    "Report the fixed-window request limit and the effective token "
                    "quota for this caller, with what the current window has already "
                    "used. It spends no quota tokens; the call itself still counts "
                    "against the request rate like any other request."
                ),
                read_only_hint=True,
            ),
        )

    @classmethod
    def models_spec(cls, action: ListModelsAction) -> ActionSpec:
        return ActionSpec(
            id="models.list",
            action=action,
            track="async",
            summary="List model descriptors, capabilities and price versions",
            input=ListModelsInput,
            output=ModelCatalogResponse,
            scopes=frozenset({Scopes.MODELS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/models", method="GET"),
            cli=CliBinding(command=("models", "list"), help="list the model catalog"),
            mcp=McpBinding(
                tool="llm_models_list",
                title="List LLM models",
                description="List the provider-neutral model catalog with capabilities and prices.",
                read_only_hint=True,
            ),
        )

    @classmethod
    def chat_spec(cls, action: ChatCompleteAction) -> ActionSpec:
        return ActionSpec(
            id="chat.complete",
            action=action,
            track="async",
            summary="Run one non-streaming provider-neutral chat completion",
            input=ChatRequest,
            output=ChatResponse,
            scopes=frozenset({Scopes.CHAT_INVOKE}),
            effect="external",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/chat", method="POST"),
            mcp=McpBinding(
                tool="llm_chat",
                title="LLM chat completion",
                description=(
                    "Run one non-streaming provider-neutral chat completion. "
                    "Supports text messages and caller-supplied tools; "
                    "the center never executes tools."
                ),
                open_world_hint=True,
            ),
        )

    @classmethod
    def embeddings_spec(cls, action: EmbeddingsInvokeAction) -> ActionSpec:
        return ActionSpec(
            id="embeddings.invoke",
            action=action,
            track="async",
            summary="Embed one batch of texts with the selected model",
            input=EmbeddingsRequest,
            output=EmbeddingsResponse,
            scopes=frozenset({Scopes.EMBEDDINGS_INVOKE}),
            effect="external",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/embeddings", method="POST"),
            mcp=McpBinding(
                tool="llm_embeddings",
                title="LLM embeddings",
                description=(
                    "Embed a batch of non-empty texts and return one vector per "
                    "input, in input order, with input-token usage and cost."
                ),
                open_world_hint=True,
            ),
        )

    @classmethod
    def eval_record_spec(cls, action: EvalRecordAction) -> ActionSpec:
        return ActionSpec(
            id="evals.record",
            action=action,
            track="async",
            summary="Record one evaluation score for a served request",
            input=EvalScoreInput,
            output=EvalScoreView,
            scopes=frozenset({Scopes.EVALS_ADMIN}),
            effect="write",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/eval-scores", method="POST"),
            cli=CliBinding(command=("evals", "record"), help="record an evaluation score"),
            mcp=McpBinding(
                tool="llm_evals_record",
                title="Record LLM evaluation score",
                description=(
                    "Record one Decimal evaluation score for a request and metric. "
                    "Scores are quality metadata; request content is never stored."
                ),
                read_only_hint=False,
            ),
        )

    @classmethod
    def eval_summary_spec(cls, action: EvalSummaryAction) -> ActionSpec:
        return ActionSpec(
            id="evals.summary",
            action=action,
            track="async",
            summary="Aggregate evaluation scores by metric and source",
            input=EvalSummaryQuery,
            output=EvalSummary,
            scopes=frozenset({Scopes.EVALS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp", "cli"}),
            rest=RestBinding(path="/v1/admin/eval-scores", method="GET"),
            cli=CliBinding(command=("evals", "summary"), help="summarize evaluation scores"),
            mcp=McpBinding(
                tool="llm_evals_summary",
                title="Summarize LLM evaluation scores",
                description="Aggregate evaluation scores per metric and source over a filter.",
                read_only_hint=True,
            ),
        )

    @classmethod
    def user_list_spec(cls, action: ListLocalUsersAction) -> ActionSpec:
        """Local identifiers are not profiles, and this is a CLI-only listing."""
        return ActionSpec(
            id="users.list",
            action=action,
            track="async",
            summary="List local user identifiers",
            input=LocalUserListInput,
            output=LocalUserListResponse,
            credential="none",
            effect="read",
            surfaces=frozenset({"cli"}),
            cli=CliBinding(command=("user", "list"), help="list local users"),
        )

    @classmethod
    def user_get_spec(cls, action: GetLocalUserAction) -> ActionSpec:
        return ActionSpec(
            id="users.get",
            action=action,
            track="async",
            summary="Read one local user identifier by row id",
            input=LocalUserIdInput,
            output=LocalUserView,
            credential="none",
            effect="read",
            surfaces=frozenset({"cli"}),
            cli=CliBinding(command=("user", "show"), help="show one local user"),
        )

    @classmethod
    def user_disable_spec(cls, action: DisableLocalUserAction) -> ActionSpec:
        return ActionSpec(
            id="users.disable",
            action=action,
            track="async",
            summary="Disable one local user (operator decision, audited)",
            input=LocalUserIdInput,
            output=LocalUserView,
            credential="none",
            effect="write",
            idempotent=True,
            surfaces=frozenset({"cli"}),
            cli=CliBinding(command=("user", "disable"), help="disable one local user"),
        )

    def fastapi(self, *, probes: bool = True) -> FastAPI:
        """The REST app: standard actions, probes, manifest, metrics, SSE and Web."""
        docs = self.docs_urls()
        lifespan = self.lifespan if self._playground_turns is not None else None
        if self._config.docs_enabled:
            app = FastAPI(
                title=self._config.name,
                version=__version__,
                docs_url=docs["docs"],
                redoc_url=docs["redoc"],
                openapi_url=docs["openapi"],
                lifespan=lifespan,
            )
        else:
            app = FastAPI(
                title=self._config.name,
                version=__version__,
                docs_url=None,
                redoc_url=None,
                openapi_url=None,
                lifespan=lifespan,
            )
        app.middleware("http")(self.trace_headers)
        self._application.mount_rest(app, probes=probes)
        app.add_api_route(
            LlmCenterManifest.PATH,
            self.manifest_response,
            methods=["GET"],
            include_in_schema=False,
        )
        if self._config.metrics_enabled:
            app.add_api_route(
                "/metrics",
                self.metrics_response,
                methods=["GET"],
                include_in_schema=False,
            )
        app.add_api_route(
            "/v1/chat/stream",
            self.chat_stream,
            methods=["POST"],
            name="llm_chat_stream",
        )
        self.mount_web(app)
        return app

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        """Reconcile resumable turns around the server's lifetime.

        Startup reaps turns whose lease lapsed while no worker ran them (a
        previous process died); shutdown stops accepting turns, cancels the
        workers and marks their turns interrupted, so no block stays locked.
        """
        turns = self._playground_turns
        if turns is not None:
            await turns.recover()
        try:
            yield
        finally:
            if turns is not None:
                await turns.shutdown()

    def docs_urls(self) -> dict[str, str]:
        """Where FastAPI's own docs live; the Web portal owns ``/docs``.

        Without the Web surface nothing moves. With it, interactive API docs
        move under ``/api`` so the developer page can use ``/docs``.
        """
        if not self._config.web_enabled:
            return {"docs": "/docs", "redoc": "/redoc", "openapi": "/openapi.json"}
        return {
            "docs": "/api/docs",
            "redoc": "/api/redoc",
            "openapi": "/api/openapi.json",
        }

    def mount_web(self, app: FastAPI) -> None:
        """Mount the optional Web surface (developer portal + admin console).

        Disabled by default. It shares the FastAPI app with REST but reads the
        application's services and repositories in-process; a deployment
        without the ``web`` extra simply leaves the flag off.

        The browser identity follows the identity switch. ``agentplane`` mode
        keeps the OIDC code flow against Keycloak; ``local`` mode mounts the
        library's standalone sign-in form and verifies its signed cookie
        against the account row on every request. An injected ``web_identity``
        always wins, so a test (or an embedder) can drive the OIDC pages
        without a real issuer.
        """
        if not self._config.web_enabled:
            return
        from ..web.i18n import WebI18n
        from ..web.identity import KeycloakIdentityProvider
        from ..web.local_login import LocalLoginMount, LocalWebSessions
        from ..web.routes import WebRoutes

        i18n = WebI18n.discover()
        identity: Any = None
        local_login: LocalLoginMount | None = None
        local_sessions: LocalWebSessions | None = None
        redirect_uri = self._config.web_redirect_uri_value()
        if self._web_identity is not None:
            identity = self._web_identity
        elif self._config.identity_oauth_issuer and redirect_uri:
            identity = KeycloakIdentityProvider(
                issuer=self._config.identity_oauth_issuer,
                client_id=self._config.web_client_id,
                client_secret=self._config.web_client_secret,
                redirect_uri=redirect_uri,
            )
        elif not self._config.identity_enabled() and self._local_identity is not None:
            # A local deployment signs browsers in itself. Without operational
            # storage there is no account table to sign anyone in from, and the
            # login endpoint keeps answering 503 rather than showing a form
            # that could never succeed.
            local = self._local_identity
            local_login = LocalLoginMount(
                config=self._config,
                accounts=local.seams,
                i18n=i18n,
            )
            local_sessions = local_login.sessions(i18n)
        routes = WebRoutes(
            config=self._config,
            identity=identity,
            service=self._service,
            content=self._content,
            catalog=self._catalog_repository,
            usage=self._usage_repository,
            delegation=self._delegation,
            playground=self._playground,
            turns=self._playground_turns,
            i18n=i18n,
            local_session=local_sessions,
            local_login_path=local_login.login_path if local_login is not None else None,
        )
        routes.mount(app)
        if local_login is not None and local_sessions is not None:
            local_login.mount(app)
            app.middleware("http")(local_sessions.middleware)
        from ..web.config_session import ConfigSessionRoutes

        ConfigSessionRoutes(
            config=self._config,
            web=routes,
            settings=self._settings_repository,
            sessions=self._config_sessions,
        ).mount(app)

    @classmethod
    async def stored_settings(
        cls,
        storage: LlmStorageModule,
        master_key: SecretStr,
    ) -> StoredSettings:
        """Read the database settings when a master key is configured, else empty.

        The overlay itself is synchronous (``build(settings_overrides=...)``);
        this helper is the async read a caller performs first. Without a
        master key nothing stored can be trusted, so the environment stays the
        only source.
        """
        cipher = SettingsCipher.from_secret(master_key)
        if cipher is None:
            return StoredSettings()
        return await AsyncSettingsRepository(storage, cipher).read_all()

    async def manifest_response(self) -> JSONResponse:
        return JSONResponse((await self.runtime_manifest()).to_mapping())

    async def runtime_manifest(self) -> AppManifest:
        """The manifest, rebuilt from the resolved catalog in ``db`` mode.

        The static manifest is built at assembly time with no model claims in
        ``db`` mode; once the resolver answers, the embedding/rerank model
        lists reflect storage. An unresolved catalog keeps the static shape
        instead of advertising environment models that are not served.
        """
        if self._catalog_resolver is None:
            return self._manifest
        try:
            snapshot = await self._catalog_resolver.refresh()
        except AgentplaneError:
            return self._manifest
        return LlmCenterManifest.build(
            self._config,
            specs=tuple(mounted.spec for mounted in self._application.actions),
            models=snapshot.catalog.models,
        )

    async def metrics_response(self, request: Request) -> Response:
        """Prometheus text snapshot; protected unless the deployment made it public."""
        if not self._config.metrics_public:
            try:
                await self.authenticate_metrics(request)
            except AgentplaneError as exc:
                return self.error_response(exc)
        return Response(
            content=self._metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    def sse_event(self, event: StreamEvent) -> str:
        payload = event.model_dump(mode="json")
        data = json.dumps(payload, ensure_ascii=False)
        return f"event: {event.type}\ndata: {data}\n\n"

    def error_response(self, exc: BaseException) -> JSONResponse:
        return JSONResponse(
            status_code=status_for(exc),
            content=error_payload(exc),
            headers=headers_for(exc),
        )

    async def authenticate(self, request: Request, scope: str) -> Principal:
        """Verify the bearer credential and one required scope."""
        if self._resolver is None:
            raise Unauthenticated(
                "this deployment has no credential verifier",
                details={"reason": "identity_unavailable"},
            )
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            raise Unauthenticated("missing bearer credential", details={"scheme": "bearer"})
        token = header[7:].strip()
        if not token:
            raise Unauthenticated("missing bearer credential", details={"scheme": "bearer"})
        principal: Principal | None = await self._resolver.resolve(token)
        if principal is None:
            raise Unauthenticated("invalid bearer credential")
        if not principal.has_scope(scope):
            raise PermissionDenied(
                "missing required scope",
                details={"required_scope": scope},
            )
        return principal

    async def authenticate_stream(self, request: Request) -> Principal:
        return await self.authenticate(request, Scopes.CHAT_INVOKE)

    async def authenticate_metrics(self, request: Request) -> Principal:
        return await self.authenticate(request, Scopes.METRICS_READ)

    async def trace_headers(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Resolve one request's trace context and echo it on the response.

        The response always carries ``X-Request-Id`` and our ``traceparent``.
        When the caller sent no request id, the generated one is published to
        the downstream scope under an internal header so the action that
        records the request resolves the same id.
        """
        headers = {key.lower(): value for key, value in request.headers.items()}
        trace = HttpTrace.context(headers)
        if not headers.get(HttpTrace.REQUEST_ID_HEADER):
            request.scope["headers"] = [
                *request.scope["headers"],
                (
                    HttpTrace.GENERATED_REQUEST_ID_HEADER.encode("ascii"),
                    trace.request_id.encode("ascii"),
                ),
            ]
        response = await call_next(request)
        response.headers.setdefault("X-Request-Id", trace.request_id)
        response.headers.setdefault("traceparent", trace.traceparent())
        return response

    async def chat_stream(self, request: Request) -> Response:
        """Custom SSE route reusing the same resolver, scope, contract and service."""
        headers = {key.lower(): value for key, value in request.headers.items()}
        trace = HttpTrace.context(headers)
        try:
            principal = await self.authenticate_stream(request)
            await self.enforce_rate_limit(principal)
            principal_key = PrincipalKey.from_identity(principal)
            local_user = await self._user_gate.admit(principal_key)
            raw_body = await request.body()
            try:
                raw = json.loads(raw_body) if raw_body else None
            except ValueError as exc:
                raise InvalidRequest("request body is not valid JSON") from exc
            if not isinstance(raw, dict):
                raise InvalidRequest("request body must be a JSON object")
            raw = self.with_idempotency_header(request, raw)
            chat_request = ChatRequest.from_protocol_data(raw)
            events = await self._service.stream(
                chat_request,
                trace_id=trace.legacy_trace_id(),
                principal=principal_key,
                provenance=RequestProvenance(
                    local_user_id=local_user.id if local_user is not None else None,
                    caller_app_id=principal_key.client_id,
                    parent_request_id=HttpTrace.parent_request_id(headers),
                ),
            )
            try:
                first = await anext(events)
            except StopAsyncIteration as exc:
                raise UpstreamUnavailable("provider stream ended without events") from exc
        except AgentplaneError as exc:
            return self.error_response(exc)

        async def event_body() -> AsyncIterator[str]:
            yield self.sse_event(first)
            async for chunk in self.heartbeat(events):
                yield chunk

        return StreamingResponse(
            event_body(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-Id": trace.request_id,
                "traceparent": trace.traceparent(),
            },
        )

    async def enforce_rate_limit(self, principal: Principal) -> None:
        """Apply the configured fixed-window limit to a custom route."""
        if self._limiter is None or self._rate_limit is None:
            return
        if not await self._limiter.allow(principal.subject, self._rate_limit):
            raise RateLimited(
                "rate limit exceeded",
                details={"key": principal.subject},
                retry_after=self._rate_limit.window_seconds,
            )

    @staticmethod
    def with_idempotency_header(request: Request, raw: dict[str, Any]) -> dict[str, Any]:
        """Let ``Idempotency-Key`` stand in for the body field, refusing conflicts."""
        header = request.headers.get("idempotency-key")
        if not header:
            return raw
        body_key = raw.get("idempotency_key")
        if body_key is not None and body_key != header:
            raise InvalidRequest(
                "Idempotency-Key header conflicts with the body idempotency_key",
                details={"field": "idempotency_key"},
            )
        return {**raw, "idempotency_key": header}

    async def heartbeat(self, events: AsyncIterator[StreamEvent]) -> AsyncIterator[str]:
        """Render SSE, emitting a comment while the provider stays idle."""
        interval = self._config.sse_heartbeat_seconds
        if interval <= 0:
            async for event in events:
                yield self.sse_event(event)
            return
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()

        async def pump() -> None:
            try:
                async for event in events:
                    await queue.put(event)
            finally:
                await queue.put(None)

        consumer = asyncio.create_task(pump())
        getter: asyncio.Future[StreamEvent | None] | None = None
        try:
            while True:
                if getter is None or getter.done():
                    getter = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait({getter}, timeout=interval)
                if not done:
                    yield ": keep-alive\n\n"
                    continue
                item = getter.result()
                getter = None
                if item is None:
                    return
                yield self.sse_event(item)
        finally:
            if getter is not None:
                getter.cancel()
            consumer.cancel()
            if consumer.done() and not consumer.cancelled():
                consumer.exception()

    def credential_verifier(self) -> Any:
        """The one verifier an MCP surface needs, or a named configuration error."""
        if self._credential_source is None:
            raise ConfigurationError(
                "the MCP surface needs a credential verifier: set "
                "LLM_CENTER_IDENTITY_SYSTEM=agentplane together with "
                "LLM_CENTER_IDENTITY_OAUTH_ISSUER for centrally issued JWTs, or "
                "run the local identity system with operational storage so its "
                "opaque tokens can be verified"
            )
        return self._credential_source

    def mcp_auth_settings(self) -> Any:
        """The SDK auth settings every MCP surface of this app shares."""
        from rhosocial.agentplane.shell.mcp import auth_settings

        return auth_settings(
            self._config.mcp_issuer_url(),
            self._config.mcp_resource_url(),
        )

    def mcp_server(self, *, name: str | None = None, **kwargs: Any) -> Any:
        """The MCP kernel: this app's tools plus auth settings and the verifier.

        ``auth_settings`` and ``token_verifier`` are supplied here rather than
        left to a caller because an ``MCPServer`` built without them serves
        every tool to every caller and says nothing. The verifier is the same
        object REST resolves through, so both surfaces agree on the caller.
        """
        from mcp.server.mcpserver import MCPServer

        server = MCPServer(
            name or self._config.name,
            auth=self.mcp_auth_settings(),
            token_verifier=self.credential_verifier(),
            **kwargs,
        )
        self._application.mount_mcp(server)
        return server

    def mcp_scopes(self) -> frozenset[str]:
        """The closed scope vocabulary the MCP transport advertises and checks."""
        return frozenset(Scopes.ALL)

    def mcp_tool_scopes(self) -> dict[str, str]:
        """Tool name → required scope, derived from the ``ActionSpec`` declarations.

        ``ActionSpec.scopes`` and ``ActionSpec.mcp.tool`` already say both facts,
        so the transport's map is computed from them rather than maintained as a
        second table that could drift away from what the shell enforces.
        """
        from rhosocial.agentplane.security import NO_SCOPE

        mapping: dict[str, str] = {}
        for mounted in self._application.actions:
            spec = mounted.spec
            if spec.mcp is None or "mcp" not in spec.surfaces:
                continue
            mapping[spec.mcp.tool] = sorted(spec.scopes)[0] if spec.scopes else NO_SCOPE
        return mapping

    def mcp_transport_security(self) -> Any:
        """The Host/Origin allowlist of the SDK's DNS-rebinding guard.

        The SDK default accepts loopback only, which answers 421 to every real
        client behind the deployment's public name. The declared public origin
        plus the loopback forms local tooling uses is exactly that allowlist.
        """
        from mcp.server.transport_security import TransportSecuritySettings

        parsed = urlsplit(self._config.mcp_resource_url())
        hostname = parsed.hostname or "localhost"
        origin = f"{parsed.scheme}://{parsed.netloc}"
        hosts = {parsed.netloc, f"{hostname}:*", "127.0.0.1:*", "localhost:*", "[::1]:*"}
        origins = {origin, "http://127.0.0.1:*", "http://localhost:*"}
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=sorted(hosts),
            allowed_origins=sorted(origins),
        )

    def mcp_asgi_app(self, *, transport_security: Any = None) -> Any:
        """The MCP ASGI transport, to be served at the origin root.

        Assembled here so the tool map, the resource identifier and the verifier
        all come from one object: ``build_mcp_app`` publishes the RFC 9728
        document at ``/.well-known/oauth-protected-resource``, answers 403
        ``insufficient_scope`` per tool, and verifies every bearer token through
        the verifier REST uses. It is served at the origin root, not under the
        REST prefix, because that document must live there for discovery.
        """
        from rhosocial.agentplane.security import ServiceConfig
        from rhosocial.agentplane.shell.mcp import build_mcp_app

        server = self.mcp_server()
        config = ServiceConfig(
            scopes=self.mcp_scopes(),
            tool_scopes=self.mcp_tool_scopes(),
            resource=self._config.mcp_resource_url(),
            service_name=self._config.name,
        )
        return build_mcp_app(
            server,
            config=config,
            verifier=self.credential_verifier(),
            resolve_projection=False,
            transport_security=transport_security or self.mcp_transport_security(),
        )

    def self_service_tool_scopes(self) -> dict[str, str]:
        """Tool name → scope of the self-service surface, and nothing else.

        Derived from the filtered application, so the map cannot name a tool
        that surface does not mount - nor omit one it does.
        """
        from rhosocial.agentplane.security import NO_SCOPE

        mapping: dict[str, str] = {}
        for mounted in self.self_service_application.actions:
            spec = mounted.spec
            if spec.mcp is None or "mcp" not in spec.surfaces:
                continue
            mapping[spec.mcp.tool] = sorted(spec.scopes)[0] if spec.scopes else NO_SCOPE
        return mapping

    def self_service_mcp_scopes(self) -> frozenset[str]:
        """The reduced vocabulary: exactly the scopes the exposed tools require.

        Not ``Scopes.ALL``: the discovery document of this surface must not
        advertise chat, administration or delegation to a caller who cannot use
        them here.
        """
        return frozenset(scope for scope in self.self_service_tool_scopes().values() if scope)

    def self_service_mcp_server(self, *, name: str | None = None) -> Any:
        """The MCP kernel of the fourth surface: only the caller's own tools."""
        from mcp.server.mcpserver import MCPServer

        server = MCPServer(
            name or f"{self._config.name} (self-service)",
            auth=self.mcp_auth_settings(),
            token_verifier=self.credential_verifier(),
        )
        self.self_service_application.mount_mcp(server)
        return server

    def self_service_mcp_asgi_app(self, *, transport_security: Any = None) -> Any:
        """The MCP ASGI transport of the self-service surface.

        Same assembly as :meth:`mcp_asgi_app` — one verifier, the RFC 9728
        document at the origin root, per-tool ``insufficient_scope`` — but over
        the filtered tool set and the reduced scope vocabulary.
        """
        from rhosocial.agentplane.security import ServiceConfig
        from rhosocial.agentplane.shell.mcp import build_mcp_app

        server = self.self_service_mcp_server()
        config = ServiceConfig(
            scopes=self.self_service_mcp_scopes(),
            tool_scopes=self.self_service_tool_scopes(),
            resource=self._config.mcp_resource_url(),
            service_name=f"{self._config.name} (self-service)",
        )
        return build_mcp_app(
            server,
            config=config,
            verifier=self.credential_verifier(),
            resolve_projection=False,
            transport_security=transport_security or self.mcp_transport_security(),
        )

    def cli_shell(
        self,
        *,
        prog: str = "llm-center",
        out: TextIO | None = None,
        err: TextIO | None = None,
    ) -> AsyncCliShell:
        """Agentplane CLI shell for catalog inspection (not the lightweight chat CLI)."""
        shell = AsyncCliShell(
            prog=prog,
            description=self._config.name,
            out=out,
            err=err,
        )
        self._application.mount_cli(shell)
        return shell
