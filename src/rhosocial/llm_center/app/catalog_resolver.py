# src/rhosocial/llm_center/app/catalog_resolver.py

"""Database-managed runtime catalog and provider construction.

In ``db`` catalog mode the center no longer trusts the environment for its
provider and model list: :class:`CatalogResolver` reads the active provider
account, its active key version and the enabled model versions from
:class:`~rhosocial.llm_center.storage.repositories.AsyncCatalogRepository`,
resolves the key *reference* through a :class:`ProviderSecretResolver` and
builds the same :class:`ModelCatalog` and provider settings the environment
path builds.

The database only ever stores a reference, a fingerprint and a version of a
provider secret -- never the material. ``EnvProviderSecretResolver`` is the
default resolver (``env:NAME`` references); a deployment with a KMS implements
the same protocol over its secret store.

Auth style and API version are protocol facts, not account columns: the
OpenAI-compatible protocols send ``Authorization: Bearer`` while Anthropic
Messages sends ``x-api-key`` plus ``anthropic-version``; the settings classes
of the protocol registry own that mapping.

A resolved snapshot is cached for a short TTL (``DEFAULT_TTL_SECONDS``) and
:meth:`CatalogResolver.invalidate` drops it immediately, so a management
operation becomes visible without any polling loop. ``db`` mode never falls
back to the environment: a missing account, key or model is an explicit
``service_unavailable`` (503).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Protocol, runtime_checkable

from pydantic import SecretStr
from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.catalog import ModelCatalog
from ..contracts.models import (
    ChatRequest,
    EmbeddingsRequest,
    ModelCatalogResponse,
    ModelDescriptor,
    ModelSelection,
    RerankRequest,
)
from ..providers.base import (
    AsyncChatProvider,
    AsyncEmbeddingsProvider,
    EmbeddingsProviderCall,
    EmbeddingsProviderReply,
    ProviderCall,
    ProviderDelta,
    ProviderReply,
)
from ..providers.openai.embeddings_async_ import AsyncOpenAICompatibleEmbeddingsProvider
from ..providers.openai.settings import OpenAICompatibleSettings
from ..providers.registry import (
    ProviderConnection,
    ProviderProtocolName,
    ProviderRegistry,
    ProviderSettings,
)
from ..storage.repositories import AsyncCatalogRepository, AsyncProviderKeyRepository
from .config import LlmCenterConfig


@runtime_checkable
class ProviderSecretResolver(Protocol):
    """Resolve one stored key reference into secret material.

    Implementations talk to a secret store (environment, KMS, vault). The
    reference and the version are the only inputs; the returned ``SecretStr``
    is never logged, serialized or persisted.
    """

    async def resolve(self, reference: str, *, key_version: str) -> SecretStr: ...


class EnvProviderSecretResolver:
    """Resolve ``env:NAME`` references from the process environment.

    This is the development and single-host deployment default: the database
    keeps ``env:LLM_CENTER_PROVIDER_API_KEY`` (a reference), the material stays
    in the environment. Any other reference scheme is refused rather than
    guessed -- a KMS deployment installs its own resolver.
    """

    PREFIX = "env:"

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = env

    @property
    def env(self) -> Mapping[str, str]:
        """The names are resolved against the settings module's environment."""
        if self._env is None:
            return LlmCenterConfig.process_environment()
        return self._env

    async def resolve(self, reference: str, *, key_version: str) -> SecretStr:
        if not reference.startswith(self.PREFIX):
            raise ServiceUnavailable(
                "provider secret reference is not supported by the environment resolver",
                details={"reason": "unsupported_key_reference"},
            )
        name = reference[len(self.PREFIX) :]
        value = self.env.get(name, "")
        if not value:
            raise ServiceUnavailable(
                "provider secret is not available",
                details={"reason": "provider_secret_missing", "key_version": key_version},
            )
        return SecretStr(value)


class CatalogSnapshot:
    """One resolved runtime view: the provider client, its settings and the catalog.

    A snapshot is immutable by convention: the resolver replaces it as a whole
    when it reloads, so a request that already captured one keeps a consistent
    catalog/provider pair.
    """

    def __init__(
        self,
        *,
        account_id: int,
        provider_name: str,
        protocol: ProviderProtocolName,
        base_url: str,
        key_version: str,
        catalog: ModelCatalog,
        settings: ProviderSettings,
        provider: AsyncChatProvider,
    ) -> None:
        self.account_id = account_id
        self.provider_name = provider_name
        self.protocol = protocol
        self.base_url = base_url
        self.key_version = key_version
        self.catalog = catalog
        self.settings = settings
        self.provider = provider

    @property
    def auth_style(self) -> str:
        """The credential header the protocol uses (a protocol fact, not a column)."""
        if self.protocol == "anthropic_messages":
            return "x-api-key"
        return "bearer"


class CatalogResolver:
    """Resolve and cache the runtime catalog of ``db`` catalog mode.

    One active provider account is served per process: the lowest-id active
    account wins and only model versions of that provider enter the catalog.
    Multi-account routing is a later slice, not a hidden fallback.

    The resolver is async-only on purpose: it reads the async storage seam and
    is consumed by async dispatch. The sync lightweight CLI never uses ``db``
    mode, so a sync twin would be dead code.
    """

    DEFAULT_TTL_SECONDS = 5.0

    def __init__(
        self,
        *,
        catalog: AsyncCatalogRepository,
        keys: AsyncProviderKeyRepository,
        secrets: ProviderSecretResolver,
        config: LlmCenterConfig,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._catalog_repository = catalog
        self._key_repository = keys
        self._secrets = secrets
        self._config = config
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._snapshot: CatalogSnapshot | None = None
        self._loaded_at = 0.0
        self._lock = asyncio.Lock()

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    @property
    def current(self) -> CatalogSnapshot:
        """The last resolved snapshot; refused before the first resolution."""
        if self._snapshot is None:
            raise ServiceUnavailable(
                "runtime catalog has not been resolved",
                details={"reason": "catalog_not_resolved"},
            )
        return self._snapshot

    def is_fresh(self) -> bool:
        """Whether the cached snapshot is still inside its TTL."""
        return self._snapshot is not None and (self._clock() - self._loaded_at) < self._ttl_seconds

    def invalidate(self) -> None:
        """Drop the cached snapshot; the next call resolves from storage again."""
        self._snapshot = None
        self._loaded_at = 0.0

    async def refresh(self) -> CatalogSnapshot:
        """Return the cached snapshot when fresh, otherwise resolve a new one."""
        if self.is_fresh():
            return self.current
        async with self._lock:
            if self.is_fresh():
                return self.current
            snapshot = await self.resolve()
            self._snapshot = snapshot
            self._loaded_at = self._clock()
            return snapshot

    async def resolve(self) -> CatalogSnapshot:
        """Read storage once and build the provider settings and model catalog.

        Every absence is explicit: no active account, no active key version, an
        unresolvable reference or no enabled model each raise
        ``service_unavailable`` with a stable ``reason`` detail. The environment
        is never consulted as a fallback in this mode.
        """
        accounts = await self._catalog_repository.active_provider_accounts()
        if not accounts:
            raise ServiceUnavailable(
                "no active provider account is configured",
                details={"reason": "no_active_provider"},
            )
        account = accounts[0]
        active_key = await self._key_repository.active_for(account.id)
        if active_key is None:
            raise ServiceUnavailable(
                "the provider account has no active key version",
                details={"reason": "no_active_key", "account_id": account.id},
            )
        if not account.key_reference:
            raise ServiceUnavailable(
                "the active key version has no secret reference",
                details={"reason": "key_reference_missing", "account_id": account.id},
            )
        secret = await self._secrets.resolve(
            account.key_reference,
            key_version=active_key.key_version,
        )
        stored = await self._catalog_repository.list_models()
        descriptors = tuple(
            descriptor for descriptor in stored.models if descriptor.provider == account.provider
        )
        if not descriptors:
            raise ServiceUnavailable(
                "the active provider has no enabled model version",
                details={"reason": "no_enabled_model", "provider": account.provider},
            )
        try:
            protocol = ProviderRegistry.resolve(account.protocol)
        except ValueError as exc:
            raise ServiceUnavailable(
                "the provider account names an unknown protocol",
                details={"reason": "unsupported_protocol", "account_id": account.id},
            ) from exc
        settings = ProviderRegistry.settings_for(
            protocol,
            self.connection(account.base_url, account.provider, secret),
        )
        provider = ProviderRegistry.async_provider(protocol, settings)
        return CatalogSnapshot(
            account_id=account.id,
            provider_name=account.provider,
            protocol=protocol,
            base_url=account.base_url,
            key_version=active_key.key_version,
            catalog=ModelCatalog(descriptors),
            settings=settings,
            provider=provider,
        )

    def connection(
        self,
        base_url: str,
        provider_name: str,
        secret: SecretStr,
    ) -> ProviderConnection:
        """Protocol-independent connection data for one account row.

        The account row carries the endpoint and the protocol; the deployment
        configuration keeps the transport-wide knobs (timeout, output-budget
        field name, Anthropic version, app attribution).
        """
        return ProviderConnection(
            base_url=base_url,
            api_key=secret,
            provider_name=provider_name,
            max_tokens_field=self._config.max_tokens_field,
            anthropic_version=self._config.anthropic_version,
            app_name=self._config.app_name or self._config.name,
            app_url=self._config.app_url or self._config.public_base_url or "",
        )


class LiveModelCatalog:
    """A catalog view that follows the resolver's latest snapshot.

    It implements :class:`CatalogPort`, not a second selection algorithm:
    every operation delegates to the snapshot's :class:`ModelCatalog`, so
    selection stays deterministic and identical to the environment path.
    Services refresh the resolver before using it, which is what makes a
    management write visible on the next request.
    """

    def __init__(self, resolver: CatalogResolver) -> None:
        self._resolver = resolver

    @property
    def resolver(self) -> CatalogResolver:
        return self._resolver

    @property
    def catalog(self) -> ModelCatalog:
        return self._resolver.current.catalog

    def list_response(self) -> ModelCatalogResponse:
        return self.catalog.list_response()

    def select(self, request: ChatRequest) -> ModelSelection:
        return self.catalog.select(request)

    def selection_for(
        self,
        descriptor: ModelDescriptor,
        request: ChatRequest | None = None,
    ) -> ModelSelection:
        return self.catalog.selection_for(descriptor, request)

    def candidates(self, request: ChatRequest) -> tuple[ModelDescriptor, ...]:
        return self.catalog.candidates(request)

    def select_embedding(self, request: EmbeddingsRequest) -> ModelSelection:
        return self.catalog.select_embedding(request)

    def embedding_candidate(self, model_id: str | None) -> ModelDescriptor:
        return self.catalog.embedding_candidate(model_id)

    def select_rerank(self, request: RerankRequest) -> ModelSelection:
        return self.catalog.select_rerank(request)

    def rerank_candidate(self, model_id: str | None) -> ModelDescriptor:
        return self.catalog.rerank_candidate(model_id)


class ResolvingChatProvider:
    """Async chat provider that follows the resolver's current snapshot."""

    def __init__(self, resolver: CatalogResolver) -> None:
        self._resolver = resolver

    async def complete(self, call: ProviderCall) -> ProviderReply:
        snapshot = await self._resolver.refresh()
        return await snapshot.provider.complete(call)

    def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        return self.iter_stream(call)

    async def iter_stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        """The async half of ``stream``: resolve once, then forward deltas."""
        snapshot = await self._resolver.refresh()
        async for delta in snapshot.provider.stream(call):
            yield delta


class ResolvingEmbeddingsProvider:
    """Async embeddings provider that follows the resolver's current snapshot."""

    def __init__(self, resolver: CatalogResolver) -> None:
        self._resolver = resolver

    async def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply:
        snapshot = await self._resolver.refresh()
        settings = snapshot.settings
        provider = self.embeddings_for(settings)
        return await provider.embed(call)

    def embeddings_for(self, settings: ProviderSettings) -> AsyncEmbeddingsProvider:
        """The embeddings client for one snapshot's settings.

        Embeddings are served by the OpenAI-compatible adapter only, so the
        Anthropic settings (which carry no embeddings endpoint) are refused
        explicitly instead of being coerced.
        """
        if not isinstance(settings, OpenAICompatibleSettings):
            raise ServiceUnavailable(
                "the active provider does not serve embeddings",
                details={"reason": "embeddings_unsupported"},
            )
        return AsyncOpenAICompatibleEmbeddingsProvider(settings)


__all__ = [
    "CatalogResolver",
    "CatalogSnapshot",
    "EnvProviderSecretResolver",
    "LiveModelCatalog",
    "ProviderSecretResolver",
    "ResolvingChatProvider",
    "ResolvingEmbeddingsProvider",
]
