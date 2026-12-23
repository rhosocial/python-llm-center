# src/rhosocial/llm_center/app/import_env.py

"""Import the environment provider/model configuration into operational storage.

This is the bridge between the ``env`` bootstrap of a fresh deployment and the
``db`` catalog mode that serves it afterwards: it upserts the active provider
account, its key version and the catalog model with its immutable price, using
exactly the repositories the REST administration surface uses.

Idempotence is the point: running it twice leaves one account, one active key
version and one model version. The provider secret never enters the database --
only its reference, fingerprint and version do; the fingerprint is a truncated
SHA-256 of the material, never the material itself.

A changed key *reference* is a new key version: the stored version is matched
by label, so an operator rotating where the secret lives bumps
``LLM_CENTER_PROVIDER_KEY_VERSION`` instead of rewriting history.
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, ConfigDict

from ..contracts.admin import ProviderAccountInput, ProviderAccountView
from ..contracts.models import ModelDescriptor
from ..contracts.providers import KnownProviderCatalog
from ..storage.repositories import AsyncCatalogRepository, AsyncProviderKeyRepository
from .config import LlmCenterConfig


class ImportEnvResult(BaseModel):
    """What one import wrote or confirmed -- never a secret."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    account_id: int
    key_reference: str
    key_version: str
    model_id: str
    price_version: str
    #: Whether a new key version was added (first import or a rotation).
    key_added: bool = False


class EnvironmentConfigImporter:
    """Upsert the environment's provider, key version and model into storage."""

    #: Where the provider secret is read from when the environment names no reference.
    DEFAULT_KEY_REFERENCE = "env:LLM_CENTER_PROVIDER_API_KEY"

    def __init__(
        self,
        catalog: AsyncCatalogRepository,
        keys: AsyncProviderKeyRepository,
        config: LlmCenterConfig,
    ) -> None:
        self._catalog = catalog
        self._keys = keys
        self._config = config

    @property
    def config(self) -> LlmCenterConfig:
        return self._config

    def provider_id(self) -> str:
        """The known-provider id: explicit, the matching catalog entry, or custom."""
        configured = self._config.provider_id.strip()
        if configured:
            return configured
        known = KnownProviderCatalog.get(self._config.provider_name)
        if known is not None:
            return known.id
        return KnownProviderCatalog.CUSTOM.id

    def display_name(self) -> str:
        """The operator-facing label; the wire provider name is the natural one."""
        return self._config.provider_name

    def key_reference(self) -> str:
        """The stored reference to the secret, never the secret."""
        return self._config.provider_key_reference.strip() or self.DEFAULT_KEY_REFERENCE

    def key_fingerprint(self) -> str:
        """A short SHA-256 of the configured key, or ``unset`` when absent."""
        material = self._config.api_key.get_secret_value()
        if not material:
            return "unset"
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
        return f"sha256:{digest[:12]}"

    def account_input(self) -> ProviderAccountInput:
        """The typed account row: endpoint and reference, never the key."""
        return ProviderAccountInput(
            provider=self.provider_id(),
            protocol=self._config.provider_protocol,
            display_name=self.display_name(),
            base_url=self._config.base_url,
            key_reference=self.key_reference(),
            key_fingerprint=self.key_fingerprint(),
            key_version=self._config.provider_key_version,
        )

    def stored_descriptor(self) -> ModelDescriptor:
        """The catalog descriptor under the serving provider id.

        The environment names the *wire* provider; a stored model belongs to
        the account that serves it, so ``provider`` is the known-provider id the
        runtime resolver matches account rows against.
        """
        descriptor = self._config.model_descriptor()
        return descriptor.model_copy(update={"provider": self.provider_id()})

    async def run(self) -> ImportEnvResult:
        """Upsert everything once; a second run changes nothing."""
        account: ProviderAccountView = await self._catalog.upsert_provider_account(
            self.account_input()
        )
        key_added = False
        active = await self._keys.active_for(account.id)
        if active is None or active.key_version != self._config.provider_key_version:
            await self._keys.add(
                account.id,
                self.key_reference(),
                self.key_fingerprint(),
                self._config.provider_key_version,
                activate=True,
            )
            key_added = True
        descriptor = self.stored_descriptor()
        await self._catalog.save_price(descriptor.price)
        await self._catalog.save_model(descriptor)
        return ImportEnvResult(
            provider=account.provider,
            account_id=account.id,
            key_reference=self.key_reference(),
            key_version=self._config.provider_key_version,
            model_id=descriptor.id,
            price_version=descriptor.price.version,
            key_added=key_added,
        )


__all__ = ["EnvironmentConfigImporter", "ImportEnvResult"]
