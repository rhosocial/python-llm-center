# src/rhosocial/llm_center/app/config.py

"""Deployment configuration for the first P0 LLM-center slice."""

from __future__ import annotations

import os
from collections.abc import Mapping
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from ..contracts.catalog import ModelCatalog
from ..contracts.models import (
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
)
from ..contracts.quota import QuotaPolicy, WindowKind
from ..providers.openai.settings import OpenAICompatibleSettings


class LlmCenterConfig(BaseModel):
    """One provider account plus one catalog model, configurable by environment.

    The API key is a ``SecretStr``: it never appears in serialization, logs or
    the model catalog. Durable provider/model storage is a later feature slice;
    this configuration keeps the first slice free of database state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="LLM Center", min_length=1, max_length=200)
    provider_name: str = Field(default="openai-compatible", min_length=1, max_length=64)
    base_url: str = Field(default="https://api.openai.com/v1", min_length=8)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    model_id: str = Field(default="default", min_length=1, max_length=200)
    upstream_model: str = Field(default="gpt-4o-mini", min_length=1, max_length=200)
    revision: str = Field(default="1", min_length=1, max_length=64)
    display_name: str = Field(default="Default chat model", max_length=200)
    context_window: int = Field(default=128_000, ge=1)
    model_max_output_tokens: int = Field(default=16_384, ge=1)
    tool_calling: bool = True
    price_version: str = Field(default="v1", min_length=1, max_length=64)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    input_per_million: Decimal = Field(default=Decimal("0"), ge=0)
    output_per_million: Decimal = Field(default=Decimal("0"), ge=0)
    cached_input_per_million: Decimal | None = Field(default=None, ge=0)
    quota_window_kind: WindowKind = "minute"
    #: 0 disables quota enforcement; usage is still recorded.
    quota_window_tokens: int = Field(default=0, ge=0)
    keycloak_issuer: str | None = None
    keycloak_audience: str = Field(default="llm-center", min_length=1, max_length=200)
    keycloak_jwks_uri: str | None = None
    public_base_url: str | None = None

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return normalized

    @field_validator("public_base_url")
    @classmethod
    def validate_public_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized:
            return None
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("public_base_url must start with http:// or https://")
        return normalized

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LlmCenterConfig:
        """Read ``LLM_CENTER_*`` variables; defaults keep a local demo runnable."""
        source = os.environ if env is None else env
        raw: dict[str, object] = {
            "name": source.get("LLM_CENTER_NAME", "LLM Center"),
            "provider_name": source.get("LLM_CENTER_PROVIDER_NAME", "openai-compatible"),
            "base_url": source.get("LLM_CENTER_PROVIDER_BASE_URL", "https://api.openai.com/v1"),
            "api_key": source.get("LLM_CENTER_PROVIDER_API_KEY", ""),
            "model_id": source.get("LLM_CENTER_MODEL_ID", "default"),
            "upstream_model": source.get("LLM_CENTER_UPSTREAM_MODEL", "gpt-4o-mini"),
            "revision": source.get("LLM_CENTER_MODEL_REVISION", "1"),
            "display_name": source.get("LLM_CENTER_MODEL_DISPLAY_NAME", "Default chat model"),
            "context_window": source.get("LLM_CENTER_CONTEXT_WINDOW", "128000"),
            "model_max_output_tokens": source.get("LLM_CENTER_MODEL_MAX_OUTPUT_TOKENS", "16384"),
            "tool_calling": source.get("LLM_CENTER_TOOL_CALLING", "true"),
            "price_version": source.get("LLM_CENTER_PRICE_VERSION", "v1"),
            "currency": source.get("LLM_CENTER_CURRENCY", "USD"),
            "input_per_million": source.get("LLM_CENTER_INPUT_PRICE_PER_MILLION", "0"),
            "output_per_million": source.get("LLM_CENTER_OUTPUT_PRICE_PER_MILLION", "0"),
            "cached_input_per_million": source.get("LLM_CENTER_CACHED_INPUT_PRICE_PER_MILLION")
            or None,
            "quota_window_kind": source.get("LLM_CENTER_QUOTA_WINDOW_KIND", "minute"),
            "quota_window_tokens": source.get("LLM_CENTER_QUOTA_WINDOW_TOKENS", "0"),
            "keycloak_issuer": source.get("LLM_CENTER_KEYCLOAK_ISSUER") or None,
            "keycloak_audience": source.get("LLM_CENTER_KEYCLOAK_AUDIENCE", "llm-center"),
            "keycloak_jwks_uri": source.get("LLM_CENTER_KEYCLOAK_JWKS_URI") or None,
            "public_base_url": source.get("LLM_CENTER_PUBLIC_BASE_URL") or None,
        }
        return cls.model_validate(raw)

    def openai_settings(self) -> OpenAICompatibleSettings:
        """The provider connection settings for this configuration."""
        return OpenAICompatibleSettings(
            base_url=self.base_url,
            api_key=self.api_key,
            provider_name=self.provider_name,
        )

    def model_descriptor(self) -> ModelDescriptor:
        """Build the catalog descriptor with its captured price version."""
        return ModelDescriptor(
            id=self.model_id,
            provider=self.provider_name,
            upstream_model=self.upstream_model,
            revision=self.revision,
            display_name=self.display_name,
            capabilities=ModelCapabilities(
                tool_calling=self.tool_calling,
                context_window=self.context_window,
                max_output_tokens=self.model_max_output_tokens,
                modalities=("text",),
            ),
            price=ModelPrice(
                version=self.price_version,
                currency=self.currency,
                input_per_million=self.input_per_million,
                output_per_million=self.output_per_million,
                cached_input_per_million=self.cached_input_per_million,
            ),
        )

    def catalog(self) -> ModelCatalog:
        """The P0 catalog containing the configured model version."""
        return ModelCatalog((self.model_descriptor(),))

    def quota_policy(self) -> QuotaPolicy:
        """The fixed-window token allowance applied per principal."""
        return QuotaPolicy(
            window_kind=self.quota_window_kind,
            window_tokens=self.quota_window_tokens,
        )
