# src/rhosocial/llm_center/app/config.py

"""Deployment configuration for the first P0 LLM-center slice."""

from __future__ import annotations

import os
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from rhosocial.agentplane.security.base import RateLimit

from ..contracts.catalog import ModelCatalog
from ..contracts.config import StoredSettings
from ..contracts.content import ContentPolicy, RetentionMode
from ..contracts.mcp import McpServerRegistry
from ..contracts.models import (
    InputModality,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    SamplingParameter,
    SourceKind,
    StructuredOutputKind,
)
from ..contracts.quota import QuotaPolicy, WindowKind
from ..contracts.skills import SkillCatalog
from ..providers.openai.settings import MaxTokensField, OpenAICompatibleSettings
from ..providers.registry import (
    ProviderConnection,
    ProviderProtocolName,
    ProviderRegistry,
    ProviderSettings,
)

#: Where the runtime catalog comes from: the environment or the database.
CatalogMode = Literal["env", "db"]


class LlmCenterConfig(BaseModel):
    """One provider account plus one catalog model, configurable by environment.

    The API key is a ``SecretStr``: it never appears in serialization, logs or
    the model catalog. Durable provider/model storage is a later feature slice;
    this configuration keeps the first slice free of database state.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="LLM Center", min_length=1, max_length=200)
    #: App attribution sent to OpenAI-compatible providers (OpenRouter shows it).
    app_name: str = Field(default="", max_length=200)
    app_url: str = Field(default="", max_length=500)
    provider_name: str = Field(default="openai-compatible", min_length=1, max_length=64)
    provider_protocol: ProviderProtocolName = "openai_chat"
    base_url: str = Field(default="https://api.openai.com/v1", min_length=8)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    #: Output-budget wire field for OpenAI Chat Completions deployments.
    max_tokens_field: MaxTokensField = "max_completion_tokens"
    anthropic_version: str = Field(default="2023-06-01", min_length=1, max_length=32)
    model_id: str = Field(default="default", min_length=1, max_length=200)
    upstream_model: str = Field(default="gpt-4o-mini", min_length=1, max_length=200)
    revision: str = Field(default="1", min_length=1, max_length=64)
    display_name: str = Field(default="Default chat model", max_length=200)
    context_window: int = Field(default=128_000, ge=1)
    model_max_output_tokens: int = Field(default=16_384, ge=1)
    tool_calling: bool = True
    #: Whether the configured model version serves the embeddings operation.
    embeddings: bool = False
    #: Whether the configured model version serves the rerank operation.
    rerank: bool = False
    #: Sampling parameters the model accepts; anything else is refused.
    sampling: tuple[SamplingParameter, ...] = ()
    #: Structured-output shapes the model accepts.
    structured_output: tuple[StructuredOutputKind, ...] = ()
    #: Input modalities the configured model declares; chat always needs text.
    modalities: tuple[InputModality, ...] = ("text",)
    #: Source kinds accepted for image parts; empty means no image input.
    image_sources: tuple[SourceKind, ...] = ()
    #: Whether a non-default image detail hint is forwarded.
    image_detail: bool = False
    price_version: str = Field(default="v1", min_length=1, max_length=64)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    input_per_million: Decimal = Field(default=Decimal("0"), ge=0)
    output_per_million: Decimal = Field(default=Decimal("0"), ge=0)
    cached_input_per_million: Decimal | None = Field(default=None, ge=0)
    quota_window_kind: WindowKind = "minute"
    #: 0 disables quota enforcement; usage is still recorded.
    quota_window_tokens: int = Field(default=0, ge=0)
    #: Content retention is off by default; 'both' keeps request and response.
    content_retention: RetentionMode = "off"
    content_ttl_seconds: int = Field(default=604_800, ge=60, le=31_536_000)
    content_max_bytes: int = Field(default=1_048_576, ge=1_024)
    #: ``version:base64key[,version:base64key]`` -- a SecretStr, never logged.
    content_keys: SecretStr = Field(default_factory=lambda: SecretStr(""))
    content_active_key: str = Field(default="", max_length=64)
    content_redact_patterns: tuple[str, ...] = ()
    #: Master key of stored-secret encryption (AES-GCM); never persisted.
    master_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    #: Lifetime of a CLI-started configuration session.
    config_session_ttl_seconds: int = Field(default=600, ge=60, le=3600)
    keycloak_issuer: str | None = None
    keycloak_audience: str = Field(default="llm-center", min_length=1, max_length=200)
    keycloak_jwks_uri: str | None = None
    public_base_url: str | None = None
    #: Mount the server-rendered Web surface (developer portal + admin console).
    web_enabled: bool = False
    #: HMAC key of the signed Web session cookie; required when Web is enabled.
    web_session_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    web_session_max_age_seconds: int = Field(default=28_800, ge=300, le=86_400)
    #: Freshness window of ``auth_time`` for step-up pages (content reads).
    web_step_up_seconds: int = Field(default=300, ge=0, le=3_600)
    #: OIDC client of the Web surface (Keycloak).
    web_client_id: str = Field(default="llm-center-web", min_length=1, max_length=200)
    web_client_secret: SecretStr = Field(default_factory=lambda: SecretStr(""))
    #: Redirect URI registered at the issuer; defaults to ``<public_base_url>/callback``.
    web_redirect_uri: str | None = None
    #: Base URL of the shared rhosocial-webui stylesheets; empty serves them locally.
    web_asset_base_url: str = Field(default="", max_length=500)
    #: Directory of uploaded Playground media; empty disables uploads.
    playground_media_dir: str = Field(default="", max_length=1000)
    #: MCP servers the Playground may offer; deployment configuration, never
    #: stored in the database. Secrets are referenced by environment variable.
    playground_mcp_servers: McpServerRegistry = Field(default_factory=McpServerRegistry)
    #: Skills the Playground may offer: built-ins plus deployment declarations.
    #: The catalog is server-owned; users only enable or disable an id.
    playground_skills: SkillCatalog = Field(default_factory=SkillCatalog.builtin)
    #: Mount ``GET /metrics``; off by default so nothing is exposed implicitly.
    metrics_enabled: bool = False
    #: When false the metrics route requires the ``llm.metrics:read`` scope.
    metrics_public: bool = False
    #: Fixed-window rate limit per principal, e.g. ``60/minute``; empty disables.
    rate_limit: str = Field(default="", max_length=32)
    #: Idle gap after which an SSE comment keeps the connection alive; 0 disables.
    sse_heartbeat_seconds: float = Field(default=15.0, ge=0.0, le=120.0)
    #: Mount FastAPI's ``/docs``, ``/redoc`` and ``/openapi.json``.
    docs_enabled: bool = True
    #: Where the runtime catalog comes from. ``env`` is the development default;
    #: a deployment that manages providers/models in storage sets ``db``.
    catalog_mode: CatalogMode = "env"
    #: Known-provider id used when importing the environment into storage.
    provider_id: str = Field(default="", max_length=64)
    #: Where the provider secret lives (a reference, never the key itself).
    provider_key_reference: str = Field(default="", max_length=500)
    #: Label of the imported key version.
    provider_key_version: str = Field(default="1", min_length=1, max_length=64)

    @field_validator("catalog_mode", mode="before")
    @classmethod
    def normalize_catalog_mode(cls, value: object) -> object:
        """Accept the documented spellings; an empty value means the default."""
        if not isinstance(value, str):
            return value
        normalized = value.strip().lower()
        return normalized or "env"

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

    @field_validator("app_name")
    @classmethod
    def normalize_app_name(cls, value: str) -> str:
        return value.strip()

    @field_validator("web_asset_base_url")
    @classmethod
    def validate_web_asset_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if normalized and not normalized.startswith(("http://", "https://", "/")):
            raise ValueError(
                "web_asset_base_url must be empty, a path, or start with http:// or https://"
            )
        return normalized

    @field_validator("app_url")
    @classmethod
    def validate_app_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if normalized and not normalized.startswith(("http://", "https://")):
            raise ValueError("app_url must start with http:// or https://")
        return normalized

    @field_validator("playground_mcp_servers", mode="before")
    @classmethod
    def parse_mcp_servers(cls, value: object) -> object:
        """Accept the deployment's JSON document for the MCP registrations."""
        if isinstance(value, str):
            return McpServerRegistry.parse(value)
        return value

    @field_validator("playground_skills", mode="before")
    @classmethod
    def parse_skills(cls, value: object) -> object:
        """Accept the deployment's JSON document of additional skills."""
        if isinstance(value, str):
            return SkillCatalog.parse(value)
        return value

    @staticmethod
    def csv(value: str) -> tuple[str, ...]:
        """Split a comma-separated declaration, dropping blanks."""
        return tuple(item.strip() for item in value.split(",") if item.strip())

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LlmCenterConfig:
        """Read ``LLM_CENTER_*`` variables; defaults keep a local demo runnable."""
        source = os.environ if env is None else env
        raw: dict[str, object] = {
            "name": source.get("LLM_CENTER_NAME", "LLM Center"),
            "app_name": source.get("LLM_CENTER_APP_NAME", ""),
            "app_url": source.get("LLM_CENTER_APP_URL", ""),
            "provider_name": source.get("LLM_CENTER_PROVIDER_NAME", "openai-compatible"),
            "provider_protocol": source.get("LLM_CENTER_PROVIDER_PROTOCOL", "openai_chat"),
            "base_url": source.get("LLM_CENTER_PROVIDER_BASE_URL", "https://api.openai.com/v1"),
            "api_key": source.get("LLM_CENTER_PROVIDER_API_KEY", ""),
            "max_tokens_field": source.get("LLM_CENTER_MAX_TOKENS_FIELD", "max_completion_tokens"),
            "anthropic_version": source.get("LLM_CENTER_ANTHROPIC_VERSION", "2023-06-01"),
            "model_id": source.get("LLM_CENTER_MODEL_ID", "default"),
            "upstream_model": source.get("LLM_CENTER_UPSTREAM_MODEL", "gpt-4o-mini"),
            "revision": source.get("LLM_CENTER_MODEL_REVISION", "1"),
            "display_name": source.get("LLM_CENTER_MODEL_DISPLAY_NAME", "Default chat model"),
            "context_window": source.get("LLM_CENTER_CONTEXT_WINDOW", "128000"),
            "model_max_output_tokens": source.get("LLM_CENTER_MODEL_MAX_OUTPUT_TOKENS", "16384"),
            "tool_calling": source.get("LLM_CENTER_TOOL_CALLING", "true"),
            "embeddings": source.get("LLM_CENTER_EMBEDDINGS", "false"),
            "rerank": source.get("LLM_CENTER_RERANK", "false"),
            "sampling": cls.csv(source.get("LLM_CENTER_SAMPLING", "")),
            "structured_output": cls.csv(source.get("LLM_CENTER_STRUCTURED_OUTPUT", "")),
            "modalities": cls.csv(source.get("LLM_CENTER_MODALITIES", "text")),
            "image_sources": cls.csv(source.get("LLM_CENTER_IMAGE_SOURCES", "")),
            "image_detail": source.get("LLM_CENTER_IMAGE_DETAIL", "false"),
            "price_version": source.get("LLM_CENTER_PRICE_VERSION", "v1"),
            "currency": source.get("LLM_CENTER_CURRENCY", "USD"),
            "input_per_million": source.get("LLM_CENTER_INPUT_PRICE_PER_MILLION", "0"),
            "output_per_million": source.get("LLM_CENTER_OUTPUT_PRICE_PER_MILLION", "0"),
            "cached_input_per_million": source.get("LLM_CENTER_CACHED_INPUT_PRICE_PER_MILLION")
            or None,
            "quota_window_kind": source.get("LLM_CENTER_QUOTA_WINDOW_KIND", "minute"),
            "quota_window_tokens": source.get("LLM_CENTER_QUOTA_WINDOW_TOKENS", "0"),
            "content_retention": source.get("LLM_CENTER_CONTENT_RETENTION", "off"),
            "content_ttl_seconds": source.get("LLM_CENTER_CONTENT_TTL_SECONDS", "604800"),
            "content_max_bytes": source.get("LLM_CENTER_CONTENT_MAX_BYTES", "1048576"),
            "content_keys": source.get("LLM_CENTER_CONTENT_KEYS", ""),
            "content_active_key": source.get("LLM_CENTER_CONTENT_ACTIVE_KEY", ""),
            "content_redact_patterns": tuple(
                item.strip()
                for item in source.get("LLM_CENTER_CONTENT_REDACT_PATTERNS", "").split(",")
                if item.strip()
            ),
            "master_key": source.get("LLM_CENTER_MASTER_KEY", ""),
            "config_session_ttl_seconds": source.get(
                "LLM_CENTER_CONFIG_SESSION_TTL_SECONDS", "600"
            ),
            "keycloak_issuer": source.get("LLM_CENTER_KEYCLOAK_ISSUER") or None,
            "keycloak_audience": source.get("LLM_CENTER_KEYCLOAK_AUDIENCE", "llm-center"),
            "keycloak_jwks_uri": source.get("LLM_CENTER_KEYCLOAK_JWKS_URI") or None,
            "public_base_url": source.get("LLM_CENTER_PUBLIC_BASE_URL") or None,
            "web_enabled": source.get("LLM_CENTER_WEB_ENABLED", "false"),
            "web_session_key": source.get("LLM_CENTER_WEB_SESSION_KEY", ""),
            "web_session_max_age_seconds": source.get(
                "LLM_CENTER_WEB_SESSION_MAX_AGE_SECONDS", "28800"
            ),
            "web_step_up_seconds": source.get("LLM_CENTER_WEB_STEP_UP_SECONDS", "300"),
            "web_client_id": source.get("LLM_CENTER_WEB_CLIENT_ID", "llm-center-web"),
            "web_client_secret": source.get("LLM_CENTER_WEB_CLIENT_SECRET", ""),
            "web_redirect_uri": source.get("LLM_CENTER_WEB_REDIRECT_URI") or None,
            "web_asset_base_url": source.get("LLM_CENTER_WEB_ASSET_BASE_URL", ""),
            "playground_media_dir": source.get("LLM_CENTER_PLAYGROUND_MEDIA_DIR", ""),
            "playground_mcp_servers": source.get("LLM_CENTER_PLAYGROUND_MCP_SERVERS", ""),
            "playground_skills": source.get("LLM_CENTER_PLAYGROUND_SKILLS", ""),
            "metrics_enabled": source.get("LLM_CENTER_METRICS_ENABLED", "false"),
            "metrics_public": source.get("LLM_CENTER_METRICS_PUBLIC", "false"),
            "rate_limit": source.get("LLM_CENTER_RATE_LIMIT", ""),
            "sse_heartbeat_seconds": source.get("LLM_CENTER_SSE_HEARTBEAT_SECONDS", "15"),
            "docs_enabled": source.get("LLM_CENTER_DOCS_ENABLED", "true"),
            "catalog_mode": source.get("LLM_CENTER_CATALOG_MODE", "env"),
            "provider_id": source.get("LLM_CENTER_PROVIDER_ID", ""),
            "provider_key_reference": source.get("LLM_CENTER_PROVIDER_KEY_REFERENCE", ""),
            "provider_key_version": source.get("LLM_CENTER_PROVIDER_KEY_VERSION", "1"),
        }
        return cls.model_validate(raw)

    def with_overrides(
        self,
        overrides: Mapping[str, str] | StoredSettings,
    ) -> LlmCenterConfig:
        """A validated copy with stored settings applied over this configuration.

        Database settings win for the keys they carry; every other field keeps
        its configured value, so the environment stays the fallback. Unknown
        keys and invalid values raise instead of being ignored.
        """
        stored = (
            overrides
            if isinstance(overrides, StoredSettings)
            else StoredSettings.from_stored(overrides)
        )
        updates = stored.config_updates()
        if not updates:
            return self
        return LlmCenterConfig.model_validate({**self.model_dump(), **updates})

    def openai_settings(self) -> OpenAICompatibleSettings:
        """The provider connection settings for this configuration."""
        return OpenAICompatibleSettings(
            base_url=self.base_url,
            api_key=self.api_key,
            provider_name=self.provider_name,
            max_tokens_field=self.max_tokens_field,
            app_name=self.app_name or self.name,
            app_url=self.app_url or self.public_base_url or "",
        )

    def provider_connection(self) -> ProviderConnection:
        """Protocol-independent connection data for the provider registry."""
        return ProviderConnection(
            base_url=self.base_url,
            api_key=self.api_key,
            provider_name=self.provider_name,
            max_tokens_field=self.max_tokens_field,
            anthropic_version=self.anthropic_version,
            app_name=self.app_name or self.name,
            app_url=self.app_url or self.public_base_url or "",
        )

    def provider_settings(self) -> ProviderSettings:
        """Settings of the configured provider protocol (``openai_chat`` by default)."""
        return ProviderRegistry.settings_for(
            self.provider_protocol,
            self.provider_connection(),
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
                modalities=self.modalities,
                image_sources=self.image_sources,
                image_detail=self.image_detail,
                embeddings=self.embeddings,
                rerank=self.rerank,
                sampling=self.sampling,
                structured_output=self.structured_output,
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

    def content_policy(self) -> ContentPolicy:
        """The retention policy; off unless a deployment opts in."""
        return ContentPolicy(
            mode=self.content_retention,
            ttl_seconds=self.content_ttl_seconds,
            max_bytes=self.content_max_bytes,
            redact_patterns=self.content_redact_patterns,
        )

    def quota_policy(self) -> QuotaPolicy:
        """The fixed-window token allowance applied per principal."""
        return QuotaPolicy(
            window_kind=self.quota_window_kind,
            window_tokens=self.quota_window_tokens,
        )

    def rate_limit_spec(self) -> RateLimit | None:
        """The configured request rate, or ``None`` when rate limiting is off."""
        if not self.rate_limit:
            return None
        return RateLimit.parse(self.rate_limit)

    def web_redirect_uri_value(self) -> str | None:
        """The OIDC redirect URI: explicit, or ``<public_base_url>/callback``."""
        if self.web_redirect_uri:
            return self.web_redirect_uri
        if self.public_base_url:
            return f"{self.public_base_url}/callback"
        return None
