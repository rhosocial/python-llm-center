# src/rhosocial/llm_center/app/config.py

"""Deployment configuration for the first P0 LLM-center slice."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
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
from ..contracts.providers import ProviderAuthStyle
from ..contracts.quota import QuotaPolicy, WindowKind
from ..contracts.skills import SkillCatalog
from ..providers.openai.settings import MaxTokensField, OpenAICompatibleSettings
from ..providers.registry import (
    ProviderConnection,
    ProviderProtocolName,
    ProviderRegistry,
    ProviderSettings,
)

logger = logging.getLogger(__name__)

#: Where the runtime catalog comes from: the environment or the database.
CatalogMode = Literal["env", "db"]

#: Which identity system one deployment selected for its whole lifetime.
#: ``agentplane`` verifies centrally issued Keycloak JWTs locally; ``local``
#: runs the development directory and verifies nothing central. No request may
#: choose, and a process never switches.
IdentitySystem = Literal["agentplane", "local"]

#: Hosts an issuer may name over plain http (local development only).
LOOPBACK_MARKERS = ("localhost", "127.0.0.1", "[::1]")


class DeploymentNames:
    """Every environment name this package reads: ``<BRAND>_LLM_CENTER_<FIELD>``.

    The brand is not compiled in. One bootstrap variable, ``APP_BRAND`` (default
    ``RHOSOCIAL``), is read once and every name is composed from that value, so
    a deployer running under its own brand sets ``APP_BRAND=ACME`` and gets
    ``ACME_LLM_CENTER_WEB_SESSION_KEY`` without patching code.

    Every lookup goes through :meth:`read` — there is one resolver, never two.
    A rename ships an alias for one release: the composed name wins, the retired
    name is read only when the composed one is absent, and every read of a
    retired name is logged so it can be removed in the following release.
    """

    #: The one bootstrap variable; the brand segment of every other name.
    BRAND_VARIABLE = "APP_BRAND"
    #: The brand a deployment gets when it says nothing.
    DEFAULT_BRAND = "RHOSOCIAL"
    #: The application segment this service owns.
    APP = "LLM_CENTER"

    def __init__(self, brand: str) -> None:
        self._brand = brand

    @property
    def brand(self) -> str:
        """The brand this deployment composes its names with."""
        return self._brand

    @classmethod
    def from_environment(cls, source: Mapping[str, str]) -> DeploymentNames:
        """Compose names for the deployment's brand, or for the default one."""
        return cls(cls.validate_brand(source.get(cls.BRAND_VARIABLE, "")))

    @classmethod
    def validate_brand(cls, value: str) -> str:
        """A brand is one bare name segment; blank means the default brand."""
        brand = value.strip().upper()
        if not brand:
            return cls.DEFAULT_BRAND
        if not brand[0].isalpha() or not all(
            character.isalnum() or character == "_" for character in brand
        ):
            raise ValueError(
                f"{cls.BRAND_VARIABLE} must be a bare name segment "
                "(letters, digits and underscores, starting with a letter)"
            )
        return brand

    def key(self, field: str) -> str:
        """The composed name of one settings field."""
        return f"{self._brand}_{self.APP}_{field}"

    def read(
        self,
        source: Mapping[str, str],
        field: str,
        default: str | None = None,
        *,
        retired: tuple[str, ...] = (),
    ) -> str | None:
        """The configured value: the composed name wins, then the retired ones.

        ``retired`` holds names that a rename left behind; the un-branded
        ``LLM_CENTER_<FIELD>`` spelling is always the first of those, because
        every name gained its brand segment in the same release.
        """
        value = source.get(self.key(field))
        if value is not None:
            return value
        for name in (f"{self.APP}_{field}", *retired):
            value = source.get(name)
            if value is not None:
                logger.warning(
                    "environment name %s is retired; set %s instead",
                    name,
                    self.key(field),
                )
                return value
        return default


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
    #: Credential style of the OpenAI-compatible deployment (Azure uses a header).
    provider_auth_style: ProviderAuthStyle = "bearer"
    #: Optional query parameter on every endpoint (Azure's ``api-version``).
    provider_api_version: str = Field(default="", max_length=64)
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
    #: Which identity system this deployment uses for its lifetime. The
    #: ``IDENTITY_*`` names are the canonical block a deployment sets; the
    #: ``KEYCLOAK_*`` names are retired aliases read only when it is absent.
    identity_system: IdentitySystem = "local"
    #: Authorization server that issued the JWTs this service trusts.
    identity_oauth_issuer: str | None = None
    #: ``aud`` a bearer token must carry: the logical API id of this service.
    identity_oauth_audience: str = Field(default="llm-center", min_length=1, max_length=200)
    #: Where the issuer publishes signing keys; derived from the issuer if unset.
    identity_oauth_jwks_uri: str | None = None
    #: RFC 8707 identifier of the MCP endpoint; defaults to ``<public_url>/mcp``.
    identity_resource: str | None = None
    #: The deployment's public origin; the base of every published link.
    public_base_url: str | None = None
    #: Mount the server-rendered Web surface (developer portal + admin console).
    web_enabled: bool = False
    #: HMAC key of the signed Web session cookie; required when Web is enabled.
    web_session_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    web_session_max_age_seconds: int = Field(default=28_800, ge=300, le=86_400)
    #: Name of the signed Web session cookie. A deployment value: an installation
    #: that needs a different browser namespace (a ``__Host-`` prefix, a co-hosted
    #: instance) renames it here; the default is the shipped name.
    web_session_cookie: str = Field(default="LLM_CENTER_WEB_SESSION", min_length=1, max_length=64)
    #: Name of the short-lived envelope carrying the pending OIDC login.
    web_login_cookie: str = Field(default="LLM_CENTER_WEB_LOGIN", min_length=1, max_length=64)
    #: Name of the short-lived envelope of a CLI-started configuration session.
    web_config_session_cookie: str = Field(
        default="LLM_CENTER_CONFIG_SESSION", min_length=1, max_length=64
    )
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

    @field_validator("identity_system", mode="before")
    @classmethod
    def normalize_identity_system(cls, value: object) -> object:
        """Accept the documented spellings; the selector is case-insensitive."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("identity_oauth_issuer")
    @classmethod
    def validate_identity_issuer(cls, value: str | None) -> str | None:
        """A blank value means "not configured"; otherwise an absolute URL."""
        if value is None:
            return None
        normalized = value.strip().rstrip("/")
        if not normalized:
            return None
        if not normalized.startswith(("https://", "http://")):
            raise ValueError("LLM_CENTER_IDENTITY_OAUTH_ISSUER must be an http(s) URL")
        return normalized

    @field_validator("identity_oauth_jwks_uri", "identity_resource")
    @classmethod
    def validate_identity_endpoint(cls, value: str | None) -> str | None:
        """The JWKS and the MCP resource identifier are absolute URLs."""
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            return None
        if not normalized.startswith(("https://", "http://")):
            raise ValueError(
                "LLM_CENTER_IDENTITY_OAUTH_JWKS_URI and LLM_CENTER_IDENTITY_RESOURCE "
                "must be absolute http(s) URLs"
            )
        return normalized

    @model_validator(mode="after")
    def validate_identity_switch(self) -> LlmCenterConfig:
        """Refuse coordinates of the identity system this deployment did not select.

        The switch is the only thing that decides where identity comes from, so
        a deployment that supplies both systems' coordinates is a deployment
        whose requests could be authenticated by the wrong one. It is a
        configuration error, never a fallback.
        """
        if self.identity_system == "agentplane":
            if not self.identity_oauth_issuer:
                raise ValueError(
                    "LLM_CENTER_IDENTITY_SYSTEM=agentplane requires "
                    "LLM_CENTER_IDENTITY_OAUTH_ISSUER"
                )
            if not self.identity_oauth_issuer.startswith("https://") and not any(
                marker in self.identity_oauth_issuer for marker in LOOPBACK_MARKERS
            ):
                raise ValueError(
                    "LLM_CENTER_IDENTITY_OAUTH_ISSUER must be https; http is accepted "
                    "only for loopback development issuers"
                )
            return self
        if self.identity_oauth_issuer:
            raise ValueError(
                "LLM_CENTER_IDENTITY_OAUTH_ISSUER is only read with "
                "LLM_CENTER_IDENTITY_SYSTEM=agentplane"
            )
        if self.identity_oauth_jwks_uri:
            raise ValueError(
                "LLM_CENTER_IDENTITY_OAUTH_JWKS_URI is only read with "
                "LLM_CENTER_IDENTITY_SYSTEM=agentplane"
            )
        return self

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

    @staticmethod
    def process_environment() -> Mapping[str, str]:
        """The process environment: the one place a deployment's values are read.

        Settings derive their fields here; every object that needs a raw lookup
        (a provider secret resolver, an MCP child environment) is handed this
        mapping by the composition root instead of reaching for ``os.environ``.
        """
        return os.environ

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LlmCenterConfig:
        """Read ``<BRAND>_LLM_CENTER_*`` variables; defaults keep a local demo runnable."""
        source = cls.process_environment() if env is None else env
        names = DeploymentNames.from_environment(source)
        issuer = (
            names.read(source, "IDENTITY_OAUTH_ISSUER", retired=("LLM_CENTER_KEYCLOAK_ISSUER",))
            or ""
        ).strip()
        raw: dict[str, object] = {
            "name": names.read(source, "NAME", "LLM Center"),
            "app_name": names.read(source, "APP_NAME", ""),
            "app_url": names.read(source, "APP_URL", ""),
            "provider_name": names.read(source, "PROVIDER_NAME", "openai-compatible"),
            "provider_protocol": names.read(source, "PROVIDER_PROTOCOL", "openai_chat"),
            "base_url": names.read(source, "PROVIDER_BASE_URL", "https://api.openai.com/v1"),
            "api_key": names.read(source, "PROVIDER_API_KEY", ""),
            "provider_auth_style": names.read(source, "PROVIDER_AUTH_STYLE", "bearer"),
            "provider_api_version": names.read(source, "PROVIDER_API_VERSION", ""),
            "max_tokens_field": names.read(source, "MAX_TOKENS_FIELD", "max_completion_tokens"),
            "anthropic_version": names.read(source, "ANTHROPIC_VERSION", "2023-06-01"),
            "model_id": names.read(source, "MODEL_ID", "default"),
            "upstream_model": names.read(source, "UPSTREAM_MODEL", "gpt-4o-mini"),
            "revision": names.read(source, "MODEL_REVISION", "1"),
            "display_name": names.read(source, "MODEL_DISPLAY_NAME", "Default chat model"),
            "context_window": names.read(source, "CONTEXT_WINDOW", "128000"),
            "model_max_output_tokens": names.read(source, "MODEL_MAX_OUTPUT_TOKENS", "16384"),
            "tool_calling": names.read(source, "TOOL_CALLING", "true"),
            "embeddings": names.read(source, "EMBEDDINGS", "false"),
            "rerank": names.read(source, "RERANK", "false"),
            "sampling": cls.csv(names.read(source, "SAMPLING", "") or ""),
            "structured_output": cls.csv(names.read(source, "STRUCTURED_OUTPUT", "") or ""),
            "modalities": cls.csv(names.read(source, "MODALITIES", "text") or "text"),
            "image_sources": cls.csv(names.read(source, "IMAGE_SOURCES", "") or ""),
            "image_detail": names.read(source, "IMAGE_DETAIL", "false"),
            "price_version": names.read(source, "PRICE_VERSION", "v1"),
            "currency": names.read(source, "CURRENCY", "USD"),
            "input_per_million": names.read(source, "INPUT_PRICE_PER_MILLION", "0"),
            "output_per_million": names.read(source, "OUTPUT_PRICE_PER_MILLION", "0"),
            "cached_input_per_million": names.read(source, "CACHED_INPUT_PRICE_PER_MILLION")
            or None,
            "quota_window_kind": names.read(source, "QUOTA_WINDOW_KIND", "minute"),
            "quota_window_tokens": names.read(source, "QUOTA_WINDOW_TOKENS", "0"),
            "content_retention": names.read(source, "CONTENT_RETENTION", "off"),
            "content_ttl_seconds": names.read(source, "CONTENT_TTL_SECONDS", "604800"),
            "content_max_bytes": names.read(source, "CONTENT_MAX_BYTES", "1048576"),
            "content_keys": names.read(source, "CONTENT_KEYS", ""),
            "content_active_key": names.read(source, "CONTENT_ACTIVE_KEY", ""),
            "content_redact_patterns": tuple(
                item.strip()
                for item in (names.read(source, "CONTENT_REDACT_PATTERNS", "") or "").split(",")
                if item.strip()
            ),
            "master_key": names.read(source, "MASTER_KEY", ""),
            "config_session_ttl_seconds": names.read(source, "CONFIG_SESSION_TTL_SECONDS", "600"),
            "identity_system": names.read(source, "IDENTITY_SYSTEM")
            or ("agentplane" if issuer else "local"),
            "identity_oauth_issuer": issuer or None,
            "identity_oauth_audience": names.read(
                source,
                "IDENTITY_OAUTH_AUDIENCE",
                retired=("LLM_CENTER_KEYCLOAK_AUDIENCE",),
            )
            or "llm-center",
            "identity_oauth_jwks_uri": names.read(
                source,
                "IDENTITY_OAUTH_JWKS_URI",
                retired=("LLM_CENTER_KEYCLOAK_JWKS_URI",),
            )
            or None,
            "identity_resource": names.read(source, "IDENTITY_RESOURCE") or None,
            "public_base_url": names.read(
                source,
                "PUBLIC_URL",
                retired=("LLM_CENTER_PUBLIC_BASE_URL",),
            )
            or None,
            "web_enabled": names.read(source, "WEB_ENABLED", "false"),
            "web_session_key": names.read(source, "WEB_SESSION_KEY", ""),
            "web_session_max_age_seconds": names.read(
                source, "WEB_SESSION_MAX_AGE_SECONDS", "28800"
            ),
            "web_session_cookie": names.read(
                source, "WEB_SESSION_COOKIE", "LLM_CENTER_WEB_SESSION"
            ),
            "web_login_cookie": names.read(source, "WEB_LOGIN_COOKIE", "LLM_CENTER_WEB_LOGIN"),
            "web_config_session_cookie": names.read(
                source, "WEB_CONFIG_SESSION_COOKIE", "LLM_CENTER_CONFIG_SESSION"
            ),
            "web_step_up_seconds": names.read(source, "WEB_STEP_UP_SECONDS", "300"),
            "web_client_id": names.read(source, "WEB_CLIENT_ID", "llm-center-web"),
            "web_client_secret": names.read(source, "WEB_CLIENT_SECRET", ""),
            "web_redirect_uri": names.read(source, "WEB_REDIRECT_URI") or None,
            "web_asset_base_url": names.read(source, "WEB_ASSET_BASE_URL", ""),
            "playground_media_dir": names.read(source, "PLAYGROUND_MEDIA_DIR", ""),
            "playground_mcp_servers": names.read(source, "PLAYGROUND_MCP_SERVERS", ""),
            "playground_skills": names.read(source, "PLAYGROUND_SKILLS", ""),
            "metrics_enabled": names.read(source, "METRICS_ENABLED", "false"),
            "metrics_public": names.read(source, "METRICS_PUBLIC", "false"),
            "rate_limit": names.read(source, "RATE_LIMIT", ""),
            "sse_heartbeat_seconds": names.read(source, "SSE_HEARTBEAT_SECONDS", "15"),
            "docs_enabled": names.read(source, "DOCS_ENABLED", "true"),
            "catalog_mode": names.read(source, "CATALOG_MODE", "env"),
            "provider_id": names.read(source, "PROVIDER_ID", ""),
            "provider_key_reference": names.read(source, "PROVIDER_KEY_REFERENCE", ""),
            "provider_key_version": names.read(source, "PROVIDER_KEY_VERSION", "1"),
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
            auth_style=self.provider_auth_style,
            api_version=self.provider_api_version,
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
            auth_style=self.provider_auth_style,
            api_version=self.provider_api_version,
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

    def identity_enabled(self) -> bool:
        """Whether this deployment verifies centrally issued JWTs."""
        return self.identity_system == "agentplane"

    def oauth_jwks_uri_value(self) -> str:
        """The signing-key location, derived from the issuer when not configured.

        Keycloak publishes keys at the realm-relative well-known path, which is
        the one layout a deployment never has to repeat.
        """
        if self.identity_oauth_jwks_uri:
            return self.identity_oauth_jwks_uri
        if not self.identity_oauth_issuer:
            raise ValueError("no identity issuer is configured, so there is no JWKS to derive")
        return f"{self.identity_oauth_issuer.rstrip('/')}/protocol/openid-connect/certs"

    def mcp_resource_url(self) -> str:
        """The RFC 8707 identifier of this deployment's MCP endpoint.

        Defaults to ``<public_url>/mcp`` because the metadata document must live
        at the origin root: clients discover it by inserting the well-known
        suffix between the host and the resource path.
        """
        if self.identity_resource:
            return self.identity_resource
        if self.public_base_url:
            return f"{self.public_base_url}/mcp"
        raise ValueError(
            "LLM_CENTER_PUBLIC_URL (or LLM_CENTER_IDENTITY_RESOURCE) is required "
            "to serve the MCP surface"
        )

    def credential_resource(self) -> str:
        """The resource identifier a verified token is reported against.

        The MCP endpoint whenever the deployment publishes one; otherwise a
        stable urn, because REST verification still needs an identifier even in
        a deployment that serves no MCP surface at all.
        """
        try:
            return self.mcp_resource_url()
        except ValueError:
            return "urn:rhosocial:llm-center:mcp"

    def mcp_issuer_url(self) -> str:
        """The authorization server the MCP transport advertises.

        Without a centrally issued identity there is no issuer to name, and the
        deployment's own origin stands in for the SDK's challenge URL.
        """
        if self.identity_oauth_issuer:
            return self.identity_oauth_issuer
        if self.public_base_url:
            return self.public_base_url
        raise ValueError(
            "LLM_CENTER_IDENTITY_OAUTH_ISSUER or LLM_CENTER_PUBLIC_URL is required "
            "to serve the MCP surface"
        )
