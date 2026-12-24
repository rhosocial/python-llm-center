# src/rhosocial/llm_center/contracts/providers.py

"""Known-provider catalog: validated value objects, not a dict bag.

A provider id is stable (``openai``, ``anthropic``, ``google``, ``deepseek``,
``nvidia``, ...) and the ``custom`` entry covers operator-defined providers.
Each entry names
the protocols an account of that provider may speak and the default endpoint
an operator would start from. The catalog is data with validation: every entry
is a frozen Pydantic model, and account inputs check themselves against it.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .inputs import ContractInput

ProviderProtocol: TypeAlias = Literal[
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
]
ProviderAuthStyle: TypeAlias = Literal["bearer", "api_key_header"]


class ProviderProtocols:
    """Stable protocol names stored on a provider account."""

    OPENAI_CHAT: ProviderProtocol = "openai_chat"
    OPENAI_RESPONSES: ProviderProtocol = "openai_responses"
    ANTHROPIC_MESSAGES: ProviderProtocol = "anthropic_messages"

    ALL: tuple[ProviderProtocol, ...] = (
        OPENAI_CHAT,
        OPENAI_RESPONSES,
        ANTHROPIC_MESSAGES,
    )


class KnownProvider(BaseModel):
    """One provider the center knows out of the box, or the custom entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=200)
    default_base_url: str = Field(default="", max_length=500)
    protocols: tuple[ProviderProtocol, ...] = Field(min_length=1)
    #: How an account of this provider presents its credential.
    auth_style: ProviderAuthStyle = "bearer"
    #: Whether the endpoint is deployment-specific, so the operator supplies it
    #: instead of starting from a catalog default.
    requires_operator_base_url: bool = False
    is_custom: bool = False

    @model_validator(mode="after")
    def validate_entry(self) -> KnownProvider:
        if len(set(self.protocols)) != len(self.protocols):
            raise ValueError("protocols must not contain duplicates")
        if self.default_base_url and not self.default_base_url.startswith(("http://", "https://")):
            raise ValueError("default_base_url must start with http:// or https://")
        if self.is_custom:
            if self.default_base_url:
                raise ValueError("the custom provider declares no default base URL")
        elif not self.default_base_url and not self.requires_operator_base_url:
            raise ValueError("a built-in provider requires a default base URL")
        return self

    def supports(self, protocol: ProviderProtocol) -> bool:
        """Whether an account of this provider may speak ``protocol``."""
        return protocol in self.protocols


class KnownProviderCatalogResponse(BaseModel):
    """The known-provider catalog listing, the custom entry included."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    providers: tuple[KnownProvider, ...]


class KnownProviderListInput(ContractInput):
    """No query fields are accepted; unknown parameters are rejected."""


class KnownProviderCatalog:
    """The built-in provider entries and their lookup policy."""

    OPENAI = KnownProvider(
        id="openai",
        display_name="OpenAI",
        default_base_url="https://api.openai.com/v1",
        protocols=(ProviderProtocols.OPENAI_CHAT, ProviderProtocols.OPENAI_RESPONSES),
    )
    #: Azure OpenAI has no fixed endpoint: the resource and deployment live in
    #: the operator's base URL and the api-version is a query parameter. The
    #: credential is the ``api-key`` header, not a bearer token.
    AZURE_OPENAI = KnownProvider(
        id="azure_openai",
        display_name="Azure OpenAI",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
        auth_style="api_key_header",
        requires_operator_base_url=True,
    )
    ANTHROPIC = KnownProvider(
        id="anthropic",
        display_name="Anthropic",
        default_base_url="https://api.anthropic.com/v1",
        protocols=(ProviderProtocols.ANTHROPIC_MESSAGES,),
    )
    #: Gemini's OpenAI-compatible layer, so an account needs no new protocol.
    #: The native generateContent API would be a separate protocol on this entry.
    GOOGLE = KnownProvider(
        id="google",
        display_name="Google Gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
    )
    DEEPSEEK = KnownProvider(
        id="deepseek",
        display_name="DeepSeek",
        default_base_url="https://api.deepseek.com/v1",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
    )
    ZHIPU = KnownProvider(
        id="zhipu",
        display_name="Zhipu GLM",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
    )
    MOONSHOT = KnownProvider(
        id="moonshot",
        display_name="Moonshot Kimi",
        default_base_url="https://api.moonshot.cn/v1",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
    )
    #: NVIDIA API Catalog (build.nvidia.com) / NIM. The URL is the documented
    #: API-catalog endpoint, not a hard requirement: a deployment may override
    #: it (for example a self-hosted NIM microservice). NIM speaks the
    #: OpenAI-compatible chat/completions (and embeddings) protocol.
    NVIDIA = KnownProvider(
        id="nvidia",
        display_name="NVIDIA NIM",
        default_base_url="https://integrate.api.nvidia.com/v1",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
    )
    #: Aggregation gateway: one endpoint for many models. It silently ignores
    #: parameters the routed model does not support, so capability gating stays
    #: on the center's side. The app attribution headers are optional settings.
    OPENROUTER = KnownProvider(
        id="openrouter",
        display_name="OpenRouter",
        default_base_url="https://openrouter.ai/api/v1",
        protocols=(ProviderProtocols.OPENAI_CHAT,),
    )
    CUSTOM = KnownProvider(
        id="custom",
        display_name="Custom provider",
        default_base_url="",
        protocols=ProviderProtocols.ALL,
        is_custom=True,
    )

    PROVIDERS: tuple[KnownProvider, ...] = (
        OPENAI,
        AZURE_OPENAI,
        ANTHROPIC,
        GOOGLE,
        DEEPSEEK,
        ZHIPU,
        MOONSHOT,
        NVIDIA,
        OPENROUTER,
        CUSTOM,
    )

    @classmethod
    def all(cls) -> tuple[KnownProvider, ...]:
        """Every known entry, the custom one last."""
        return cls.PROVIDERS

    @classmethod
    def ids(cls) -> tuple[str, ...]:
        return tuple(entry.id for entry in cls.PROVIDERS)

    @classmethod
    def get(cls, provider_id: str) -> KnownProvider | None:
        """The entry for ``provider_id``, or ``None`` when it is unknown."""
        for entry in cls.PROVIDERS:
            if entry.id == provider_id:
                return entry
        return None

    @classmethod
    def response(cls) -> KnownProviderCatalogResponse:
        return KnownProviderCatalogResponse(providers=cls.PROVIDERS)
