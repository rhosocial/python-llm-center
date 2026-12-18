# src/rhosocial/llm_center/contracts/providers.py

"""Known-provider catalog: validated value objects, not a dict bag.

A provider id is stable (``openai``, ``anthropic``, ``deepseek``, ``nvidia``)
and the ``custom`` entry covers operator-defined providers. Each entry names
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
        elif not self.default_base_url:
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
    ANTHROPIC = KnownProvider(
        id="anthropic",
        display_name="Anthropic",
        default_base_url="https://api.anthropic.com/v1",
        protocols=(ProviderProtocols.ANTHROPIC_MESSAGES,),
    )
    DEEPSEEK = KnownProvider(
        id="deepseek",
        display_name="DeepSeek",
        default_base_url="https://api.deepseek.com/v1",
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
    CUSTOM = KnownProvider(
        id="custom",
        display_name="Custom provider",
        default_base_url="",
        protocols=ProviderProtocols.ALL,
        is_custom=True,
    )

    PROVIDERS: tuple[KnownProvider, ...] = (OPENAI, ANTHROPIC, DEEPSEEK, NVIDIA, CUSTOM)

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
