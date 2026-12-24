# src/rhosocial/llm_center/providers/registry.py

"""Stable provider-protocol names and the factories behind them.

Extension point: a new wire protocol plugs in here. Add a codec package under
``providers/<protocol>/`` (codec, settings, sync client, async client), extend
:data:`ProviderProtocolName`, then add the name to ``ProviderRegistry.NAMES``
and the matching branches in ``settings_for``, ``sync_provider`` and
``async_provider``. Protocols are only added from a confirmed public
specification; nothing is inferred or invented.

Client factories import their track lazily, so importing this registry does not
load either the sync or the async client modules.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from ..contracts.providers import ProviderAuthStyle
from .anthropic.settings import AnthropicSettings
from .base import AsyncChatProvider, ChatProvider
from .openai.settings import MaxTokensField, OpenAICompatibleSettings

ProviderProtocolName: TypeAlias = Literal[
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
]
ProviderSettings: TypeAlias = OpenAICompatibleSettings | AnthropicSettings


class ProviderConnection(BaseModel):
    """Protocol-independent connection data; each protocol reads what it needs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=8)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    auth_style: ProviderAuthStyle = "bearer"
    api_version: str = Field(default="", max_length=64)
    provider_name: str = Field(default="openai-compatible", min_length=1, max_length=64)
    timeout_seconds: float = Field(default=60.0, gt=0)
    stream_usage: bool = True
    #: Output-budget wire field for OpenAI Chat Completions deployments.
    max_tokens_field: MaxTokensField = "max_completion_tokens"
    anthropic_version: str = Field(default="2023-06-01", min_length=1, max_length=32)
    #: Optional app attribution, forwarded by OpenAI-compatible protocols.
    app_name: str = Field(default="", max_length=200)
    app_url: str = Field(default="", max_length=500)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return normalized


class ProviderRegistry:
    """Stable protocol names mapped to their settings and client factories."""

    NAMES: tuple[ProviderProtocolName, ...] = (
        "openai_chat",
        "openai_responses",
        "anthropic_messages",
    )
    DEFAULT: ProviderProtocolName = "openai_chat"

    @classmethod
    def resolve(cls, name: str | None) -> ProviderProtocolName:
        """Return a known protocol name, defaulting to ``openai_chat``."""
        if name is None:
            return cls.DEFAULT
        for candidate in cls.NAMES:
            if candidate == name:
                return candidate
        raise ValueError(f"unknown provider protocol: {name!r}")

    @classmethod
    def settings_for(
        cls,
        name: str | None,
        connection: ProviderConnection,
    ) -> ProviderSettings:
        """Build the settings type the resolved protocol expects."""
        protocol = cls.resolve(name)
        if protocol == "anthropic_messages":
            return AnthropicSettings(
                base_url=connection.base_url,
                api_key=connection.api_key,
                provider_name=connection.provider_name,
                timeout_seconds=connection.timeout_seconds,
                anthropic_version=connection.anthropic_version,
            )
        return OpenAICompatibleSettings(
            base_url=connection.base_url,
            api_key=connection.api_key,
            auth_style=connection.auth_style,
            api_version=connection.api_version,
            provider_name=connection.provider_name,
            timeout_seconds=connection.timeout_seconds,
            stream_usage=connection.stream_usage,
            max_tokens_field=connection.max_tokens_field,
            app_name=connection.app_name,
            app_url=connection.app_url,
        )

    @classmethod
    def sync_provider(cls, name: str | None, settings: ProviderSettings) -> ChatProvider:
        """Build the sync client of the resolved protocol."""
        protocol = cls.resolve(name)
        if protocol == "openai_chat":
            from .openai.sync import OpenAICompatibleProvider

            if not isinstance(settings, OpenAICompatibleSettings):
                raise ValueError("openai_chat requires OpenAI-compatible settings")
            return OpenAICompatibleProvider(settings)
        if protocol == "openai_responses":
            from .openai_responses.sync import OpenAIResponsesProvider

            if not isinstance(settings, OpenAICompatibleSettings):
                raise ValueError("openai_responses requires OpenAI-compatible settings")
            return OpenAIResponsesProvider(settings)
        from .anthropic.sync import AnthropicProvider

        if not isinstance(settings, AnthropicSettings):
            raise ValueError("anthropic_messages requires Anthropic settings")
        return AnthropicProvider(settings)

    @classmethod
    def async_provider(cls, name: str | None, settings: ProviderSettings) -> AsyncChatProvider:
        """Build the async client of the resolved protocol."""
        protocol = cls.resolve(name)
        if protocol == "openai_chat":
            from .openai.async_ import AsyncOpenAICompatibleProvider

            if not isinstance(settings, OpenAICompatibleSettings):
                raise ValueError("openai_chat requires OpenAI-compatible settings")
            return AsyncOpenAICompatibleProvider(settings)
        if protocol == "openai_responses":
            from .openai_responses.async_ import AsyncOpenAIResponsesProvider

            if not isinstance(settings, OpenAICompatibleSettings):
                raise ValueError("openai_responses requires OpenAI-compatible settings")
            return AsyncOpenAIResponsesProvider(settings)
        from .anthropic.async_ import AsyncAnthropicProvider

        if not isinstance(settings, AnthropicSettings):
            raise ValueError("anthropic_messages requires Anthropic settings")
        return AsyncAnthropicProvider(settings)
