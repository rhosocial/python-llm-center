# src/rhosocial/llm_center/providers/openai/settings.py

"""Settings of one OpenAI-compatible provider account.

The API key is a ``SecretStr`` and is never logged, serialized into a model
catalog or persisted by this project. Deployment may read it from the process
environment; the lightweight CLI accepts only an environment variable name.
"""

from __future__ import annotations

from typing import Literal, TypeAlias
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from ...contracts.providers import ProviderAuthStyle

#: Wire field carrying the output budget on OpenAI Chat Completions.
#: ``max_completion_tokens`` is the current documented name (``max_tokens`` is
#: deprecated and rejected by o-series models); legacy OpenAI-compatible
#: gateways that only accept the old name are served with ``max_tokens``.
MaxTokensField: TypeAlias = Literal["max_completion_tokens", "max_tokens"]


class OpenAICompatibleSettings(BaseModel):
    """Connection and credential configuration of an OpenAI-compatible provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=8)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    #: How the credential is presented: a bearer token or the ``api-key`` header.
    auth_style: ProviderAuthStyle = "bearer"
    #: Query parameter appended to every endpoint (Azure's ``api-version``).
    api_version: str = Field(default="", max_length=64)
    provider_name: str = Field(default="openai-compatible", min_length=1, max_length=64)
    timeout_seconds: float = Field(default=60.0, gt=0)
    stream_usage: bool = True
    #: Output-budget wire field; see :data:`MaxTokensField`.
    max_tokens_field: MaxTokensField = "max_completion_tokens"
    #: Optional app attribution. OpenRouter shows it in its dashboard as the
    #: application name and referrer instead of "Unknown".
    app_name: str = Field(default="", max_length=200)
    app_url: str = Field(default="", max_length=500)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return normalized

    @field_validator("api_version")
    @classmethod
    def normalize_api_version(cls, value: str) -> str:
        return value.strip()

    @field_validator("app_name")
    @classmethod
    def normalize_app_name(cls, value: str) -> str:
        return value.strip()

    @field_validator("app_url")
    @classmethod
    def validate_app_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if normalized and not normalized.startswith(("http://", "https://")):
            raise ValueError("app_url must start with http:// or https://")
        return normalized

    def has_api_key(self) -> bool:
        """Whether a non-empty credential is present, without exposing it."""
        return bool(self.api_key.get_secret_value())

    def endpoint(self, path: str) -> str:
        """The absolute URL of ``path`` under the base URL, versioned if configured."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        if self.api_version:
            url = f"{url}?api-version={quote(self.api_version, safe='')}"
        return url

    def authorization_headers(self) -> dict[str, str]:
        """The credential header, or none when no credential is configured."""
        secret = self.api_key.get_secret_value()
        if not secret:
            return {}
        if self.auth_style == "api_key_header":
            return {"api-key": secret}
        return {"Authorization": f"Bearer {secret}"}

    def attribution_headers(self) -> dict[str, str]:
        """Optional caller identification; OpenRouter reads these two."""
        headers: dict[str, str] = {}
        if self.app_name:
            headers["X-Title"] = self.app_name
        if self.app_url:
            headers["HTTP-Referer"] = self.app_url
        return headers

    def request_headers(self) -> dict[str, str]:
        """Everything sent with a provider request: auth plus attribution."""
        return {**self.authorization_headers(), **self.attribution_headers()}
