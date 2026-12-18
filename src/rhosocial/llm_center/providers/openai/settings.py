# src/rhosocial/llm_center/providers/openai/settings.py

"""Settings of one OpenAI-compatible provider account.

The API key is a ``SecretStr`` and is never logged, serialized into a model
catalog or persisted by this project. Deployment may read it from the process
environment; the lightweight CLI accepts only an environment variable name.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class OpenAICompatibleSettings(BaseModel):
    """Connection and credential configuration of an OpenAI-compatible provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=8)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    provider_name: str = Field(default="openai-compatible", min_length=1, max_length=64)
    timeout_seconds: float = Field(default=60.0, gt=0)
    stream_usage: bool = True

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return normalized

    def has_api_key(self) -> bool:
        """Whether a non-empty credential is present, without exposing it."""
        return bool(self.api_key.get_secret_value())

    def authorization_headers(self) -> dict[str, str]:
        """The bearer header, or none when no credential is configured."""
        secret = self.api_key.get_secret_value()
        if not secret:
            return {}
        return {"Authorization": f"Bearer {secret}"}
