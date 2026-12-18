# src/rhosocial/llm_center/storage/settings.py

"""PostgreSQL deployment settings for the operational state.

The backend package lives in the optional ``postgres`` extra, so its config is
imported lazily: a deployment that only runs the tests on SQLite never needs
psycopg installed. Credentials are ``SecretStr`` and are never printed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from .schema import LlmSchema


class PostgresSettings(BaseModel):
    """Coordinates of one PostgreSQL deployment of the center."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = Field(default="localhost", min_length=1, max_length=255)
    port: int = Field(default=5432, ge=1, le=65535)
    username: str = Field(default="root", min_length=1, max_length=128)
    password: SecretStr = Field(default_factory=lambda: SecretStr(""))
    database: str = Field(default="llm_center", min_length=1, max_length=63)
    sslmode: str = Field(default="require", min_length=1, max_length=32)
    sslrootcert: str | None = None
    schema_name: str = Field(default=LlmSchema.SCHEMA, min_length=1, max_length=63)
    pool_min_size: int = Field(default=1, ge=0)
    pool_max_size: int = Field(default=8, ge=1)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PostgresSettings:
        """Read ``LLM_CENTER_DB_*`` variables; the defaults are a local server."""
        source = os.environ if env is None else env
        raw: dict[str, Any] = {
            "host": source.get("LLM_CENTER_DB_HOST", "localhost"),
            "port": source.get("LLM_CENTER_DB_PORT", "5432"),
            "username": source.get("LLM_CENTER_DB_USERNAME", "root"),
            "password": source.get("LLM_CENTER_DB_PASSWORD", ""),
            "database": source.get("LLM_CENTER_DB_NAME", "llm_center"),
            "sslmode": source.get("LLM_CENTER_DB_SSLMODE", "require"),
            "sslrootcert": source.get("LLM_CENTER_DB_SSLROOTCERT") or None,
            "schema_name": source.get("LLM_CENTER_DB_SCHEMA", LlmSchema.SCHEMA),
            "pool_min_size": source.get("LLM_CENTER_DB_POOL_MIN", "1"),
            "pool_max_size": source.get("LLM_CENTER_DB_POOL_MAX", "8"),
        }
        return cls.model_validate(raw)

    def search_path(self) -> str:
        """The schema first, ``public`` second for extension objects."""
        if self.schema_name == "public":
            return "public"
        return f"{self.schema_name},public"

    def connection_config(self) -> Any:
        """The PostgreSQL connection config (requires the ``postgres`` extra)."""
        from rhosocial.activerecord.backend.impl.postgres.config import (
            PostgresConnectionConfig,
        )

        return PostgresConnectionConfig(
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password.get_secret_value(),
            database=self.database,
            sslmode=self.sslmode,
            sslrootcert=self.sslrootcert,
            default_schema=self.schema_name,
            # libpq has no search_path keyword; it is a server setting passed
            # through `options` (-c key=value) at connect time.
            options={"search_path": self.search_path(), "timezone": "UTC"},
        )
