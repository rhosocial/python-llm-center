# src/rhosocial/llm_center/storage/settings.py

"""PostgreSQL deployment settings for the operational state.

The backend package lives in the optional ``postgres`` extra, so its config is
imported lazily: a deployment that only runs the tests on SQLite never needs
psycopg installed. Credentials are ``SecretStr`` and are never printed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..models.schema import LlmSchema

if TYPE_CHECKING:
    from ..app.config import DeploymentNames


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
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        names: DeploymentNames | None = None,
    ) -> PostgresSettings:
        """Read ``<BRAND>_LLM_CENTER_DB_*`` variables; defaults are a local server."""
        source = os.environ if env is None else env
        resolved = names or cls.deployment_names(source)
        raw: dict[str, Any] = {
            "host": resolved.read(source, "DB_HOST", "localhost"),
            "port": resolved.read(source, "DB_PORT", "5432"),
            "username": resolved.read(source, "DB_USERNAME", "root"),
            "password": resolved.read(source, "DB_PASSWORD", ""),
            "database": resolved.read(source, "DB_NAME", "llm_center"),
            "sslmode": resolved.read(source, "DB_SSLMODE", "require"),
            "sslrootcert": resolved.read(source, "DB_SSLROOTCERT") or None,
            "schema_name": resolved.read(source, "DB_SCHEMA", LlmSchema.SCHEMA),
            "pool_min_size": resolved.read(source, "DB_POOL_MIN", "1"),
            "pool_max_size": resolved.read(source, "DB_POOL_MAX", "8"),
        }
        return cls.model_validate(raw)

    @staticmethod
    def deployment_names(source: Mapping[str, str]) -> DeploymentNames:
        """The deployment's name composer, imported here so settings stay a leaf."""
        from ..app.config import DeploymentNames

        return DeploymentNames.from_environment(source)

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
