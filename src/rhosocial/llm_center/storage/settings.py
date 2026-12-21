# src/rhosocial/llm_center/storage/settings.py

"""PostgreSQL deployment settings for the operational state.

The backend package lives in the optional ``postgres`` extra, so its config is
imported lazily: a deployment that only runs the tests on SQLite never needs
psycopg installed. Credentials are ``SecretStr`` and are never printed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, ClassVar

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
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        prefix: str = "LLM_CENTER_DB_",
        schema_default: str = LlmSchema.SCHEMA,
    ) -> PostgresSettings:
        """Read ``LLM_CENTER_DB_*`` variables; the defaults are a local server.

        *prefix* lets a second database block (the identity system's) reuse the
        same vocabulary, and *schema_default* is its own starting schema.
        """
        source = os.environ if env is None else env
        raw: dict[str, Any] = {
            "host": source.get(f"{prefix}HOST", "localhost"),
            "port": source.get(f"{prefix}PORT", "5432"),
            "username": source.get(f"{prefix}USERNAME", "root"),
            "password": source.get(f"{prefix}PASSWORD", ""),
            "database": source.get(f"{prefix}NAME", "llm_center"),
            "sslmode": source.get(f"{prefix}SSLMODE", "require"),
            "sslrootcert": source.get(f"{prefix}SSLROOTCERT") or None,
            "schema_name": source.get(f"{prefix}SCHEMA", schema_default),
            "pool_min_size": source.get(f"{prefix}POOL_MIN", "1"),
            "pool_max_size": source.get(f"{prefix}POOL_MAX", "8"),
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


class IdentityDatabaseSettings(BaseModel):
    """Where the local identity system keeps its tables, read-only.

    ``LLM_CENTER_IDENTITY_CONNECTION`` names a registered activerecord
    connection; otherwise the ``LLM_CENTER_IDENTITY_DB_*`` block applies; with
    neither, the center's own database connection is reused (the identity
    tables normally live in ``public`` beside the ``llm`` schema). Setting both
    is ambiguous and refused. The identity application owns those tables: this
    center never creates, migrates or writes them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    PREFIX: ClassVar[str] = "LLM_CENTER_IDENTITY_DB_"
    NAMED_CONNECTION: ClassVar[str] = "LLM_CENTER_IDENTITY_CONNECTION"
    #: Identity tables have no application prefix, so the starting schema is public.
    DEFAULT_SCHEMA: ClassVar[str] = "public"

    named_connection: str | None = None
    postgres: PostgresSettings
    #: Whether the deployment configured anything identity-specific at all.
    explicit: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> IdentityDatabaseSettings:
        """Read the identity block; an incomplete block is refused, not defaulted."""
        source = os.environ if env is None else env
        named = (source.get(cls.NAMED_CONNECTION) or "").strip() or None
        block = {key: value for key, value in source.items() if key.startswith(cls.PREFIX)}
        if named is not None and block:
            raise ValueError(
                f"{cls.NAMED_CONNECTION} and {cls.PREFIX}* cannot be combined; "
                "configure exactly one identity database"
            )
        if block:
            missing = [
                key for key in ("HOST", "NAME", "USERNAME") if not source.get(f"{cls.PREFIX}{key}")
            ]
            if missing:
                raise ValueError(
                    "incomplete identity database configuration; missing: "
                    + ", ".join(f"{cls.PREFIX}{key}" for key in missing)
                )
            postgres = PostgresSettings.from_env(
                source,
                prefix=cls.PREFIX,
                schema_default=cls.DEFAULT_SCHEMA,
            )
        else:
            postgres = PostgresSettings.from_env(source)
        return cls(
            named_connection=named,
            postgres=postgres,
            explicit=named is not None or bool(block),
        )

    def connection_config(self) -> Any:
        """The activerecord connection config of the identity database."""
        if self.named_connection:
            from rhosocial.activerecord.backend.named_connection import (
                NamedConnectionResolver,
            )

            return NamedConnectionResolver(self.named_connection).load().resolve({})
        return self.postgres.connection_config()
