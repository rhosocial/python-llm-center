# tests/test_postgres_integration.py

"""Opt-in round trip against a real PostgreSQL server.

Skipped unless ``LLM_CENTER_TEST_POSTGRES_HOST`` is set. The test creates a
throwaway schema, runs the real migrations and repositories against it, and
drops the schema afterwards. It never touches an existing application schema.

Example (PowerShell):

    $env:LLM_CENTER_TEST_POSTGRES_HOST = 'postgres-19.private-test.invalid'
    $env:LLM_CENTER_TEST_POSTGRES_PASSWORD = '...'
    $env:LLM_CENTER_TEST_POSTGRES_SSLROOTCERT = '...\\postgres_root.pem'
    .\\.venv3.14\\Scripts\\python.exe -m pytest tests/test_postgres_integration.py -q
"""

from __future__ import annotations

import asyncio
import base64
import os
import selectors
import sys
import uuid
from decimal import Decimal
from typing import Any

import pytest
from rhosocial.activerecord.backend.impl.postgres.backend import AsyncPostgresBackend
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.security.base import Principal

from rhosocial.llm_center.app.actions import ReadContentAction
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.contracts.admin import UsageQuery
from rhosocial.llm_center.contracts.content import ContentPolicy
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    TextPart,
    Usage,
)
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.quota import QuotaPolicy
from rhosocial.llm_center.providers.base import ProviderCall, ProviderReply
from rhosocial.llm_center.services.accounting import AsyncRequestAccounting
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.storage import (
    AsyncCatalogRepository,
    AsyncContentRepository,
    AsyncIdempotencyRepository,
    AsyncQuotaRepository,
    AsyncUsageRepository,
    ContentCipher,
    EnvContentKeyProvider,
    LlmSchema,
    LlmStorageModule,
)
from rhosocial.llm_center.storage.settings import PostgresSettings

pytestmark = pytest.mark.skipif(
    not os.environ.get("LLM_CENTER_TEST_POSTGRES_HOST"),
    reason="set LLM_CENTER_TEST_POSTGRES_HOST to run against a real PostgreSQL",
)

KEY = base64.b64encode(b"k" * 32).decode()


class _CountingProvider:
    """A provider that counts calls so replay can prove it did not run."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls += 1
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )

    async def stream(self, call: ProviderCall):
        self.calls += 1
        yield


class PostgresRoundTrip:
    """One scratch-schema round trip, returning the facts the test asserts."""

    @staticmethod
    def settings(schema: str) -> PostgresSettings:
        return PostgresSettings(
            host=os.environ["LLM_CENTER_TEST_POSTGRES_HOST"],
            port=int(os.environ.get("LLM_CENTER_TEST_POSTGRES_PORT", "5432")),
            username=os.environ.get("LLM_CENTER_TEST_POSTGRES_USERNAME", "root"),
            password=os.environ.get("LLM_CENTER_TEST_POSTGRES_PASSWORD", "password"),
            database=os.environ.get("LLM_CENTER_TEST_POSTGRES_DATABASE", "test_db"),
            sslmode=os.environ.get("LLM_CENTER_TEST_POSTGRES_SSLMODE", "require"),
            sslrootcert=os.environ.get("LLM_CENTER_TEST_POSTGRES_SSLROOTCERT") or None,
            schema_name=schema,
        )

    @staticmethod
    def chat_request(**overrides: object) -> ChatRequest:
        data: dict[str, object] = {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        }
        data.update(overrides)
        return ChatRequest.from_protocol_data(data)

    @classmethod
    async def run(cls, schema: str) -> dict[str, Any]:
        settings = cls.settings(schema)
        storage = await LlmStorageModule.create(
            lambda: AsyncPostgresBackend(connection_config=settings.connection_config()),
            schema=schema,
        )
        try:
            async with storage.connection() as backend:
                await LlmSchema.create_schema(backend, schema)
            first = await storage.migrate()
            second = await storage.migrate()
            state = await storage.inspect_schema()

            config = LlmCenterConfig.from_env({})
            descriptor = config.model_descriptor()
            catalog = AsyncCatalogRepository(storage)
            await catalog.save_price(descriptor.price)
            await catalog.save_model(descriptor)
            listed = await catalog.list_models()

            principal = PrincipalKey(
                issuer="https://id.example", subject="user-1", client_id="console"
            )
            content = AsyncContentRepository(
                storage,
                ContentCipher(EnvContentKeyProvider.from_spec(f"v1:{KEY}", "v1")),
                ContentPolicy(mode="both"),
            )
            provider = _CountingProvider()
            accounting = AsyncRequestAccounting(
                AsyncUsageRepository(storage),
                AsyncIdempotencyRepository(storage),
                quota=AsyncQuotaRepository(storage),
                policy=QuotaPolicy(window_kind="minute", window_tokens=100_000),
                content=content,
            )
            service = AsyncChatService(config.catalog(), provider, accounting)
            idempotent = cls.chat_request(idempotency_key="pg-1")
            first_response = await service.complete(idempotent, principal=principal)
            second_response = await service.complete(idempotent, principal=principal)

            owner = Principal(
                "user-1",
                frozenset({"llm.content:read"}),
                issuer="https://id.example",
                client_id="console",
            )
            read = await ReadContentAction(content).run(
                ActionContext(input={"request_id": 1}, identity=owner)
            )
            summary = await AsyncUsageRepository(storage).summarize(UsageQuery())
            async with storage.connection() as backend:
                partitions = await LlmSchema.content_partition_names(backend)
            return {
                "first_migration": first,
                "second_migration": second,
                "missing_tables": state.missing_tables,
                "catalog": [model.id for model in listed.models],
                "replay_equal": first_response == second_response,
                "provider_calls": provider.calls,
                "content_read": read.request_id,
                "summary_requests": summary.requests,
                "summary_cost": summary.cost_total,
                "partitions": partitions,
            }
        finally:
            async with storage.connection() as backend:
                await backend.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            await storage.close()

    @classmethod
    def execute(cls) -> dict[str, Any]:
        schema = f"llm_it_{uuid.uuid4().hex[:8]}"
        if sys.platform == "win32" and sys.version_info >= (3, 12):
            return asyncio.run(
                cls.run(schema),
                loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
            )
        return asyncio.run(cls.run(schema))


def test_postgres_operational_state_round_trip() -> None:
    facts = PostgresRoundTrip.execute()
    assert facts["first_migration"] == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    assert facts["second_migration"] == ()
    assert facts["missing_tables"] == ()
    assert facts["catalog"] == ["default"]
    assert facts["replay_equal"] is True
    assert facts["provider_calls"] == 1
    assert facts["content_read"] == 1
    assert facts["summary_requests"] == 1
    assert facts["summary_cost"] == Decimal("0")
    partitions = facts["partitions"]
    assert "llm_content_records_default" in partitions
    assert any(partition[-7:].replace("_", "").isdigit() for partition in partitions)
