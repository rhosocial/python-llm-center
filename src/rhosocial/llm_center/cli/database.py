# src/rhosocial/llm_center/cli/database.py

"""``llm-center-db``: migrate, inspect or drop the operational schema.

This is the deployment-side CLI for the PostgreSQL operational state, not the
lightweight chat demo. It reads ``LLM_CENTER_DB_*`` variables; the password is a
secret and is never printed. The CLI assembles the same ``LlmStorageModule`` the
service uses, so models resolve their connection exactly as in production.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from ..app.config import LlmCenterConfig
from ..storage.content import AsyncContentRepository, ContentCipher, EnvContentKeyProvider
from ..storage.module import LlmStorageModule
from ..storage.schema import LlmSchema
from ..storage.settings import PostgresSettings


class DatabaseCli:
    """Provisioning commands for the operational schema."""

    PROG = "llm-center-db"

    def __init__(
        self,
        backend_factory: Callable[[PostgresSettings], Any] | None = None,
    ) -> None:
        self._backend_factory = backend_factory

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog=self.PROG,
            description="Manage the LLM center PostgreSQL schema (LLM_CENTER_DB_* settings).",
        )
        sub = parser.add_subparsers(dest="command", required=True)

        migrate = sub.add_parser("migrate", help="apply pending migrations")
        migrate.add_argument(
            "--create-schema",
            action="store_true",
            default=False,
            help="create the application schema first",
        )

        sub.add_parser("inspect", help="report missing tables and applied versions")
        partitions = sub.add_parser(
            "partitions", help="pre-create monthly content partitions (PostgreSQL)"
        )
        partitions.add_argument("--months-ahead", type=int, default=1)
        sub.add_parser(
            "purge-content",
            help="delete expired retained content and drop expired partitions",
        )
        sub.add_parser("drop", help="drop every operational table")

        return parser

    def backend_for(self, settings: PostgresSettings) -> Any:
        """The PostgreSQL backend, or the injected one in tests."""
        if self._backend_factory is not None:
            return self._backend_factory(settings)
        from rhosocial.activerecord.backend.impl.postgres.backend import (
            AsyncPostgresBackend,
        )

        return AsyncPostgresBackend(connection_config=settings.connection_config())

    @staticmethod
    def run_loop(coro: Any) -> Any:
        """Run on a psycopg-compatible loop: Windows defaults to Proactor."""
        import asyncio
        import sys

        if sys.platform != "win32":
            return asyncio.run(coro)
        if sys.version_info >= (3, 12):
            import selectors

            return asyncio.run(
                coro,
                loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
            )
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        return asyncio.run(coro)

    def main(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(list(argv) if argv is not None else None)
        return int(self.run_loop(self.run(args)) or 0)

    async def storage_for(self, settings: PostgresSettings) -> LlmStorageModule:
        """One pool over the configured database; the caller closes it."""
        return await LlmStorageModule.create(
            lambda: self.backend_for(settings),
            schema=settings.schema_name,
        )

    async def run(self, args: argparse.Namespace) -> int:
        settings = PostgresSettings.from_env()
        storage = await self.storage_for(settings)
        try:
            if args.command == "migrate":
                if args.create_schema:
                    async with storage.connection() as backend:
                        await LlmSchema.create_schema(backend, settings.schema_name)
                applied = await storage.migrate()
                print(f"applied migrations: {list(applied)}")
            elif args.command == "inspect":
                state = await storage.inspect_schema()
                versions = await storage.migration_versions()
                print(f"missing tables: {list(state.missing_tables)}")
                print(f"applied versions: {sorted(versions)}")
            elif args.command == "purge-content":
                config = LlmCenterConfig.from_env()
                policy = config.content_policy()
                if not policy.enabled:
                    print("content retention is off; nothing to purge")
                    return 0
                repository = AsyncContentRepository(
                    storage,
                    ContentCipher(
                        EnvContentKeyProvider.from_spec(
                            config.content_keys.get_secret_value(),
                            config.content_active_key,
                        )
                    ),
                    policy,
                )
                deleted = await repository.purge()
                cutoff = datetime.now(timezone.utc) - timedelta(seconds=policy.ttl_seconds)
                dropped = await storage.drop_expired_content_partitions(cutoff)
                print(f"purged content records: {deleted}; " f"dropped partitions: {list(dropped)}")
            elif args.command == "partitions":
                names = await storage.ensure_content_partitions(months_ahead=args.months_ahead)
                print(f"content partitions: {list(names)}")
            elif args.command == "drop":
                await storage.drop()
                print("dropped operational tables")
            else:  # pragma: no cover - argparse refuses unknown commands
                print(f"unknown command: {args.command}")
                return 2
        finally:
            await storage.close()
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return DatabaseCli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
