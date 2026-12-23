# src/rhosocial/llm_center/cli/database.py

"""``llm-center-db``: migrate, inspect or drop the operational schema.

This is the deployment-side CLI for the PostgreSQL operational state, not the
lightweight chat demo. It reads ``LLM_CENTER_DB_*`` variables; the password is a
secret and is never printed. The CLI assembles the same ``LlmStorageModule`` the
service uses, so models resolve their connection exactly as in production.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, TextIO

from ..app.config import LlmCenterConfig
from ..app.import_env import EnvironmentConfigImporter, ImportEnvResult
from ..storage.content import AsyncContentRepository, ContentCipher, EnvContentKeyProvider
from ..storage.module import LlmStorageModule
from ..storage.repositories import AsyncCatalogRepository, AsyncProviderKeyRepository
from ..storage.schema import LlmSchema
from ..storage.settings import PostgresSettings
from .admin import CatalogAdminCli


class DatabaseCli:
    """Provisioning and management commands for the operational schema."""

    PROG = "llm-center-db"

    def __init__(
        self,
        backend_factory: Callable[[PostgresSettings], Any] | None = None,
        *,
        out: TextIO | None = None,
        err: TextIO | None = None,
        stdin: TextIO | None = None,
    ) -> None:
        self._backend_factory = backend_factory
        self._out = out or sys.stdout
        self._err = err or sys.stderr
        self._admin = CatalogAdminCli(out=self._out, err=self._err, stdin=stdin)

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

        config = sub.add_parser(
            "config",
            help="import the environment provider/model configuration into storage",
        )
        config_sub = config.add_subparsers(dest="config_command", required=True)
        config_sub.add_parser(
            "import-env",
            help=(
                "idempotently upsert LLM_CENTER_PROVIDER_* / LLM_CENTER_MODEL_* "
                "as provider account, key version and model rows (never the secret)"
            ),
        )

        self._admin.add_commands(sub)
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

    async def import_env(self, storage: LlmStorageModule) -> ImportEnvResult:
        """Upsert the environment configuration; storage must already be migrated."""
        importer = EnvironmentConfigImporter(
            AsyncCatalogRepository(storage),
            AsyncProviderKeyRepository(storage),
            LlmCenterConfig.from_env(),
        )
        return await importer.run()

    async def run(self, args: argparse.Namespace) -> int:
        try:
            settings = PostgresSettings.from_env()
        except ValueError as exc:
            print(f"invalid_request: {exc}", file=self._err)
            return 2
        try:
            storage = await self.storage_for(settings)
        except Exception as exc:  # noqa: BLE001 - a CLI reports, it never prints a traceback
            print(
                "service_unavailable: cannot open the operational database "
                f"({type(exc).__name__}: {exc}); check LLM_CENTER_DB_*",
                file=self._err,
            )
            return 7
        try:
            if args.command in CatalogAdminCli.GROUPS:
                return await self._admin.run(args, storage)
            if args.command == "config":
                result = await self.import_env(storage)
                print(f"provider account: {result.provider} (id {result.account_id})")
                print(f"key version: {result.key_version} reference {result.key_reference}")
                print(f"model: {result.model_id} price {result.price_version}")
            elif args.command == "migrate":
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
