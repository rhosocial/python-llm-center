# tests/test_catalog_cli.py

"""Management subcommands of ``llm-center-db`` on an in-process SQLite database.

The CLI is exercised end to end against the same Actions REST mounts: no
PostgreSQL, no provider endpoint, no Keycloak. Every command prints through
injected streams so the tests can assert exactly what an operator sees --
including that no secret material ever does.
"""

from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ddl_support import SchemaApplier
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from rhosocial.llm_center.cli.database import DatabaseCli
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.storage import LlmStorageModule
from rhosocial.llm_center.storage.users import AsyncUserRepository

SECRET = "sk-catalog-cli-super-secret"


def sqlite_backend(database: Path) -> AsyncSQLiteBackend:
    return AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(database)))


def sqlite_factory(database: Path):
    """The DatabaseCli factory: it receives the deployment settings."""
    return lambda settings: sqlite_backend(database)


def cli_for(
    database: Path,
    *,
    out: io.StringIO | None = None,
    err: io.StringIO | None = None,
    stdin: io.StringIO | None = None,
    factory=None,
) -> DatabaseCli:
    return DatabaseCli(
        factory or sqlite_factory(database),
        out=out,
        err=err,
        stdin=stdin,
    )


async def open_storage(database: Path) -> LlmStorageModule:
    return await LlmStorageModule.create(lambda: sqlite_backend(database), schema="main")


async def migrated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_CENTER_DB_SCHEMA", "main")
    database = tmp_path / "catalog-cli.db"
    module = await open_storage(database)
    try:
        await SchemaApplier.provision_module(module, schema="main")
    finally:
        await module.close()
    return database


@pytest.fixture
async def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Path]:
    yield await migrated(tmp_path, monkeypatch)


def test_parser_accepts_every_management_command() -> None:
    parser = DatabaseCli().build_parser()

    provider = parser.parse_args(
        [
            "provider",
            "add",
            "--provider",
            "openai",
            "--base-url",
            "https://api.example.test/v1",
            "--key-reference",
            "env:PROVIDER_KEY",
            "--key-version",
            "1",
        ]
    )
    assert (provider.command, provider.provider_command) == ("provider", "add")
    assert parser.parse_args(["provider", "delete", "--account-id", "2"]).account_id == 2
    assert parser.parse_args(["model", "list", "--active-only"]).active_only is True
    assert parser.parse_args(["key", "retire", "--account-id", "1", "--key-version", "2"])
    assert parser.parse_args(["user", "list", "--status", "disabled"]).status == "disabled"
    assert parser.parse_args(["config", "import-env"]).config_command == "import-env"


async def test_provider_lifecycle(database: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    cli = cli_for(database, out=out, err=err)
    parser = cli.build_parser()

    added = parser.parse_args(
        [
            "provider",
            "add",
            "--provider",
            "openai",
            "--base-url",
            "https://api.example.test/v1",
            "--key-reference",
            "env:PROVIDER_KEY",
            "--key-version",
            "1",
            "--json",
        ]
    )
    assert await cli.run(added) == 0, err.getvalue()
    account = json.loads(out.getvalue())
    account_id = account["id"]
    assert account["provider"] == "openai"
    assert account["key_fingerprint"].startswith("ref:sha256:")
    assert account["key_version"] == "1"
    assert SECRET not in out.getvalue()

    out.seek(0)
    out.truncate()
    assert await cli.run(parser.parse_args(["provider", "list", "--json"])) == 0
    listing = json.loads(out.getvalue())
    assert listing["total"] == 1
    assert listing["accounts"][0]["id"] == account_id

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(parser.parse_args(["provider", "show", "--account-id", str(account_id)])) == 0
    )
    assert f"provider account {account_id}" in out.getvalue()
    assert "active: yes" in out.getvalue()

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(["provider", "disable", "--account-id", str(account_id), "--json"])
        )
        == 0
    )
    assert json.loads(out.getvalue())["is_active"] is False

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(["provider", "delete", "--account-id", str(account_id), "--json"])
        )
        == 0
    )
    assert json.loads(out.getvalue())["deleted"] is True
    assert await cli.run(parser.parse_args(["provider", "show", "--account-id", "999"])) == 4


async def test_key_lifecycle_shows_fingerprint_and_version_only(database: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    cli = cli_for(database, out=out, err=err)
    parser = cli.build_parser()
    assert (
        await cli.run(
            parser.parse_args(
                [
                    "provider",
                    "add",
                    "--provider",
                    "openai",
                    "--base-url",
                    "https://api.example.test/v1",
                    "--key-reference",
                    "env:PROVIDER_KEY",
                    "--key-version",
                    "1",
                ]
            )
        )
        == 0
    )

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(
                [
                    "key",
                    "add",
                    "--account-id",
                    "1",
                    "--key-reference",
                    "env:PROVIDER_KEY",
                    "--key-version",
                    "2",
                    "--json",
                ]
            )
        )
        == 0
    )
    added = json.loads(out.getvalue())
    assert added["key_version"] == "2"
    assert added["status"] == "active"
    assert added["key_fingerprint"].startswith("ref:sha256:")
    assert "key_reference" not in added
    assert "env:PROVIDER_KEY" not in out.getvalue()
    assert SECRET not in out.getvalue()

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(
                [
                    "key",
                    "add",
                    "--account-id",
                    "1",
                    "--key-reference",
                    "env:PROVIDER_KEY",
                    "--key-version",
                    "3",
                    "--no-activate",
                ]
            )
        )
        == 0
    )
    assert "retired" in out.getvalue()

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(
                ["key", "activate", "--account-id", "1", "--key-version", "3", "--json"]
            )
        )
        == 0
    )
    assert json.loads(out.getvalue())["status"] == "active"

    out.seek(0)
    out.truncate()
    assert await cli.run(parser.parse_args(["key", "list", "--account-id", "1", "--json"])) == 0
    versions = json.loads(out.getvalue())["keys"]
    assert {item["key_version"] for item in versions} == {"2", "3"}
    assert versions[0]["status"] == "active"

    assert (
        await cli.run(
            parser.parse_args(["key", "retire", "--account-id", "1", "--key-version", "3"])
        )
        == 0
    )


async def test_key_reference_rejects_material_without_echoing_it(database: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    cli = cli_for(database, out=out, err=err)
    parser = cli.build_parser()

    for reference in ("sk-raw-material-not-a-reference", "sk-live:material"):
        err.seek(0)
        err.truncate()
        code = await cli.run(
            parser.parse_args(
                [
                    "key",
                    "add",
                    "--account-id",
                    "1",
                    "--key-reference",
                    reference,
                    "--key-version",
                    "1",
                ]
            )
        )

        assert code == 2
        assert "key_reference" in err.getvalue()
        assert reference not in err.getvalue()
    assert out.getvalue() == ""


async def test_model_add_list_show_disable(database: Path, tmp_path: Path) -> None:
    document = {
        "model": {
            "id": "model-one",
            "provider": "openai",
            "upstream_model": "gpt-upstream",
            "revision": "1",
            "display_name": "Model One",
            "capabilities": {"context_window": 8192, "max_output_tokens": 1024},
            "price": {
                "version": "v1",
                "currency": "USD",
                "input_per_million": "1.5",
                "output_per_million": "2.5",
            },
        },
        "price": {
            "version": "v1",
            "currency": "USD",
            "input_per_million": "1.5",
            "output_per_million": "2.5",
        },
    }
    source = tmp_path / "model.json"
    source.write_text(json.dumps(document), encoding="utf-8")

    out, err = io.StringIO(), io.StringIO()
    cli = cli_for(database, out=out, err=err)
    parser = cli.build_parser()

    assert (
        await cli.run(parser.parse_args(["model", "add", "--from-json", str(source), "--json"]))
        == 0
    )
    assert json.loads(out.getvalue())["model"]["id"] == "model-one"

    out.seek(0)
    out.truncate()
    assert await cli.run(parser.parse_args(["model", "list", "--json"])) == 0
    listing = json.loads(out.getvalue())
    assert listing["total"] == 1
    assert listing["versions"][0]["is_active"] is True

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(["model", "show", "--model-id", "model-one", "--revision", "1"])
        )
        == 0
    )
    assert "active: yes" in out.getvalue()

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(
            parser.parse_args(
                ["model", "disable", "--model-id", "model-one", "--revision", "1", "--json"]
            )
        )
        == 0
    )
    assert json.loads(out.getvalue())["is_active"] is False

    out.seek(0)
    out.truncate()
    assert await cli.run(parser.parse_args(["model", "list", "--active-only", "--json"])) == 0
    assert json.loads(out.getvalue())["total"] == 0
    assert (
        await cli.run(
            parser.parse_args(["model", "show", "--model-id", "missing", "--revision", "1"])
        )
        == 4
    )


async def test_user_list_show_disable(database: Path) -> None:
    storage = await open_storage(database)
    try:
        users = AsyncUserRepository(storage)
        first = await users.provision(PrincipalKey(issuer="https://id.example", subject="user-one"))
        await users.provision(PrincipalKey(issuer="https://id.example", subject="user-two"))
    finally:
        await storage.close()

    out, err = io.StringIO(), io.StringIO()
    cli = cli_for(database, out=out, err=err)
    parser = cli.build_parser()

    assert await cli.run(parser.parse_args(["user", "list", "--json"])) == 0
    listing = json.loads(out.getvalue())
    assert listing["total"] == 2
    assert {user["subject"] for user in listing["users"]} == {"user-one", "user-two"}

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(parser.parse_args(["user", "show", "--user-id", str(first.id), "--json"]))
        == 0
    )
    assert json.loads(out.getvalue())["status"] == "active"

    out.seek(0)
    out.truncate()
    assert (
        await cli.run(parser.parse_args(["user", "disable", "--user-id", str(first.id), "--json"]))
        == 0
    )
    assert json.loads(out.getvalue())["status"] == "disabled"

    out.seek(0)
    out.truncate()
    assert await cli.run(parser.parse_args(["user", "list", "--status", "disabled", "--json"])) == 0
    assert json.loads(out.getvalue())["total"] == 1
    assert await cli.run(parser.parse_args(["user", "show", "--user-id", "999"])) == 4


async def test_missing_database_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_CENTER_DB_SCHEMA", "main")
    err = io.StringIO()

    def refused(settings):
        raise RuntimeError("connection refused")

    cli = cli_for(tmp_path / "unused.db", err=err, factory=refused)
    code = await cli.run(cli.build_parser().parse_args(["provider", "list"]))

    assert code == 7
    assert "service_unavailable" in err.getvalue()
    assert "LLM_CENTER_DB_*" in err.getvalue()
    assert "Traceback" not in err.getvalue()


async def test_unknown_account_is_a_json_not_found_error(database: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    cli = cli_for(database, out=out, err=err)

    code = await cli.run(
        cli.build_parser().parse_args(["provider", "show", "--account-id", "42", "--json"])
    )

    assert code == 4
    assert json.loads(err.getvalue())["error"]["code"] == "not_found"
