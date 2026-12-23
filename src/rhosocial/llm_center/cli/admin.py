# src/rhosocial/llm_center/cli/admin.py

"""Management subcommands of ``llm-center-db``.

This module is a shell, nothing more: argparse binds the operator's flags, the
same Pydantic contracts REST uses validate them, and the call is dispatched to
the same mounted Actions ``LlmCenterApp`` exposes over REST and MCP. Rendering
(tables or JSON) and exit codes are the only decisions made here.

Provider secrets never cross this boundary. ``key``/``provider`` commands take
a secret-store *reference* (``env:NAME``, ``kms://...``) and never a key; when
no fingerprint is given, one is derived from the reference itself (prefixed
``ref:``) because the CLI never reads the secret material.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError as PydanticValidationError
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import AgentplaneError
from rhosocial.agentplane.security.base import Principal

from ..app.application import LlmCenterApp
from ..app.config import LlmCenterConfig
from ..contracts.admin import (
    ModelUpsertInput,
    ModelVersionIdInput,
    ModelVersionListInput,
    ModelVersionListResponse,
    ModelVersionView,
    ProviderAccountDeleteView,
    ProviderAccountIdInput,
    ProviderAccountInput,
    ProviderAccountListInput,
    ProviderAccountListResponse,
    ProviderAccountView,
    ProviderKeyAddInput,
    ProviderKeyListInput,
    ProviderKeyStatusInput,
    ProviderKeyVersionList,
    ProviderKeyVersionView,
)
from ..contracts.identity import (
    LocalUserIdInput,
    LocalUserListInput,
    LocalUserListResponse,
    LocalUserView,
)
from ..contracts.inputs import ContractInput
from ..contracts.scopes import Scopes
from ..storage.module import LlmStorageModule


class CatalogAdminCli:
    """The ``provider`` / ``model`` / ``key`` / ``user`` commands of the CLI."""

    #: Subcommand groups this class owns inside ``llm-center-db``.
    GROUPS = ("provider", "model", "key", "user")

    #: Exit codes shared with the lightweight CLI and the agentplane shells.
    EXIT_CODES: Mapping[str, int] = {
        "ok": 0,
        "invalid_request": 2,
        "validation_error": 2,
        "context_length_exceeded": 2,
        "content_filtered": 2,
        "not_entitled": 3,
        "unauthorized": 3,
        "forbidden": 3,
        "not_found": 4,
        "conflict": 5,
        "duplicate_resource": 5,
        "rate_limited": 6,
        "quota_exceeded": 6,
        "service_unavailable": 7,
        "deadline_exceeded": 7,
        "upstream_timeout": 7,
        "upstream_unavailable": 7,
        "cancelled": 130,
    }

    #: The identity the deployment CLI acts as. Local access (the database
    #: credentials) is the real credential; this only names the operator for
    #: scope checks and audit rows.
    CLI_ISSUER = "urn:llm-center:cli"
    CLI_SUBJECT = "llm-center-db"

    def __init__(
        self,
        *,
        out: TextIO | None = None,
        err: TextIO | None = None,
        stdin: TextIO | None = None,
    ) -> None:
        self._out = out or sys.stdout
        self._err = err or sys.stderr
        self._stdin = stdin or sys.stdin

    # --- identity -----------------------------------------------------------

    @classmethod
    def principal(cls) -> Principal:
        """The local operator: every scope, because the deployment granted all."""
        return Principal(
            subject=cls.CLI_SUBJECT,
            scopes=frozenset(Scopes.ALL),
            client_id=cls.CLI_SUBJECT,
            issuer=cls.CLI_ISSUER,
        )

    # --- parser -------------------------------------------------------------

    def add_commands(self, subparsers: Any) -> None:
        """Attach the four management groups to ``llm-center-db``'s subparsers."""
        self.add_provider_commands(subparsers)
        self.add_model_commands(subparsers)
        self.add_key_commands(subparsers)
        self.add_user_commands(subparsers)

    @staticmethod
    def leaf(subparsers: Any, name: str, *, help_text: str) -> argparse.ArgumentParser:
        """One leaf command, always with ``--json``."""
        parser: argparse.ArgumentParser = subparsers.add_parser(name, help=help_text)
        parser.add_argument(
            "--json",
            action="store_true",
            default=False,
            help="emit JSON on stdout",
        )
        return parser

    def add_provider_commands(self, subparsers: Any) -> None:
        provider = subparsers.add_parser("provider", help="manage provider accounts")
        commands = provider.add_subparsers(dest="provider_command", required=True)
        add = self.leaf(commands, "add", help_text="register or update a provider account")
        add.add_argument("--provider", required=True, help="known provider id, e.g. openai")
        add.add_argument("--protocol", default="openai_chat", help="wire protocol name")
        add.add_argument("--display-name", default="")
        add.add_argument("--base-url", required=True)
        add.add_argument(
            "--key-reference",
            required=True,
            help="secret-store reference (env:NAME, kms://...); never the key itself",
        )
        add.add_argument(
            "--key-fingerprint",
            default=None,
            help="fingerprint of the secret; defaults to one derived from the reference",
        )
        add.add_argument("--key-version", required=True)
        add.add_argument("--region", default="")
        listing = self.leaf(commands, "list", help_text="list provider accounts")
        listing.add_argument("--limit", type=int, default=50)
        listing.add_argument("--offset", type=int, default=0)
        for name, help_text in (
            ("show", "show one provider account"),
            ("disable", "disable one provider account"),
            ("delete", "delete one provider account"),
        ):
            leaf = self.leaf(commands, name, help_text=help_text)
            leaf.add_argument("--account-id", type=int, required=True)

    def add_model_commands(self, subparsers: Any) -> None:
        model = subparsers.add_parser("model", help="manage catalog model versions")
        commands = model.add_subparsers(dest="model_command", required=True)
        add = self.leaf(commands, "add", help_text="register or update a model version and price")
        add.add_argument(
            "--from-json",
            required=True,
            metavar="PATH",
            help="ModelUpsertInput JSON document (model descriptor + price); - reads stdin",
        )
        listing = self.leaf(commands, "list", help_text="list stored model versions")
        listing.add_argument(
            "--active-only",
            action="store_true",
            default=False,
            help="hide versions a disable took out of the runtime catalog",
        )
        listing.add_argument("--limit", type=int, default=50)
        listing.add_argument("--offset", type=int, default=0)
        for name, help_text in (
            ("show", "show one model version"),
            ("disable", "disable one model version"),
        ):
            leaf = self.leaf(commands, name, help_text=help_text)
            leaf.add_argument("--model-id", required=True)
            leaf.add_argument("--revision", required=True)

    def add_key_commands(self, subparsers: Any) -> None:
        key = subparsers.add_parser("key", help="manage provider key versions")
        commands = key.add_subparsers(dest="key_command", required=True)
        add = self.leaf(commands, "add", help_text="add a key version (a reference, never the key)")
        add.add_argument("--account-id", type=int, required=True)
        add.add_argument(
            "--key-reference",
            required=True,
            help="secret-store reference (env:NAME, kms://...); never the key itself",
        )
        add.add_argument(
            "--key-fingerprint",
            default=None,
            help="fingerprint of the secret; defaults to one derived from the reference",
        )
        add.add_argument("--key-version", required=True)
        add.add_argument("--weight", type=int, default=100)
        add.add_argument(
            "--no-activate",
            action="store_true",
            default=False,
            help="stage the version as retired instead of rotating to it",
        )
        for name, help_text in (
            ("activate", "make one key version active"),
            ("retire", "take one key version out of service"),
        ):
            leaf = self.leaf(commands, name, help_text=help_text)
            leaf.add_argument("--account-id", type=int, required=True)
            leaf.add_argument("--key-version", required=True)
        listing = self.leaf(commands, "list", help_text="list an account's key versions")
        listing.add_argument("--account-id", type=int, required=True)

    def add_user_commands(self, subparsers: Any) -> None:
        user = subparsers.add_parser("user", help="manage local user identifiers")
        commands = user.add_subparsers(dest="user_command", required=True)
        listing = self.leaf(commands, "list", help_text="list local users")
        listing.add_argument("--status", choices=("active", "disabled"), default=None)
        listing.add_argument("--limit", type=int, default=50)
        listing.add_argument("--offset", type=int, default=0)
        for name, help_text in (
            ("show", "show one local user"),
            ("disable", "disable one local user"),
        ):
            leaf = self.leaf(commands, name, help_text=help_text)
            leaf.add_argument("--user-id", type=int, required=True)

    # --- inputs -------------------------------------------------------------

    @classmethod
    def fingerprint(cls, reference: str) -> str:
        """A stable fingerprint of the *reference*, clearly not of the secret."""
        digest = hashlib.sha256(reference.encode("utf-8")).hexdigest()
        return f"ref:sha256:{digest[:12]}"

    def read_json(self, source: str) -> Any:
        """Parse one JSON document from a path or stdin (``-``)."""
        text = self._stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
        return json.loads(text)

    @classmethod
    def fingerprint_or_default(cls, reference: str, fingerprint: str | None) -> str:
        return fingerprint or cls.fingerprint(reference)

    def resolve(self, args: argparse.Namespace) -> tuple[str, ContractInput]:
        """Map one parsed command to its Action id and typed input."""
        group = str(args.command)
        subcommand = str(getattr(args, f"{group}_command", "") or "")
        if group == "provider":
            return self.resolve_provider(args, subcommand)
        if group == "model":
            return self.resolve_model(args, subcommand)
        if group == "key":
            return self.resolve_key(args, subcommand)
        if group == "user":
            return self.resolve_user(args, subcommand)
        raise ValueError(f"unknown command group: {group}")

    def resolve_provider(
        self, args: argparse.Namespace, subcommand: str
    ) -> tuple[str, ContractInput]:
        if subcommand == "add":
            return "providers.upsert", ProviderAccountInput(
                provider=args.provider,
                protocol=args.protocol,
                display_name=args.display_name,
                base_url=args.base_url,
                key_reference=args.key_reference,
                key_fingerprint=self.fingerprint_or_default(
                    args.key_reference, args.key_fingerprint
                ),
                key_version=args.key_version,
                region=args.region,
            )
        if subcommand == "list":
            return "providers.list", ProviderAccountListInput(limit=args.limit, offset=args.offset)
        if subcommand == "show":
            return "providers.get", ProviderAccountIdInput(account_id=args.account_id)
        if subcommand == "disable":
            return "providers.disable", ProviderAccountIdInput(account_id=args.account_id)
        if subcommand == "delete":
            return "providers.delete", ProviderAccountIdInput(account_id=args.account_id)
        raise ValueError(f"unknown provider command: {subcommand}")

    def resolve_model(self, args: argparse.Namespace, subcommand: str) -> tuple[str, ContractInput]:
        if subcommand == "add":
            document = self.read_json(args.from_json)
            return "models.upsert", ModelUpsertInput.model_validate(document)
        if subcommand == "list":
            return "models.admin.list", ModelVersionListInput(
                include_inactive=not args.active_only,
                limit=args.limit,
                offset=args.offset,
            )
        if subcommand == "show":
            return "models.get", ModelVersionIdInput(model_id=args.model_id, revision=args.revision)
        if subcommand == "disable":
            return "models.disable", ModelVersionIdInput(
                model_id=args.model_id, revision=args.revision
            )
        raise ValueError(f"unknown model command: {subcommand}")

    def resolve_key(self, args: argparse.Namespace, subcommand: str) -> tuple[str, ContractInput]:
        if subcommand == "add":
            return "providers.keys.add", ProviderKeyAddInput(
                account_id=args.account_id,
                key_reference=args.key_reference,
                key_fingerprint=self.fingerprint_or_default(
                    args.key_reference, args.key_fingerprint
                ),
                key_version=args.key_version,
                weight=args.weight,
                activate=not args.no_activate,
            )
        if subcommand == "activate":
            return "providers.keys.activate", ProviderKeyStatusInput(
                account_id=args.account_id, key_version=args.key_version
            )
        if subcommand == "retire":
            return "providers.keys.retire", ProviderKeyStatusInput(
                account_id=args.account_id, key_version=args.key_version
            )
        if subcommand == "list":
            return "providers.keys.list", ProviderKeyListInput(account_id=args.account_id)
        raise ValueError(f"unknown key command: {subcommand}")

    def resolve_user(self, args: argparse.Namespace, subcommand: str) -> tuple[str, ContractInput]:
        if subcommand == "list":
            return "users.list", LocalUserListInput(
                status=args.status, limit=args.limit, offset=args.offset
            )
        if subcommand == "show":
            return "users.get", LocalUserIdInput(user_id=args.user_id)
        if subcommand == "disable":
            return "users.disable", LocalUserIdInput(user_id=args.user_id)
        raise ValueError(f"unknown user command: {subcommand}")

    # --- execution ----------------------------------------------------------

    def application(self, storage: LlmStorageModule) -> LlmCenterApp:
        """The same assembled application REST is served from, without HTTP."""
        return LlmCenterApp.build(config=LlmCenterConfig.from_env(), storage=storage)

    async def run(self, args: argparse.Namespace, storage: LlmStorageModule) -> int:
        """Dispatch one management command and render what the Action returned."""
        as_json = bool(getattr(args, "json", False))
        try:
            action_id, input_value = self.resolve(args)
            app = self.application(storage)
            view = await app.application.dispatch(
                action_id,
                ActionContext(
                    identity=self.principal(),
                    input=input_value,
                    transport={"name": "cli", "cli": {"command": self.command_of(args)}},
                ),
            )
        except AgentplaneError as exc:
            self.write_error(exc, as_json=as_json)
            return self.exit_code(exc)
        except PydanticValidationError as exc:
            self.write_invalid(self.validation_message(exc), as_json=as_json)
            return 2
        except (OSError, ValueError) as exc:
            self.write_invalid(str(exc), as_json=as_json)
            return 2
        self.write_view(view, as_json=as_json)
        return 0

    @staticmethod
    def command_of(args: argparse.Namespace) -> list[str]:
        group = str(args.command)
        subcommand = getattr(args, f"{group}_command", None)
        return [group] if subcommand is None else [group, str(subcommand)]

    @staticmethod
    def validation_message(exc: PydanticValidationError) -> str:
        """Pydantic's messages without the offending input values.

        Input values are exactly what must not be echoed (an operator may have
        pasted a secret where a reference belongs), so only the location and
        the reason are printed.
        """
        parts: list[str] = []
        for error in exc.errors(include_url=False, include_input=False):
            location = ".".join(str(item) for item in error["loc"]) or "<input>"
            parts.append(f"{location}: {error['msg']}")
        return "; ".join(parts)

    def write_invalid(self, message: str, *, as_json: bool) -> None:
        if as_json:
            payload = {"error": {"code": "invalid_request", "message": message}}
            print(json.dumps(payload, ensure_ascii=False), file=self._err)
        else:
            print(f"invalid_request: {message}", file=self._err)

    def write_error(self, exc: AgentplaneError, *, as_json: bool) -> None:
        if as_json:
            print(json.dumps({"error": exc.as_dict()}, ensure_ascii=False), file=self._err)
            return
        message = f"{exc.code}: {exc}"
        if str(exc.code) == "service_unavailable":
            message += " (check LLM_CENTER_DB_* connectivity and that `llm-center-db migrate` ran)"
        print(message, file=self._err)

    def exit_code(self, exc: AgentplaneError) -> int:
        return self.EXIT_CODES.get(str(exc.code), 1)

    # --- rendering ----------------------------------------------------------

    def write_view(self, view: Any, *, as_json: bool) -> None:
        if as_json:
            print(
                json.dumps(view.model_dump(mode="json"), indent=2, ensure_ascii=False),
                file=self._out,
            )
            return
        for line in self.human_lines(view):
            print(line, file=self._out)

    @classmethod
    def human_lines(cls, view: Any) -> list[str]:
        if isinstance(view, ProviderAccountListResponse):
            return cls.account_table(view)
        if isinstance(view, ProviderAccountView):
            return cls.account_lines(view)
        if isinstance(view, ProviderAccountDeleteView):
            return [f"deleted provider account {view.account_id}"]
        if isinstance(view, ProviderKeyVersionList):
            return cls.key_table(view.account_id, view.keys)
        if isinstance(view, ProviderKeyVersionView):
            return cls.key_table(view.account_id, (view,))
        if isinstance(view, ModelVersionListResponse):
            return cls.model_table(view)
        if isinstance(view, ModelVersionView):
            return cls.model_lines(view)
        if isinstance(view, LocalUserListResponse):
            return cls.user_table(view)
        if isinstance(view, LocalUserView):
            return cls.user_lines(view)
        return [str(view)]

    @classmethod
    def table(cls, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
        """A plain aligned table; every cell is stringified once."""
        cells = [[str(value) for value in row] for row in rows]
        widths = [len(header) for header in headers]
        for row in cells:
            widths = [max(width, len(value)) for width, value in zip(widths, row, strict=False)]

        def render(values: Sequence[str]) -> str:
            padded = [value.ljust(width) for value, width in zip(values, widths, strict=False)]
            return "  ".join(padded).rstrip()

        lines = [render(list(headers)), render(["-" * width for width in widths])]
        if not cells:
            lines.append("(no rows)")
            return lines
        lines.extend(render(row) for row in cells)
        return lines

    @classmethod
    def account_table(cls, view: ProviderAccountListResponse) -> list[str]:
        rows = [
            (
                account.id,
                account.provider,
                account.protocol,
                account.display_name or "-",
                "yes" if account.is_active else "no",
                account.key_fingerprint,
                account.key_version,
            )
            for account in view.accounts
        ]
        return [
            f"provider accounts: {view.total}",
            *cls.table(
                ("ID", "PROVIDER", "PROTOCOL", "NAME", "ACTIVE", "FINGERPRINT", "VERSION"),
                rows,
            ),
        ]

    @classmethod
    def account_lines(cls, view: ProviderAccountView) -> list[str]:
        return [
            f"provider account {view.id}",
            f"  provider: {view.provider}",
            f"  protocol: {view.protocol}",
            f"  display name: {view.display_name or '-'}",
            f"  region: {view.region or '-'}",
            f"  base url: {view.base_url}",
            f"  key: {view.key_fingerprint} (version {view.key_version})",
            f"  active: {'yes' if view.is_active else 'no'}",
        ]

    @classmethod
    def key_table(cls, account_id: int, keys: Sequence[ProviderKeyVersionView]) -> list[str]:
        rows = [
            (key.id, key.key_version, key.key_fingerprint, key.status, key.weight) for key in keys
        ]
        return [
            f"key versions of provider account {account_id}",
            *cls.table(("ID", "VERSION", "FINGERPRINT", "STATUS", "WEIGHT"), rows),
        ]

    @classmethod
    def model_table(cls, view: ModelVersionListResponse) -> list[str]:
        rows = [
            (
                version.id,
                version.model.id,
                version.model.provider,
                version.model.revision,
                "yes" if version.is_active else "no",
                version.model.price.version,
            )
            for version in view.versions
        ]
        return [
            f"model versions: {view.total}",
            *cls.table(
                ("ID", "MODEL", "PROVIDER", "REVISION", "ACTIVE", "PRICE"),
                rows,
            ),
        ]

    @classmethod
    def model_lines(cls, view: ModelVersionView) -> list[str]:
        model = view.model
        return [
            f"model version {view.id} (price row {view.price_id})",
            f"  model: {model.id}",
            f"  provider: {model.provider}",
            f"  upstream model: {model.upstream_model}",
            f"  revision: {model.revision}",
            f"  display name: {model.display_name or '-'}",
            f"  active: {'yes' if view.is_active else 'no'}",
            f"  price: {model.price.version} {model.price.currency} "
            f"input={model.price.input_per_million} output={model.price.output_per_million}",
        ]

    @classmethod
    def user_table(cls, view: LocalUserListResponse) -> list[str]:
        rows = [
            (
                user.id,
                user.issuer,
                user.subject,
                user.principal_type,
                user.status,
                user.last_seen_at.isoformat() if user.last_seen_at else "-",
            )
            for user in view.users
        ]
        return [
            f"local users: {view.total}",
            *cls.table(
                ("ID", "ISSUER", "SUBJECT", "TYPE", "STATUS", "LAST SEEN"),
                rows,
            ),
        ]

    @classmethod
    def user_lines(cls, view: LocalUserView) -> list[str]:
        return [
            f"local user {view.id}",
            f"  issuer: {view.issuer}",
            f"  subject: {view.subject}",
            f"  type: {view.principal_type}",
            f"  client: {view.client_id or '-'}",
            f"  status: {view.status}",
            f"  created: {view.created_at.isoformat() if view.created_at else '-'}",
            f"  last seen: {view.last_seen_at.isoformat() if view.last_seen_at else '-'}",
        ]


__all__ = ["CatalogAdminCli"]
