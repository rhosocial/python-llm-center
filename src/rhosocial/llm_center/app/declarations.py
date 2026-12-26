# src/rhosocial/llm_center/app/declarations.py

"""The human-readable half of the permission declaration.

Every scope this application defines is declared once here: what holding it lets
a caller do, who should normally hold it, how much damage a mistake can do and
where it is enforced. The enforcement list is derived from the same
``ActionSpec`` table the tools and routes are mounted from, so an action cannot
appear without a declared scope and a declaration cannot name a scope no action
uses.

The machine-readable declaration is ``AppManifest.permissions``; this module
adds the sentences that do not fit in a label. The declaration page renders
both, and ``tests/test_permissions_page.py`` asserts they cover the vocabulary
exactly.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict
from rhosocial.agentplane.actions import ActionSpec

from ..contracts.scopes import Scopes

#: Holders a permission is suggested for, matching the manifest's audiences.
HOLDERS: tuple[str, ...] = ("user", "operator", "agent")
#: Risk bands a permission can carry.
RISKS: tuple[str, ...] = ("low", "medium", "high")


@dataclass(frozen=True)
class ScopeDeclaration:
    """One declared permission: the sentence behind the scope name.

    ``surfaces`` names the Web pages that enforce the scope outside the mounted
    actions (a page action has no tool or route binding, but the scope is still
    checked there).
    """

    scope: str
    allows: str
    holder: str
    risk: str
    surfaces: tuple[str, ...] = ()


class PermissionRow(BaseModel):
    """One row of the declaration page: the sentence plus its enforcement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: str
    allows: str
    holder: str
    risk: str
    enforced_on: tuple[str, ...] = ()
    surfaces: tuple[str, ...] = ()


class PermissionCatalogue:
    """The declared permissions: what each one allows and where it applies."""

    #: Every declared permission, in the vocabulary's order (``Scopes.ALL``).
    DECLARATIONS: ClassVar[dict[str, ScopeDeclaration]] = {
        Scopes.CHAT_INVOKE: ScopeDeclaration(
            scope=Scopes.CHAT_INVOKE,
            allows=(
                "Send chat completions, streamed or not. The call is billed to the "
                "caller, so this is a spending permission."
            ),
            holder="user",
            risk="medium",
            surfaces=("/playground", "/playground/simulate"),
        ),
        Scopes.EMBEDDINGS_INVOKE: ScopeDeclaration(
            scope=Scopes.EMBEDDINGS_INVOKE,
            allows="Embed batches of text. Billed per input token, like chat.",
            holder="user",
            risk="medium",
        ),
        Scopes.MODELS_READ: ScopeDeclaration(
            scope=Scopes.MODELS_READ,
            allows="Read the model catalog: ids, capabilities, context windows and prices.",
            holder="user",
            risk="low",
            surfaces=("/models",),
        ),
        Scopes.PROVIDERS_READ: ScopeDeclaration(
            scope=Scopes.PROVIDERS_READ,
            allows=(
                "Read the registered provider accounts: endpoints, key references, "
                "fingerprints and versions."
            ),
            holder="operator",
            risk="low",
            surfaces=("/admin/providers",),
        ),
        Scopes.PROVIDERS_ADMIN: ScopeDeclaration(
            scope=Scopes.PROVIDERS_ADMIN,
            allows=(
                "Register, disable or delete provider accounts and their key versions, "
                "including rotating an account's active key."
            ),
            holder="operator",
            risk="high",
        ),
        Scopes.MODELS_ADMIN: ScopeDeclaration(
            scope=Scopes.MODELS_ADMIN,
            allows=(
                "Register model versions and prices. This changes what every caller is "
                "served and what that call costs."
            ),
            holder="operator",
            risk="high",
        ),
        Scopes.USAGE_READ: ScopeDeclaration(
            scope=Scopes.USAGE_READ,
            allows=(
                "Read usage, cost and quota summaries and other principals' request "
                "metadata. It reads no retained content."
            ),
            holder="operator",
            risk="medium",
            surfaces=("/requests", "/admin/usage"),
        ),
        Scopes.QUOTA_ADMIN: ScopeDeclaration(
            scope=Scopes.QUOTA_ADMIN,
            allows=(
                "Set token limits per principal. A wrong limit either refuses service "
                "or over-admits spend."
            ),
            holder="operator",
            risk="high",
        ),
        Scopes.CONTENT_READ: ScopeDeclaration(
            scope=Scopes.CONTENT_READ,
            allows=(
                "Read this principal's retained prompt/response content, which needs a "
                "fresh sign-in (step-up) and is audited on every read."
            ),
            holder="user",
            risk="high",
            surfaces=("/admin/content/{request_id}",),
        ),
        Scopes.CONTENT_ADMIN: ScopeDeclaration(
            scope=Scopes.CONTENT_ADMIN,
            allows="Read any principal's retained content. Every read is audited.",
            holder="operator",
            risk="high",
            surfaces=("/admin/content/{request_id}",),
        ),
        Scopes.METRICS_READ: ScopeDeclaration(
            scope=Scopes.METRICS_READ,
            allows=(
                "Read the operational metrics snapshot. It counts requests and errors, "
                "never content or credentials."
            ),
            holder="operator",
            risk="low",
            surfaces=("/metrics",),
        ),
        Scopes.EVALS_ADMIN: ScopeDeclaration(
            scope=Scopes.EVALS_ADMIN,
            allows="Record one evaluation score against a served request.",
            holder="user",
            risk="low",
        ),
        Scopes.EVALS_READ: ScopeDeclaration(
            scope=Scopes.EVALS_READ,
            allows="Read evaluation aggregates by metric and source.",
            holder="operator",
            risk="low",
        ),
    }

    @classmethod
    def declarations(cls) -> tuple[ScopeDeclaration, ...]:
        """Every declaration, in the vocabulary's order."""
        return tuple(cls.DECLARATIONS[scope] for scope in Scopes.ALL)

    @classmethod
    def declaration(cls, scope: str) -> ScopeDeclaration | None:
        """One scope's declaration, or ``None`` for an unknown scope."""
        return cls.DECLARATIONS.get(scope)

    @classmethod
    def markers(cls, spec: ActionSpec) -> tuple[str, ...]:
        """Where one action enforces its scopes: tools, routes or its id."""
        names: list[str] = []
        if spec.mcp is not None and "mcp" in spec.surfaces:
            names.append(spec.mcp.tool)
        if spec.rest is not None and "rest" in spec.surfaces:
            names.append(f"{spec.rest.method} {spec.rest.path}")
        if spec.cli is not None and "cli" in spec.surfaces:
            names.append("cli " + " ".join(spec.cli.command))
        return tuple(names) or (spec.id,)

    @classmethod
    def enforcement(cls, specs: Iterable[ActionSpec]) -> dict[str, tuple[str, ...]]:
        """The enforcement points of each scope, derived from the mounted specs."""
        found: dict[str, list[str]] = {}
        for spec in specs:
            for scope in spec.scopes:
                found.setdefault(scope, []).extend(cls.markers(spec))
        return {scope: tuple(sorted(set(names))) for scope, names in found.items()}

    @classmethod
    def rows(cls, specs: Iterable[ActionSpec]) -> tuple[PermissionRow, ...]:
        """The rows the declaration page renders, in the vocabulary's order."""
        enforcement = cls.enforcement(specs)
        return tuple(
            PermissionRow(
                scope=item.scope,
                allows=item.allows,
                holder=item.holder,
                risk=item.risk,
                enforced_on=enforcement.get(item.scope, ()),
                surfaces=item.surfaces,
            )
            for item in cls.declarations()
        )


__all__ = [
    "HOLDERS",
    "RISKS",
    "PermissionCatalogue",
    "PermissionRow",
    "ScopeDeclaration",
]
