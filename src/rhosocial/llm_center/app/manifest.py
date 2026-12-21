# src/rhosocial/llm_center/app/manifest.py

"""The application manifest published at ``/.well-known/agent-app.json``.

The manifest is the exposure contract, not prose: its surfaces come from the
actions actually mounted (plus the optional Web shell) and its permissions are
the scopes this application can enforce. ``ManifestDoctor`` cross-checks the
two directions so a declared-but-absent surface cannot go unnoticed.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict
from rhosocial.agentplane.actions import ActionSpec
from rhosocial.agentplane.registry import (
    AppManifest,
    AppVersion,
    OwnerDescriptor,
    PermissionDescriptor,
)

from .. import __version__
from ..contracts.delegation import DelegatedScopePolicy
from ..contracts.identity import LOCAL_IDENTITY_ISSUER
from ..contracts.scopes import Scopes
from .config import LlmCenterConfig


class DoctorCheck(BaseModel):
    """One manifest/config consistency check, as data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    ok: bool
    detail: str = ""


class DoctorReport(BaseModel):
    """The outcome of every consistency check; never an exception."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checks: tuple[DoctorCheck, ...] = ()

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 2

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [check.model_dump() for check in self.checks],
        }


class LlmCenterManifest:
    """Build the center's manifest from deployment configuration."""

    PATH = "/.well-known/agent-app.json"
    NAME = "LLM Center"
    SOURCE = "https://github.com/rhosocial/python-llm-center"
    LICENSE = "Apache-2.0"
    LANGUAGES = ("en", "zh-CN", "ar", "fr", "ru", "es")
    DEFAULT_LANGUAGE = "en"

    @classmethod
    def permission_labels(cls) -> dict[str, str]:
        """One English label per scope this application can enforce."""
        return {
            Scopes.CHAT_INVOKE: "Invoke chat completions",
            Scopes.EMBEDDINGS_INVOKE: "Invoke embeddings",
            Scopes.MODELS_READ: "Read the model catalog",
            Scopes.PROVIDERS_READ: "Read provider accounts and the known catalog",
            Scopes.PROVIDERS_ADMIN: "Manage provider accounts",
            Scopes.MODELS_ADMIN: "Manage the model catalog and prices",
            Scopes.USAGE_READ: "Read usage, cost and quota-policy summaries",
            Scopes.QUOTA_ADMIN: "Manage quota policies",
            Scopes.CONTENT_READ: "Read own retained content",
            Scopes.CONTENT_ADMIN: "Read any principal's retained content",
            Scopes.METRICS_READ: "Read operational metrics",
            Scopes.EVALS_ADMIN: "Record evaluation scores",
            Scopes.EVALS_READ: "Read evaluation summaries",
            Scopes.DELEGATED_CREATE: "Issue, list and revoke delegated access links",
        }

    @classmethod
    def permissions(cls) -> tuple[PermissionDescriptor, ...]:
        """Every declared scope with its label; a missing label drops nothing silently."""
        labels = cls.permission_labels()
        missing = [scope for scope in Scopes.ALL if scope not in labels]
        if missing:
            raise ValueError(f"manifest labels missing for: {missing}")
        return tuple(
            PermissionDescriptor(name=scope, label={"en": labels[scope]}) for scope in Scopes.ALL
        )

    @classmethod
    def surfaces(
        cls,
        config: LlmCenterConfig,
        specs: Iterable[ActionSpec],
    ) -> tuple[str, ...]:
        """The surfaces actually mounted: the actions' own plus the Web shell."""
        names = {surface for spec in specs for surface in spec.surfaces}
        if config.web_enabled:
            names.add("web")
        return tuple(sorted(names))

    @classmethod
    def identity_descriptor(cls, config: LlmCenterConfig) -> dict[str, Any]:
        """The identity binding of this deployment, one system per manifest.

        ``agentplane`` keeps the Keycloak audience and both principal types;
        ``local`` names its fixed issuer and has no OAuth audience to declare
        (the local identity application is not an authorization server).
        """
        if config.identity_system == "local":
            return {
                "system": "local",
                "issuer": LOCAL_IDENTITY_ISSUER,
                "principal_types": ["user"],
            }
        return {
            "system": "agentplane",
            "audience": config.keycloak_audience,
            "principal_types": ["user", "service"],
        }

    @classmethod
    def build(
        cls,
        config: LlmCenterConfig,
        specs: Iterable[ActionSpec] | None = None,
    ) -> AppManifest:
        entry_points: dict[str, str] = {}
        health: dict[str, str] = {}
        if config.public_base_url:
            base = config.public_base_url
            entry_points = {
                "rest": f"{base}/v1",
                "mcp": f"{base}/mcp",
                "manifest": f"{base}{cls.PATH}",
            }
            health = {
                "live": f"{base}/livez",
                "ready": f"{base}/readyz",
            }
            if config.web_enabled:
                entry_points["web"] = f"{base}/"
        if specs is not None:
            surfaces = cls.surfaces(config, specs)
        else:
            names = {"rest", "mcp", "cli"}
            if config.web_enabled:
                names.add("web")
            surfaces = tuple(sorted(names))
        return AppManifest(
            app_id=Scopes.APP_ID,
            name=config.name,
            version=AppVersion.parse(__version__),
            languages=cls.LANGUAGES,
            default_language=cls.DEFAULT_LANGUAGE,
            source=cls.SOURCE,
            license=cls.LICENSE,
            owner=OwnerDescriptor(name="Rho Social", contact="dev@rhosocial.org"),
            entry_points=entry_points,
            health=health,
            identity=cls.identity_descriptor(config),
            permissions=cls.permissions(),
            capabilities={
                "surfaces": list(surfaces),
                "streaming": {"rest": "sse"},
                "quota": {
                    "window_kind": config.quota_window_kind,
                    "enforced": config.quota_policy().enabled,
                    "policy_resolution": "most_specific",
                },
                "content_retention": {
                    "mode": config.content_retention,
                    "replay": config.content_policy().enabled,
                },
                "chat": {
                    "content_parts": ["text"],
                    "tools": True,
                    "finish_reasons": [
                        "stop",
                        "length",
                        "tool_calls",
                        "content_filter",
                        "cancelled",
                        "error",
                    ],
                },
                "embeddings": {
                    "wire": "openai-compatible",
                    "usage": "input-only",
                    "models": [
                        descriptor.id
                        for descriptor in config.catalog().models
                        if descriptor.capabilities.embeddings
                    ],
                },
                "rerank": {
                    # No standard wire protocol exists yet, so no adapter ships.
                    "wire": None,
                    "provider_required": True,
                    "models": [
                        descriptor.id
                        for descriptor in config.catalog().models
                        if descriptor.capabilities.rerank
                    ],
                },
                "evaluation_scores": {"storage": "llm_eval_scores"},
                "request_attempts": {"storage": "llm_request_attempts"},
                "delegated_access": {
                    "token": "one-time",
                    "stored": "sha256",
                    "channels": ["web", "rest", "mcp"],
                    "scopes": sorted(DelegatedScopePolicy.ALLOWED),
                    "content_scopes": False,
                },
            },
        )


class ManifestDoctor:
    """Cross-checks the published manifest against what is mounted."""

    @classmethod
    def check(
        cls,
        config: LlmCenterConfig,
        manifest: AppManifest,
        specs: Iterable[ActionSpec],
    ) -> DoctorReport:
        """Run every consistency check and return them as data."""
        spec_list = tuple(specs)
        return DoctorReport(
            checks=(
                cls.app_id_check(manifest),
                cls.permission_check(manifest),
                cls.action_scope_check(manifest, spec_list),
                cls.surface_check(config, manifest, spec_list),
                cls.entry_point_check(config, manifest),
                cls.language_check(manifest),
            )
        )

    @staticmethod
    def app_id_check(manifest: AppManifest) -> DoctorCheck:
        return DoctorCheck(
            name="app_id",
            ok=manifest.app_id == Scopes.APP_ID,
            detail=manifest.app_id,
        )

    @staticmethod
    def permission_check(manifest: AppManifest) -> DoctorCheck:
        declared = {permission.name for permission in manifest.permissions}
        expected = set(Scopes.ALL)
        missing = sorted(expected - declared)
        extra = sorted(declared - expected)
        ok = not missing and not extra
        detail = "" if ok else f"missing={missing} extra={extra}"
        return DoctorCheck(name="permissions_complete", ok=ok, detail=detail)

    @staticmethod
    def action_scope_check(
        manifest: AppManifest,
        specs: tuple[ActionSpec, ...],
    ) -> DoctorCheck:
        declared = {permission.name for permission in manifest.permissions}
        used = {scope for spec in specs for scope in spec.scopes}
        unknown = sorted(used - declared)
        return DoctorCheck(
            name="action_scopes_declared",
            ok=not unknown,
            detail=f"undeclared={unknown}" if unknown else f"{len(used)} scopes used",
        )

    @staticmethod
    def surface_check(
        config: LlmCenterConfig,
        manifest: AppManifest,
        specs: tuple[ActionSpec, ...],
    ) -> DoctorCheck:
        declared = set(manifest.capabilities.get("surfaces", ()))
        expected = set(LlmCenterManifest.surfaces(config, specs))
        ok = declared == expected
        return DoctorCheck(
            name="surfaces",
            ok=ok,
            detail="" if ok else f"declared={sorted(declared)} mounted={sorted(expected)}",
        )

    @staticmethod
    def entry_point_check(config: LlmCenterConfig, manifest: AppManifest) -> DoctorCheck:
        has_base = bool(config.public_base_url)
        entries = dict(manifest.entry_points)
        health = dict(manifest.health)
        problems: list[str] = []
        if bool(entries) != has_base:
            problems.append("entry_points presence")
        if bool(health) != has_base:
            problems.append("health presence")
        if has_base:
            base = config.public_base_url or ""
            outside = [url for url in {**entries, **health}.values() if not url.startswith(base)]
            if outside:
                problems.append(f"outside the public base URL: {outside}")
        if ("web" in entries) != config.web_enabled:
            problems.append("web entry point")
        return DoctorCheck(
            name="entry_points",
            ok=not problems,
            detail=", ".join(problems),
        )

    @staticmethod
    def language_check(manifest: AppManifest) -> DoctorCheck:
        languages = tuple(manifest.languages)
        ok = manifest.default_language in languages and "en" in languages
        return DoctorCheck(
            name="languages",
            ok=ok,
            detail=f"default={manifest.default_language} declared={list(languages)}",
        )
