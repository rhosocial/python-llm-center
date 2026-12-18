# src/rhosocial/llm_center/app/manifest.py

"""The application manifest published at ``/.well-known/agent-app.json``."""

from __future__ import annotations

from rhosocial.agentplane.registry import (
    AppManifest,
    AppVersion,
    OwnerDescriptor,
    PermissionDescriptor,
)

from .. import __version__
from ..contracts.delegation import DelegatedScopePolicy
from ..contracts.scopes import Scopes
from .config import LlmCenterConfig


class LlmCenterManifest:
    """Build the center's manifest from deployment configuration."""

    PATH = "/.well-known/agent-app.json"
    NAME = "LLM Center"
    SOURCE = "https://github.com/rhosocial/python-llm-center"
    LICENSE = "Apache-2.0"
    LANGUAGES = ("en", "zh-CN", "ar", "fr", "ru", "es")
    DEFAULT_LANGUAGE = "en"

    @classmethod
    def build(cls, config: LlmCenterConfig) -> AppManifest:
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
            identity={
                "audience": config.keycloak_audience,
                "principal_types": ["user", "service"],
            },
            permissions=(
                PermissionDescriptor(
                    name=Scopes.CHAT_INVOKE,
                    label={"en": "Invoke chat completions"},
                ),
                PermissionDescriptor(
                    name=Scopes.EMBEDDINGS_INVOKE,
                    label={"en": "Invoke embeddings"},
                ),
                PermissionDescriptor(
                    name=Scopes.MODELS_READ,
                    label={"en": "Read the model catalog"},
                ),
                PermissionDescriptor(
                    name=Scopes.PROVIDERS_READ,
                    label={"en": "Read provider accounts and the known catalog"},
                ),
                PermissionDescriptor(
                    name=Scopes.PROVIDERS_ADMIN,
                    label={"en": "Manage provider accounts"},
                ),
                PermissionDescriptor(
                    name=Scopes.MODELS_ADMIN,
                    label={"en": "Manage the model catalog and prices"},
                ),
                PermissionDescriptor(
                    name=Scopes.USAGE_READ,
                    label={"en": "Read usage, cost and quota-policy summaries"},
                ),
                PermissionDescriptor(
                    name=Scopes.QUOTA_ADMIN,
                    label={"en": "Manage quota policies"},
                ),
                PermissionDescriptor(
                    name=Scopes.CONTENT_READ,
                    label={"en": "Read own retained content"},
                ),
                PermissionDescriptor(
                    name=Scopes.CONTENT_ADMIN,
                    label={"en": "Read any principal's retained content"},
                ),
                PermissionDescriptor(
                    name=Scopes.METRICS_READ,
                    label={"en": "Read operational metrics"},
                ),
                PermissionDescriptor(
                    name=Scopes.EVALS_ADMIN,
                    label={"en": "Record evaluation scores"},
                ),
                PermissionDescriptor(
                    name=Scopes.EVALS_READ,
                    label={"en": "Read evaluation summaries"},
                ),
                PermissionDescriptor(
                    name=Scopes.DELEGATED_CREATE,
                    label={"en": "Issue, list and revoke delegated access links"},
                ),
            ),
            capabilities={
                "surfaces": ["rest", "mcp", "cli"] + (["web"] if config.web_enabled else []),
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
                "delegated_access": {
                    "token": "one-time",
                    "stored": "sha256",
                    "channels": ["web", "rest", "mcp"],
                    "scopes": sorted(DelegatedScopePolicy.ALLOWED),
                    "content_scopes": False,
                },
            },
        )
