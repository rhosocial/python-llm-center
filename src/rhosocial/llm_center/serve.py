# src/rhosocial/llm_center/serve.py

"""Zero-argument deployment factories for the two llm-center surfaces.

``create_app`` is the REST/SSE/Web application; ``create_mcp_asgi`` is the MCP
transport. They are separate ASGI applications because the MCP surface's RFC
9728 discovery document has to live at the origin root
(``/.well-known/oauth-protected-resource``), which a deployment that mounts the
REST routes below a prefix cannot provide.

Both factories read the canonical ``LLM_CENTER_*`` identity block once and
assemble the same application object graph, so the MCP transport verifies
bearer tokens through exactly the verifier REST uses. This module is the entry
point: a deployment runs it under ``uvicorn --factory`` or imports it directly.

No database pool is opened here. The center serves chat, models and embeddings
without operational storage, and the administration tools answer 503 exactly as
they do on REST when a deployment supplies none; a launcher that owns a pool
builds the app itself and hands storage to ``LlmCenterApp.build``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI

from .app.application import LlmCenterApp
from .app.config import LlmCenterConfig

__all__ = ["Deployment", "create_app", "create_mcp_asgi"]


class Deployment:
    """One llm-center process, assembled from the deployment environment."""

    def __init__(self, center: LlmCenterApp) -> None:
        self._center = center

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Deployment:
        """Read the configuration once and build the application."""
        source = os.environ if env is None else env
        return cls(LlmCenterApp.build(config=LlmCenterConfig.from_env(source)))

    @property
    def center(self) -> LlmCenterApp:
        return self._center

    def rest_app(self) -> FastAPI:
        """The REST/SSE/probes/manifest/Web application."""
        return self._center.fastapi()

    def mcp_asgi(self) -> Any:
        """The MCP ASGI transport, authenticated by the selected identity system."""
        return self._center.mcp_asgi_app()


def create_app() -> FastAPI:
    """The REST application, for ``uvicorn rhosocial.llm_center.serve:create_app``."""
    return Deployment.from_env().rest_app()


def create_mcp_asgi() -> Any:
    """The MCP ASGI transport, served at the origin root.

    A deployment runs it with
    ``uvicorn rhosocial.llm_center.serve:create_mcp_asgi --factory``; the
    protected-resource metadata then answers at
    ``/.well-known/oauth-protected-resource``.
    """
    return Deployment.from_env().mcp_asgi()
