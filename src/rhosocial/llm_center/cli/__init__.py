# src/rhosocial/llm_center/cli/__init__.py

"""Lightweight standalone CLI (no database, no center auth path)."""

from __future__ import annotations

from .lightweight import LightweightCli

__all__ = ["LightweightCli"]
