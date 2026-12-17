# src/rhosocial/llm_center/contracts/scopes.py

"""The permission vocabulary this application declares."""

from __future__ import annotations


class Scopes:
    """Stable ``<app>.<resource>:<action>`` permissions of the LLM center."""

    APP_ID = "llm"
    CHAT_INVOKE = "llm.chat:invoke"
    MODELS_READ = "llm.models:read"

    ALL = (CHAT_INVOKE, MODELS_READ)
