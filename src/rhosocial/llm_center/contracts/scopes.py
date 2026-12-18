# src/rhosocial/llm_center/contracts/scopes.py

"""The permission vocabulary this application declares."""

from __future__ import annotations


class Scopes:
    """Stable ``<app>.<resource>:<action>`` permissions of the LLM center."""

    APP_ID = "llm"
    CHAT_INVOKE = "llm.chat:invoke"
    EMBEDDINGS_INVOKE = "llm.embeddings:invoke"
    MODELS_READ = "llm.models:read"
    PROVIDERS_ADMIN = "llm.providers:admin"
    MODELS_ADMIN = "llm.models:admin"
    USAGE_READ = "llm.usage:read"
    CONTENT_READ = "llm.content:read"
    CONTENT_ADMIN = "llm.content:admin"
    EVALS_ADMIN = "llm.evals:admin"
    EVALS_READ = "llm.evals:read"

    ALL = (
        CHAT_INVOKE,
        EMBEDDINGS_INVOKE,
        MODELS_READ,
        PROVIDERS_ADMIN,
        MODELS_ADMIN,
        USAGE_READ,
        CONTENT_READ,
        CONTENT_ADMIN,
        EVALS_ADMIN,
        EVALS_READ,
    )
