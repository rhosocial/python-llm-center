# src/rhosocial/llm_center/providers/openai/__init__.py

"""OpenAI-compatible wire translation and provider settings.

The sync and async clients live in ``sync.py`` and ``async_.py``; importing
this package does not import either track.
"""

from __future__ import annotations

from .codec import OpenAICodec, OpenAIStreamDecoder
from .settings import OpenAICompatibleSettings

__all__ = ["OpenAICodec", "OpenAICompatibleSettings", "OpenAIStreamDecoder"]
