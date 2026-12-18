# src/rhosocial/llm_center/providers/openai/__init__.py

"""OpenAI-compatible wire translation and provider settings.

The sync and async clients live in ``sync.py`` / ``async_.py`` (chat) and
``embeddings_sync.py`` / ``embeddings_async_.py`` (embeddings); importing this
package does not import any track.
"""

from __future__ import annotations

from .codec import OpenAICodec, OpenAIStreamDecoder
from .embeddings_codec import OpenAIEmbeddingsCodec
from .settings import OpenAICompatibleSettings

__all__ = [
    "OpenAICodec",
    "OpenAICompatibleSettings",
    "OpenAIEmbeddingsCodec",
    "OpenAIStreamDecoder",
]
