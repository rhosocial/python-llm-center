# src/rhosocial/llm_center/providers/openai/embeddings_async_.py

"""Asynchronous OpenAI-compatible embeddings provider over httpx."""

from __future__ import annotations

from typing import Any

import httpx

from ...contracts.errors import UpstreamTimeout, UpstreamUnavailable
from ..base import EmbeddingsProviderCall, EmbeddingsProviderReply
from .codec import OpenAICodec
from .embeddings_codec import OpenAIEmbeddingsCodec
from .settings import OpenAICompatibleSettings


class AsyncOpenAICompatibleEmbeddingsProvider:
    """Async ``/embeddings`` client for any OpenAI-compatible endpoint."""

    def __init__(
        self,
        settings: OpenAICompatibleSettings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._client = client

    @property
    def settings(self) -> OpenAICompatibleSettings:
        return self._settings

    def endpoint(self) -> str:
        return f"{self._settings.base_url}/embeddings"

    def request_headers(self) -> dict[str, str]:
        return self._settings.authorization_headers()

    async def ensure_success(self, response: httpx.Response) -> None:
        if 200 <= response.status_code < 300:
            return
        OpenAICodec.raise_for_upstream(response.status_code, response.headers, response.text)

    async def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply:
        if self._client is not None:
            return await self.post_embed(self._client, call)
        async with httpx.AsyncClient() as client:
            return await self.post_embed(client, call)

    async def post_embed(
        self,
        client: httpx.AsyncClient,
        call: EmbeddingsProviderCall,
    ) -> EmbeddingsProviderReply:
        payload = OpenAIEmbeddingsCodec.build_payload(call)
        try:
            response = await client.post(
                self.endpoint(),
                json=payload,
                headers=self.request_headers(),
                timeout=call.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise UpstreamTimeout(
                "provider request timed out",
                details={"timeout_seconds": call.timeout_seconds},
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailable(
                "provider transport error",
                details={"error": type(exc).__name__},
            ) from exc
        await self.ensure_success(response)
        try:
            data: Any = response.json()
        except ValueError as exc:
            raise UpstreamUnavailable("provider embeddings reply is not JSON") from exc
        return OpenAIEmbeddingsCodec.parse_reply(data)
