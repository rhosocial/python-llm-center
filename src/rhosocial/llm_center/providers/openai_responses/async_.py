# src/rhosocial/llm_center/providers/openai_responses/async_.py

"""Asynchronous OpenAI Responses API provider over httpx.

The account settings are the shared OpenAI-compatible ones; ``stream_usage``
does not apply because Responses streams always report usage in the terminal
``response.completed`` event.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ...contracts.errors import UpstreamTimeout, UpstreamUnavailable
from ..base import ProviderCall, ProviderDelta, ProviderReply
from ..openai.settings import OpenAICompatibleSettings
from .codec import ResponsesCodec, ResponsesStreamDecoder


class AsyncOpenAIResponsesProvider:
    """Async Responses API client for an OpenAI-compatible endpoint."""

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
        return f"{self._settings.base_url}/responses"

    def request_headers(self) -> dict[str, str]:
        secret = self._settings.api_key.get_secret_value()
        if not secret:
            return {}
        return {"Authorization": f"Bearer {secret}"}

    async def ensure_success(
        self,
        response: httpx.Response,
        *,
        read_body: bool = False,
    ) -> None:
        if 200 <= response.status_code < 300:
            return
        if read_body:
            await response.aread()
        ResponsesCodec.raise_for_upstream(response.status_code, response.headers, response.text)

    async def complete(self, call: ProviderCall) -> ProviderReply:
        if self._client is not None:
            return await self.post_complete(self._client, call)
        async with httpx.AsyncClient() as client:
            return await self.post_complete(client, call)

    async def post_complete(
        self,
        client: httpx.AsyncClient,
        call: ProviderCall,
    ) -> ProviderReply:
        payload = ResponsesCodec.build_payload(call, stream=False)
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
            raise UpstreamUnavailable("provider reply is not JSON") from exc
        return ResponsesCodec.parse_reply(data)

    async def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        if self._client is not None:
            async for delta in self.stream_with(self._client, call):
                yield delta
            return
        async with httpx.AsyncClient() as client:
            async for delta in self.stream_with(client, call):
                yield delta

    async def stream_with(
        self,
        client: httpx.AsyncClient,
        call: ProviderCall,
    ) -> AsyncIterator[ProviderDelta]:
        payload = ResponsesCodec.build_payload(call, stream=True)
        decoder = ResponsesStreamDecoder()
        started_at = time.monotonic()
        try:
            async with client.stream(
                "POST",
                self.endpoint(),
                json=payload,
                headers=self.request_headers(),
                timeout=call.timeout_seconds,
            ) as response:
                await self.ensure_success(response, read_body=True)
                lines = response.aiter_lines()
                while True:
                    remaining = call.timeout_seconds - (time.monotonic() - started_at)
                    if remaining <= 0:
                        raise UpstreamTimeout(
                            "provider stream timed out",
                            details={"timeout_seconds": call.timeout_seconds},
                        )
                    try:
                        line = await asyncio.wait_for(anext(lines), timeout=remaining)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError as exc:
                        raise UpstreamTimeout(
                            "provider stream timed out",
                            details={"timeout_seconds": call.timeout_seconds},
                        ) from exc
                    for delta in decoder.feed_sse_line(line):
                        yield delta
                    if decoder.done:
                        break
                for delta in decoder.finish():
                    yield delta
        except httpx.TimeoutException as exc:
            raise UpstreamTimeout(
                "provider stream timed out",
                details={"timeout_seconds": call.timeout_seconds},
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamUnavailable(
                "provider transport error",
                details={"error": type(exc).__name__},
            ) from exc
