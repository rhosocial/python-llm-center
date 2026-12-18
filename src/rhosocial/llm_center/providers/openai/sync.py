# src/rhosocial/llm_center/providers/openai/sync.py

"""Synchronous OpenAI-compatible provider over httpx."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx

from ...contracts.errors import UpstreamTimeout, UpstreamUnavailable
from ..base import (
    ProviderCall,
    ProviderDelta,
    ProviderReply,
)
from .codec import OpenAICodec, OpenAIStreamDecoder
from .settings import OpenAICompatibleSettings


class OpenAICompatibleProvider:
    """Sync chat-completions client for any OpenAI-compatible endpoint."""

    def __init__(
        self,
        settings: OpenAICompatibleSettings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = client

    @property
    def settings(self) -> OpenAICompatibleSettings:
        return self._settings

    def endpoint(self) -> str:
        return f"{self._settings.base_url}/chat/completions"

    def request_headers(self) -> dict[str, str]:
        return self._settings.request_headers()

    def ensure_success(self, response: httpx.Response, *, read_body: bool = False) -> None:
        if 200 <= response.status_code < 300:
            return
        if read_body:
            response.read()
        OpenAICodec.raise_for_upstream(response.status_code, response.headers, response.text)

    def complete(self, call: ProviderCall) -> ProviderReply:
        if self._client is not None:
            return self.post_complete(self._client, call)
        with httpx.Client() as client:
            return self.post_complete(client, call)

    def post_complete(self, client: httpx.Client, call: ProviderCall) -> ProviderReply:
        payload = OpenAICodec.build_payload(
            call,
            stream=False,
            stream_usage=False,
            max_tokens_field=self._settings.max_tokens_field,
        )
        try:
            response = client.post(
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
        self.ensure_success(response)
        try:
            data: Any = response.json()
        except ValueError as exc:
            raise UpstreamUnavailable("provider reply is not JSON") from exc
        return OpenAICodec.parse_reply(data)

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
        if self._client is not None:
            yield from self.stream_with(self._client, call)
            return
        with httpx.Client() as client:
            yield from self.stream_with(client, call)

    def stream_with(self, client: httpx.Client, call: ProviderCall) -> Iterator[ProviderDelta]:
        payload = OpenAICodec.build_payload(
            call,
            stream=True,
            stream_usage=self._settings.stream_usage,
            max_tokens_field=self._settings.max_tokens_field,
        )
        decoder = OpenAIStreamDecoder()
        try:
            with client.stream(
                "POST",
                self.endpoint(),
                json=payload,
                headers=self.request_headers(),
                timeout=call.timeout_seconds,
            ) as response:
                self.ensure_success(response, read_body=True)
                for line in response.iter_lines():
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
