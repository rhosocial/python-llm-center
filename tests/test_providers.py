# tests/test_providers.py

"""OpenAI-compatible sync/async provider transport tests over httpx.MockTransport."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from rhosocial.llm_center.contracts.errors import (
    ContentFiltered,
    UpstreamRateLimited,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from rhosocial.llm_center.contracts.models import (
    ChatRequest,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)
from rhosocial.llm_center.providers.openai.async_ import AsyncOpenAICompatibleProvider
from rhosocial.llm_center.providers.openai.settings import OpenAICompatibleSettings
from rhosocial.llm_center.providers.openai.sync import OpenAICompatibleProvider

DESCRIPTOR = ModelDescriptor(
    id="default",
    provider="openai-compatible",
    upstream_model="upstream-chat",
    revision="1",
    capabilities=ModelCapabilities(tool_calling=True),
    price=ModelPrice(
        version="v1",
        currency="USD",
        input_per_million=Decimal("1"),
        output_per_million=Decimal("2"),
    ),
)

SSE_BODY = (
    'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
    "data: [DONE]\n\n"
)

TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhf"
    "DwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def make_call(stream: bool = False) -> ProviderCall:
    request = ChatRequest.from_protocol_data(
        {
            "stream": stream,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }
    )
    return ProviderCall(request=request, model=DESCRIPTOR, timeout_seconds=5.0)


def settings() -> OpenAICompatibleSettings:
    return OpenAICompatibleSettings(
        base_url="https://provider.example/v1/",
        api_key=SecretStr("sk-test"),
    )


def completion_body() -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }


def test_settings_validation_and_secret_redaction() -> None:
    resolved = settings()
    assert resolved.base_url == "https://provider.example/v1"
    assert resolved.has_api_key() is True
    assert "sk-test" not in repr(resolved)
    assert "sk-test" not in resolved.model_dump_json()
    assert OpenAICompatibleSettings(base_url="https://x.example").has_api_key() is False
    with pytest.raises(ValueError):
        OpenAICompatibleSettings(base_url="ftp://x.example")

    attributed = OpenAICompatibleSettings(
        base_url="https://provider.example/v1",
        api_key=SecretStr("sk-test"),
        app_name="LLM Center",
        app_url="https://llm.example/",
    )
    assert attributed.request_headers() == {
        "Authorization": "Bearer sk-test",
        "X-Title": "LLM Center",
        "HTTP-Referer": "https://llm.example",
    }
    assert resolved.request_headers() == {"Authorization": "Bearer sk-test"}
    with pytest.raises(ValueError):
        OpenAICompatibleSettings(base_url="https://x.example", app_url="ftp://x.example")
    with pytest.raises(ValueError):
        OpenAICompatibleSettings(
            base_url="https://x.example",
            max_tokens_field="max_output_tokens",
        )


def test_azure_style_settings_headers_and_endpoint() -> None:
    azure = OpenAICompatibleSettings(
        base_url="https://resource.openai.azure.com/openai/deployments/dep",
        api_key=SecretStr("azure-key"),
        auth_style="api_key_header",
        api_version="2024-10-21",
    )
    assert azure.request_headers() == {"api-key": "azure-key"}
    assert azure.endpoint("chat/completions") == (
        "https://resource.openai.azure.com/openai/deployments/dep/chat/completions"
        "?api-version=2024-10-21"
    )
    assert azure.endpoint("/embeddings") == (
        "https://resource.openai.azure.com/openai/deployments/dep/embeddings"
        "?api-version=2024-10-21"
    )
    # Without an api version the endpoint is unchanged.
    assert settings().endpoint("chat/completions") == (
        "https://provider.example/v1/chat/completions"
    )
    with pytest.raises(ValueError):
        OpenAICompatibleSettings(base_url="https://x.example", auth_style="basic")


def test_sync_complete_azure_header_and_api_version() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("api-key")
        captured["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json=completion_body())

    azure = OpenAICompatibleSettings(
        base_url="https://resource.openai.azure.com/openai/deployments/dep",
        api_key=SecretStr("azure-key"),
        auth_style="api_key_header",
        api_version="2024-10-21",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        OpenAICompatibleProvider(azure, client=client).complete(make_call())

    assert captured["url"] == (
        "https://resource.openai.azure.com/openai/deployments/dep/chat/completions"
        "?api-version=2024-10-21"
    )
    assert captured["api_key"] == "azure-key"
    assert captured["authorization"] is None


def test_sync_provider_uses_the_configured_max_tokens_field() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=completion_body())

    legacy = OpenAICompatibleSettings(
        base_url="https://provider.example/v1",
        api_key=SecretStr("sk-test"),
        max_tokens_field="max_tokens",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        OpenAICompatibleProvider(legacy, client=client).complete(make_call())

    assert captured["payload"]["max_tokens"] == 1024
    assert "max_completion_tokens" not in captured["payload"]


def test_sync_complete_request_and_reply() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=completion_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        reply = provider.complete(make_call())

    assert captured["url"] == "https://provider.example/v1/chat/completions"
    assert captured["method"] == "POST"
    assert captured["authorization"] == "Bearer sk-test"
    assert captured["payload"]["model"] == "upstream-chat"
    assert captured["payload"]["max_completion_tokens"] == 1024
    assert captured["payload"]["stream"] is False
    assert "stream_options" not in captured["payload"]
    assert isinstance(reply, ProviderReply)
    assert reply.message.content[0].text == "hello"
    assert reply.usage is not None
    assert reply.usage.input_tokens == 3


def test_sync_provider_sends_attribution_headers() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(200, json=completion_body())

    attributed = OpenAICompatibleSettings(
        base_url="https://provider.example/v1",
        api_key=SecretStr("sk-test"),
        app_name="python-llm-center",
        app_url="https://github.com/rhosocial/python-llm-center",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        OpenAICompatibleProvider(attributed, client=client).complete(make_call())

    assert captured["x-title"] == "python-llm-center"
    assert captured["http-referer"] == "https://github.com/rhosocial/python-llm-center"


def test_sync_stream_decodes_sse() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=SSE_BODY.encode(),
            headers={"content-type": "text/event-stream"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        deltas = list(provider.stream(make_call(stream=True)))

    assert captured["payload"]["stream"] is True
    assert captured["payload"]["stream_options"] == {"include_usage": True}
    text = [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)]
    assert text == ["Hel", "lo"]
    final = deltas[-1]
    assert isinstance(final, ProviderFinished)
    assert final.finish_reason == "stop"
    assert final.usage is not None
    assert final.usage.output_tokens == 2


def test_sync_complete_sends_image_content() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=completion_body())

    request = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/cat.png"},
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": TINY_PNG_BASE64,
                            },
                        },
                    ],
                }
            ]
        }
    )
    call = ProviderCall(request=request, model=DESCRIPTOR, timeout_seconds=5.0)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        OpenAICompatibleProvider(settings(), client=client).complete(call)

    assert captured["payload"]["messages"][0]["content"] == [
        {"type": "text", "text": "look"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/cat.png", "detail": "auto"},
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{TINY_PNG_BASE64}",
                "detail": "auto",
            },
        },
    ]


def test_sync_complete_maps_http_errors() -> None:
    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "3"},
            json={"error": {"type": "rate_limit_error", "message": "slow down"}},
        )

    with httpx.Client(transport=httpx.MockTransport(rate_limited)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(UpstreamRateLimited) as caught:
            provider.complete(make_call())
    assert caught.value.retry_after == 3.0
    assert caught.value.details["upstream_status"] == 429

    def filtered(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    with httpx.Client(transport=httpx.MockTransport(filtered)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(UpstreamUnavailable):
            provider.complete(make_call())


def test_sync_complete_maps_timeout_and_transport_errors() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(UpstreamTimeout):
            provider.complete(make_call())

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(down)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(UpstreamUnavailable):
            provider.complete(make_call())


def test_sync_stream_maps_http_error_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": "content_filter", "message": "blocked"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(ContentFiltered):
            list(provider.stream(make_call(stream=True)))


async def test_async_complete_request_and_reply() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=completion_body())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AsyncOpenAICompatibleProvider(settings(), client=client)
        reply = await provider.complete(make_call())

    assert captured["url"] == "https://provider.example/v1/chat/completions"
    assert captured["authorization"] == "Bearer sk-test"
    assert captured["payload"]["model"] == "upstream-chat"
    assert reply.message.content[0].text == "hello"


async def test_async_stream_decodes_sse() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=SSE_BODY.encode(),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AsyncOpenAICompatibleProvider(settings(), client=client)
        deltas = [delta async for delta in provider.stream(make_call(stream=True))]

    assert captured["payload"]["stream"] is True
    assert [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)] == [
        "Hel",
        "lo",
    ]
    assert isinstance(deltas[-1], ProviderFinished)


async def test_async_timeout_and_error_mapping() -> None:
    async def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout)) as client:
        provider = AsyncOpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(UpstreamTimeout):
            await provider.complete(make_call())

    async def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "1"},
            json={"error": {"message": "slow down"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(rate_limited)) as client:
        provider = AsyncOpenAICompatibleProvider(settings(), client=client)
        with pytest.raises(UpstreamRateLimited) as caught:
            await provider.complete(make_call())
    assert caught.value.retry_after == 1.0


def test_provider_protocol_surface() -> None:
    provider = OpenAICompatibleProvider(settings())
    assert provider.endpoint() == "https://provider.example/v1/chat/completions"
    assert provider.request_headers() == {"Authorization": "Bearer sk-test"}
    assert provider.settings.base_url == "https://provider.example/v1"
