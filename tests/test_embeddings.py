# tests/test_embeddings.py

"""Embeddings and rerank tests: contracts, codec, providers, services, refusal."""

from __future__ import annotations

import asyncio
import json
import time
from decimal import Decimal
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.errors import (
    DeadlineExceeded,
    InvalidRequest,
    NotEntitled,
    UpstreamRateLimited,
    UpstreamUnavailable,
)
from rhosocial.llm_center.contracts.models import (
    EmbeddingsRequest,
    EmbeddingsResponse,
    InputUsage,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    RerankRequest,
    RerankResult,
)
from rhosocial.llm_center.providers.base import (
    EmbeddingsProviderCall,
    EmbeddingsProviderReply,
    RerankProviderCall,
    RerankProviderReply,
)
from rhosocial.llm_center.providers.openai.embeddings_async_ import (
    AsyncOpenAICompatibleEmbeddingsProvider,
)
from rhosocial.llm_center.providers.openai.embeddings_codec import OpenAIEmbeddingsCodec
from rhosocial.llm_center.providers.openai.embeddings_sync import (
    OpenAICompatibleEmbeddingsProvider,
)
from rhosocial.llm_center.providers.openai.settings import OpenAICompatibleSettings
from rhosocial.llm_center.services.embeddings import EmbeddingsService
from rhosocial.llm_center.services.embeddings_async import AsyncEmbeddingsService
from rhosocial.llm_center.services.rerank import RerankService
from rhosocial.llm_center.services.rerank_async import AsyncRerankService

DESCRIPTOR = ModelDescriptor(
    id="embed-default",
    provider="openai-compatible",
    upstream_model="upstream-embed",
    revision="1",
    capabilities=ModelCapabilities(embeddings=True, rerank=True),
    price=ModelPrice(
        version="v1",
        currency="USD",
        input_per_million=Decimal("2"),
        output_per_million=Decimal("4"),
    ),
)


def make_catalog(*, embeddings: bool = True, rerank: bool = True) -> ModelCatalog:
    return ModelCatalog(
        (
            DESCRIPTOR.model_copy(
                update={
                    "capabilities": ModelCapabilities(
                        embeddings=embeddings,
                        rerank=rerank,
                    )
                }
            ),
        )
    )


def make_request(**overrides: object) -> EmbeddingsRequest:
    data: dict[str, object] = {"input": ["alpha", "beta"]}
    data.update(overrides)
    return EmbeddingsRequest.from_protocol_data(data)


def make_rerank_request(**overrides: object) -> RerankRequest:
    data: dict[str, object] = {"query": "which one", "documents": ["a", "b", "c"]}
    data.update(overrides)
    return RerankRequest.from_protocol_data(data)


def embeddings_call(**overrides: object) -> EmbeddingsProviderCall:
    return EmbeddingsProviderCall(
        request=make_request(**overrides),
        model=DESCRIPTOR,
        timeout_seconds=5.0,
    )


def settings() -> OpenAICompatibleSettings:
    return OpenAICompatibleSettings(
        base_url="https://provider.example/v1/",
        api_key=SecretStr("sk-test"),
    )


class SyncFakeEmbeddingsProvider:
    def __init__(
        self,
        *,
        reply: EmbeddingsProviderReply | None = None,
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.reply = reply or EmbeddingsProviderReply(
            embeddings=((0.1, 0.2), (0.3, 0.4)),
            usage=InputUsage(input_tokens=4, source="provider"),
        )
        self.error = error
        self.delay = delay
        self.calls: list[EmbeddingsProviderCall] = []

    def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply:
        self.calls.append(call)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply


class AsyncFakeEmbeddingsProvider:
    def __init__(
        self,
        *,
        reply: EmbeddingsProviderReply | None = None,
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.reply = reply or EmbeddingsProviderReply(
            embeddings=((0.1, 0.2), (0.3, 0.4)),
            usage=InputUsage(input_tokens=4, source="provider"),
        )
        self.error = error
        self.delay = delay
        self.calls: list[EmbeddingsProviderCall] = []

    async def embed(self, call: EmbeddingsProviderCall) -> EmbeddingsProviderReply:
        self.calls.append(call)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply


class SyncFakeRerankProvider:
    def __init__(self, reply: RerankProviderReply | None = None) -> None:
        self.reply = reply or RerankProviderReply(
            results=(
                RerankResult(index=2, score=0.9),
                RerankResult(index=0, score=0.2),
            ),
            usage=InputUsage(input_tokens=9, source="provider"),
        )
        self.calls: list[RerankProviderCall] = []

    def rerank(self, call: RerankProviderCall) -> RerankProviderReply:
        self.calls.append(call)
        return self.reply


class AsyncFakeRerankProvider:
    def __init__(self, reply: RerankProviderReply | None = None) -> None:
        self.reply = reply or RerankProviderReply(
            results=(RerankResult(index=1, score=0.5),),
            usage=None,
        )
        self.calls: list[RerankProviderCall] = []

    async def rerank(self, call: RerankProviderCall) -> RerankProviderReply:
        self.calls.append(call)
        return self.reply


def test_embeddings_request_validation() -> None:
    request = make_request(dimensions=256, deadline_ms=1000, idempotency_key="k-1")
    assert request.input == ("alpha", "beta")
    assert request.dimensions == 256
    assert request.input_type is None
    assert make_request(input_type="passage").input_type == "passage"

    with pytest.raises(InvalidRequest):
        make_request(input_type="document")

    with pytest.raises(InvalidRequest):
        make_request(input=[])
    with pytest.raises(InvalidRequest):
        make_request(input=[""])
    with pytest.raises(InvalidRequest):
        make_request(dimensions=0)
    with pytest.raises(InvalidRequest):
        make_request(deadline_ms=0)
    with pytest.raises(InvalidRequest):
        make_request(unknown=True)
    with pytest.raises(InvalidRequest):
        make_request(extensions={"vendor": {"x": 1}})


def test_embeddings_response_validation() -> None:
    valid = EmbeddingsResponse(
        embeddings=((0.1, 0.2), (0.3, 0.4)),
        usage=InputUsage(input_tokens=2, source="provider"),
        cost={"currency": "USD", "amount": Decimal("0.000004"), "price_version": "v1"},
        binding={
            "provider": "openai-compatible",
            "model": "embed-default",
            "upstream_model": "upstream-embed",
            "revision": "1",
            "price_version": "v1",
        },
    )
    assert valid.embeddings[0] == (0.1, 0.2)
    with pytest.raises(ValueError):
        EmbeddingsResponse(
            embeddings=(),
            usage=valid.usage,
            cost=valid.cost,
            binding=valid.binding,
        )
    with pytest.raises(ValueError):
        EmbeddingsResponse(
            embeddings=((0.1,), (0.2, 0.3)),
            usage=valid.usage,
            cost=valid.cost,
            binding=valid.binding,
        )
    with pytest.raises(ValueError):
        EmbeddingsResponse(
            embeddings=((0.1, float("inf")),),
            usage=valid.usage,
            cost=valid.cost,
            binding=valid.binding,
        )


def test_embeddings_codec_payload() -> None:
    payload = OpenAIEmbeddingsCodec.build_payload(embeddings_call())
    assert payload == {"model": "upstream-embed", "input": ["alpha", "beta"]}

    sized = OpenAIEmbeddingsCodec.build_payload(embeddings_call(dimensions=128))
    assert sized["dimensions"] == 128

    asymmetric = OpenAIEmbeddingsCodec.build_payload(embeddings_call(input_type="query"))
    assert asymmetric["input_type"] == "query"
    assert "input_type" not in payload


def test_embeddings_codec_reply() -> None:
    reply = OpenAIEmbeddingsCodec.parse_reply(
        {
            "data": [
                {"index": 1, "embedding": [0.3, 0.4]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ],
            "usage": {"prompt_tokens": 4, "total_tokens": 4},
        }
    )
    assert reply.embeddings == ((0.1, 0.2), (0.3, 0.4))
    assert reply.usage is not None
    assert reply.usage.input_tokens == 4
    assert reply.usage.source == "provider"

    no_usage = OpenAIEmbeddingsCodec.parse_reply({"data": [{"embedding": [1.0]}]})
    assert no_usage.usage is None


def test_embeddings_codec_reply_errors() -> None:
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_reply(["not", "an", "object"])
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_reply({"data": []})
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_reply({"data": [{"embedding": []}]})
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_reply({"data": [{"embedding": [True]}]})
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_reply(
            {"data": [{"index": 1, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}]}
        )
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_reply({"data": [{"index": 3, "embedding": [1.0]}]})
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_usage({"prompt_tokens": True})
    with pytest.raises(UpstreamUnavailable):
        OpenAIEmbeddingsCodec.parse_usage({"prompt_tokens": -1})


def test_embeddings_sync_provider_over_mock_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [0.5, 0.25]}],
                "usage": {"prompt_tokens": 2},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleEmbeddingsProvider(settings(), client=client)
        reply = provider.embed(
            EmbeddingsProviderCall(
                request=make_request(input=["alpha"], dimensions=8),
                model=DESCRIPTOR,
                timeout_seconds=5.0,
            )
        )

    assert captured["url"] == "https://provider.example/v1/embeddings"
    assert captured["authorization"] == "Bearer sk-test"
    assert captured["payload"] == {
        "model": "upstream-embed",
        "input": ["alpha"],
        "dimensions": 8,
    }
    assert reply.embeddings == ((0.5, 0.25),)
    assert reply.usage is not None
    assert reply.usage.input_tokens == 2


def test_embeddings_sync_provider_maps_http_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "2"},
            json={"error": {"type": "rate_limit_error", "message": "slow down"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleEmbeddingsProvider(settings(), client=client)
        with pytest.raises(UpstreamRateLimited) as caught:
            provider.embed(embeddings_call())
    assert caught.value.retry_after == 2.0


async def test_embeddings_async_provider_over_mock_transport() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0, 2.0]}],
                "usage": {"prompt_tokens": 1},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AsyncOpenAICompatibleEmbeddingsProvider(settings(), client=client)
        reply = await provider.embed(embeddings_call(input=["alpha"]))

    assert captured["url"] == "https://provider.example/v1/embeddings"
    assert captured["payload"]["input"] == ["alpha"]
    assert reply.embeddings == ((1.0, 2.0),)


def test_embeddings_service_usage_and_cost() -> None:
    provider = SyncFakeEmbeddingsProvider()
    service = EmbeddingsService(make_catalog(), provider)
    response = service.embed(make_request(), trace_id="emb-1")
    assert response.embeddings == ((0.1, 0.2), (0.3, 0.4))
    assert response.usage.input_tokens == 4
    assert response.cost.amount == Decimal("0.000008")
    assert response.cost.price_version == "v1"
    assert response.binding.model == "embed-default"
    assert response.trace_id == "emb-1"
    assert provider.calls[0].model.upstream_model == "upstream-embed"
    assert provider.calls[0].timeout_seconds > 0


def test_embeddings_service_estimates_usage() -> None:
    provider = SyncFakeEmbeddingsProvider(
        reply=EmbeddingsProviderReply(embeddings=((0.1,), (0.2,)), usage=None)
    )
    service = EmbeddingsService(make_catalog(), provider)
    response = service.embed(make_request())
    assert response.usage.source == "estimated"
    assert response.usage.input_tokens > 0


def test_embeddings_service_requires_capability() -> None:
    service = EmbeddingsService(make_catalog(embeddings=False), SyncFakeEmbeddingsProvider())
    with pytest.raises(InvalidRequest) as caught:
        service.embed(make_request())
    assert caught.value.code == "invalid_request"


def test_embeddings_service_rejects_count_mismatch() -> None:
    provider = SyncFakeEmbeddingsProvider(reply=EmbeddingsProviderReply(embeddings=((0.1, 0.2),)))
    service = EmbeddingsService(make_catalog(), provider)
    with pytest.raises(UpstreamUnavailable):
        service.embed(make_request())


def test_embeddings_service_deadline() -> None:
    provider = SyncFakeEmbeddingsProvider(delay=0.02)
    service = EmbeddingsService(make_catalog(), provider)
    with pytest.raises(DeadlineExceeded):
        service.embed(make_request(deadline_ms=5))
    assert len(provider.calls) == 1


async def test_async_embeddings_service_usage_and_cost() -> None:
    provider = AsyncFakeEmbeddingsProvider()
    service = AsyncEmbeddingsService(make_catalog(), provider)
    response = await service.embed(make_request(), trace_id="emb-a")
    assert response.usage.input_tokens == 4
    assert response.cost.amount == Decimal("0.000008")
    assert response.trace_id == "emb-a"
    assert len(provider.calls) == 1


async def test_async_embeddings_service_deadline() -> None:
    provider = AsyncFakeEmbeddingsProvider(delay=0.02)
    service = AsyncEmbeddingsService(make_catalog(), provider)
    with pytest.raises(DeadlineExceeded):
        await service.embed(make_request(deadline_ms=5))


def test_rerank_request_validation() -> None:
    request = make_rerank_request(top_n=2)
    assert request.documents == ("a", "b", "c")
    with pytest.raises(InvalidRequest):
        make_rerank_request(documents=[])
    with pytest.raises(InvalidRequest):
        make_rerank_request(documents=[""])
    with pytest.raises(InvalidRequest):
        make_rerank_request(top_n=4)
    with pytest.raises(InvalidRequest):
        make_rerank_request(extensions={"x": 1})


def test_rerank_service_refuses_without_provider() -> None:
    service = RerankService(make_catalog())
    with pytest.raises(NotEntitled) as caught:
        service.rerank(make_rerank_request())
    assert caught.value.code == "not_entitled"
    assert caught.value.details["reason"] == "no_rerank_provider"


async def test_async_rerank_service_refuses_without_provider() -> None:
    service = AsyncRerankService(make_catalog())
    with pytest.raises(NotEntitled) as caught:
        await service.rerank(make_rerank_request())
    assert caught.value.code == "not_entitled"


def test_rerank_service_with_provider_respects_top_n() -> None:
    provider = SyncFakeRerankProvider()
    service = RerankService(make_catalog(), provider)
    response = service.rerank(make_rerank_request(top_n=1))
    assert response.results == (RerankResult(index=2, score=0.9),)
    assert response.usage.input_tokens == 9
    assert response.binding.model == "embed-default"
    assert len(provider.calls) == 1


def test_rerank_service_rejects_unknown_document_index() -> None:
    provider = SyncFakeRerankProvider(
        reply=RerankProviderReply(results=(RerankResult(index=9, score=0.1),))
    )
    service = RerankService(make_catalog(), provider)
    with pytest.raises(UpstreamUnavailable):
        service.rerank(make_rerank_request())


async def test_async_rerank_service_with_provider_estimates_usage() -> None:
    provider = AsyncFakeRerankProvider()
    service = AsyncRerankService(make_catalog(), provider)
    response = await service.rerank(make_rerank_request())
    assert response.results[0].index == 1
    assert response.usage.source == "estimated"
    assert response.usage.input_tokens > 0
