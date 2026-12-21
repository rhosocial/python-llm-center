# tests/test_client.py

"""Caller-side client: wire round trips, tracing headers and typed errors.

Everything runs over ``httpx.MockTransport``: no network, no database, no
server. The tests pin the two things the center needs from a caller -- the
user's bearer token and a request id for the conversation chain -- and that a
failure becomes a typed exception carrying the status and wire code.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx
import pytest

from rhosocial.llm_center.client import (
    AsyncLlmCenterClient,
    LlmCenterForbiddenError,
    LlmCenterHttpError,
    LlmCenterProtocolError,
    LlmCenterRateLimitedError,
    LlmCenterServerError,
    LlmCenterTimeoutError,
    LlmCenterTransportError,
    LlmCenterUnauthorizedError,
    RequestScope,
    SseDecoder,
)
from rhosocial.llm_center.contracts.models import (
    ChatRequest,
    ChatResponse,
    Message,
    ModelBinding,
    ResponseCompletedEvent,
    ResponseStartedEvent,
    StreamEvent,
    TextDeltaEvent,
    TextPart,
)

BASE_URL = "https://llm.example.test"
TOKEN = "user-access-token-0123456789"
TRACEPARENT = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"


class Wire:
    """The real wire shapes, built from the real contract models."""

    @staticmethod
    def chat_request() -> ChatRequest:
        return ChatRequest(
            messages=(Message(role="user", content=(TextPart(text="hello"),)),),
        )

    @staticmethod
    def binding() -> ModelBinding:
        return ModelBinding(
            provider="openai",
            model="chat-small",
            upstream_model="gpt-4o-mini",
            revision="2026-01",
            price_version="price-1",
        )

    @staticmethod
    def chat_response_payload() -> dict[str, Any]:
        return {
            "message": {"content": [{"type": "text", "text": "hello back"}]},
            "finish_reason": "stop",
            "usage": {"input_tokens": 3, "output_tokens": 2, "source": "provider"},
            "cost": {"currency": "USD", "amount": "0.0001", "price_version": "price-1"},
            "binding": {
                "provider": "openai",
                "model": "chat-small",
                "upstream_model": "gpt-4o-mini",
                "revision": "2026-01",
                "price_version": "price-1",
            },
            "trace_id": "turn-1",
        }

    @staticmethod
    def chat_response() -> ChatResponse:
        return ChatResponse.model_validate(Wire.chat_response_payload())

    @staticmethod
    def sse(*events: StreamEvent) -> str:
        """The server's framing: comments, one event field, one data field."""
        chunks = [": keep-alive\n\n"]
        for event in events:
            data = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
            chunks.append(f"event: {event.type}\ndata: {data}\n\n")
        return "".join(chunks)


class Stub:
    """A MockTransport handler: records requests, replays queued answers."""

    def __init__(self, *answers: httpx.Response | BaseException) -> None:
        self.requests: list[httpx.Request] = []
        self._answers = list(answers)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


def client_for(stub: Stub, *, token: str = TOKEN) -> AsyncLlmCenterClient:
    return AsyncLlmCenterClient(
        BASE_URL + "/",
        token,
        client=httpx.AsyncClient(transport=httpx.MockTransport(stub)),
    )


# ---- transport shape ---------------------------------------------------------


async def test_authorization_header_is_the_injected_user_token() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        await client.chat(Wire.chat_request())
    assert stub.requests[0].headers["authorization"] == f"Bearer {TOKEN}"


async def test_chat_posts_the_contract_body_to_v1_chat() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        reply = await client.chat(Wire.chat_request(), request_id="turn-1")
    sent = stub.requests[0]
    assert sent.method == "POST"
    assert str(sent.url) == f"{BASE_URL}/v1/chat"
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == Wire.chat_request().model_dump(mode="json")
    assert reply == Wire.chat_response()


async def test_explicit_request_id_is_propagated() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        await client.chat(Wire.chat_request(), request_id="copilot-session-7/turn-3")
    assert stub.requests[0].headers["x-request-id"] == "copilot-session-7/turn-3"


async def test_request_id_is_generated_when_absent() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        await client.chat(Wire.chat_request())
    assert re.fullmatch(r"[0-9a-f]{32}", stub.requests[0].headers["x-request-id"])


def test_request_scope_normalizes_or_generates_the_id() -> None:
    assert RequestScope.resolve("  turn-1  ").request_id == "turn-1"
    assert re.fullmatch(r"[0-9a-f]{32}", RequestScope.resolve().request_id)


async def test_traceparent_is_forwarded_when_valid() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        await client.chat(Wire.chat_request(), traceparent=TRACEPARENT)
    assert stub.requests[0].headers["traceparent"] == TRACEPARENT


async def test_invalid_traceparent_is_refused_before_sending() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        with pytest.raises(ValueError):
            await client.chat(Wire.chat_request(), traceparent="not-a-traceparent")
    assert stub.requests == []


async def test_unusable_request_id_is_refused_before_sending() -> None:
    stub = Stub(httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        with pytest.raises(ValueError):
            await client.chat(Wire.chat_request(), request_id="x" * 129)
    assert stub.requests == []


def test_base_url_is_validated_and_normalized() -> None:
    assert AsyncLlmCenterClient.normalize_base_url("https://llm.example.test/") == BASE_URL
    for value in ("", "llm.example.test", "ftp://llm.example.test", "https://u:p@x.test"):
        with pytest.raises(ValueError):
            AsyncLlmCenterClient.normalize_base_url(value)


def test_empty_access_token_is_refused() -> None:
    with pytest.raises(ValueError):
        AsyncLlmCenterClient(BASE_URL, "")


async def test_aclose_leaves_an_injected_client_open() -> None:
    transport = httpx.MockTransport(Stub(httpx.Response(200)))
    http = httpx.AsyncClient(transport=transport)
    client = AsyncLlmCenterClient(BASE_URL, TOKEN, client=http)
    await client.aclose()
    assert not http.is_closed
    await http.aclose()


# ---- error mapping -----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "kind"),
    [
        (401, "unauthorized", LlmCenterUnauthorizedError),
        (403, "forbidden", LlmCenterForbiddenError),
        (429, "quota_exceeded", LlmCenterRateLimitedError),
        (500, "internal_error", LlmCenterServerError),
        (503, "service_unavailable", LlmCenterServerError),
    ],
)
async def test_http_errors_are_typed(
    status: int,
    code: str,
    kind: type[LlmCenterHttpError],
) -> None:
    body = {"error": {"code": code, "message": "refused", "details": {"field": "model"}}}
    headers = {"Retry-After": "7"} if status == 429 else None
    stub = Stub(httpx.Response(status, json=body, headers=headers))
    async with client_for(stub) as client:
        with pytest.raises(kind) as caught:
            await client.chat(Wire.chat_request(), request_id="turn-9")
    exc = caught.value
    assert isinstance(exc, LlmCenterHttpError)
    assert exc.status == status
    assert exc.code == code
    assert exc.details == {"field": "model"}
    assert exc.request_id == "turn-9"
    assert "refused" in str(exc)
    if status == 429:
        assert exc.retry_after == 7.0


async def test_error_body_without_the_envelope_still_maps() -> None:
    stub = Stub(httpx.Response(502, text="bad gateway"))
    async with client_for(stub) as client:
        with pytest.raises(LlmCenterServerError) as caught:
            await client.chat(Wire.chat_request())
    assert caught.value.status == 502
    assert caught.value.code == ""
    assert caught.value.retry_after is None


async def test_transport_error_is_typed_and_keeps_the_cause() -> None:
    stub = Stub(httpx.ConnectError("connection refused"))
    async with client_for(stub) as client:
        with pytest.raises(LlmCenterTransportError) as caught:
            await client.chat(Wire.chat_request(), request_id="turn-1")
    assert caught.value.request_id == "turn-1"
    assert isinstance(caught.value.__cause__, httpx.ConnectError)


async def test_timeout_is_a_transport_error_subtype() -> None:
    stub = Stub(httpx.ReadTimeout("too slow"))
    async with client_for(stub) as client:
        with pytest.raises(LlmCenterTimeoutError):
            await client.chat(Wire.chat_request())


async def test_malformed_success_payload_is_a_protocol_error() -> None:
    stub = Stub(httpx.Response(200, json={"unexpected": True}))
    async with client_for(stub) as client:
        with pytest.raises(LlmCenterProtocolError):
            await client.chat(Wire.chat_request())


# ---- secrecy -----------------------------------------------------------------


async def test_repr_never_contains_the_token() -> None:
    async with client_for(Stub(httpx.Response(200))) as client:
        assert TOKEN not in repr(client)
        assert TOKEN not in str(client)


async def test_token_is_never_logged_or_echoed(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    unauthorized = httpx.Response(
        401,
        json={"error": {"code": "unauthorized", "message": "invalid credential"}},
    )
    stub = Stub(unauthorized, httpx.Response(200, json=Wire.chat_response_payload()))
    async with client_for(stub) as client:
        with pytest.raises(LlmCenterUnauthorizedError) as caught:
            await client.chat(Wire.chat_request())
        await client.chat(Wire.chat_request())
    assert TOKEN not in caplog.text
    assert TOKEN not in str(caught.value)


# ---- streaming ---------------------------------------------------------------


async def test_chat_stream_yields_typed_events() -> None:
    started = ResponseStartedEvent(binding=Wire.binding(), trace_id="turn-1")
    delta = TextDeltaEvent(delta="hello")
    completed = ResponseCompletedEvent(response=Wire.chat_response())
    stub = Stub(
        httpx.Response(
            200,
            text=Wire.sse(started, delta, completed),
            headers={"content-type": "text/event-stream"},
        )
    )
    async with client_for(stub) as client:
        events = [
            event async for event in client.chat_stream(Wire.chat_request(), request_id="turn-1")
        ]
    assert events == [started, delta, completed]
    sent = stub.requests[0]
    assert sent.url.path == "/v1/chat/stream"
    assert json.loads(sent.content)["stream"] is True
    assert sent.headers["x-request-id"] == "turn-1"


async def test_chat_stream_maps_pre_output_errors() -> None:
    stub = Stub(
        httpx.Response(
            429,
            json={"error": {"code": "rate_limited", "message": "slow down"}},
            headers={"Retry-After": "2"},
        )
    )
    async with client_for(stub) as client:
        with pytest.raises(LlmCenterRateLimitedError) as caught:
            async for _ in client.chat_stream(Wire.chat_request()):
                pass
    assert caught.value.status == 429
    assert caught.value.code == "rate_limited"
    assert caught.value.retry_after == 2.0


def test_sse_decoder_joins_multiline_data() -> None:
    decoder = SseDecoder()
    assert decoder.feed("event: text_delta") is None
    assert decoder.feed('data: {"type": "text_delta",') is None
    assert decoder.feed('data: "delta": "hi"}') is None
    event = decoder.feed("")
    assert event == TextDeltaEvent(delta="hi")


def test_sse_decoder_refuses_an_event_name_mismatch() -> None:
    decoder = SseDecoder()
    decoder.feed("event: usage")
    decoder.feed('data: {"type": "text_delta", "delta": "hi"}')
    with pytest.raises(LlmCenterProtocolError):
        decoder.feed("")
