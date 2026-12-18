# tests/test_codec.py

"""OpenAI-compatible wire translation, SSE decoding and error mapping tests."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from rhosocial.llm_center.contracts.errors import (
    ContentFiltered,
    ContextLengthExceeded,
    InvalidRequest,
    UpstreamRateLimited,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from rhosocial.llm_center.contracts.models import (
    ChatRequest,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    ReasoningPart,
    Usage,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderFinished,
    ProviderReasoningDelta,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)
from rhosocial.llm_center.providers.openai.codec import OpenAICodec, OpenAIStreamDecoder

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

TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhf"
    "DwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def make_call(**overrides: object) -> ProviderCall:
    data: dict[str, object] = {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ]
    }
    data.update(overrides)
    request = ChatRequest.from_protocol_data(data)
    return ProviderCall(request=request, model=DESCRIPTOR, timeout_seconds=5.0)


def test_build_payload_with_tools_and_tool_history() -> None:
    call = make_call(
        model="default",
        max_output_tokens=256,
        tools=[
            {
                "name": "lookup",
                "description": "look something up",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
            }
        ],
        tool_choice={"name": "lookup"},
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "name": "lookup", "arguments": {"q": "x"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "ok"}]},
        ],
    )
    payload = OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert payload["model"] == "upstream-chat"
    assert payload["max_completion_tokens"] == 256
    assert "max_tokens" not in payload
    assert payload["stream"] is False
    assert "stream_options" not in payload
    assert payload["messages"][0] == {"role": "system", "content": "be brief"}
    assert payload["messages"][1] == {"role": "user", "content": "hi"}
    assistant = payload["messages"][2]
    assert assistant["content"] is None
    assert assistant["tool_calls"][0]["function"]["name"] == "lookup"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    assert payload["messages"][3] == {
        "role": "tool",
        "content": "ok",
        "tool_call_id": "c1",
    }
    assert payload["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert payload["tools"][0]["function"]["parameters"]["type"] == "object"
    assert payload["tools"][0]["function"]["description"] == "look something up"


def test_build_payload_max_tokens_field_is_configurable() -> None:
    call = make_call(max_output_tokens=64)
    modern = OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert modern["max_completion_tokens"] == 64
    assert "max_tokens" not in modern

    legacy = OpenAICodec.build_payload(
        call,
        stream=False,
        stream_usage=False,
        max_tokens_field="max_tokens",
    )
    assert legacy["max_tokens"] == 64
    assert "max_completion_tokens" not in legacy


def test_build_payload_with_image_parts() -> None:
    call = make_call(
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/cat.png"},
                        "detail": "high",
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
            },
        ]
    )
    payload = OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert payload["messages"][0]["content"] == "be brief"
    assert payload["messages"][1]["content"] == [
        {"type": "text", "text": "look"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/cat.png", "detail": "high"},
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{TINY_PNG_BASE64}",
                "detail": "auto",
            },
        },
    ]


def test_build_payload_omits_tool_fields_without_tools() -> None:
    call = make_call()
    payload = OpenAICodec.build_payload(call, stream=False, stream_usage=True)
    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert "stream_options" not in payload

    streaming = OpenAICodec.build_payload(call, stream=True, stream_usage=True)
    assert streaming["stream"] is True
    assert streaming["stream_options"] == {"include_usage": True}

    no_usage = OpenAICodec.build_payload(call, stream=True, stream_usage=False)
    assert "stream_options" not in no_usage


def test_build_payload_string_tool_choice() -> None:
    call = make_call(
        tools=[{"name": "lookup", "input_schema": {"type": "object"}}],
        tool_choice="required",
    )
    payload = OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert payload["tool_choice"] == "required"


def test_parse_reply_with_usage_and_content_list() -> None:
    reply = OpenAICodec.parse_reply(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "Hel"},
                            {"type": "output_text", "text": "lo"},
                        ]
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 1},
            },
        }
    )
    assert [part.text for part in reply.message.content] == ["Hel", "lo"]
    assert reply.finish_reason == "stop"
    assert reply.usage is not None
    assert reply.usage.input_tokens == 5
    assert reply.usage.output_tokens == 2
    assert reply.usage.cached_tokens == 1
    assert reply.usage.source == "provider"


def test_parse_usage_extended_statistics() -> None:
    usage = OpenAICodec.parse_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 6,
            "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
    )
    assert usage == Usage(
        input_tokens=10,
        output_tokens=6,
        cached_tokens=4,
        reasoning_tokens=3,
        cache_write_tokens=2,
        source="provider",
    )
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_usage(
            {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "completion_tokens_details": {"reasoning_tokens": -1},
            }
        )


def test_parse_reply_tool_calls_and_missing_usage() -> None:
    reply = OpenAICodec.parse_reply(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    assert reply.message.content == ()
    assert reply.message.tool_calls[0].arguments == {"q": "x"}
    assert reply.finish_reason == "tool_calls"
    assert reply.usage is None


def test_parse_reply_error_conditions() -> None:
    with pytest.raises(ContentFiltered):
        OpenAICodec.parse_reply(
            {"choices": [{"message": {"content": None, "refusal": "no"}, "finish_reason": "stop"}]}
        )
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_reply(
            {
                "choices": [
                    {
                        "message": {"content": [{"type": "image", "data": "x"}]},
                        "finish_reason": "stop",
                    }
                ]
            }
        )
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_reply(
            {"choices": [{"message": {"content": "x"}, "finish_reason": "weird"}]}
        )
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_reply({"choices": []})
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_reply(["not", "an", "object"])
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_usage({"prompt_tokens": True, "completion_tokens": 1})
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_usage(
            {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 2},
            }
        )


def test_stream_decoder_text_and_tool_calls() -> None:
    lines = [
        'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
        '"function":{"name":"lookup","arguments":"{\\"q\\":"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
        '"function":{"arguments":"\\"x\\"}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
        'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}',
        "data: [DONE]",
        'data: {"choices":[{"delta":{"content":"ignored"},"finish_reason":"stop"}]}',
    ]
    decoder = OpenAIStreamDecoder()
    deltas = []
    for line in lines:
        deltas.extend(decoder.feed_sse_line(line))
    assert decoder.done is True
    deltas.extend(decoder.finish())

    text = [delta for delta in deltas if isinstance(delta, ProviderTextDelta)]
    assert [delta.text for delta in text] == ["Hel", "lo"]
    started = [delta for delta in deltas if isinstance(delta, ProviderToolCallStarted)]
    assert [(delta.id, delta.name) for delta in started] == [("c1", "lookup")]
    fragments = [delta for delta in deltas if isinstance(delta, ProviderToolCallArgumentsDelta)]
    assert [delta.delta for delta in fragments] == ['{"q":', '"x"}']
    finished_calls = [d for d in deltas if isinstance(d, ProviderToolCallFinished)]
    assert len(finished_calls) == 1
    assert finished_calls[0].arguments == {"q": "x"}
    final = deltas[-1]
    assert isinstance(final, ProviderFinished)
    assert final.finish_reason == "tool_calls"
    assert final.usage is not None
    assert final.usage.input_tokens == 10
    assert final.usage.output_tokens == 5


def test_stream_decoder_tool_call_assembled_only_at_finish() -> None:
    decoder = OpenAIStreamDecoder()
    deltas = decoder.feed_sse_line(
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
        '"function":{"name":"lookup"}}]},"finish_reason":null}]}'
    )
    assert deltas == []
    deltas.extend(
        decoder.feed_sse_line(
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
            '"function":{"arguments":"{}"}}]},"finish_reason":null}]}'
        )
    )
    assert isinstance(deltas[0], ProviderToolCallStarted)
    assert isinstance(deltas[1], ProviderToolCallArgumentsDelta)
    decoded = decoder.feed_sse_line('data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}')
    assert decoded == []
    finished = decoder.finish()
    assert isinstance(finished[0], ProviderToolCallFinished)
    assert finished[0].arguments == {}


def test_stream_decoder_error_conditions() -> None:
    decoder = OpenAIStreamDecoder()
    with pytest.raises(UpstreamUnavailable):
        decoder.feed_sse_line("data: not-json")
    with pytest.raises(UpstreamUnavailable):
        decoder.feed_sse_line('data: {"error":{"message":"boom"}}')
    with pytest.raises(ContentFiltered):
        OpenAIStreamDecoder().feed_sse_line(
            'data: {"choices":[{"delta":{"refusal":"no"},"finish_reason":null}]}'
        )
    with pytest.raises(UpstreamUnavailable):
        OpenAIStreamDecoder().finish()
    bad_index = OpenAIStreamDecoder()
    with pytest.raises(UpstreamUnavailable):
        bad_index.feed_sse_line(
            'data: {"choices":[{"delta":{"tool_calls":[{"index":true,'
            '"id":"c1","function":{"name":"lookup"}}]},"finish_reason":null}]}'
        )


def test_parse_reply_reasoning_content_extension() -> None:
    reply = OpenAICodec.parse_reply(
        {
            "choices": [
                {
                    "message": {"content": "answer", "reasoning_content": "step by step"},
                    "finish_reason": "stop",
                }
            ]
        }
    )
    assert reply.message.reasoning == (ReasoningPart(text="step by step"),)
    assert [part.text for part in reply.message.content] == ["answer"]

    empty = OpenAICodec.parse_reply(
        {
            "choices": [
                {"message": {"content": "x", "reasoning_content": ""}, "finish_reason": "stop"}
            ]
        }
    )
    assert empty.message.reasoning == ()

    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.parse_reply(
            {
                "choices": [
                    {
                        "message": {"content": "x", "reasoning_content": {"step": 1}},
                        "finish_reason": "stop",
                    }
                ]
            }
        )


def test_stream_decoder_reasoning_content_before_text() -> None:
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"th"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"reasoning_content":"ink"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
    ]
    decoder = OpenAIStreamDecoder()
    deltas = []
    for line in lines:
        deltas.extend(decoder.feed_sse_line(line))
    deltas.extend(decoder.finish())

    assert [type(delta) for delta in deltas[:3]] == [
        ProviderReasoningDelta,
        ProviderReasoningDelta,
        ProviderTextDelta,
    ]
    assert [delta.text for delta in deltas[:2]] == ["th", "ink"]
    assert deltas[-1].finish_reason == "stop"

    with pytest.raises(UpstreamUnavailable):
        OpenAIStreamDecoder().feed_sse_line(
            'data: {"choices":[{"delta":{"reasoning_content":1},"finish_reason":null}]}'
        )


def test_build_messages_refuses_reasoning_history() -> None:
    call = make_call(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "answer"}],
                "reasoning": [{"text": "hmm"}],
            },
        ]
    )
    with pytest.raises(InvalidRequest) as caught:
        OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert caught.value.details["field"] == "messages[1].reasoning"
    assert caught.value.details["protocol"] == "openai_chat"


def test_upstream_http_error_mapping() -> None:
    with pytest.raises(UpstreamRateLimited) as caught:
        OpenAICodec.raise_for_upstream(
            429,
            {"retry-after": "2.5"},
            '{"error":{"type":"rate_limit_error","message":"slow down"}}',
        )
    assert caught.value.code == "rate_limited"
    assert caught.value.retry_after == 2.5
    assert caught.value.details["upstream_status"] == 429
    assert caught.value.details["upstream_code"] == "rate_limit_error"

    with pytest.raises(ContextLengthExceeded):
        OpenAICodec.raise_for_upstream(
            400,
            {},
            '{"error":{"code":"context_length_exceeded","message":"too long"}}',
        )
    with pytest.raises(ContentFiltered):
        OpenAICodec.raise_for_upstream(400, {}, '{"error":{"message":"blocked by content policy"}}')
    with pytest.raises(InvalidRequest):
        OpenAICodec.raise_for_upstream(400, {}, '{"error":{"message":"bad parameter"}}')
    with pytest.raises(UpstreamTimeout):
        OpenAICodec.raise_for_upstream(504, {}, "")
    with pytest.raises(UpstreamUnavailable):
        OpenAICodec.raise_for_upstream(503, {}, "")


def test_build_payload_sampling_and_json_object() -> None:
    call = make_call(
        temperature=0.3,
        top_p=0.8,
        seed=11,
        stop=["END", "STOP"],
        response_format="json_object",
    )
    payload = OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert payload["temperature"] == 0.3
    assert payload["top_p"] == 0.8
    assert payload["seed"] == 11
    assert payload["stop"] == ["END", "STOP"]
    assert payload["response_format"] == {"type": "json_object"}

    plain = OpenAICodec.build_payload(make_call(), stream=False, stream_usage=False)
    for key in ("temperature", "top_p", "seed", "stop", "response_format"):
        assert key not in plain


def test_build_payload_json_schema() -> None:
    call = make_call(
        response_format={
            "type": "json_schema",
            "name": "answer",
            "json_schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            "description": "the answer",
            "strict": True,
        }
    )
    payload = OpenAICodec.build_payload(call, stream=False, stream_usage=False)
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            "strict": True,
            "description": "the answer",
        },
    }
