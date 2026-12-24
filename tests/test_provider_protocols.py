# tests/test_provider_protocols.py

"""Responses and Anthropic protocol adapters: codecs, decoders, clients, registry."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from rhosocial.llm_center.app.config import LlmCenterConfig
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
)
from rhosocial.llm_center.providers.anthropic.async_ import AsyncAnthropicProvider
from rhosocial.llm_center.providers.anthropic.codec import (
    AnthropicCodec,
    AnthropicStreamDecoder,
)
from rhosocial.llm_center.providers.anthropic.settings import AnthropicSettings
from rhosocial.llm_center.providers.anthropic.sync import AnthropicProvider
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderFinished,
    ProviderReasoningDelta,
    ProviderReply,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)
from rhosocial.llm_center.providers.openai.async_ import AsyncOpenAICompatibleProvider
from rhosocial.llm_center.providers.openai.settings import OpenAICompatibleSettings
from rhosocial.llm_center.providers.openai.sync import OpenAICompatibleProvider
from rhosocial.llm_center.providers.openai_responses.async_ import AsyncOpenAIResponsesProvider
from rhosocial.llm_center.providers.openai_responses.codec import (
    ResponsesCodec,
    ResponsesStreamDecoder,
)
from rhosocial.llm_center.providers.openai_responses.sync import OpenAIResponsesProvider
from rhosocial.llm_center.providers.registry import ProviderConnection, ProviderRegistry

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

LOOKUP_TOOL: dict[str, object] = {
    "name": "lookup",
    "description": "look something up",
    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
}

TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhf"
    "DwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def image_message() -> dict[str, object]:
    return {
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


def openai_settings() -> OpenAICompatibleSettings:
    return OpenAICompatibleSettings(
        base_url="https://provider.example/v1/",
        api_key=SecretStr("sk-test"),
    )


def anthropic_settings() -> AnthropicSettings:
    return AnthropicSettings(
        base_url="https://anthropic.example/v1/",
        api_key=SecretStr("sk-ant-test"),
        anthropic_version="2023-06-01",
    )


def responses_body() -> dict[str, Any]:
    return {
        "id": "resp_1",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "hello"}],
            }
        ],
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }


def anthropic_body() -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }


RESPONSES_SSE = (
    "event: response.created\n"
    'data: {"type":"response.created","response":{"status":"in_progress"}}\n\n'
    'data: {"type":"response.output_text.delta","delta":"Hel"}\n\n'
    'data: {"type":"response.output_text.delta","delta":"lo"}\n\n'
    'data: {"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call",'
    '"call_id":"c1","name":"lookup","arguments":""}}\n\n'
    'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1",'
    '"delta":"{\\"q\\":"}\n\n'
    'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1",'
    '"delta":"\\"x\\"}"}\n\n'
    'data: {"type":"response.function_call_arguments.done","item_id":"fc_1",'
    '"arguments":"{\\"q\\":\\"x\\"}"}\n\n'
    'data: {"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call",'
    '"call_id":"c1","name":"lookup","arguments":"{\\"q\\":\\"x\\"}"}}\n\n'
    'data: {"type":"response.completed","response":{"status":"completed","output":['
    '{"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\\"q\\":\\"x\\"}"}],'
    '"usage":{"input_tokens":10,"output_tokens":5}}}\n\n'
)

ANTHROPIC_SSE = (
    "event: message_start\n"
    'data: {"type":"message_start","message":{"usage":{"input_tokens":5,'
    '"output_tokens":1,"cache_read_input_tokens":1}}}\n\n'
    "event: content_block_start\n"
    'data: {"type":"content_block_start","index":0,"content_block":'
    '{"type":"text","text":""}}\n\n'
    "event: content_block_delta\n"
    'data: {"type":"content_block_delta","index":0,"delta":'
    '{"type":"text_delta","text":"Hel"}}\n\n'
    "event: content_block_delta\n"
    'data: {"type":"content_block_delta","index":0,"delta":'
    '{"type":"text_delta","text":"lo"}}\n\n'
    "event: content_block_stop\n"
    'data: {"type":"content_block_stop","index":0}\n\n'
    "event: content_block_start\n"
    'data: {"type":"content_block_start","index":1,"content_block":'
    '{"type":"tool_use","id":"c1","name":"lookup","input":{}}}\n\n'
    "event: content_block_delta\n"
    'data: {"type":"content_block_delta","index":1,"delta":'
    '{"type":"input_json_delta","partial_json":"{\\"q\\":"}}\n\n'
    "event: content_block_delta\n"
    'data: {"type":"content_block_delta","index":1,"delta":'
    '{"type":"input_json_delta","partial_json":"\\"x\\"}"}}\n\n'
    "event: content_block_stop\n"
    'data: {"type":"content_block_stop","index":1}\n\n'
    "event: message_delta\n"
    'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},'
    '"usage":{"output_tokens":5}}\n\n'
    "event: message_stop\n"
    'data: {"type":"message_stop"}\n\n'
)


# --- Responses codec -------------------------------------------------------


def test_responses_build_payload_with_tools_and_history() -> None:
    call = make_call(
        model="default",
        max_output_tokens=256,
        tools=[LOOKUP_TOOL],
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
    payload = ResponsesCodec.build_payload(call, stream=False)
    assert payload["model"] == "upstream-chat"
    assert payload["max_output_tokens"] == 256
    assert payload["stream"] is False
    assert payload["input"][0] == {"role": "system", "content": "be brief"}
    assert payload["input"][1] == {"role": "user", "content": "hi"}
    assert payload["input"][2]["type"] == "function_call"
    assert payload["input"][2]["call_id"] == "c1"
    assert json.loads(payload["input"][2]["arguments"]) == {"q": "x"}
    assert payload["input"][3] == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": "ok",
    }
    assert payload["tools"][0] == {
        "type": "function",
        "name": "lookup",
        "description": "look something up",
        "parameters": LOOKUP_TOOL["input_schema"],
    }
    assert payload["tool_choice"] == {"type": "function", "name": "lookup"}


def test_responses_build_payload_stream_and_string_tool_choice() -> None:
    call = make_call(tools=[LOOKUP_TOOL], tool_choice="required")
    payload = ResponsesCodec.build_payload(call, stream=True)
    assert payload["stream"] is True
    assert payload["tool_choice"] == "required"

    plain = ResponsesCodec.build_payload(make_call(), stream=False)
    assert "tools" not in plain
    assert "tool_choice" not in plain


def test_responses_build_payload_maps_sampling_and_text_format() -> None:
    sampled = ResponsesCodec.build_payload(make_call(temperature=0.4, top_p=0.9), stream=False)
    assert sampled["temperature"] == 0.4
    assert sampled["top_p"] == 0.9

    plain = ResponsesCodec.build_payload(make_call(), stream=False)
    assert "temperature" not in plain
    assert "top_p" not in plain
    assert "text" not in plain

    json_object = ResponsesCodec.build_payload(
        make_call(response_format="json_object"),
        stream=False,
    )
    assert json_object["text"] == {"format": {"type": "json_object"}}

    json_schema = ResponsesCodec.build_payload(
        make_call(
            response_format={
                "type": "json_schema",
                "name": "answer",
                "json_schema": {"type": "object", "properties": {"a": {"type": "string"}}},
                "strict": False,
            }
        ),
        stream=False,
    )
    assert json_schema["text"] == {
        "format": {
            "type": "json_schema",
            "name": "answer",
            "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            "strict": False,
        }
    }


@pytest.mark.parametrize("field", ["seed", "stop"])
def test_responses_rejects_parameters_absent_from_the_reference(field: str) -> None:
    values: dict[str, object] = {"seed": 7, "stop": ["END"]}
    with pytest.raises(InvalidRequest) as caught:
        ResponsesCodec.build_payload(make_call(**{field: values[field]}), stream=False)
    assert caught.value.details["field"] == field
    assert caught.value.details["protocol"] == "openai_responses"


def test_responses_parse_reply_text_tools_and_usage() -> None:
    reply = ResponsesCodec.parse_reply(
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "Hel"},
                        {"type": "output_text", "text": "lo"},
                    ],
                },
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "lookup",
                    "arguments": '{"q":"x"}',
                },
                {"type": "reasoning", "summary": []},
            ],
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "input_tokens_details": {"cached_tokens": 1},
            },
        }
    )
    assert [part.text for part in reply.message.content] == ["Hel", "lo"]
    assert reply.message.tool_calls[0].arguments == {"q": "x"}
    assert reply.finish_reason == "tool_calls"
    assert reply.usage is not None
    assert reply.usage.input_tokens == 5
    assert reply.usage.output_tokens == 2
    assert reply.usage.cached_tokens == 1


def test_responses_parse_reply_length_and_content_filter() -> None:
    length = ResponsesCodec.parse_reply(
        {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}],
        }
    )
    assert length.finish_reason == "length"

    with pytest.raises(ContentFiltered):
        ResponsesCodec.parse_reply(
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
                "output": [],
            }
        )
    with pytest.raises(ContentFiltered):
        ResponsesCodec.parse_reply(
            {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}],
            }
        )


def test_responses_parse_reply_reasoning_item() -> None:
    reply = ResponsesCodec.parse_reply(
        {
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "thought"}],
                    "encrypted_content": "enc-token",
                },
                {"type": "message", "content": [{"type": "output_text", "text": "hi"}]},
            ],
        }
    )
    assert reply.message.reasoning == (ReasoningPart(text="thought", signature="enc-token"),)

    # An empty reasoning item has nothing to represent and yields no part.
    empty = ResponsesCodec.parse_reply(
        {"status": "completed", "output": [{"type": "reasoning", "summary": []}]}
    )
    assert empty.message.reasoning == ()


def test_responses_reasoning_item_error_conditions() -> None:
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply(
            {
                "status": "completed",
                "output": [
                    {"type": "reasoning", "summary": [{"type": "mystery", "text": "x"}]},
                ],
            }
        )
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply(
            {"status": "completed", "output": [{"type": "reasoning", "encrypted_content": 5}]}
        )
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply(
            {"status": "completed", "output": [{"type": "reasoning", "summary": "nope"}]}
        )


def test_responses_stream_decoder_reasoning_text_and_signature() -> None:
    lines = [
        'data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1",'
        '"delta":"th"}\n\n',
        'data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1",'
        '"delta":"ink"}\n\n',
        'data: {"type":"response.reasoning_summary_text.done","item_id":"rs_1",'
        '"text":"think"}\n\n',
        'data: {"type":"response.reasoning_text.delta","item_id":"rs_1","delta":"!"}\n\n',
        'data: {"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning",'
        '"summary":[{"type":"summary_text","text":"think!"}],"encrypted_content":"enc-token"}}\n\n',
        'data: {"type":"response.output_text.delta","delta":"answer"}\n\n',
        'data: {"type":"response.completed","response":{"status":"completed","output":['
        '{"id":"rs_1","type":"reasoning","summary":[{"type":"summary_text","text":"think!"}],'
        '"encrypted_content":"enc-token"}],"usage":{"input_tokens":3,"output_tokens":2}}}\n\n',
    ]
    decoder = ResponsesStreamDecoder()
    deltas = []
    for line in lines:
        deltas.extend(decoder.feed_sse_line(line))
    deltas.extend(decoder.finish())

    reasoning = [delta for delta in deltas if isinstance(delta, ProviderReasoningDelta)]
    # The signature is emitted once, from the item's final form, not twice
    # (output_item.done and response.completed repeat the same item).
    assert [(delta.text, delta.signature) for delta in reasoning] == [
        ("th", None),
        ("ink", None),
        ("!", None),
        ("", "enc-token"),
    ]
    assert [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)] == ["answer"]
    assert isinstance(deltas[-1], ProviderFinished)

    with pytest.raises(UpstreamUnavailable):
        ResponsesStreamDecoder().feed_sse_line(
            'data: {"type":"response.reasoning_summary_text.delta","delta":1}'
        )


def test_responses_replays_reasoning_history() -> None:
    call = make_call(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {
                "role": "assistant",
                "reasoning": [{"text": "thought", "signature": "enc-token"}],
            },
        ]
    )
    payload = ResponsesCodec.build_payload(call, stream=False)
    assert payload["input"][1] == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "thought"}],
        "encrypted_content": "enc-token",
    }


def test_responses_refuses_unrepresentable_reasoning_history() -> None:
    call = make_call(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {
                "role": "assistant",
                "reasoning": [{"provider_data": {"redacted_thinking": "opaque"}}],
            },
        ]
    )
    with pytest.raises(InvalidRequest) as caught:
        ResponsesCodec.build_payload(call, stream=False)
    assert caught.value.details["field"] == "messages[1].reasoning"


def test_responses_parse_reply_error_conditions() -> None:
    with pytest.raises(ContextLengthExceeded):
        ResponsesCodec.parse_reply(
            {
                "status": "failed",
                "error": {"code": "context_length_exceeded", "message": "too long"},
                "output": [],
            }
        )
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply({"status": "in_progress", "output": []})
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply({"status": "mystery", "output": []})
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply({"status": "completed", "output": "nope"})
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply({"status": "completed", "output": [{"type": "web_search_call"}]})
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_reply(
            {
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "lookup",
                        "arguments": "not-json",
                    }
                ],
            }
        )
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_usage({"input_tokens": True, "output_tokens": 1})
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.parse_usage(
            {
                "input_tokens": 1,
                "output_tokens": 1,
                "input_tokens_details": {"cached_tokens": 2},
            }
        )


def test_responses_stream_decoder_text_tool_calls_and_usage() -> None:
    decoder = ResponsesStreamDecoder()
    deltas = []
    for line in RESPONSES_SSE.splitlines():
        deltas.extend(decoder.feed_sse_line(line))
    deltas.extend(decoder.finish())

    text = [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)]
    assert text == ["Hel", "lo"]
    started = [delta for delta in deltas if isinstance(delta, ProviderToolCallStarted)]
    assert [(delta.id, delta.name) for delta in started] == [("c1", "lookup")]
    fragments = [
        delta.delta for delta in deltas if isinstance(delta, ProviderToolCallArgumentsDelta)
    ]
    assert fragments == ['{"q":', '"x"}']
    finished_calls = [delta for delta in deltas if isinstance(delta, ProviderToolCallFinished)]
    assert len(finished_calls) == 1
    assert finished_calls[0].arguments == {"q": "x"}
    final = deltas[-1]
    assert isinstance(final, ProviderFinished)
    assert final.finish_reason == "tool_calls"
    assert final.usage is not None
    assert final.usage.input_tokens == 10
    assert final.usage.output_tokens == 5


def test_responses_stream_decoder_incomplete_and_errors() -> None:
    decoder = ResponsesStreamDecoder()
    deltas = decoder.feed_sse_line(
        'data: {"type":"response.incomplete","response":{"status":"incomplete",'
        '"incomplete_details":{"reason":"max_output_tokens"},"output":[]}}'
    )
    assert isinstance(deltas[-1], ProviderFinished)
    assert deltas[-1].finish_reason == "length"

    with pytest.raises(UpstreamRateLimited):
        ResponsesStreamDecoder().feed_sse_line(
            'data: {"type":"error","code":"rate_limit_exceeded","message":"slow down"}'
        )
    with pytest.raises(UpstreamUnavailable):
        ResponsesStreamDecoder().feed_sse_line("data: not-json")
    with pytest.raises(UpstreamUnavailable):
        ResponsesStreamDecoder().feed_sse_line("data: []")
    with pytest.raises(UpstreamUnavailable):
        ResponsesStreamDecoder().feed_sse_line('data: {"delta":"no type"}')
    with pytest.raises(UpstreamUnavailable):
        ResponsesStreamDecoder().feed_sse_line(
            'data: {"type":"response.output_item.done","item":{"id":"fc_1",'
            '"type":"function_call","call_id":"c1","name":"lookup","arguments":"not-json"}}'
        )
    with pytest.raises(UpstreamUnavailable):
        ResponsesStreamDecoder().finish()


def test_responses_upstream_http_error_mapping() -> None:
    with pytest.raises(UpstreamRateLimited) as caught:
        ResponsesCodec.raise_for_upstream(
            429,
            {"retry-after": "2"},
            '{"error":{"code":"rate_limit_exceeded","message":"slow down"}}',
        )
    assert caught.value.retry_after == 2.0
    assert caught.value.details["upstream_status"] == 429

    with pytest.raises(ContextLengthExceeded):
        ResponsesCodec.raise_for_upstream(
            400,
            {},
            '{"error":{"code":"context_length_exceeded","message":"too long"}}',
        )
    with pytest.raises(ContentFiltered):
        ResponsesCodec.raise_for_upstream(
            400,
            {},
            '{"error":{"message":"blocked by content policy"}}',
        )
    with pytest.raises(InvalidRequest):
        ResponsesCodec.raise_for_upstream(400, {}, '{"error":{"message":"bad parameter"}}')
    with pytest.raises(ContextLengthExceeded):
        ResponsesCodec.raise_for_upstream(413, {}, "")
    with pytest.raises(UpstreamTimeout):
        ResponsesCodec.raise_for_upstream(504, {}, "")
    with pytest.raises(UpstreamUnavailable):
        ResponsesCodec.raise_for_upstream(503, {}, "")


# --- Anthropic codec -------------------------------------------------------


def test_anthropic_build_payload_system_messages_and_tools() -> None:
    call = make_call(
        max_output_tokens=256,
        tools=[LOOKUP_TOOL],
        tool_choice="required",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "name": "lookup", "arguments": {"q": "x"}},
                    {"id": "c2", "name": "lookup", "arguments": {"q": "y"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "ok"}]},
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "no"}]},
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ],
    )
    payload = AnthropicCodec.build_payload(call, stream=False)
    assert payload["model"] == "upstream-chat"
    assert payload["max_tokens"] == 256
    assert payload["stream"] is False
    assert payload["system"] == "be brief"
    messages = payload["messages"]
    assert messages[0] == {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"][0] == {
        "type": "tool_use",
        "id": "c1",
        "name": "lookup",
        "input": {"q": "x"},
    }
    assert messages[1]["content"][1]["id"] == "c2"
    assert messages[2]["role"] == "user"
    assert messages[2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "c1",
        "content": "ok",
    }
    assert messages[2]["content"][1]["tool_use_id"] == "c2"
    assert messages[2]["content"][2] == {"type": "text", "text": "next"}
    assert payload["tools"][0] == {
        "name": "lookup",
        "description": "look something up",
        "input_schema": LOOKUP_TOOL["input_schema"],
    }
    assert payload["tool_choice"] == {"type": "any"}


def test_anthropic_maps_stop_and_json_schema_output() -> None:
    call = make_call(
        stop=["END", "STOP"],
        response_format={
            "type": "json_schema",
            "name": "answer",
            "json_schema": {"type": "object", "properties": {"a": {"type": "string"}}},
        },
    )
    payload = AnthropicCodec.build_payload(call, stream=False)
    assert payload["stop_sequences"] == ["END", "STOP"]
    assert payload["output_config"] == {
        "format": {
            "type": "json_schema",
            "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
        }
    }


@pytest.mark.parametrize("field", ["temperature", "top_p", "seed"])
def test_anthropic_rejects_parameters_absent_from_the_reference(field: str) -> None:
    values: dict[str, object] = {"temperature": 0.2, "top_p": 0.5, "seed": 7}
    with pytest.raises(InvalidRequest) as caught:
        AnthropicCodec.build_payload(make_call(**{field: values[field]}), stream=False)
    assert caught.value.details["field"] == field
    assert caught.value.details["protocol"] == "anthropic_messages"


def test_anthropic_rejects_unsupported_structured_output() -> None:
    with pytest.raises(InvalidRequest) as caught:
        AnthropicCodec.build_payload(make_call(response_format="json_object"), stream=False)
    assert caught.value.details["field"] == "response_format"

    non_strict = make_call(
        response_format={
            "type": "json_schema",
            "name": "answer",
            "json_schema": {"type": "object"},
            "strict": False,
        }
    )
    with pytest.raises(InvalidRequest) as caught:
        AnthropicCodec.build_payload(non_strict, stream=False)
    assert caught.value.details["field"] == "response_format.strict"


def test_anthropic_tool_choice_mapping_and_omission() -> None:
    tools = [LOOKUP_TOOL]
    auto = AnthropicCodec.build_payload(make_call(tools=tools), stream=False)
    assert auto["tool_choice"] == {"type": "auto"}
    none = AnthropicCodec.build_payload(
        make_call(tools=tools, tool_choice="none"),
        stream=False,
    )
    assert none["tool_choice"] == {"type": "none"}
    named = AnthropicCodec.build_payload(
        make_call(tools=tools, tool_choice={"name": "lookup"}),
        stream=False,
    )
    assert named["tool_choice"] == {"type": "tool", "name": "lookup"}

    plain = AnthropicCodec.build_payload(make_call(), stream=False)
    assert "tools" not in plain
    assert "tool_choice" not in plain
    no_tools_none = AnthropicCodec.build_payload(
        make_call(tool_choice="none"),
        stream=False,
    )
    assert "tool_choice" not in no_tools_none


def test_anthropic_build_payload_rejects_empty_content() -> None:
    call = make_call(
        messages=[{"role": "user", "content": [{"type": "text", "text": ""}]}],
    )
    with pytest.raises(InvalidRequest):
        AnthropicCodec.build_payload(call, stream=False)


def test_anthropic_parse_reply_text_tools_and_cached_usage() -> None:
    reply = AnthropicCodec.parse_reply(
        {
            "type": "message",
            "content": [
                {"type": "text", "text": "Hel"},
                {"type": "thinking", "thinking": "hidden"},
                {"type": "tool_use", "id": "c1", "name": "lookup", "input": {"q": "x"}},
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "cache_read_input_tokens": 1,
                "cache_creation_input_tokens": 3,
            },
        }
    )
    assert [part.text for part in reply.message.content] == ["Hel"]
    assert reply.message.tool_calls[0].arguments == {"q": "x"}
    assert reply.finish_reason == "tool_calls"
    assert reply.usage is not None
    assert reply.usage.input_tokens == 9
    assert reply.usage.output_tokens == 2
    assert reply.usage.cached_tokens == 1


def test_anthropic_stop_reason_mapping() -> None:
    assert AnthropicCodec.map_stop_reason("end_turn") == "stop"
    assert AnthropicCodec.map_stop_reason("stop_sequence") == "stop"
    assert AnthropicCodec.map_stop_reason("pause_turn") == "stop"
    assert AnthropicCodec.map_stop_reason("tool_use") == "tool_calls"
    assert AnthropicCodec.map_stop_reason("max_tokens") == "length"
    assert AnthropicCodec.map_stop_reason("refusal") == "content_filter"
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.map_stop_reason("mystery")


def test_anthropic_parse_reply_error_conditions() -> None:
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.parse_reply({"type": "message", "content": [], "stop_reason": "weird"})
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.parse_reply(
            {
                "type": "message",
                "content": [{"type": "image", "source": {}}],
                "stop_reason": "end_turn",
            }
        )
    with pytest.raises(ContentFiltered):
        AnthropicCodec.parse_reply(
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "content policy"},
            }
        )
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.parse_usage({"input_tokens": -1, "output_tokens": 1})


def test_anthropic_parse_reply_thinking_and_redacted() -> None:
    reply = AnthropicCodec.parse_reply(
        {
            "type": "message",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "answer"},
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 3,
                "output_tokens": 5,
                "output_tokens_details": {"thinking_tokens": 4},
            },
        }
    )
    assert reply.message.reasoning == (
        ReasoningPart(text="hmm", signature="sig"),
        ReasoningPart(provider_data={"redacted_thinking": "opaque"}),
    )
    assert reply.usage is not None
    assert reply.usage.reasoning_tokens == 4

    # An entirely empty thinking block yields no part.
    empty = AnthropicCodec.parse_reply(
        {
            "type": "message",
            "content": [{"type": "thinking", "thinking": "", "signature": ""}],
            "stop_reason": "end_turn",
        }
    )
    assert empty.message.reasoning == ()


def test_anthropic_thinking_block_error_conditions() -> None:
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.parse_reply(
            {
                "type": "message",
                "content": [{"type": "thinking", "thinking": 1}],
                "stop_reason": "end_turn",
            }
        )
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.parse_reply(
            {
                "type": "message",
                "content": [{"type": "redacted_thinking", "data": ""}],
                "stop_reason": "end_turn",
            }
        )


def test_anthropic_replays_thinking_before_text() -> None:
    call = make_call(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "answer"}],
                "reasoning": [
                    {"text": "hmm", "signature": "sig"},
                    {"provider_data": {"redacted_thinking": "opaque"}},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ]
    )
    payload = AnthropicCodec.build_payload(call, stream=False)
    assert payload["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "hmm", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": "answer"},
    ]


def test_anthropic_refuses_unrepresentable_reasoning_history() -> None:
    unsigned = make_call(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "answer"}],
                "reasoning": [{"text": "no signature"}],
            },
        ]
    )
    with pytest.raises(InvalidRequest) as caught:
        AnthropicCodec.build_payload(unsigned, stream=False)
    assert caught.value.details["field"] == "messages[1].reasoning"

    unknown_data = make_call(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "answer"}],
                "reasoning": [{"provider_data": {"foreign": "x"}}],
            },
        ]
    )
    with pytest.raises(InvalidRequest):
        AnthropicCodec.build_payload(unknown_data, stream=False)


def test_anthropic_stream_decoder_thinking_and_signature() -> None:
    lines = [
        'data: {"type":"content_block_start","index":0,"content_block":'
        '{"type":"thinking","thinking":""}}\n\n',
        'data: {"type":"content_block_delta","index":0,"delta":'
        '{"type":"thinking_delta","thinking":"hmm"}}\n\n',
        'data: {"type":"content_block_delta","index":0,"delta":'
        '{"type":"signature_delta","signature":"sig"}}\n\n',
        'data: {"type":"content_block_stop","index":0}\n\n',
        'data: {"type":"content_block_start","index":1,"content_block":'
        '{"type":"text","text":""}}\n\n',
        'data: {"type":"content_block_delta","index":1,"delta":'
        '{"type":"text_delta","text":"answer"}}\n\n',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        '"usage":{"output_tokens":5}}\n\n',
        'data: {"type":"message_stop"}\n\n',
    ]
    decoder = AnthropicStreamDecoder()
    deltas = []
    for line in lines:
        deltas.extend(decoder.feed_sse_line(line))

    reasoning = [delta for delta in deltas if isinstance(delta, ProviderReasoningDelta)]
    assert [(delta.text, delta.signature) for delta in reasoning] == [
        ("hmm", None),
        ("", "sig"),
    ]
    assert [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)] == ["answer"]
    assert isinstance(deltas[-1], ProviderFinished)


def test_anthropic_stream_decoder_redacted_thinking_fails_loudly() -> None:
    with pytest.raises(UpstreamUnavailable) as caught:
        AnthropicStreamDecoder().feed_sse_line(
            'data: {"type":"content_block_start","index":0,"content_block":'
            '{"type":"redacted_thinking","data":"opaque"}}'
        )
    assert caught.value.details["block_type"] == "redacted_thinking"


def test_anthropic_stream_decoder_text_tool_calls_and_usage() -> None:
    decoder = AnthropicStreamDecoder()
    deltas = []
    for line in ANTHROPIC_SSE.splitlines():
        deltas.extend(decoder.feed_sse_line(line))
    deltas.extend(decoder.finish())

    text = [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)]
    assert text == ["Hel", "lo"]
    started = [delta for delta in deltas if isinstance(delta, ProviderToolCallStarted)]
    assert [(delta.id, delta.name) for delta in started] == [("c1", "lookup")]
    fragments = [
        delta.delta for delta in deltas if isinstance(delta, ProviderToolCallArgumentsDelta)
    ]
    assert fragments == ['{"q":', '"x"}']
    finished_calls = [delta for delta in deltas if isinstance(delta, ProviderToolCallFinished)]
    assert len(finished_calls) == 1
    assert finished_calls[0].arguments == {"q": "x"}
    final = deltas[-1]
    assert isinstance(final, ProviderFinished)
    assert final.finish_reason == "tool_calls"
    assert final.usage is not None
    assert final.usage.input_tokens == 6
    assert final.usage.output_tokens == 5
    assert final.usage.cached_tokens == 1


def test_anthropic_stream_decoder_initial_input_and_errors() -> None:
    decoder = AnthropicStreamDecoder()
    deltas = decoder.feed_sse_line(
        'data: {"type":"content_block_start","index":0,"content_block":'
        '{"type":"tool_use","id":"c1","name":"lookup","input":{"q":"x"}}}'
    )
    assert isinstance(deltas[0], ProviderToolCallStarted)
    finished = decoder.feed_sse_line('data: {"type":"content_block_stop","index":0}')
    assert isinstance(finished[0], ProviderToolCallFinished)
    assert finished[0].arguments == {"q": "x"}

    with pytest.raises(UpstreamRateLimited):
        AnthropicStreamDecoder().feed_sse_line(
            'data: {"type":"error","error":{"type":"rate_limit_error","message":"slow"}}'
        )
    with pytest.raises(UpstreamUnavailable):
        AnthropicStreamDecoder().feed_sse_line("data: not-json")
    with pytest.raises(UpstreamUnavailable):
        AnthropicStreamDecoder().feed_sse_line(
            'data: {"type":"content_block_delta","index":0,"delta":'
            '{"type":"input_json_delta","partial_json":"{}"}}'
        )
    with pytest.raises(UpstreamUnavailable):
        AnthropicStreamDecoder().finish()

    bad_json = AnthropicStreamDecoder()
    bad_json.feed_sse_line(
        'data: {"type":"content_block_start","index":0,"content_block":'
        '{"type":"tool_use","id":"c1","name":"lookup","input":{}}}'
    )
    bad_json.feed_sse_line(
        'data: {"type":"content_block_delta","index":0,"delta":'
        '{"type":"input_json_delta","partial_json":"not-json"}}'
    )
    with pytest.raises(UpstreamUnavailable):
        bad_json.feed_sse_line('data: {"type":"content_block_stop","index":0}')


def test_anthropic_upstream_http_error_mapping() -> None:
    with pytest.raises(UpstreamRateLimited) as caught:
        AnthropicCodec.raise_for_upstream(
            429,
            {"retry-after": "1.5"},
            '{"type":"error","error":{"type":"rate_limit_error","message":"slow"}}',
        )
    assert caught.value.retry_after == 1.5
    assert caught.value.details["upstream_code"] == "rate_limit_error"

    with pytest.raises(ContextLengthExceeded):
        AnthropicCodec.raise_for_upstream(
            400,
            {},
            '{"type":"error","error":{"type":"invalid_request_error",'
            '"message":"prompt is too long"}}',
        )
    with pytest.raises(InvalidRequest):
        AnthropicCodec.raise_for_upstream(
            400,
            {},
            '{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}',
        )
    with pytest.raises(UpstreamUnavailable):
        AnthropicCodec.raise_for_upstream(
            529,
            {},
            '{"type":"error","error":{"type":"overloaded_error","message":"busy"}}',
        )


# --- Provider clients ------------------------------------------------------


def test_responses_sync_complete_and_stream() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=responses_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIResponsesProvider(openai_settings(), client=client)
        reply = provider.complete(make_call())

    assert captured["url"] == "https://provider.example/v1/responses"
    assert captured["authorization"] == "Bearer sk-test"
    assert captured["payload"]["model"] == "upstream-chat"
    assert captured["payload"]["stream"] is False
    assert isinstance(reply, ProviderReply)
    assert reply.message.content[0].text == "hello"
    assert reply.usage is not None
    assert reply.usage.input_tokens == 3

    def stream_handler(request: httpx.Request) -> httpx.Response:
        captured["stream_payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=RESPONSES_SSE.encode(),
            headers={"content-type": "text/event-stream"},
        )

    with httpx.Client(transport=httpx.MockTransport(stream_handler)) as client:
        provider = OpenAIResponsesProvider(openai_settings(), client=client)
        deltas = list(provider.stream(make_call(stream=True)))

    assert captured["stream_payload"]["stream"] is True
    assert [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)] == [
        "Hel",
        "lo",
    ]
    assert isinstance(deltas[-1], ProviderFinished)


def test_responses_sync_error_and_timeout_mapping() -> None:
    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "3"},
            json={"error": {"code": "rate_limit_exceeded", "message": "slow"}},
        )

    with httpx.Client(transport=httpx.MockTransport(rate_limited)) as client:
        provider = OpenAIResponsesProvider(openai_settings(), client=client)
        with pytest.raises(UpstreamRateLimited) as caught:
            provider.complete(make_call())
    assert caught.value.retry_after == 3.0

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        provider = OpenAIResponsesProvider(openai_settings(), client=client)
        with pytest.raises(UpstreamTimeout):
            provider.complete(make_call())


async def test_responses_async_complete_and_stream() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=responses_body())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AsyncOpenAIResponsesProvider(openai_settings(), client=client)
        reply = await provider.complete(make_call())

    assert captured["url"] == "https://provider.example/v1/responses"
    assert reply.message.content[0].text == "hello"

    async def stream_handler(request: httpx.Request) -> httpx.Response:
        captured["stream_payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=RESPONSES_SSE.encode(),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)) as client:
        provider = AsyncOpenAIResponsesProvider(openai_settings(), client=client)
        deltas = [delta async for delta in provider.stream(make_call(stream=True))]

    assert captured["stream_payload"]["stream"] is True
    assert isinstance(deltas[-1], ProviderFinished)


def test_anthropic_sync_complete_headers_and_stream() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-api-key")
        captured["version"] = request.headers.get("anthropic-version")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=anthropic_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(anthropic_settings(), client=client)
        reply = provider.complete(make_call())

    assert captured["url"] == "https://anthropic.example/v1/messages"
    assert captured["api_key"] == "sk-ant-test"
    assert captured["version"] == "2023-06-01"
    assert captured["payload"]["max_tokens"] == 1024
    assert captured["payload"]["stream"] is False
    assert reply.message.content[0].text == "hello"
    assert reply.finish_reason == "stop"

    def stream_handler(request: httpx.Request) -> httpx.Response:
        captured["stream_payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=ANTHROPIC_SSE.encode(),
            headers={"content-type": "text/event-stream"},
        )

    with httpx.Client(transport=httpx.MockTransport(stream_handler)) as client:
        provider = AnthropicProvider(anthropic_settings(), client=client)
        deltas = list(provider.stream(make_call(stream=True)))

    assert captured["stream_payload"]["stream"] is True
    assert [delta.text for delta in deltas if isinstance(delta, ProviderTextDelta)] == [
        "Hel",
        "lo",
    ]
    assert isinstance(deltas[-1], ProviderFinished)


def test_anthropic_wire_payload_carries_stop_sequences() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=anthropic_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(anthropic_settings(), client=client)
        provider.complete(make_call(stop=["END"]))

    assert captured["payload"]["stop_sequences"] == ["END"]
    assert "temperature" not in captured["payload"]


def test_responses_wire_payload_carries_temperature_and_text_format() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=responses_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIResponsesProvider(openai_settings(), client=client)
        provider.complete(
            make_call(
                temperature=0.2,
                response_format={
                    "type": "json_schema",
                    "name": "answer",
                    "json_schema": {"type": "object"},
                },
            )
        )

    assert captured["payload"]["temperature"] == 0.2
    assert captured["payload"]["text"] == {
        "format": {
            "type": "json_schema",
            "name": "answer",
            "schema": {"type": "object"},
            "strict": True,
        }
    }


def test_anthropic_sync_error_and_timeout_mapping() -> None:
    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "2"},
            json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}},
        )

    with httpx.Client(transport=httpx.MockTransport(rate_limited)) as client:
        provider = AnthropicProvider(anthropic_settings(), client=client)
        with pytest.raises(UpstreamRateLimited) as caught:
            provider.complete(make_call())
    assert caught.value.retry_after == 2.0

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        provider = AnthropicProvider(anthropic_settings(), client=client)
        with pytest.raises(UpstreamTimeout):
            provider.complete(make_call())


async def test_anthropic_async_complete_and_stream() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-api-key")
        return httpx.Response(200, json=anthropic_body())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AsyncAnthropicProvider(anthropic_settings(), client=client)
        reply = await provider.complete(make_call())

    assert captured["url"] == "https://anthropic.example/v1/messages"
    assert captured["api_key"] == "sk-ant-test"
    assert reply.message.content[0].text == "hello"

    async def stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=ANTHROPIC_SSE.encode(),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(stream_handler)) as client:
        provider = AsyncAnthropicProvider(anthropic_settings(), client=client)
        deltas = [delta async for delta in provider.stream(make_call(stream=True))]

    assert isinstance(deltas[-1], ProviderFinished)
    assert deltas[-1].usage is not None
    assert deltas[-1].usage.output_tokens == 5


# --- Registry and configuration -------------------------------------------


def test_registry_names_and_default() -> None:
    assert ProviderRegistry.DEFAULT == "openai_chat"
    assert ProviderRegistry.resolve(None) == "openai_chat"
    assert ProviderRegistry.resolve("openai_responses") == "openai_responses"
    assert ProviderRegistry.resolve("anthropic_messages") == "anthropic_messages"
    with pytest.raises(ValueError):
        ProviderRegistry.resolve("unknown_protocol")


def test_registry_settings_for_each_protocol() -> None:
    connection = ProviderConnection(
        base_url="https://provider.example/v1/",
        api_key=SecretStr("sk-test"),
    )
    chat = ProviderRegistry.settings_for("openai_chat", connection)
    responses = ProviderRegistry.settings_for("openai_responses", connection)
    anthropic = ProviderRegistry.settings_for("anthropic_messages", connection)
    assert isinstance(chat, OpenAICompatibleSettings)
    assert isinstance(responses, OpenAICompatibleSettings)
    assert isinstance(anthropic, AnthropicSettings)
    assert chat.base_url == "https://provider.example/v1"
    assert anthropic.anthropic_version == "2023-06-01"
    assert "sk-test" not in repr(anthropic)

    legacy = ProviderConnection(
        base_url="https://provider.example/v1",
        max_tokens_field="max_tokens",
    )
    assert ProviderRegistry.settings_for("openai_chat", legacy).max_tokens_field == "max_tokens"


def test_registry_builds_track_clients() -> None:
    connection = ProviderConnection(
        base_url="https://provider.example/v1",
        api_key=SecretStr("sk-test"),
    )
    chat_settings = ProviderRegistry.settings_for("openai_chat", connection)
    responses_settings = ProviderRegistry.settings_for("openai_responses", connection)
    anthropic = ProviderRegistry.settings_for("anthropic_messages", connection)

    assert isinstance(
        ProviderRegistry.sync_provider("openai_chat", chat_settings),
        OpenAICompatibleProvider,
    )
    assert isinstance(
        ProviderRegistry.sync_provider("openai_responses", responses_settings),
        OpenAIResponsesProvider,
    )
    assert isinstance(
        ProviderRegistry.sync_provider("anthropic_messages", anthropic),
        AnthropicProvider,
    )
    assert isinstance(
        ProviderRegistry.async_provider("openai_chat", chat_settings),
        AsyncOpenAICompatibleProvider,
    )
    assert isinstance(
        ProviderRegistry.async_provider("openai_responses", responses_settings),
        AsyncOpenAIResponsesProvider,
    )
    assert isinstance(
        ProviderRegistry.async_provider("anthropic_messages", anthropic),
        AsyncAnthropicProvider,
    )
    with pytest.raises(ValueError):
        ProviderRegistry.sync_provider("anthropic_messages", chat_settings)


def test_responses_build_payload_with_image_parts() -> None:
    call = make_call(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/cat.png"},
                        "detail": "low",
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
    )
    payload = ResponsesCodec.build_payload(call, stream=False)
    assert payload["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {
                    "type": "input_image",
                    "image_url": "https://example.com/cat.png",
                    "detail": "low",
                },
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{TINY_PNG_BASE64}",
                    "detail": "auto",
                },
            ],
        }
    ]


def test_responses_sync_sends_image_input() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=responses_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIResponsesProvider(openai_settings(), client=client)
        provider.complete(make_call(messages=[image_message()]))

    assert captured["payload"]["input"][0]["content"][1] == {
        "type": "input_image",
        "image_url": "https://example.com/cat.png",
        "detail": "auto",
    }


def test_anthropic_build_payload_with_image_parts() -> None:
    call = make_call(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": TINY_PNG_BASE64,
                        },
                    },
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/cat.png"},
                    },
                ],
            }
        ]
    )
    payload = AnthropicCodec.build_payload(call, stream=False)
    assert payload["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": TINY_PNG_BASE64,
                    },
                },
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.com/cat.png"},
                },
            ],
        }
    ]


def test_anthropic_rejects_unrepresentable_image_detail() -> None:
    call = make_call(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/cat.png"},
                        "detail": "high",
                    }
                ],
            }
        ]
    )
    with pytest.raises(InvalidRequest) as caught:
        AnthropicCodec.build_payload(call, stream=False)
    assert caught.value.details["provider"] == "anthropic_messages"
    assert caught.value.details["detail"] == "high"


def test_anthropic_sync_sends_image_blocks() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=anthropic_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(anthropic_settings(), client=client)
        provider.complete(make_call(messages=[image_message()]))

    content = captured["payload"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1] == {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/cat.png"},
    }
    assert content[2]["source"]["type"] == "base64"


def test_config_provider_protocol_defaults_and_override() -> None:
    default = LlmCenterConfig.from_env({})
    assert default.provider_protocol == "openai_chat"
    assert default.max_tokens_field == "max_completion_tokens"
    assert isinstance(default.provider_settings(), OpenAICompatibleSettings)

    legacy = LlmCenterConfig.from_env({"LLM_CENTER_MAX_TOKENS_FIELD": "max_tokens"})
    legacy_settings = legacy.provider_settings()
    assert isinstance(legacy_settings, OpenAICompatibleSettings)
    assert legacy_settings.max_tokens_field == "max_tokens"

    with pytest.raises(ValueError):
        LlmCenterConfig.from_env({"LLM_CENTER_MAX_TOKENS_FIELD": "max_output_tokens"})

    anthropic_config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_PROVIDER_PROTOCOL": "anthropic_messages",
            "LLM_CENTER_ANTHROPIC_VERSION": "2024-01-01",
        }
    )
    anthropic = anthropic_config.provider_settings()
    assert isinstance(anthropic, AnthropicSettings)
    assert anthropic.anthropic_version == "2024-01-01"

    azure_config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_PROVIDER_AUTH_STYLE": "api_key_header",
            "LLM_CENTER_PROVIDER_API_VERSION": "2024-10-21",
        }
    )
    azure = azure_config.provider_settings()
    assert isinstance(azure, OpenAICompatibleSettings)
    assert azure.auth_style == "api_key_header"
    assert azure.api_version == "2024-10-21"

    with pytest.raises(ValueError):
        LlmCenterConfig.from_env({"LLM_CENTER_PROVIDER_AUTH_STYLE": "basic"})
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env({"LLM_CENTER_PROVIDER_PROTOCOL": "unknown_protocol"})
