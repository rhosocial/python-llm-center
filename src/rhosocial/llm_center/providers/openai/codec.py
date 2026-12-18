# src/rhosocial/llm_center/providers/openai/codec.py

"""Pure wire translation between the normalized contract and OpenAI chat completions.

Everything here is protocol data in and protocol data out: no sockets, no
locks, no global state. Sync and async clients feed the same payload builder,
reply parser and stream decoder, so both tracks cannot drift apart.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from ...contracts.errors import ContentFiltered, InvalidRequest, UpstreamUnavailable
from ...contracts.inputs import ContractInput
from ...contracts.models import (
    AssistantMessage,
    Base64Source,
    ChatRequest,
    FinishReason,
    ImagePart,
    InputPart,
    JsonSchemaFormat,
    ReasoningPart,
    ResponseFormat,
    TextPart,
    ToolCall,
    ToolDefinition,
    UrlSource,
    Usage,
)
from ..base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReasoningDelta,
    ProviderReply,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)
from ..wire import SSEDecoder, WireCodec
from .settings import MaxTokensField


class OpenAICodec(WireCodec):
    """Provider-neutral data in, OpenAI-compatible chat completions data out."""

    #: Content-part types accepted in a normalized assistant reply.
    TEXT_PART_TYPES = frozenset({"text", "output_text"})

    @classmethod
    def build_payload(
        cls,
        call: ProviderCall,
        *,
        stream: bool,
        stream_usage: bool,
        max_tokens_field: MaxTokensField = "max_completion_tokens",
    ) -> dict[str, Any]:
        """Translate one normalized request into a chat completions body.

        ``max_tokens_field`` selects how the output budget is named on the
        wire: the current ``max_completion_tokens`` by default, or the legacy
        ``max_tokens`` for OpenAI-compatible gateways that predate it. Every
        other contract parameter here has a documented Chat Completions slot,
        so nothing is dropped.
        """
        request = call.request
        payload: dict[str, Any] = {
            "model": call.model.upstream_model,
            "messages": cls.build_messages(request),
            max_tokens_field: request.max_output_tokens,
            "stream": stream,
        }
        if request.tools:
            payload["tools"] = [cls.build_tool(tool) for tool in request.tools]
        if request.tools or request.tool_choice != "auto":
            payload["tool_choice"] = cls.build_tool_choice(request)
        cls.apply_sampling(payload, request)
        if request.response_format != "text":
            payload["response_format"] = cls.build_response_format(request.response_format)
        if stream and stream_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @classmethod
    def apply_sampling(cls, payload: dict[str, Any], request: ChatRequest) -> None:
        """Copy sampling parameters; an unset value means the provider default."""
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)

    @classmethod
    def build_response_format(cls, response_format: ResponseFormat) -> dict[str, Any]:
        """Translate the requested structured-output shape."""
        if response_format == "json_object":
            return {"type": "json_object"}
        if isinstance(response_format, JsonSchemaFormat):
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": response_format.name,
                    "schema": response_format.json_schema,
                    "strict": response_format.strict,
                    "description": response_format.description,
                },
            }
        raise InvalidRequest(
            "response_format is not a provider payload",
            details={"response_format": str(response_format)},
        )

    @classmethod
    def build_messages(cls, request: ChatRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for index, message in enumerate(request.messages):
            field = f"messages[{index}]"
            item: dict[str, Any] = {"role": message.role}
            if message.role == "assistant":
                if message.reasoning:
                    # Chat Completions documents no reasoning-history field. The
                    # DeepSeek/Qwen dialects accept ``reasoning_content`` back,
                    # but this codec speaks the documented OpenAI shape, so the
                    # history is refused instead of dropped or guessed at.
                    raise InvalidRequest(
                        "openai_chat cannot replay reasoning history",
                        details={"field": f"{field}.reasoning", "protocol": "openai_chat"},
                    )
                text = cls.text_content(message.content, provider="openai_chat", field=field)
                item["content"] = text if text else None
                if message.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments,
                                    ensure_ascii=False,
                                    sort_keys=True,
                                ),
                            },
                        }
                        for call in message.tool_calls
                    ]
            elif message.role == "tool":
                item["content"] = cls.text_content(
                    message.content, provider="openai_chat", field=field
                )
                item["tool_call_id"] = message.tool_call_id
            elif message.role == "user":
                item["content"] = cls.build_user_content(message.content, field)
            else:
                item["content"] = cls.text_content(
                    message.content, provider="openai_chat", field=field
                )
            messages.append(item)
        return messages

    @classmethod
    def build_user_content(
        cls,
        parts: tuple[InputPart, ...],
        field: str,
    ) -> str | list[dict[str, Any]]:
        """A plain string for text-only turns; a content array once media appears."""
        if not cls.has_media(parts):
            return cls.text_content(parts, provider="openai_chat", field=field)
        blocks: list[dict[str, Any]] = []
        for part in parts:
            if isinstance(part, TextPart):
                if part.text:
                    blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                blocks.append(cls.image_block(part, field=field))
            else:
                cls.reject_part(part, provider="openai_chat", field=field)
        return blocks

    @classmethod
    def image_block(cls, part: ImagePart, *, field: str) -> dict[str, Any]:
        """The chat-completions ``image_url`` block for one image part."""
        source = part.source
        if isinstance(source, UrlSource):
            url = source.url
        elif isinstance(source, Base64Source):
            url = cls.data_uri(source)
        else:
            cls.reject_part(part, provider="openai_chat", field=field)
        return {"type": "image_url", "image_url": {"url": url, "detail": part.detail}}

    @classmethod
    def build_tool(cls, tool: ToolDefinition) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }

    @classmethod
    def build_tool_choice(cls, request: ChatRequest) -> Any:
        choice = request.tool_choice
        if isinstance(choice, str):
            return choice
        return {"type": "function", "function": {"name": choice.name}}

    @classmethod
    def map_finish_reason(cls, raw: object) -> FinishReason:
        if raw == "stop":
            return "stop"
        if raw == "length":
            return "length"
        if raw in ("tool_calls", "function_call"):
            return "tool_calls"
        if raw == "content_filter":
            return "content_filter"
        raise UpstreamUnavailable(
            "provider returned an unsupported finish_reason",
            details={"finish_reason": str(raw)[:64]},
        )

    @classmethod
    def parse_reply(cls, data: object) -> ProviderReply:
        """Translate one non-streaming chat completions reply."""
        if not isinstance(data, Mapping):
            raise UpstreamUnavailable("provider reply is not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise UpstreamUnavailable("provider reply has no choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise UpstreamUnavailable("provider reply choice is not an object")
        message_raw = choice.get("message")
        if not isinstance(message_raw, Mapping):
            raise UpstreamUnavailable("provider reply has no message object")
        refusal = message_raw.get("refusal")
        if isinstance(refusal, str) and refusal:
            raise ContentFiltered("provider refused the response")

        parts = cls.parse_reply_content(message_raw.get("content"))
        calls = cls.parse_reply_tool_calls(message_raw.get("tool_calls"))
        reasoning = cls.parse_reply_reasoning(message_raw.get("reasoning_content"))
        try:
            message = AssistantMessage(
                content=tuple(parts),
                tool_calls=tuple(calls),
                reasoning=reasoning,
            )
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider message failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc
        finish_reason = cls.map_finish_reason(choice.get("finish_reason"))
        usage = cls.parse_usage(data.get("usage"))
        return ProviderReply(message=message, finish_reason=finish_reason, usage=usage)

    @classmethod
    def parse_reply_content(cls, content: object) -> list[TextPart]:
        if isinstance(content, str):
            return [TextPart(text=content)] if content else []
        if content is None:
            return []
        if isinstance(content, list):
            parts: list[TextPart] = []
            for item in content:
                if (
                    isinstance(item, Mapping)
                    and item.get("type") in cls.TEXT_PART_TYPES
                    and isinstance(item.get("text"), str)
                ):
                    if item["text"]:
                        parts.append(TextPart(text=str(item["text"])))
                    continue
                raise UpstreamUnavailable("provider returned an unsupported content part")
            return parts
        raise UpstreamUnavailable("provider message content has an unsupported type")

    @classmethod
    def parse_reply_reasoning(cls, raw: object) -> tuple[ReasoningPart, ...]:
        """Read the ``reasoning_content`` extension (DeepSeek, Qwen, GLM, Kimi).

        The OpenAI Chat Completions reference documents no reasoning field, so
        this is parsed as a compatible-provider extension only: an absent or
        empty value yields no part, and an unexpected shape is an explicit
        upstream failure instead of being dropped.
        """
        if raw is None:
            return ()
        if isinstance(raw, str):
            return (ReasoningPart(text=raw),) if raw else ()
        raise UpstreamUnavailable(
            "provider reasoning_content has an unsupported type",
            details={"field": "reasoning_content"},
        )

    @classmethod
    def parse_reply_tool_calls(cls, raw: object) -> list[ToolCall]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise UpstreamUnavailable("provider tool_calls is not a list")
        calls: list[ToolCall] = []
        for item in raw:
            if not isinstance(item, Mapping):
                raise UpstreamUnavailable("provider tool call is not an object")
            call_id = item.get("id")
            function = item.get("function")
            if not isinstance(call_id, str) or not call_id or not isinstance(function, Mapping):
                raise UpstreamUnavailable("provider tool call has no id or function")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise UpstreamUnavailable("provider tool call has no function name")
            raw_args = function.get("arguments", "")
            if isinstance(raw_args, Mapping):
                arguments = dict(raw_args)
            elif isinstance(raw_args, str):
                arguments = cls.parse_arguments(raw_args)
            else:
                raise UpstreamUnavailable("provider tool call arguments are malformed")
            try:
                calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
            except PydanticValidationError as exc:
                raise UpstreamUnavailable(
                    "provider tool call failed contract validation",
                    details={"errors": ContractInput.validation_errors(exc)},
                ) from exc
        return calls


class OpenAIStreamDecoder(SSEDecoder):
    """Accumulate chat-completions stream chunks into normalized deltas."""

    def __init__(self) -> None:
        super().__init__()
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._finish_reason: FinishReason | None = None
        self._usage: Usage | None = None
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    def accepts_input(self) -> bool:
        return not (self._finished or self.done)

    def feed(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        if self._finished:
            return []
        events: list[ProviderDelta] = []
        error = chunk.get("error")
        if error:
            raise UpstreamUnavailable(
                "provider stream reported an error event",
                details={"upstream_message": str(error)[:300]},
            )
        raw_usage = chunk.get("usage")
        if raw_usage is not None:
            usage = OpenAICodec.parse_usage(raw_usage)
            if usage is not None:
                self._usage = usage
        choices = chunk.get("choices")
        if choices is None:
            return events
        if not isinstance(choices, list):
            raise UpstreamUnavailable("provider stream chunk has invalid choices")
        if not choices:
            return events
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise UpstreamUnavailable("provider stream choice is not an object")
        delta = choice.get("delta") or {}
        if not isinstance(delta, Mapping):
            raise UpstreamUnavailable("provider stream delta is not an object")
        refusal = delta.get("refusal")
        if isinstance(refusal, str) and refusal:
            raise ContentFiltered("provider refused the response")
        # ``reasoning_content`` is a compatible-provider extension (DeepSeek,
        # Qwen, GLM, Kimi stream it before the visible content), not an OpenAI
        # Chat Completions field.
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str):
            if reasoning:
                events.append(ProviderReasoningDelta(text=reasoning))
        elif reasoning is not None:
            raise UpstreamUnavailable("provider stream reasoning_content is not text")
        content = delta.get("content")
        if isinstance(content, str):
            if content:
                events.append(ProviderTextDelta(text=content))
        elif content is not None:
            raise UpstreamUnavailable("provider stream content has an unsupported type")
        raw_tool_calls = delta.get("tool_calls")
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise UpstreamUnavailable("provider stream tool_calls is not a list")
            for raw_call in raw_tool_calls:
                events.extend(self.apply_tool_call_delta(raw_call))
        raw_finish = choice.get("finish_reason")
        if raw_finish is not None:
            self._finish_reason = OpenAICodec.map_finish_reason(raw_finish)
        return events

    def apply_tool_call_delta(self, raw_call: object) -> list[ProviderDelta]:
        if not isinstance(raw_call, Mapping):
            raise UpstreamUnavailable("provider stream tool call delta is not an object")
        index = raw_call.get("index", 0)
        if isinstance(index, bool) or not isinstance(index, int):
            raise UpstreamUnavailable("provider stream tool call index is not an integer")
        state = self._tool_calls.setdefault(
            index,
            {"id": None, "name": None, "arguments": [], "started": False},
        )
        call_id = raw_call.get("id")
        if call_id is not None:
            if not isinstance(call_id, str) or not call_id:
                raise UpstreamUnavailable("provider stream tool call has an empty id")
            if state["id"] is None:
                state["id"] = call_id
            elif state["id"] != call_id:
                raise UpstreamUnavailable("provider changed a tool call id mid-stream")
        new_args = ""
        function = raw_call.get("function")
        if function is not None:
            if not isinstance(function, Mapping):
                raise UpstreamUnavailable("provider stream tool call function is not an object")
            name = function.get("name")
            if isinstance(name, str) and name:
                if state["name"] is None:
                    state["name"] = name
                elif state["name"] != name:
                    raise UpstreamUnavailable("provider changed a tool call name mid-stream")
            raw_args = function.get("arguments")
            if raw_args is not None:
                if not isinstance(raw_args, str):
                    raise UpstreamUnavailable("provider stream tool call arguments are not text")
                new_args = raw_args
        events: list[ProviderDelta] = []
        if new_args:
            state["arguments"].append(new_args)
        if not state["started"] and state["id"] and state["name"]:
            self.validate_call_identity(str(state["id"]), str(state["name"]))
            state["started"] = True
            events.append(ProviderToolCallStarted(id=str(state["id"]), name=str(state["name"])))
            buffered = "".join(state["arguments"])
            if buffered:
                events.append(ProviderToolCallArgumentsDelta(id=str(state["id"]), delta=buffered))
        elif state["started"] and new_args:
            events.append(ProviderToolCallArgumentsDelta(id=str(state["id"]), delta=new_args))
        return events

    def validate_call_identity(self, call_id: str, name: str) -> None:
        try:
            ToolCall(id=call_id, name=name, arguments={})
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider tool call identity failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc

    def finish(self) -> list[ProviderDelta]:
        if self._finished:
            return []
        self._finished = True
        if self._finish_reason is None:
            raise UpstreamUnavailable("provider stream ended without a finish_reason")
        events: list[ProviderDelta] = []
        for index in sorted(self._tool_calls):
            state = self._tool_calls[index]
            if not state["id"] or not state["name"]:
                raise UpstreamUnavailable(
                    "provider tool call stream ended without an id or name",
                    details={"index": index},
                )
            call_id = str(state["id"])
            name = str(state["name"])
            raw_args = "".join(state["arguments"])
            arguments = OpenAICodec.parse_arguments(raw_args)
            try:
                call = ToolCall(id=call_id, name=name, arguments=arguments)
            except PydanticValidationError as exc:
                raise UpstreamUnavailable(
                    "provider tool call failed contract validation",
                    details={"errors": ContractInput.validation_errors(exc)},
                ) from exc
            if not state["started"]:
                events.append(ProviderToolCallStarted(id=call.id, name=call.name))
                if raw_args:
                    events.append(ProviderToolCallArgumentsDelta(id=call.id, delta=raw_args))
            events.append(
                ProviderToolCallFinished(
                    id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                )
            )
        events.append(ProviderFinished(finish_reason=self._finish_reason, usage=self._usage))
        return events
