# src/rhosocial/llm_center/providers/openai/codec.py

"""Pure wire translation between the normalized contract and OpenAI chat completions.

Everything here is protocol data in and protocol data out: no sockets, no
locks, no global state. Sync and async clients feed the same payload builder,
reply parser and stream decoder, so both tracks cannot drift apart.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, NoReturn

from pydantic import ValidationError as PydanticValidationError

from ...contracts.errors import (
    ContentFiltered,
    ContextLengthExceeded,
    InvalidRequest,
    UpstreamRateLimited,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from ...contracts.inputs import ContractInput
from ...contracts.models import (
    AssistantMessage,
    ChatRequest,
    FinishReason,
    JsonSchemaFormat,
    ResponseFormat,
    TextPart,
    ToolCall,
    ToolDefinition,
    Usage,
)
from ..base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
    ProviderToolCallArgumentsDelta,
    ProviderToolCallFinished,
    ProviderToolCallStarted,
)


class OpenAICodec:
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
    ) -> dict[str, Any]:
        """Translate one normalized request into a chat completions body."""
        request = call.request
        payload: dict[str, Any] = {
            "model": call.model.upstream_model,
            "messages": cls.build_messages(request),
            "max_tokens": request.max_output_tokens,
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
        for message in request.messages:
            text = "".join(part.text for part in message.content)
            item: dict[str, Any] = {"role": message.role}
            if message.role == "assistant":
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
                item["content"] = text
                item["tool_call_id"] = message.tool_call_id
            else:
                item["content"] = text
            messages.append(item)
        return messages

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
    def parse_arguments(cls, raw: str) -> dict[str, Any]:
        """Parse a provider tool-call argument string as a JSON object."""
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise UpstreamUnavailable("provider tool call arguments are not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise UpstreamUnavailable("provider tool call arguments must be a JSON object")
        return parsed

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
    def parse_usage(cls, raw: object) -> Usage | None:
        """Read provider-reported token counts; ``None`` when the provider sent none."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise UpstreamUnavailable("provider usage is not an object")
        input_tokens = raw.get("prompt_tokens", raw.get("input_tokens"))
        output_tokens = raw.get("completion_tokens", raw.get("output_tokens"))
        if input_tokens is None and output_tokens is None:
            return None
        if (
            isinstance(input_tokens, bool)
            or not isinstance(input_tokens, int)
            or input_tokens < 0
            or isinstance(output_tokens, bool)
            or not isinstance(output_tokens, int)
            or output_tokens < 0
        ):
            raise UpstreamUnavailable("provider usage has invalid token counts")
        cached_tokens = 0
        details = raw.get("prompt_tokens_details")
        if details is None:
            details = raw.get("input_tokens_details")
        if isinstance(details, Mapping):
            cached_raw = details.get("cached_tokens", 0)
            if cached_raw is None:
                cached_raw = 0
            if isinstance(cached_raw, bool) or not isinstance(cached_raw, int) or cached_raw < 0:
                raise UpstreamUnavailable("provider usage has invalid cached token count")
            cached_tokens = cached_raw
        if cached_tokens > input_tokens:
            raise UpstreamUnavailable("provider usage cached_tokens exceeds input_tokens")
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            source="provider",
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
        try:
            message = AssistantMessage(content=tuple(parts), tool_calls=tuple(calls))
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

    @classmethod
    def parse_retry_after(cls, raw: object) -> float | None:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
            return value if value >= 0 else None
        if not isinstance(raw, str):
            return None
        try:
            value = float(raw.strip())
        except ValueError:
            return None
        return value if value >= 0 else None

    @classmethod
    def raise_for_upstream(
        cls,
        status: int,
        headers: Mapping[str, str],
        body: str,
    ) -> NoReturn:
        """Turn an HTTP failure from the upstream into a normalized error."""
        upstream_code = ""
        upstream_message = ""
        try:
            parsed = json.loads(body) if body else None
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            error = parsed.get("error")
            if isinstance(error, Mapping):
                raw_code = error.get("code") or error.get("type")
                if raw_code is not None:
                    upstream_code = str(raw_code)[:80]
                raw_message = error.get("message")
                if isinstance(raw_message, str):
                    upstream_message = raw_message[:300]
            elif isinstance(error, str):
                upstream_message = error[:300]
        details: dict[str, Any] = {"upstream_status": status}
        if upstream_code:
            details["upstream_code"] = upstream_code
        if upstream_message:
            details["upstream_message"] = upstream_message
        message = f"provider returned HTTP {status}"
        if upstream_code:
            message += f" ({upstream_code})"
        lowered = f"{upstream_code} {upstream_message}".lower()
        if status == 429:
            retry_after = cls.parse_retry_after(headers.get("retry-after"))
            raise UpstreamRateLimited(message, details=details, retry_after=retry_after)
        if status in (408, 504):
            raise UpstreamTimeout(message, details=details)
        if status == 400:
            if any(
                token in lowered
                for token in (
                    "context_length",
                    "context length",
                    "maximum context",
                    "context window",
                    "too many tokens",
                )
            ):
                raise ContextLengthExceeded(message, details=details)
            if any(
                token in lowered
                for token in ("content_filter", "content filter", "content policy", "safety")
            ):
                raise ContentFiltered(message, details=details)
            raise InvalidRequest(message, details=details)
        raise UpstreamUnavailable(message, details=details)


class OpenAIStreamDecoder:
    """Accumulate chat-completions stream chunks into normalized deltas."""

    def __init__(self) -> None:
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._finish_reason: FinishReason | None = None
        self._usage: Usage | None = None
        self._finished = False
        self._done = False

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def done(self) -> bool:
        """Whether the provider sent the SSE ``[DONE]`` sentinel."""
        return self._done

    def feed_sse_line(self, line: str) -> list[ProviderDelta]:
        """Consume one SSE line; ``[DONE]`` marks the stream complete."""
        if self._finished or self._done:
            return []
        stripped = line.strip()
        if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
            return []
        data_text = stripped[5:].strip()
        if not data_text:
            return []
        if data_text == "[DONE]":
            self._done = True
            return []
        try:
            chunk = json.loads(data_text)
        except ValueError as exc:
            raise UpstreamUnavailable("provider stream sent malformed JSON") from exc
        if not isinstance(chunk, Mapping):
            raise UpstreamUnavailable("provider stream chunk is not a JSON object")
        return self.feed(chunk)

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
