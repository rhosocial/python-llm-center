# src/rhosocial/llm_center/providers/openai_responses/codec.py

"""Pure wire translation between the normalized contract and the OpenAI Responses API.

Owns ``POST {base_url}/responses`` payload building, non-streaming reply
parsing, SSE event decoding and error mapping. No sockets, no locks, no global
state: sync and async clients feed the same codec.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from ...contracts.errors import (
    ContentFiltered,
    ContextLengthExceeded,
    InvalidRequest,
    LlmCenterError,
    UpstreamRateLimited,
    UpstreamUnavailable,
)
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


class ResponsesCodec(WireCodec):
    """Provider-neutral data in, OpenAI Responses API data out."""

    #: Content block types accepted as assistant text.
    TEXT_BLOCK_TYPES = frozenset({"output_text", "text"})
    #: Content block types that carry reasoning text inside a reasoning item.
    #: The exact reasoning item shape is not fully documented ([不确定]); the
    #: accepted block names follow the published summary/content examples.
    REASONING_TEXT_BLOCK_TYPES = frozenset({"summary_text", "reasoning_text", "text"})

    @classmethod
    def build_payload(cls, call: ProviderCall, *, stream: bool) -> dict[str, Any]:
        """Translate one normalized request into a Responses body.

        Every contract parameter is either mapped onto its documented
        Responses field or explicitly rejected: ``temperature`` / ``top_p``
        are mapped, ``seed`` and ``stop`` are refused (the Responses reference
        has no such parameters) and ``response_format`` becomes
        ``text.format``. Center-only fields (``deadline_ms``,
        ``idempotency_key``, ``needs``) never belong on the provider wire;
        ``extensions`` are already rejected by the contract.
        """
        request = call.request
        payload: dict[str, Any] = {
            "model": call.model.upstream_model,
            "input": cls.build_input(request),
            "max_output_tokens": request.max_output_tokens,
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.seed is not None:
            cls.reject_unsupported(
                "seed",
                protocol="openai_responses",
                reason="the Responses API reference has no seed parameter",
            )
        if request.stop:
            cls.reject_unsupported(
                "stop",
                protocol="openai_responses",
                reason="the Responses API reference has no stop parameter",
            )
        if request.response_format != "text":
            payload["text"] = {"format": cls.build_text_format(request.response_format)}
        if request.tools:
            payload["tools"] = [cls.build_tool(tool) for tool in request.tools]
        if request.tools or request.tool_choice != "auto":
            payload["tool_choice"] = cls.build_tool_choice(request)
        return payload

    @classmethod
    def build_text_format(cls, response_format: ResponseFormat) -> dict[str, Any]:
        """Translate the structured-output shape into ``text.format``.

        ``name`` is sent because the Responses format object documents it;
        ``description`` is a contract-side label with no documented Responses
        slot and is intentionally not transmitted.
        """
        if response_format == "json_object":
            return {"type": "json_object"}
        if isinstance(response_format, JsonSchemaFormat):
            return {
                "type": "json_schema",
                "name": response_format.name,
                "schema": response_format.json_schema,
                "strict": response_format.strict,
            }
        raise InvalidRequest(
            "response_format is not a provider payload",
            details={"field": "response_format"},
        )

    @classmethod
    def build_input(cls, request: ChatRequest) -> list[dict[str, Any]]:
        """Flatten the conversation into Responses input items."""
        items: list[dict[str, Any]] = []
        for index, message in enumerate(request.messages):
            field = f"messages[{index}]"
            if message.role == "tool":
                if message.tool_call_id is None:
                    raise InvalidRequest(
                        "tool message requires tool_call_id",
                        details={"field": "messages.tool_call_id"},
                    )
                output = cls.text_content(message.content, provider="openai_responses", field=field)
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": output,
                    }
                )
                continue
            if message.role == "user":
                content = cls.build_user_content(message.content, field)
                if content:
                    items.append({"role": "user", "content": content})
            else:
                if message.role == "assistant":
                    # Reasoning items precede the turn's message and tool calls,
                    # matching the order the API returns them in ``output``.
                    for part in message.reasoning:
                        items.append(cls.reasoning_input_item(part, field=field))
                text = cls.text_content(message.content, provider="openai_responses", field=field)
                if text:
                    items.append({"role": message.role, "content": text})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False, sort_keys=True),
                    }
                )
        return items

    @classmethod
    def reasoning_input_item(cls, part: ReasoningPart, *, field: str) -> dict[str, Any]:
        """Replay one reasoning part as a Responses reasoning input item.

        ``encrypted_content`` is the documented round-trip token; the summary
        text is sent when present. Provider data this protocol cannot carry is
        refused, never dropped.
        """
        if not part.text and part.signature is None:
            raise InvalidRequest(
                "openai_responses cannot replay this reasoning part",
                details={"field": f"{field}.reasoning", "protocol": "openai_responses"},
            )
        item: dict[str, Any] = {"type": "reasoning"}
        if part.text:
            item["summary"] = [{"type": "summary_text", "text": part.text}]
        if part.signature is not None:
            item["encrypted_content"] = part.signature
        return item

    @classmethod
    def build_user_content(
        cls,
        parts: tuple[InputPart, ...],
        field: str,
    ) -> str | list[dict[str, Any]]:
        """A plain string for text-only turns; input blocks once media appears."""
        if not cls.has_media(parts):
            return cls.text_content(parts, provider="openai_responses", field=field)
        blocks: list[dict[str, Any]] = []
        for part in parts:
            if isinstance(part, TextPart):
                if part.text:
                    blocks.append({"type": "input_text", "text": part.text})
            elif isinstance(part, ImagePart):
                blocks.append(cls.image_block(part, field=field))
            else:
                cls.reject_part(part, provider="openai_responses", field=field)
        return blocks

    @classmethod
    def image_block(cls, part: ImagePart, *, field: str) -> dict[str, Any]:
        """The Responses ``input_image`` item for one image part."""
        source = part.source
        if isinstance(source, UrlSource):
            url = source.url
        elif isinstance(source, Base64Source):
            url = cls.data_uri(source)
        else:
            cls.reject_part(part, provider="openai_responses", field=field)
        return {"type": "input_image", "image_url": url, "detail": part.detail}

    @classmethod
    def build_tool(cls, tool: ToolDefinition) -> dict[str, Any]:
        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        }

    @classmethod
    def build_tool_choice(cls, request: ChatRequest) -> Any:
        choice = request.tool_choice
        if isinstance(choice, str):
            return choice
        return {"type": "function", "name": choice.name}

    @classmethod
    def parse_reply(cls, data: object) -> ProviderReply:
        """Translate one non-streaming Responses reply."""
        if not isinstance(data, Mapping):
            raise UpstreamUnavailable("provider reply is not a JSON object")
        status = data.get("status")
        if status == "failed":
            raise cls.error_for(data.get("error"))
        if status in ("in_progress", "queued"):
            raise UpstreamUnavailable(
                "provider reply is not complete",
                details={"status": str(status)},
            )
        if status not in (None, "completed", "incomplete", "cancelled"):
            raise UpstreamUnavailable(
                "provider reply has an unsupported status",
                details={"status": str(status)[:64]},
            )
        output = data.get("output")
        if not isinstance(output, list):
            raise UpstreamUnavailable("provider reply has no output list")
        parts: list[TextPart] = []
        calls: list[ToolCall] = []
        reasoning: list[ReasoningPart] = []
        for item in output:
            if not isinstance(item, Mapping):
                raise UpstreamUnavailable("provider reply output item is not an object")
            item_type = item.get("type")
            if item_type == "reasoning":
                part = cls.parse_reasoning_item(item)
                if part is not None:
                    reasoning.append(part)
            elif item_type == "message":
                parts.extend(cls.parse_message_item(item))
            elif item_type == "function_call":
                calls.append(cls.parse_function_call(item))
            else:
                raise UpstreamUnavailable(
                    "provider returned an unsupported output item",
                    details={"item_type": str(item_type)[:64]},
                )
        try:
            message = AssistantMessage(
                content=tuple(parts),
                tool_calls=tuple(calls),
                reasoning=tuple(reasoning),
            )
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider message failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc
        finish_reason = cls.finish_reason(data, has_tool_calls=bool(calls))
        usage = cls.parse_usage(data.get("usage"))
        return ProviderReply(message=message, finish_reason=finish_reason, usage=usage)

    @classmethod
    def parse_message_item(cls, item: Mapping[str, Any]) -> list[TextPart]:
        content = item.get("content")
        if content is None:
            return []
        if not isinstance(content, list):
            raise UpstreamUnavailable("provider message content is not a list")
        parts: list[TextPart] = []
        for block in content:
            if not isinstance(block, Mapping):
                raise UpstreamUnavailable("provider message content block is not an object")
            block_type = block.get("type")
            if block_type == "refusal":
                raise ContentFiltered("provider refused the response")
            if block_type not in cls.TEXT_BLOCK_TYPES:
                raise UpstreamUnavailable(
                    "provider returned an unsupported content block",
                    details={"block_type": str(block_type)[:64]},
                )
            text = block.get("text")
            if not isinstance(text, str):
                raise UpstreamUnavailable("provider content block has no text")
            if text:
                parts.append(TextPart(text=text))
        return parts

    @classmethod
    def parse_reasoning_item(cls, item: Mapping[str, Any]) -> ReasoningPart | None:
        """Read one ``reasoning`` output item into a reasoning part.

        Text comes from ``summary`` (and ``content`` when the provider returns
        the raw reasoning there); ``encrypted_content`` is the opaque
        signature. An item with neither yields no part -- there is nothing to
        represent and nothing is lost -- while an unexpected shape is an
        explicit upstream failure, never a silent skip. The exact item shape is
        not fully documented ([不确定]); the field names follow the published
        summary/content examples.
        """
        texts: list[str] = []
        for field_name in ("summary", "content"):
            raw_blocks = item.get(field_name)
            if raw_blocks is None:
                continue
            if not isinstance(raw_blocks, list):
                raise UpstreamUnavailable(
                    "provider reasoning item is not a list of blocks",
                    details={"field": field_name},
                )
            for block in raw_blocks:
                if not isinstance(block, Mapping):
                    raise UpstreamUnavailable("provider reasoning block is not an object")
                block_type = block.get("type")
                if block_type not in cls.REASONING_TEXT_BLOCK_TYPES:
                    raise UpstreamUnavailable(
                        "provider returned an unsupported reasoning block",
                        details={"block_type": str(block_type)[:64]},
                    )
                text = block.get("text")
                if not isinstance(text, str):
                    raise UpstreamUnavailable("provider reasoning block has no text")
                if text:
                    texts.append(text)
        signature = item.get("encrypted_content")
        if signature is not None and (not isinstance(signature, str) or not signature):
            raise UpstreamUnavailable("provider reasoning item has an invalid encrypted_content")
        text = "".join(texts)
        if not text and signature is None:
            return None
        return ReasoningPart(text=text, signature=signature)

    @classmethod
    def parse_function_call(cls, item: Mapping[str, Any]) -> ToolCall:
        call_id = item.get("call_id") or item.get("id")
        name = item.get("name")
        if not isinstance(call_id, str) or not call_id:
            raise UpstreamUnavailable("provider function call has no call_id")
        if not isinstance(name, str) or not name:
            raise UpstreamUnavailable("provider function call has no name")
        raw_arguments = item.get("arguments", "")
        if isinstance(raw_arguments, Mapping):
            arguments = dict(raw_arguments)
        elif isinstance(raw_arguments, str):
            arguments = cls.parse_arguments(raw_arguments)
        else:
            raise UpstreamUnavailable("provider function call arguments are malformed")
        try:
            return ToolCall(id=call_id, name=name, arguments=arguments)
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider function call failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc

    @classmethod
    def finish_reason(cls, data: Mapping[str, Any], *, has_tool_calls: bool) -> FinishReason:
        status = data.get("status")
        if status == "cancelled":
            return "cancelled"
        if status == "incomplete":
            details = data.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, Mapping) else None
            if reason == "content_filter":
                raise ContentFiltered("provider stopped the response by content policy")
            if reason == "max_output_tokens":
                return "tool_calls" if has_tool_calls else "length"
            raise UpstreamUnavailable(
                "provider reply is incomplete for an unsupported reason",
                details={"reason": str(reason)[:64]},
            )
        return "tool_calls" if has_tool_calls else "stop"

    @classmethod
    def error_fields(cls, error: object) -> tuple[str, str]:
        if isinstance(error, Mapping):
            raw_code = error.get("code") or error.get("type") or ""
            raw_message = error.get("message") or ""
            return str(raw_code)[:80], str(raw_message)[:300]
        if isinstance(error, str):
            return "", error[:300]
        return "", ""

    @classmethod
    def error_for(cls, error: object) -> LlmCenterError:
        """Normalize an in-stream or failed-response error object."""
        code, upstream_message = cls.error_fields(error)
        details: dict[str, Any] = {}
        if code:
            details["upstream_code"] = code
        if upstream_message:
            details["upstream_message"] = upstream_message
        message = "provider reported an error"
        if code:
            message += f" ({code})"
        lowered = f"{code} {upstream_message}".lower()
        if "rate_limit" in lowered or "rate limit" in lowered:
            return UpstreamRateLimited(message, details=details)
        if any(token in lowered for token in cls.CONTEXT_LENGTH_TOKENS):
            return ContextLengthExceeded(message, details=details)
        if any(token in lowered for token in cls.CONTENT_FILTER_TOKENS):
            return ContentFiltered(message, details=details)
        if "invalid" in code:
            return InvalidRequest(message, details=details)
        return UpstreamUnavailable(message, details=details)


class ResponsesToolCallState:
    """Accumulation state of one streamed Responses function call."""

    def __init__(self, item_id: str) -> None:
        self.item_id = item_id
        self.call_id: str | None = None
        self.name: str | None = None
        self.arguments: list[str] = []
        self.started = False
        self.finished = False


class ResponsesStreamDecoder(SSEDecoder):
    """Accumulate Responses SSE events into normalized provider deltas."""

    def __init__(self) -> None:
        super().__init__()
        self._calls: dict[str, ResponsesToolCallState] = {}
        self._order: list[str] = []
        self._reasoning_seen: set[str] = set()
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
        event_type = chunk.get("type")
        if not isinstance(event_type, str):
            raise UpstreamUnavailable("provider stream event has no type")
        if event_type == "response.output_text.delta":
            delta = chunk.get("delta")
            if not isinstance(delta, str):
                raise UpstreamUnavailable("provider text delta is not text")
            return [ProviderTextDelta(text=delta)] if delta else []
        if event_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            # The delta event names are documented; the ``.done`` twin carries
            # the final full text, already covered by the deltas, so it is not
            # re-emitted.
            delta = chunk.get("delta")
            if not isinstance(delta, str):
                raise UpstreamUnavailable("provider reasoning delta is not text")
            return [ProviderReasoningDelta(text=delta)] if delta else []
        if event_type == "response.refusal.delta":
            raise ContentFiltered("provider refused the response")
        if event_type == "response.output_item.added":
            return self.apply_item(chunk.get("item"), done=False)
        if event_type == "response.output_item.done":
            return self.apply_item(chunk.get("item"), done=True)
        if event_type == "response.function_call_arguments.delta":
            return self.apply_arguments_delta(chunk)
        if event_type == "response.function_call_arguments.done":
            return self.apply_arguments_done(chunk)
        if event_type in ("response.completed", "response.incomplete"):
            return self.apply_response_done(chunk)
        if event_type == "response.failed":
            response = chunk.get("response")
            error = response.get("error") if isinstance(response, Mapping) else None
            raise ResponsesCodec.error_for(error)
        if event_type == "error":
            raise ResponsesCodec.error_for(chunk)
        # Lifecycle events (created/in_progress/content_part.*/output_text.done)
        # and the reasoning ``.done`` / ``summary_part.*`` twins carry no new
        # contract output: their text already arrived as deltas.
        return []

    def state_for(self, item_id: str) -> ResponsesToolCallState:
        state = self._calls.get(item_id)
        if state is None:
            state = ResponsesToolCallState(item_id)
            self._calls[item_id] = state
            self._order.append(item_id)
        return state

    def find_item_id(self, call_id: str) -> str | None:
        """Match a completion item without an ``id`` back to its streamed state."""
        for item_id in self._order:
            if self._calls[item_id].call_id == call_id:
                return item_id
        return None

    def apply_item(self, raw_item: object, *, done: bool) -> list[ProviderDelta]:
        if not isinstance(raw_item, Mapping):
            raise UpstreamUnavailable("provider stream item is not an object")
        item_type = raw_item.get("type")
        if item_type == "reasoning":
            return self.apply_reasoning_item(raw_item) if done else []
        if item_type != "function_call":
            return []
        item_id = raw_item.get("id")
        call_id = raw_item.get("call_id")
        if not isinstance(item_id, str) or not item_id:
            if isinstance(call_id, str) and call_id:
                item_id = self.find_item_id(call_id) or call_id
            else:
                raise UpstreamUnavailable("provider stream function call has no item id")
        state = self.state_for(item_id)
        self.apply_identity(state, raw_item)
        raw_arguments = raw_item.get("arguments")
        if done and not state.arguments and isinstance(raw_arguments, str) and raw_arguments:
            state.arguments.append(raw_arguments)
        events = self.emit_started(state)
        if done:
            events.extend(self.finalize(state))
        return events

    def apply_reasoning_item(self, item: Mapping[str, Any]) -> list[ProviderDelta]:
        """Emit the item's opaque reasoning signature once, at its final form.

        The summary text already arrived as named deltas, so the final item is
        only mined for ``encrypted_content`` (the round-trip signature); the
        same item is repeated inside ``response.completed`` and is deduplicated
        by id (or by signature when no id is present).
        """
        part = ResponsesCodec.parse_reasoning_item(item)
        if part is None or part.signature is None:
            return []
        item_id = item.get("id")
        key = item_id if isinstance(item_id, str) and item_id else part.signature
        if key in self._reasoning_seen:
            return []
        self._reasoning_seen.add(key)
        return [ProviderReasoningDelta(signature=part.signature)]

    def apply_identity(self, state: ResponsesToolCallState, item: Mapping[str, Any]) -> None:
        call_id = item.get("call_id")
        if call_id is not None:
            if not isinstance(call_id, str) or not call_id:
                raise UpstreamUnavailable("provider stream function call has an empty call_id")
            if state.call_id is None:
                state.call_id = call_id
            elif state.call_id != call_id:
                raise UpstreamUnavailable("provider changed a function call id mid-stream")
        name = item.get("name")
        if name is not None:
            if not isinstance(name, str) or not name:
                raise UpstreamUnavailable("provider stream function call has an empty name")
            if state.name is None:
                state.name = name
            elif state.name != name:
                raise UpstreamUnavailable("provider changed a function call name mid-stream")

    def validate_identity(self, call_id: str, name: str) -> None:
        try:
            ToolCall(id=call_id, name=name, arguments={})
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider function call identity failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc

    def emit_started(self, state: ResponsesToolCallState) -> list[ProviderDelta]:
        if state.started:
            return []
        if state.call_id is None or state.name is None:
            return []
        self.validate_identity(state.call_id, state.name)
        state.started = True
        events: list[ProviderDelta] = [ProviderToolCallStarted(id=state.call_id, name=state.name)]
        buffered = "".join(state.arguments)
        if buffered:
            events.append(ProviderToolCallArgumentsDelta(id=state.call_id, delta=buffered))
        return events

    def apply_arguments_delta(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        item_id = chunk.get("item_id")
        delta = chunk.get("delta")
        if not isinstance(item_id, str) or not item_id:
            raise UpstreamUnavailable("provider arguments delta has no item id")
        if not isinstance(delta, str):
            raise UpstreamUnavailable("provider arguments delta is not text")
        if not delta:
            return []
        state = self.state_for(item_id)
        state.arguments.append(delta)
        if state.started and state.call_id is not None:
            return [ProviderToolCallArgumentsDelta(id=state.call_id, delta=delta)]
        return self.emit_started(state)

    def apply_arguments_done(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        item_id = chunk.get("item_id")
        arguments = chunk.get("arguments")
        if not isinstance(item_id, str) or not item_id:
            raise UpstreamUnavailable("provider arguments event has no item id")
        if not isinstance(arguments, str):
            raise UpstreamUnavailable("provider arguments event is not text")
        state = self.state_for(item_id)
        if not state.arguments and arguments:
            state.arguments.append(arguments)
        return self.emit_started(state)

    def finalize(self, state: ResponsesToolCallState) -> list[ProviderDelta]:
        if state.finished:
            return []
        if state.call_id is None or state.name is None:
            raise UpstreamUnavailable("provider function call stream ended without an id or name")
        events = self.emit_started(state)
        arguments = ResponsesCodec.parse_arguments("".join(state.arguments))
        try:
            call = ToolCall(id=state.call_id, name=state.name, arguments=arguments)
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider function call failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc
        state.finished = True
        events.append(
            ProviderToolCallFinished(
                id=call.id,
                name=call.name,
                arguments=call.arguments,
            )
        )
        return events

    def apply_response_done(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        response = chunk.get("response")
        if not isinstance(response, Mapping):
            raise UpstreamUnavailable("provider completion event has no response object")
        events: list[ProviderDelta] = []
        output = response.get("output")
        if output is not None:
            if not isinstance(output, list):
                raise UpstreamUnavailable("provider completion output is not a list")
            for item in output:
                events.extend(self.apply_item(item, done=True))
        for item_id in self._order:
            events.extend(self.finalize(self._calls[item_id]))
        self._finish_reason = ResponsesCodec.finish_reason(
            response,
            has_tool_calls=bool(self._order),
        )
        self._usage = ResponsesCodec.parse_usage(response.get("usage"))
        self._finished = True
        events.append(ProviderFinished(finish_reason=self._finish_reason, usage=self._usage))
        return events

    def finish(self) -> list[ProviderDelta]:
        if self._finished:
            return []
        raise UpstreamUnavailable("provider stream ended without a completion event")
