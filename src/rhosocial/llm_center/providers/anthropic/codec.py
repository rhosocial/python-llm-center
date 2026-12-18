# src/rhosocial/llm_center/providers/anthropic/codec.py

"""Pure wire translation between the normalized contract and the Anthropic Messages API.

Owns ``POST {base_url}/messages`` payload building (system prompt hoisting,
tool-result turns), non-streaming reply parsing, SSE event decoding and error
mapping. No sockets, no locks, no global state.
"""

from __future__ import annotations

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
    JsonSchemaFormat,
    Message,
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


class AnthropicTurn:
    """One merged Messages API turn: a role plus its content blocks."""

    def __init__(self, role: str, blocks: list[dict[str, Any]]) -> None:
        self.role = role
        self.blocks = blocks

    def merge(self, blocks: list[dict[str, Any]]) -> None:
        """Append blocks, keeping tool results ahead of text and in their own order."""
        if blocks and all(block.get("type") == "tool_result" for block in blocks):
            position = 0
            while position < len(self.blocks) and self.blocks[position].get("type") == (
                "tool_result"
            ):
                position += 1
            self.blocks[position:position] = blocks
        else:
            self.blocks.extend(blocks)

    def as_payload(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.blocks}


class AnthropicCodec(WireCodec):
    """Provider-neutral data in, Anthropic Messages API data out."""

    #: Normalized roles mapped onto the two Messages API roles.
    ROLE_MAP = {"user": "user", "assistant": "assistant", "tool": "user"}
    #: The provider-data key that carries a redacted thinking payload.
    REDACTED_THINKING_KEY = "redacted_thinking"

    @classmethod
    def build_payload(cls, call: ProviderCall, *, stream: bool) -> dict[str, Any]:
        """Translate one normalized request into a Messages body.

        Every contract parameter is either mapped onto its documented
        Messages field or explicitly rejected: ``stop`` becomes
        ``stop_sequences``, ``response_format`` becomes ``output_config.format``
        for JSON Schema, while ``temperature``, ``top_p`` and ``seed`` are
        refused because the current Messages reference does not list them.
        Center-only fields never belong on the provider wire; ``extensions``
        are already rejected by the contract.
        """
        request = call.request
        payload: dict[str, Any] = {
            "model": call.model.upstream_model,
            "max_tokens": request.max_output_tokens,
            "messages": cls.build_messages(request),
            "stream": stream,
        }
        system = cls.build_system(request)
        if system:
            payload["system"] = system
        if request.temperature is not None:
            cls.reject_unsupported(
                "temperature",
                protocol="anthropic_messages",
                reason="the current Messages API reference does not list temperature",
            )
        if request.top_p is not None:
            cls.reject_unsupported(
                "top_p",
                protocol="anthropic_messages",
                reason="the current Messages API reference does not list top_p",
            )
        if request.seed is not None:
            cls.reject_unsupported(
                "seed",
                protocol="anthropic_messages",
                reason="the Messages API has no seed parameter",
            )
        if request.stop:
            payload["stop_sequences"] = list(request.stop)
        if request.response_format != "text":
            payload["output_config"] = {"format": cls.build_output_format(request.response_format)}
        if request.tools:
            payload["tools"] = [cls.build_tool(tool) for tool in request.tools]
            payload["tool_choice"] = cls.build_tool_choice(request)
        elif request.tool_choice == "none":
            # Without tools there is nothing to disable; the default behavior
            # already matches 'none'. Any other non-auto choice is rejected by
            # the contract before it reaches a provider.
            pass
        elif request.tool_choice != "auto":
            raise InvalidRequest(
                "tool_choice requires tools",
                details={"field": "tool_choice"},
            )
        return payload

    @classmethod
    def build_output_format(cls, response_format: ResponseFormat) -> dict[str, Any]:
        """Translate the structured-output shape into ``output_config.format``.

        Anthropic documents only ``{type: "json_schema", schema}``: there is
        no ``json_object`` mode and no non-strict variant. ``name`` and
        ``description`` are contract-side labels with no documented Messages
        slot and are intentionally not transmitted.
        """
        if response_format == "json_object":
            cls.reject_unsupported(
                "response_format",
                protocol="anthropic_messages",
                reason="the Messages API has no json_object output mode",
            )
        if isinstance(response_format, JsonSchemaFormat):
            if not response_format.strict:
                cls.reject_unsupported(
                    "response_format.strict",
                    protocol="anthropic_messages",
                    reason="the Messages API has no non-strict JSON Schema mode",
                )
            return {"type": "json_schema", "schema": response_format.json_schema}
        raise InvalidRequest(
            "response_format is not a provider payload",
            details={"field": "response_format"},
        )

    @classmethod
    def build_system(cls, request: ChatRequest) -> str:
        texts: list[str] = []
        for index, message in enumerate(request.messages):
            if message.role != "system":
                continue
            text = cls.text_content(
                message.content,
                provider="anthropic_messages",
                field=f"messages[{index}]",
            )
            if text:
                texts.append(text)
        return "\n\n".join(texts)

    @classmethod
    def build_messages(cls, request: ChatRequest) -> list[dict[str, Any]]:
        turns: list[AnthropicTurn] = []
        for index, message in enumerate(request.messages):
            if message.role == "system":
                continue
            role = cls.ROLE_MAP[message.role]
            blocks = cls.build_content(message, field=f"messages[{index}]")
            if turns and turns[-1].role == role:
                turns[-1].merge(blocks)
            else:
                turns.append(AnthropicTurn(role, blocks))
        return [turn.as_payload() for turn in turns]

    @classmethod
    def build_content(cls, message: Message, field: str = "messages") -> list[dict[str, Any]]:
        if message.role == "tool":
            if message.tool_call_id is None:
                raise InvalidRequest(
                    "tool message requires tool_call_id",
                    details={"field": "messages.tool_call_id"},
                )
            return [
                {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "content": cls.text_content(
                        message.content,
                        provider="anthropic_messages",
                        field=field,
                    ),
                }
            ]
        blocks: list[dict[str, Any]] = []
        # Thinking blocks must precede text and tool_use in an assistant turn,
        # and must be echoed back verbatim and in order.
        for reasoning in message.reasoning:
            blocks.append(cls.reasoning_block(reasoning, field=field))
        if cls.has_media(message.content):
            for part in message.content:
                if isinstance(part, TextPart):
                    if part.text:
                        blocks.append({"type": "text", "text": part.text})
                elif isinstance(part, ImagePart):
                    blocks.append(cls.image_block(part, field=field))
                else:
                    cls.reject_part(part, provider="anthropic_messages", field=field)
        else:
            text = cls.text_content(
                message.content,
                provider="anthropic_messages",
                field=field,
            )
            if text:
                blocks.append({"type": "text", "text": text})
        for call in message.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )
        if not blocks:
            raise InvalidRequest(
                "message has no non-empty content",
                details={"field": field, "role": message.role},
            )
        return blocks

    @classmethod
    def reasoning_block(cls, part: ReasoningPart, *, field: str) -> dict[str, Any]:
        """Replay one reasoning part as a thinking block, or refuse it.

        A redacted payload travels through ``provider_data`` and is restored
        as ``redacted_thinking``; signed thinking text becomes a ``thinking``
        block. Reasoning text without a signature and provider data this
        protocol does not know cannot be represented, so they are refused
        instead of dropped.
        """
        redacted = part.provider_data.get(cls.REDACTED_THINKING_KEY)
        if redacted is not None:
            if not isinstance(redacted, str) or not redacted or len(part.provider_data) != 1:
                raise InvalidRequest(
                    "anthropic_messages cannot represent this reasoning provider data",
                    details={"field": f"{field}.reasoning", "protocol": "anthropic_messages"},
                )
            return {"type": "redacted_thinking", "data": redacted}
        if part.signature is None:
            raise InvalidRequest(
                "anthropic_messages requires a signature to replay reasoning",
                details={"field": f"{field}.reasoning", "protocol": "anthropic_messages"},
            )
        return {"type": "thinking", "thinking": part.text, "signature": part.signature}

    @classmethod
    def image_block(cls, part: ImagePart, *, field: str) -> dict[str, Any]:
        """The Messages image block for one image part, or an explicit refusal."""
        if part.detail != "auto":
            raise InvalidRequest(
                "anthropic_messages cannot represent image detail hints",
                details={
                    "field": field,
                    "part_type": "image",
                    "provider": "anthropic_messages",
                    "detail": part.detail,
                },
            )
        source = part.source
        if isinstance(source, Base64Source):
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": source.media_type,
                    "data": source.data,
                },
            }
        if isinstance(source, UrlSource):
            return {"type": "image", "source": {"type": "url", "url": source.url}}
        cls.reject_part(part, provider="anthropic_messages", field=field)

    @classmethod
    def build_tool(cls, tool: ToolDefinition) -> dict[str, Any]:
        return {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.input_schema,
        }

    @classmethod
    def build_tool_choice(cls, request: ChatRequest) -> dict[str, Any]:
        choice = request.tool_choice
        if isinstance(choice, str):
            if choice == "auto":
                return {"type": "auto"}
            if choice == "none":
                return {"type": "none"}
            return {"type": "any"}
        return {"type": "tool", "name": choice.name}

    @classmethod
    def parse_reply(cls, data: object) -> ProviderReply:
        """Translate one non-streaming Messages reply."""
        if not isinstance(data, Mapping):
            raise UpstreamUnavailable("provider reply is not a JSON object")
        if data.get("type") == "error":
            raise cls.error_for(data.get("error"))
        content = data.get("content")
        if not isinstance(content, list):
            raise UpstreamUnavailable("provider reply has no content list")
        parts: list[TextPart] = []
        calls: list[ToolCall] = []
        reasoning: list[ReasoningPart] = []
        for block in content:
            if not isinstance(block, Mapping):
                raise UpstreamUnavailable("provider content block is not an object")
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text")
                if not isinstance(text, str):
                    raise UpstreamUnavailable("provider text block has no text")
                if text:
                    parts.append(TextPart(text=text))
            elif block_type == "tool_use":
                calls.append(cls.parse_tool_use(block))
            elif block_type == "thinking":
                part = cls.parse_thinking_block(block)
                if part is not None:
                    reasoning.append(part)
            elif block_type == "redacted_thinking":
                reasoning.append(cls.parse_redacted_thinking(block))
            else:
                raise UpstreamUnavailable(
                    "provider returned an unsupported content block",
                    details={"block_type": str(block_type)[:64]},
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
        stop_reason = data.get("stop_reason")
        finish_reason = cls.map_stop_reason(stop_reason)
        usage = cls.parse_usage(data.get("usage"))
        return ProviderReply(message=message, finish_reason=finish_reason, usage=usage)

    @classmethod
    def parse_tool_use(cls, block: Mapping[str, Any]) -> ToolCall:
        call_id = block.get("id")
        name = block.get("name")
        if not isinstance(call_id, str) or not call_id:
            raise UpstreamUnavailable("provider tool_use block has no id")
        if not isinstance(name, str) or not name:
            raise UpstreamUnavailable("provider tool_use block has no name")
        raw_input = block.get("input", {})
        if isinstance(raw_input, Mapping):
            arguments = dict(raw_input)
        elif isinstance(raw_input, str):
            arguments = cls.parse_arguments(raw_input)
        else:
            raise UpstreamUnavailable("provider tool_use input is malformed")
        try:
            return ToolCall(id=call_id, name=name, arguments=arguments)
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider tool_use block failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc

    @classmethod
    def parse_thinking_block(cls, block: Mapping[str, Any]) -> ReasoningPart | None:
        """Read one ``thinking`` block: text plus its signature.

        An entirely empty block yields no part; a malformed one is an explicit
        upstream failure, never a silent skip.
        """
        text = block.get("thinking")
        if not isinstance(text, str):
            raise UpstreamUnavailable("provider thinking block has no thinking text")
        signature = block.get("signature")
        if signature is not None and not isinstance(signature, str):
            raise UpstreamUnavailable("provider thinking block has an invalid signature")
        if not text and not signature:
            return None
        return ReasoningPart(text=text, signature=signature or None)

    @classmethod
    def parse_redacted_thinking(cls, block: Mapping[str, Any]) -> ReasoningPart:
        """Read one ``redacted_thinking`` block into the opaque provider slot."""
        data = block.get("data")
        if not isinstance(data, str) or not data:
            raise UpstreamUnavailable("provider redacted_thinking block has no data")
        return ReasoningPart(provider_data={cls.REDACTED_THINKING_KEY: data})

    @classmethod
    def map_stop_reason(cls, raw: object) -> FinishReason:
        if raw in ("end_turn", "stop_sequence", "pause_turn"):
            return "stop"
        if raw == "tool_use":
            return "tool_calls"
        if raw == "max_tokens":
            return "length"
        if raw == "refusal":
            return "content_filter"
        raise UpstreamUnavailable(
            "provider returned an unsupported stop_reason",
            details={"stop_reason": str(raw)[:64]},
        )

    @staticmethod
    def count(value: object, field: str) -> int:
        if value is None:
            return 0
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise UpstreamUnavailable(
                "provider usage has an invalid token count",
                details={"field": field},
            )
        return value

    @classmethod
    def parse_usage(cls, raw: object) -> Usage | None:
        """Read Anthropic usage; cached reads count as input tokens."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise UpstreamUnavailable("provider usage is not an object")
        known = (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
        if not any(key in raw for key in known):
            return None
        input_tokens = cls.count(raw.get("input_tokens"), "input_tokens")
        output_tokens = cls.count(raw.get("output_tokens"), "output_tokens")
        cached_tokens = cls.count(raw.get("cache_read_input_tokens"), "cache_read_input_tokens")
        cache_creation = cls.count(
            raw.get("cache_creation_input_tokens"),
            "cache_creation_input_tokens",
        )
        thinking_tokens = 0
        details = raw.get("output_tokens_details")
        if isinstance(details, Mapping):
            thinking_tokens = cls.count(details.get("thinking_tokens"), "thinking_tokens")
        return Usage(
            input_tokens=input_tokens + cached_tokens + cache_creation,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=thinking_tokens,
            cache_write_tokens=cache_creation,
            source="provider",
        )

    @classmethod
    def merge_usage(cls, current: Usage | None, raw: object) -> Usage | None:
        """Fold message_delta usage (usually only output tokens) into the running total."""
        if raw is None:
            return current
        update = cls.parse_usage(raw)
        if update is None:
            return current
        if current is None:
            return update
        return current.model_copy(
            update={
                "input_tokens": max(current.input_tokens, update.input_tokens),
                "output_tokens": update.output_tokens,
                "cached_tokens": max(current.cached_tokens, update.cached_tokens),
                "reasoning_tokens": max(current.reasoning_tokens, update.reasoning_tokens),
                "cache_write_tokens": max(current.cache_write_tokens, update.cache_write_tokens),
            }
        )

    @classmethod
    def error_fields(cls, error: object) -> tuple[str, str]:
        if isinstance(error, Mapping):
            raw_code = error.get("type") or error.get("code") or ""
            raw_message = error.get("message") or ""
            return str(raw_code)[:80], str(raw_message)[:300]
        if isinstance(error, str):
            return "", error[:300]
        return "", ""

    @classmethod
    def error_for(cls, error: object) -> LlmCenterError:
        """Normalize an in-stream or reply error object."""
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
        if code == "rate_limit_error" or "rate_limit" in lowered:
            return UpstreamRateLimited(message, details=details)
        if any(token in lowered for token in cls.CONTEXT_LENGTH_TOKENS):
            return ContextLengthExceeded(message, details=details)
        if any(token in lowered for token in cls.CONTENT_FILTER_TOKENS):
            return ContentFiltered(message, details=details)
        if code == "invalid_request_error":
            return InvalidRequest(message, details=details)
        return UpstreamUnavailable(message, details=details)


class AnthropicToolBlock:
    """Accumulation state of one streamed ``tool_use`` content block."""

    def __init__(
        self,
        index: int,
        block_id: str,
        name: str,
        initial_input: dict[str, Any],
    ) -> None:
        self.index = index
        self.id = block_id
        self.name = name
        self.initial_input = initial_input
        self.arguments: list[str] = []
        self.finished = False


class AnthropicStreamDecoder(SSEDecoder):
    """Accumulate Messages SSE events into normalized provider deltas."""

    def __init__(self) -> None:
        super().__init__()
        self._blocks: dict[int, AnthropicToolBlock] = {}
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
        if event_type == "message_start":
            self.apply_message_start(chunk)
            return []
        if event_type == "content_block_start":
            return self.apply_block_start(chunk)
        if event_type == "content_block_delta":
            return self.apply_block_delta(chunk)
        if event_type == "content_block_stop":
            state = self._blocks.get(self.block_index(chunk))
            return self.finalize(state) if state is not None else []
        if event_type == "message_delta":
            self.apply_message_delta(chunk)
            return []
        if event_type == "message_stop":
            return self.finish()
        if event_type == "error":
            raise AnthropicCodec.error_for(chunk.get("error"))
        # 'ping' and unknown lifecycle events carry no contract output.
        return []

    def block_index(self, chunk: Mapping[str, Any]) -> int:
        index = chunk.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise UpstreamUnavailable("provider stream event has an invalid index")
        return index

    def apply_message_start(self, chunk: Mapping[str, Any]) -> None:
        message = chunk.get("message")
        if not isinstance(message, Mapping):
            raise UpstreamUnavailable("provider message_start has no message object")
        self._usage = AnthropicCodec.parse_usage(message.get("usage"))

    def apply_block_start(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        index = self.block_index(chunk)
        block = chunk.get("content_block")
        if not isinstance(block, Mapping):
            raise UpstreamUnavailable("provider content_block_start has no block object")
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise UpstreamUnavailable("provider text block has no text")
            return [ProviderTextDelta(text=text)] if text else []
        if block_type == "tool_use":
            block_id = block.get("id")
            name = block.get("name")
            if not isinstance(block_id, str) or not block_id:
                raise UpstreamUnavailable("provider tool_use block has no id")
            if not isinstance(name, str) or not name:
                raise UpstreamUnavailable("provider tool_use block has no name")
            raw_input = block.get("input", {})
            if raw_input is None:
                raw_input = {}
            if not isinstance(raw_input, Mapping):
                raise UpstreamUnavailable("provider tool_use input is malformed")
            state = AnthropicToolBlock(index, block_id, name, dict(raw_input))
            self._blocks[index] = state
            self.validate_identity(state.id, state.name)
            return [ProviderToolCallStarted(id=state.id, name=state.name)]
        if block_type == "thinking":
            return self.apply_thinking_start(block)
        if block_type == "redacted_thinking":
            # The opaque payload has no reasoning-delta slot, so a streamed
            # redacted block cannot be round-tripped; failing loudly beats
            # losing the block the next turn must echo back.
            raise UpstreamUnavailable(
                "streamed redacted_thinking cannot be represented in this slice",
                details={"block_type": "redacted_thinking"},
            )
        raise UpstreamUnavailable(
            "provider started an unsupported content block",
            details={"block_type": str(block_type)[:64]},
        )

    def apply_thinking_start(self, block: Mapping[str, Any]) -> list[ProviderDelta]:
        """Emit the initial thinking text/signature a block may already carry."""
        events: list[ProviderDelta] = []
        text = block.get("thinking")
        if text is not None:
            if not isinstance(text, str):
                raise UpstreamUnavailable("provider thinking block has no thinking text")
            if text:
                events.append(ProviderReasoningDelta(text=text))
        signature = block.get("signature")
        if signature:
            if not isinstance(signature, str):
                raise UpstreamUnavailable("provider thinking block has an invalid signature")
            events.append(ProviderReasoningDelta(signature=signature))
        return events

    def apply_block_delta(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        index = self.block_index(chunk)
        delta = chunk.get("delta")
        if not isinstance(delta, Mapping):
            raise UpstreamUnavailable("provider content_block_delta has no delta object")
        delta_type = delta.get("type")
        if delta_type == "text_delta":
            text = delta.get("text")
            if not isinstance(text, str):
                raise UpstreamUnavailable("provider text delta is not text")
            return [ProviderTextDelta(text=text)] if text else []
        if delta_type == "input_json_delta":
            partial = delta.get("partial_json")
            if not isinstance(partial, str):
                raise UpstreamUnavailable("provider tool arguments delta is not text")
            if not partial:
                return []
            state = self._blocks.get(index)
            if state is None:
                raise UpstreamUnavailable("provider sent tool arguments for an unknown block")
            state.arguments.append(partial)
            return [ProviderToolCallArgumentsDelta(id=state.id, delta=partial)]
        if delta_type == "thinking_delta":
            thinking = delta.get("thinking")
            if not isinstance(thinking, str):
                raise UpstreamUnavailable("provider thinking delta is not text")
            return [ProviderReasoningDelta(text=thinking)] if thinking else []
        if delta_type == "signature_delta":
            signature = delta.get("signature")
            if not isinstance(signature, str) or not signature:
                raise UpstreamUnavailable("provider signature delta has no signature")
            return [ProviderReasoningDelta(signature=signature)]
        raise UpstreamUnavailable(
            "provider sent an unsupported content delta",
            details={"delta_type": str(delta_type)[:64]},
        )

    def apply_message_delta(self, chunk: Mapping[str, Any]) -> None:
        delta = chunk.get("delta")
        if isinstance(delta, Mapping):
            stop_reason = delta.get("stop_reason")
            if stop_reason is not None:
                self._finish_reason = AnthropicCodec.map_stop_reason(stop_reason)
        self._usage = AnthropicCodec.merge_usage(self._usage, chunk.get("usage"))

    def validate_identity(self, call_id: str, name: str) -> None:
        try:
            ToolCall(id=call_id, name=name, arguments={})
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider tool call identity failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc

    def finalize(self, state: AnthropicToolBlock) -> list[ProviderDelta]:
        if state.finished:
            return []
        raw = "".join(state.arguments)
        arguments = AnthropicCodec.parse_arguments(raw) if raw else dict(state.initial_input)
        try:
            call = ToolCall(id=state.id, name=state.name, arguments=arguments)
        except PydanticValidationError as exc:
            raise UpstreamUnavailable(
                "provider tool call failed contract validation",
                details={"errors": ContractInput.validation_errors(exc)},
            ) from exc
        state.finished = True
        return [ProviderToolCallFinished(id=call.id, name=call.name, arguments=call.arguments)]

    def finish(self) -> list[ProviderDelta]:
        if self._finished:
            return []
        if self._finish_reason is None:
            raise UpstreamUnavailable("provider stream ended without a stop_reason")
        self._finished = True
        events: list[ProviderDelta] = []
        for index in sorted(self._blocks):
            events.extend(self.finalize(self._blocks[index]))
        events.append(ProviderFinished(finish_reason=self._finish_reason, usage=self._usage))
        return events
