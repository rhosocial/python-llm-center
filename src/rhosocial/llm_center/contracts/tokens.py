# src/rhosocial/llm_center/contracts/tokens.py

"""Approximate token estimation used only when a provider reports no usage.

The estimate is deliberately simple and always marked ``source: estimated``;
it is not a tokenizer promise. Providers that report usage are passed through
verbatim with ``source: provider``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from .models import (
    AssistantMessage,
    ChatRequest,
    EmbeddingsRequest,
    ImagePart,
    InputUsage,
    ReasoningPart,
    RerankRequest,
    TextPart,
    Usage,
)


class TokenEstimator:
    """A conservative character-count heuristic for provider-less usage."""

    CHARS_PER_TOKEN = 4
    #: Fixed allowance per input image: the center cannot tokenize media, and
    #: base64 characters must never be counted as text tokens.
    IMAGE_INPUT_TOKENS = 1024

    @classmethod
    def from_chars(cls, chars: int) -> int:
        if chars <= 0:
            return 0
        return max(1, math.ceil(chars / cls.CHARS_PER_TOKEN))

    @classmethod
    def reasoning_chars(cls, parts: Sequence[ReasoningPart]) -> int:
        """Characters of reasoning text and opaque tokens, for estimation only."""
        total = 0
        for part in parts:
            total += len(part.text)
            if part.signature:
                total += len(part.signature)
            if part.provider_data:
                total += len(json.dumps(part.provider_data, sort_keys=True, ensure_ascii=False))
        return total

    @classmethod
    def estimate_input(cls, request: ChatRequest) -> int:
        chars = 0
        media_tokens = 0
        for message in request.messages:
            chars += 8
            for part in message.content:
                if isinstance(part, TextPart):
                    chars += len(part.text)
                elif isinstance(part, ImagePart):
                    media_tokens += cls.IMAGE_INPUT_TOKENS
            chars += cls.reasoning_chars(message.reasoning)
            if message.tool_call_id:
                chars += len(message.tool_call_id)
            for call in message.tool_calls:
                chars += len(call.id) + len(call.name)
                chars += len(json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
        for tool in request.tools:
            chars += len(tool.name) + len(tool.description)
            chars += len(json.dumps(tool.input_schema, sort_keys=True, ensure_ascii=False))
        return cls.from_chars(chars) + media_tokens

    @classmethod
    def estimate_output(cls, message: AssistantMessage) -> int:
        chars = sum(len(part.text) for part in message.content)
        chars += cls.reasoning_chars(message.reasoning)
        for call in message.tool_calls:
            chars += len(call.id) + len(call.name)
            chars += len(json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
        return cls.from_chars(chars)

    @classmethod
    def estimate_usage(
        cls,
        request: ChatRequest,
        message: AssistantMessage,
    ) -> Usage:
        return Usage(
            input_tokens=cls.estimate_input(request),
            output_tokens=cls.estimate_output(message),
            cached_tokens=0,
            source="estimated",
        )

    @classmethod
    def estimate_embedding_input(cls, request: EmbeddingsRequest) -> int:
        """Input tokens of one embeddings batch, estimated from its texts."""
        return cls.from_chars(sum(len(item) for item in request.input))

    @classmethod
    def estimate_embedding_usage(cls, request: EmbeddingsRequest) -> InputUsage:
        """The input-only usage of an embeddings batch when none is reported."""
        return InputUsage(input_tokens=cls.estimate_embedding_input(request), source="estimated")

    @classmethod
    def estimate_rerank_input(cls, request: RerankRequest) -> int:
        """Input tokens of one rerank call: the query plus every document."""
        return cls.from_chars(len(request.query) + sum(len(item) for item in request.documents))

    @classmethod
    def estimate_rerank_usage(cls, request: RerankRequest) -> InputUsage:
        """The input-only usage of a rerank call when none is reported."""
        return InputUsage(input_tokens=cls.estimate_rerank_input(request), source="estimated")


class TokenCounter:
    """The assist ``TokenCounter`` protocol over this center's estimate.

    The framework's context budget counts text through a structural protocol
    (``count(text) -> int``) and refuses to guess a tokenizer. This class is the
    center's answer: the same conservative character estimate used when a
    provider reports no usage, so a budget never promises more than the
    accounting does. It does not import the assist package -- the protocol is
    satisfied structurally.
    """

    def count(self, text: str) -> int:
        return TokenEstimator.from_chars(len(text))
