# src/rhosocial/llm_center/providers/openai/embeddings_codec.py

"""Pure wire translation for the OpenAI-compatible ``/embeddings`` endpoint.

Protocol data in and protocol data out: no sockets, no locks, no global state.
The sync and async embeddings clients feed the same payload builder and reply
parser, so both tracks cannot drift apart. HTTP failures reuse
``OpenAICodec.raise_for_upstream``: embeddings and chat share one normalized
error vocabulary.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ...contracts.errors import UpstreamUnavailable
from ...contracts.models import InputUsage
from ..base import EmbeddingsProviderCall, EmbeddingsProviderReply


class OpenAIEmbeddingsCodec:
    """Provider-neutral embeddings data in, OpenAI-compatible data out."""

    @classmethod
    def build_payload(cls, call: EmbeddingsProviderCall) -> dict[str, Any]:
        """Translate one normalized embeddings request into a wire body."""
        payload: dict[str, Any] = {
            "model": call.model.upstream_model,
            "input": list(call.request.input),
        }
        if call.request.dimensions is not None:
            payload["dimensions"] = call.request.dimensions
        if call.request.input_type is not None:
            payload["input_type"] = call.request.input_type
        return payload

    @classmethod
    def parse_usage(cls, raw: object) -> InputUsage | None:
        """Read provider-reported input tokens; ``None`` when none were sent."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise UpstreamUnavailable("provider embeddings usage is not an object")
        input_tokens = raw.get("prompt_tokens")
        if input_tokens is None:
            input_tokens = raw.get("input_tokens")
        if input_tokens is None:
            input_tokens = raw.get("total_tokens")
        if input_tokens is None:
            return None
        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int):
            raise UpstreamUnavailable("provider embeddings usage has invalid token counts")
        if input_tokens < 0:
            raise UpstreamUnavailable("provider embeddings usage has negative token counts")
        return InputUsage(input_tokens=input_tokens, source="provider")

    @classmethod
    def parse_reply(cls, data: object) -> EmbeddingsProviderReply:
        """Translate one ``/embeddings`` reply into vectors in input order."""
        if not isinstance(data, Mapping):
            raise UpstreamUnavailable("provider embeddings reply is not a JSON object")
        entries = data.get("data")
        if not isinstance(entries, list) or not entries:
            raise UpstreamUnavailable("provider embeddings reply has no data")
        indexed: dict[int, tuple[float, ...]] = {}
        for position, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise UpstreamUnavailable("provider embeddings entry is not an object")
            index = entry.get("index", position)
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise UpstreamUnavailable("provider embeddings entry has an invalid index")
            if index in indexed:
                raise UpstreamUnavailable("provider embeddings reply repeats an index")
            indexed[index] = cls.parse_vector(entry.get("embedding"), index)
        ordered = sorted(indexed)
        if ordered != list(range(len(ordered))):
            raise UpstreamUnavailable("provider embeddings reply has gaps in its indexes")
        return EmbeddingsProviderReply(
            embeddings=tuple(indexed[index] for index in ordered),
            usage=cls.parse_usage(data.get("usage")),
        )

    @classmethod
    def parse_vector(cls, raw: object, index: int) -> tuple[float, ...]:
        """One embedding vector: non-empty, numeric and finite."""
        if not isinstance(raw, list) or not raw:
            raise UpstreamUnavailable(
                "provider embedding is not a non-empty list",
                details={"index": index},
            )
        values: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise UpstreamUnavailable(
                    "provider embedding has a non-numeric value",
                    details={"index": index},
                )
            number = float(item)
            if not math.isfinite(number):
                raise UpstreamUnavailable(
                    "provider embedding has a non-finite value",
                    details={"index": index},
                )
            values.append(number)
        return tuple(values)
