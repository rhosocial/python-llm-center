# src/rhosocial/llm_center/providers/wire.py

"""Shared wire primitives: SSE line decoding and upstream error normalization.

Protocol codecs inherit :class:`WireCodec` for the common HTTP failure mapping,
tool-argument assembly and OpenAI-shaped token usage; stream decoders inherit
:class:`SSEDecoder` for incremental ``data:`` line handling. Protocol-specific
payload shapes stay in each provider package.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from ..contracts.errors import (
    ContentFiltered,
    ContextLengthExceeded,
    InvalidRequest,
    UpstreamRateLimited,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from ..contracts.models import Base64Source, InputPart, TextPart, Usage
from .base import ProviderDelta


class WireCodec:
    """Protocol-neutral codec pieces shared by every wire protocol."""

    #: Substrings that mark a client error as a context-window overflow.
    CONTEXT_LENGTH_TOKENS = (
        "context_length",
        "context length",
        "maximum context",
        "context window",
        "too many tokens",
        "prompt is too long",
        "request too large",
        "request_too_large",
    )
    #: Substrings that mark a client error as a content-policy block.
    CONTENT_FILTER_TOKENS = (
        "content_filter",
        "content filter",
        "content policy",
        "safety",
        "refusal",
    )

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

    @staticmethod
    def token_count(raw: object, label: str) -> int:
        """A non-negative provider token count, or ``upstream_unavailable``."""
        if raw is None:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise UpstreamUnavailable(f"provider usage has invalid {label} token count")
        return raw

    @classmethod
    def has_media(cls, parts: Sequence[InputPart]) -> bool:
        """Whether any part is not plain text."""
        return any(not isinstance(part, TextPart) for part in parts)

    @classmethod
    def text_content(
        cls,
        parts: Sequence[InputPart],
        *,
        provider: str,
        field: str,
    ) -> str:
        """Join text parts; a media part in a text-only position is refused."""
        chunks: list[str] = []
        for part in parts:
            if isinstance(part, TextPart):
                chunks.append(part.text)
            else:
                cls.reject_part(part, provider=provider, field=field)
        return "".join(chunks)

    @classmethod
    def reject_part(cls, part: InputPart, *, provider: str, field: str) -> NoReturn:
        """Refuse a part the protocol cannot represent; never drop it."""
        details: dict[str, Any] = {
            "field": field,
            "part_type": part.type,
            "provider": provider,
        }
        source = getattr(part, "source", None)
        if source is not None:
            details["source"] = source.type
        raise InvalidRequest("provider cannot represent the content part", details=details)

    @classmethod
    def data_uri(cls, source: Base64Source) -> str:
        """The ``data:`` URI form of an inline media payload."""
        return f"data:{source.media_type};base64,{source.data}"

    @classmethod
    def parse_usage(cls, raw: object) -> Usage | None:
        """Read OpenAI-shaped token counts; ``None`` when the provider sent none."""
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
        details = raw.get("prompt_tokens_details")
        if details is None:
            details = raw.get("input_tokens_details")
        cached_tokens = 0
        cache_write_tokens = 0
        if isinstance(details, Mapping):
            cached_tokens = cls.token_count(details.get("cached_tokens"), "cached")
            cache_write_tokens = cls.token_count(details.get("cache_write_tokens"), "cache write")
        output_details = raw.get("completion_tokens_details")
        if output_details is None:
            output_details = raw.get("output_tokens_details")
        reasoning_tokens = 0
        if isinstance(output_details, Mapping):
            reasoning_tokens = cls.token_count(output_details.get("reasoning_tokens"), "reasoning")
        if cached_tokens > input_tokens:
            raise UpstreamUnavailable("provider usage cached_tokens exceeds input_tokens")
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            cache_write_tokens=cache_write_tokens,
            source="provider",
        )

    @classmethod
    def reject_unsupported(cls, field: str, *, protocol: str, reason: str) -> NoReturn:
        """Refuse a contract field the protocol has no documented wire slot for.

        Request parameters are never silently dropped: a codec either maps one
        onto the documented wire field or fails the request with
        ``invalid_request`` naming the field and the protocol.
        """
        raise InvalidRequest(
            f"{protocol} does not support {field}: {reason}",
            details={"field": field, "protocol": protocol},
        )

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
    def error_envelope(cls, body: str) -> tuple[str, str]:
        """Read ``(code, message)`` from the ``{"error": {...}}`` HTTP error body."""
        try:
            parsed = json.loads(body) if body else None
        except ValueError:
            parsed = None
        code = ""
        message = ""
        if isinstance(parsed, Mapping):
            error = parsed.get("error")
            if isinstance(error, Mapping):
                raw_code = error.get("code") or error.get("type")
                if raw_code is not None:
                    code = str(raw_code)[:80]
                raw_message = error.get("message")
                if isinstance(raw_message, str):
                    message = raw_message[:300]
            elif isinstance(error, str):
                message = error[:300]
        return code, message

    @classmethod
    def raise_for_upstream(
        cls,
        status: int,
        headers: Mapping[str, str],
        body: str,
    ) -> NoReturn:
        """Turn an HTTP failure from the upstream into a normalized error."""
        upstream_code, upstream_message = cls.error_envelope(body)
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
        if status == 413:
            raise ContextLengthExceeded(message, details=details)
        if status == 400:
            if any(token in lowered for token in cls.CONTEXT_LENGTH_TOKENS):
                raise ContextLengthExceeded(message, details=details)
            if any(token in lowered for token in cls.CONTENT_FILTER_TOKENS):
                raise ContentFiltered(message, details=details)
            raise InvalidRequest(message, details=details)
        raise UpstreamUnavailable(message, details=details)


class SSEDecoder:
    """Incremental Server-Sent Events decoder over ``data:`` lines.

    Subclasses implement :meth:`feed` with their protocol's event model. The
    ``event:`` field is not needed because every supported provider repeats the
    event name inside the JSON payload.
    """

    DATA_PREFIX = "data:"
    DONE_SENTINEL = "[DONE]"

    def __init__(self) -> None:
        self._done = False

    @property
    def done(self) -> bool:
        """Whether the provider sent the SSE ``[DONE]`` sentinel."""
        return self._done

    def accepts_input(self) -> bool:
        """Whether more lines may still carry output."""
        return not self._done

    def feed_sse_line(self, line: str) -> list[ProviderDelta]:
        """Consume one SSE line and return the normalized deltas it carried."""
        if not self.accepts_input():
            return []
        stripped = line.strip()
        if not stripped or stripped.startswith(":") or not stripped.startswith(self.DATA_PREFIX):
            return []
        data_text = stripped[len(self.DATA_PREFIX) :].strip()
        if not data_text:
            return []
        if data_text == self.DONE_SENTINEL:
            self._done = True
            return []
        return self.feed_data(data_text)

    def feed_data(self, data_text: str) -> list[ProviderDelta]:
        try:
            payload = json.loads(data_text)
        except ValueError as exc:
            raise UpstreamUnavailable("provider stream sent malformed JSON") from exc
        if not isinstance(payload, Mapping):
            raise UpstreamUnavailable("provider stream chunk is not a JSON object")
        return self.feed(payload)

    def feed(self, chunk: Mapping[str, Any]) -> list[ProviderDelta]:
        raise NotImplementedError
