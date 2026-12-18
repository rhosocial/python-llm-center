# src/rhosocial/llm_center/contracts/media.py

"""Media limits and header-only signature checks for input content parts.

The center never decodes media: it enforces the documented size ceilings and
compares the first bytes of a base64 payload with the declared MIME type. A
mismatch is refused, never corrected -- the provider must receive exactly the
type the caller declared.
"""

from __future__ import annotations

from typing import ClassVar


class MediaLimits:
    """Documented size and count ceilings of one chat request, in bytes and parts.

    The values are conservative proposals, not measurements. Base64 inflates
    the wire size by roughly a third, so peak memory is about twice the decoded
    ceiling while a request is validated and forwarded.
    """

    IMAGE_MAX_BYTES = 20 * 1024 * 1024
    AUDIO_MAX_BYTES = 25 * 1024 * 1024
    VIDEO_MAX_BYTES = 100 * 1024 * 1024
    DOCUMENT_MAX_BYTES = 20 * 1024 * 1024
    REQUEST_MEDIA_MAX_BYTES = 50 * 1024 * 1024
    MESSAGE_MEDIA_MAX_PARTS = 20
    REQUEST_MEDIA_MAX_PARTS = 100


class MediaSniffer:
    """Header-only MIME check: detect the payload signature.

    This is a safety check, not a parser: only the first bytes are inspected
    and the payload is never decoded further. Declared types with no signature
    of their own (plain text documents) are accepted as declared.
    """

    #: MIME types that carry no binary signature.
    TEXTUAL_MEDIA_TYPES: ClassVar[frozenset[str]] = frozenset({"text/plain", "text/markdown"})
    #: ``(media type, leading bytes)`` in match order.
    SIGNATURES: ClassVar[tuple[tuple[str, bytes], ...]] = (
        ("image/png", b"\x89PNG\r\n\x1a\n"),
        ("image/jpeg", b"\xff\xd8\xff"),
        ("image/gif", b"GIF87a"),
        ("image/gif", b"GIF89a"),
        ("application/pdf", b"%PDF-"),
        ("audio/flac", b"fLaC"),
        ("audio/ogg", b"OggS"),
        ("audio/mpeg", b"ID3"),
        ("video/webm", b"\x1aE\xdf\xa3"),
    )

    @classmethod
    def sniff(cls, payload: bytes) -> str | None:
        """The detected media type of a payload, or ``None`` when unknown."""
        for media_type, signature in cls.SIGNATURES:
            if payload.startswith(signature):
                return media_type
        if len(payload) >= 12 and payload[:4] == b"RIFF":
            if payload[8:12] == b"WEBP":
                return "image/webp"
            if payload[8:12] == b"WAVE":
                return "audio/wav"
        if len(payload) >= 12 and payload[4:8] == b"ftyp":
            return "video/mp4"
        if len(payload) >= 2 and payload[0] == 0xFF and (payload[1] & 0xE0) == 0xE0:
            return "audio/mpeg"
        return None

    @classmethod
    def validate(cls, declared: str, payload: bytes) -> None:
        """Refuse a payload whose signature contradicts the declared type."""
        if declared in cls.TEXTUAL_MEDIA_TYPES:
            return
        detected = cls.sniff(payload)
        if detected is None:
            raise ValueError("media payload has an unrecognized signature")
        if detected != declared:
            raise ValueError("media payload signature does not match the declared media_type")
