# src/rhosocial/llm_center/contracts/playground.py

"""Typed Playground session domain over the assist conversation contracts.

A Playground session is a persisted thread owned by one opaque principal; a
message is one turn made of assist ``MessagePart`` objects stored as JSONB.
Two boundaries live here and nowhere else:

* :class:`PlaygroundParts` is the stored JSON form of the parts. Every part
  carries the assist ``schema_version``, and decoding validates it instead of
  guessing, so a stored transcript can be migrated when the contract changes.
* :class:`PlaygroundTranscript` converts assist messages into this center's
  chat contract on the way out, and a provider reply back into assist parts on
  the way in. The center never executes tools, so a tool call is stored as a
  pending part, not run.

Media is always a reference, never bytes: :class:`PlaygroundMediaRef` is what
the composer submits and ``FileRefPart`` is what the transcript stores. A data
URL is refused like any other non-http(s) URL, so the JSONB column only ever
holds the reference (URL, MIME hint, alt text), never the payload.

The domain never touches storage or the Web: records project onto these
models, services consume them, and templates read them.
"""

from __future__ import annotations

import json
import mimetypes
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, Literal, TypeAlias, cast
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from rhosocial.agentplane.assist import (
    SCHEMA_VERSION,
    ChangePart,
    ContextPlan,
    ContextSegment,
    ContextUsage,
    FileRefPart,
    Message,
    MessagePart,
    ReasoningPart,
    Role,
    Session,
    StepPart,
    SummaryPart,
    TextPart,
    TokenCounter,
    ToolCall,
    ToolCallDisplay,
    ToolCallPart,
    ToolOutcome,
    ToolResultPart,
)

from .errors import InvalidRequest
from .media import MediaLimits, MediaSniffer
from .models import (
    IMAGE_MEDIA_TYPES,
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Cost,
)
from .models import ImagePart as ChatImagePart
from .models import Message as ChatMessage
from .models import ReasoningPart as ChatReasoningPart
from .models import TextPart as ChatTextPart
from .models import ToolCall as ChatToolCall
from .models import ToolDefinition as ChatToolDefinition
from .models import UrlSource as ChatUrlSource
from .models import Usage as ChatUsage

#: Version of the stored Playground transcript envelope (the parts array).
PLAYGROUND_SCHEMA_VERSION = SCHEMA_VERSION


class ReasoningEffort(str, Enum):
    """The composer's thinking-effort choice, recorded per turn.

    The chat contract of this build has no reasoning-effort field: reasoning
    is an output channel (``ReasoningPart``), not a request parameter. The
    choice is therefore stored on the assistant message row and never turned
    into a vendor-specific request parameter here.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PlaygroundSessionMode(str, Enum):
    """What a stored session records: a live chat or a simulated run.

    A ``chat`` session holds real model turns of the chat service; a
    ``simulate`` session holds one recorded run of the scripted playground
    (the same tables, so a run is locatable, replayable and deletable like a
    conversation). Writes go through this enum, and migration 14 adds the
    ``mode`` column with a database CHECK of the same two values.
    """

    CHAT = "chat"
    SIMULATE = "simulate"


class PlaygroundTitleSource(str, Enum):
    """Who owns a session's title, in increasing authority.

    ``derived`` is the deterministic fallback (the first user line, capped);
    ``generated`` is a model-written name that may only replace a derived
    title; ``user`` is an explicit edit and is never overwritten by
    generation. Migration 19 stores it as a bounded string with a
    ``derived`` default.
    """

    DERIVED = "derived"
    GENERATED = "generated"
    USER = "user"


class PlaygroundParts:
    """The versioned JSON form of a stored message's assist parts.

    Encoding refuses anything that is not a ``MessagePart``; decoding refuses
    unknown fields, a mismatched ``schema_version`` and unknown part kinds --
    a stored transcript is validated, never trusted. A backend that returns the
    JSONB column as text is accepted too.
    """

    VERSION = PLAYGROUND_SCHEMA_VERSION

    @classmethod
    def encode(cls, parts: Sequence[MessagePart]) -> list[dict[str, Any]]:
        """The JSONB value of one message's parts, each with its schema version."""
        encoded: list[dict[str, Any]] = []
        for part in parts:
            if not isinstance(part, MessagePart):
                raise TypeError(f"playground parts must be MessagePart, got {part!r}")
            payload = part.to_json()
            if payload.get("schema_version") != cls.VERSION:
                raise ValueError(
                    f"assist part schema_version must be {cls.VERSION}, "
                    f"got {payload.get('schema_version')!r}"
                )
            encoded.append(payload)
        return encoded

    @classmethod
    def decode(cls, raw: object) -> tuple[MessagePart, ...]:
        """Parse a stored parts value back into typed parts."""
        if raw is None:
            return ()
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, Mapping) or not isinstance(raw, (list, tuple)):
            raise TypeError("stored playground parts must be a JSON array")
        return tuple(MessagePart.from_json(item) for item in raw)


class PlaygroundContextSource(str, Enum):
    """The source categories of one accounted prompt, in assembly order.

    ``system`` is a static system prompt: this build assembles none, because
    the only leading system message is the session summary, which is attributed
    to ``summary`` instead. ``tools`` is the declared tool catalog, ``history``
    the kept conversation and ``current`` the message being sent. The values
    are stable display keys, never renamed once stored.
    """

    SYSTEM = "system"
    TOOLS = "tools"
    SUMMARY = "summary"
    HISTORY = "history"
    CURRENT = "current"


class PlaygroundContextSegment(BaseModel):
    """One stored slice of a turn's prompt composition.

    The fields mirror the assist ``ContextSegment`` exactly. The assist type is
    the stdlib value object of the computation; this model is the validated
    JSONB form that is stored next to the answer and rendered by the page.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = Field(min_length=1, max_length=50)
    source_id: str = Field(min_length=1, max_length=200)
    tokens: int = Field(ge=0)
    stable: bool = False

    @classmethod
    def of(cls, segment: ContextSegment) -> PlaygroundContextSegment:
        """Project one assist segment onto its stored form."""
        return cls(
            kind=segment.kind,
            source_id=segment.source_id,
            tokens=segment.tokens,
            stable=segment.stable,
        )

    def to_assist(self) -> ContextSegment:
        """This stored slice as the assist contract's segment."""
        return ContextSegment(
            kind=self.kind,
            source_id=self.source_id,
            tokens=self.tokens,
            stable=self.stable,
        )


class PlaygroundContextUsage(BaseModel):
    """One assistant turn's context accounting, stored beside the answer.

    ``segments`` is the estimated prompt composition in assembly order,
    ``budget`` the selected model's context window, and ``actual`` the
    provider-reported usage (prompt, completion, cached and reasoning tokens)
    when the response carried one. Only these numbers are stored -- never the
    prompt text. Displays prefer ``actual`` for the total, the utilization and
    the cache hit rate, and fall back to the estimate otherwise; the per-source
    split always comes from the estimate because a provider reports one total,
    not a split by source.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segments: tuple[PlaygroundContextSegment, ...] = ()
    budget: int = Field(default=0, ge=0)
    actual: ChatUsage | None = None

    @property
    def estimated_tokens(self) -> int:
        """The sum of the accounted segments."""
        return sum(segment.tokens for segment in self.segments)

    @property
    def prompt_tokens(self) -> int:
        """The prompt size to display: provider-reported, else estimated."""
        return self.estimated_tokens if self.actual is None else self.actual.input_tokens

    @property
    def cached_tokens(self) -> int:
        """The cached input tokens to display (only a provider reports them)."""
        return 0 if self.actual is None else self.actual.cached_tokens

    @property
    def cache_hit_rate(self) -> float:
        """Cached share of the displayed prompt, in ``0..1``."""
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    @property
    def utilization(self) -> float:
        """Displayed prompt as a share of the model's context window."""
        return self.prompt_tokens / self.budget if self.budget else 0.0

    def to_assist(self) -> ContextUsage:
        """The assist accounting of the estimate.

        The cache count is deliberately not copied: ``ContextUsage`` requires
        cached tokens to be a subset of its own estimated total, while the
        provider's count is kept separately in ``actual`` and may exceed it.
        """
        return ContextUsage(
            segments=tuple(segment.to_assist() for segment in self.segments),
            budget=self.budget,
        )

    def to_json(self) -> dict[str, Any]:
        """The JSONB value: versioned, JSON-native and prompt-free."""
        return {
            "schema_version": PLAYGROUND_SCHEMA_VERSION,
            "segments": [segment.model_dump(mode="json") for segment in self.segments],
            "budget": self.budget,
            "actual": None if self.actual is None else self.actual.model_dump(mode="json"),
        }

    @classmethod
    def from_json(cls, raw: object) -> PlaygroundContextUsage:
        """Parse a stored envelope; unknown fields and versions are refused."""
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, Mapping):
            raise TypeError("stored context usage must be a JSON object")
        expected = {"schema_version", "segments", "budget", "actual"}
        if set(raw) != expected:
            raise ValueError(
                f"stored context usage must have exactly the fields {sorted(expected)}"
            )
        if raw["schema_version"] != PLAYGROUND_SCHEMA_VERSION:
            raise ValueError(
                f"stored context usage schema_version must be {PLAYGROUND_SCHEMA_VERSION}"
            )
        segments = raw["segments"]
        if not isinstance(segments, (list, tuple)):
            raise TypeError("stored context usage segments must be a JSON array")
        actual = raw["actual"]
        return cls(
            segments=tuple(PlaygroundContextSegment.model_validate(item) for item in segments),
            budget=raw["budget"],
            actual=None if actual is None else ChatUsage.model_validate(actual),
        )


class PlaygroundSession(BaseModel):
    """One persisted conversation: owner, optional document, summary, revision.

    ``revision`` is the optimistic lock of appends: a write states the revision
    it was made from and is refused when another write got there first.
    ``summarized_through`` is the id of the last message the summary covers.
    ``message_count`` is a projection a listing fills; it is not a column.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=36)
    owner_issuer: str = ""
    owner_subject: str = ""
    document_id: str | None = Field(default=None, max_length=36)
    title: str = ""
    title_source: PlaygroundTitleSource = PlaygroundTitleSource.DERIVED
    model: str = ""
    mode: PlaygroundSessionMode = PlaygroundSessionMode.CHAT
    context_summary: str = ""
    summarized_through: str | None = Field(default=None, max_length=36)
    revision: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None = None
    message_count: int = Field(default=0, ge=0)

    @property
    def archived(self) -> bool:
        return self.archived_at is not None

    def to_assist(self) -> Session:
        """This stored session as the framework's conversation identity.

        The owner is the compact opaque key ``issuer#subject``; the framework
        never interprets it. The document association stays optional because
        the center has no documents -- the column is part of the agreed shape.
        """
        return Session(
            id=UUID(self.id),
            owner=f"{self.owner_issuer}#{self.owner_subject}",
            document_id=None if self.document_id is None else UUID(self.document_id),
            revision=self.revision,
        )


class PlaygroundMessage(BaseModel):
    """One stored turn: its server-assigned sequence, role and typed parts.

    ``provider``, ``upstream_model``, ``reasoning_effort``, ``cached_tokens``
    and ``cost`` are the per-turn facts of the answer: the provider that served
    it, the upstream model behind the catalog route, the effort the composer
    asked for, the cached input tokens the provider reported and the cost
    computed against the captured price. ``context_usage`` is the turn's
    prompt accounting (estimated composition plus the actual usage when
    reported); the repository decodes the stored effort, ``Cost`` and context
    JSON before it builds this model, so the rest of the code only sees the
    typed contract.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    id: str = Field(min_length=1, max_length=36)
    session_id: str = Field(min_length=1, max_length=36)
    seq: int = Field(ge=0)
    role: Role
    parts: tuple[MessagePart, ...] = ()
    model: str = ""
    provider: str = Field(default="", max_length=200)
    #: The provider-side model the route actually called; empty when unknown.
    upstream_model: str = Field(default="", max_length=200)
    reasoning_effort: ReasoningEffort | None = None
    cached_tokens: int = Field(default=0, ge=0)
    cost: Cost | None = None
    context_usage: PlaygroundContextUsage | None = None
    trace_id: str = ""
    token_count: int = Field(default=0, ge=0)
    #: The owner pinned this message: the context budget never trims it.
    pinned: bool = False
    created_at: datetime

    @field_validator("parts")
    @classmethod
    def typed_parts(cls, value: tuple[MessagePart, ...]) -> tuple[MessagePart, ...]:
        for part in value:
            if not isinstance(part, MessagePart):
                raise ValueError(f"message parts must be MessagePart, got {part!r}")
        return tuple(value)

    def to_assist(self) -> Message:
        """This stored turn as an assist conversation message."""
        return Message(role=self.role, parts=self.parts, seq=self.seq)


class PlaygroundSessionPage(BaseModel):
    """One session with every message of it, oldest first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: PlaygroundSession
    messages: tuple[PlaygroundMessage, ...] = ()


class PlaygroundSessionQuery(BaseModel):
    """Bounded listing filters; an offset page, newest activity first.

    ``mode`` narrows the listing to live chats or recorded simulations; the
    default (``None``) lists both.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    include_archived: bool = False
    mode: PlaygroundSessionMode | None = None


class PlaygroundSessionList(BaseModel):
    """One offset page of a principal's sessions plus the matching total."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sessions: tuple[PlaygroundSession, ...] = ()
    limit: int = 20
    offset: int = 0
    total: int = 0


class PlaygroundSessionCreate(BaseModel):
    """What a new session form submits; the owner comes from the caller."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(default="", max_length=200)
    model: str = Field(default="", max_length=200)
    document_id: str | None = Field(default=None, max_length=36)
    mode: PlaygroundSessionMode = PlaygroundSessionMode.CHAT

    @field_validator("title", "model")
    @classmethod
    def stripped(cls, value: str) -> str:
        return value.strip()


#: The image detail hints a model may accept.
MediaDetail: TypeAlias = Literal["auto", "low", "high"]


class PlaygroundMediaKind(str, Enum):
    """Where a stored media reference points: an origin URL or an attachment."""

    URL = "url"
    ATTACHMENT = "attachment"


class PlaygroundMediaRef(BaseModel):
    """One media reference a composed message carries: reference, MIME and alt.

    A ``url`` reference points at the origin that serves the bytes (``http(s)``
    only -- a ``data:`` URL is refused with every other scheme, so a payload can
    never ride into the stored transcript). An ``attachment`` reference is the
    id of an ``llm_playground_attachments`` row whose bytes live in the
    deployment's local media store. ``media_type`` is the declared image type
    and ``alt`` the accessible description, which is required. ``detail`` is the
    optional image detail hint.

    The chat contract carries https URLs and inline bytes only; a URL reference
    is stored as sent, and ``PlaygroundTranscript`` decides what can reach the
    model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Attachment ids are opaque server-generated tokens (UUID forms).
    ATTACHMENT_ID: ClassVar[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F-]{1,64}$")

    kind: PlaygroundMediaKind = PlaygroundMediaKind.URL
    reference: str = Field(min_length=1, max_length=2048)
    media_type: str = Field(default="", max_length=100)
    alt: str = Field(min_length=1, max_length=500)
    detail: MediaDetail = "auto"

    @field_validator("reference")
    @classmethod
    def validate_reference(cls, value: str, info: ValidationInfo) -> str:
        reference = value.strip()
        kind = info.data.get("kind", PlaygroundMediaKind.URL)
        if kind is PlaygroundMediaKind.ATTACHMENT:
            if not cls.ATTACHMENT_ID.fullmatch(reference):
                raise ValueError("attachment reference must be a stored attachment id")
            return reference
        if any(character.isspace() for character in reference):
            raise ValueError("url must not contain whitespace")
        try:
            parts = urlsplit(reference)
        except ValueError as exc:
            raise ValueError("url is not a valid absolute URL") from exc
        if parts.scheme not in {"http", "https"}:
            raise ValueError("url must be http(s)")
        if not parts.hostname:
            raise ValueError("url must name a host")
        if parts.username is not None or parts.password is not None:
            raise ValueError("url must not carry userinfo")
        return reference

    @field_validator("alt")
    @classmethod
    def validate_alt(cls, value: str) -> str:
        return cls.normalize_alt(value)

    @field_validator("media_type")
    @classmethod
    def validate_media_type(cls, value: str) -> str:
        declared = value.strip().lower()
        if declared and declared not in IMAGE_MEDIA_TYPES:
            raise ValueError("media_type must be one of the accepted image types")
        return declared

    @field_validator("detail", mode="before")
    @classmethod
    def default_detail(cls, value: object) -> object:
        """The form's empty choice means the contract default."""
        return "auto" if value in (None, "") else value

    @classmethod
    def normalize_alt(cls, value: str) -> str:
        """The one-line alt text: whitespace collapsed and non-empty."""
        text = " ".join(value.split())
        if not text:
            raise ValueError("alt text is required for a media reference")
        if len(text) > 500:
            raise ValueError("alt text is longer than 500 characters")
        return text

    @staticmethod
    def is_url(reference: str) -> bool:
        """Whether a stored reference is an http(s) URL (else an attachment id)."""
        try:
            return urlsplit(reference).scheme in {"http", "https"}
        except ValueError:
            return False

    @classmethod
    def for_url(
        cls,
        url: str,
        alt: str,
        *,
        detail: str = "",
        media_type: str = "",
    ) -> PlaygroundMediaRef:
        """A URL image reference, MIME type guessed from the URL when absent."""
        declared = media_type.strip().lower() or (mimetypes.guess_type(url)[0] or "")
        if declared not in IMAGE_MEDIA_TYPES:
            declared = ""
        return cls(
            kind=PlaygroundMediaKind.URL,
            reference=url,
            alt=alt,
            media_type=declared,
            detail=cast(MediaDetail, detail or "auto"),
        )

    @classmethod
    def for_attachment(
        cls,
        attachment_id: str,
        *,
        media_type: str,
        alt: str,
        detail: str = "",
    ) -> PlaygroundMediaRef:
        """A reference to one stored attachment (its bytes stay in the store)."""
        return cls(
            kind=PlaygroundMediaKind.ATTACHMENT,
            reference=attachment_id,
            alt=alt,
            media_type=media_type,
            detail=cast(MediaDetail, detail or "auto"),
        )


class PlaygroundUpload(BaseModel):
    """One uploaded image before it is stored: bytes, alt and detail hint.

    The MIME type is never taken from the request: the payload's own header
    signature decides it, and a payload that is not a supported image within
    the documented ceiling is refused before anything is written.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    payload: bytes
    alt: str = Field(min_length=1, max_length=500)
    detail: MediaDetail = "auto"

    @field_validator("alt")
    @classmethod
    def validate_alt(cls, value: str) -> str:
        return PlaygroundMediaRef.normalize_alt(value)

    @field_validator("detail", mode="before")
    @classmethod
    def default_detail(cls, value: object) -> object:
        return "auto" if value in (None, "") else value

    @model_validator(mode="after")
    def validate_payload(self) -> PlaygroundUpload:
        if not self.payload:
            raise ValueError("the uploaded file is empty")
        if len(self.payload) > MediaLimits.IMAGE_MAX_BYTES:
            raise ValueError(
                f"the uploaded image exceeds the {MediaLimits.IMAGE_MAX_BYTES}-byte ceiling"
            )
        if MediaSniffer.sniff(self.payload) not in IMAGE_MEDIA_TYPES:
            raise ValueError("the uploaded file is not a supported image")
        return self

    @property
    def media_type(self) -> str:
        """The sniffed type of the payload (validated in the model)."""
        detected = MediaSniffer.sniff(self.payload)
        assert detected is not None
        return detected


class PlaygroundAttachment(BaseModel):
    """One stored media attachment: metadata plus its storage key, never bytes.

    ``storage_key`` addresses the payload in the deployment's local media
    store; ``message_id`` is the message the attachment was used by, and stays
    ``None`` when the reference is only kept in the message parts. The owner is
    the creator's opaque principal key, so a foreign row reads as missing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=36)
    session_id: str = Field(min_length=1, max_length=36)
    message_id: str | None = Field(default=None, max_length=36)
    kind: Literal["image"] = "image"
    mime: str = Field(min_length=1, max_length=100)
    byte_size: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    storage_key: str = Field(min_length=1, max_length=100)
    alt: str = Field(min_length=1, max_length=500)
    created_by_issuer: str = Field(default="", max_length=200)
    created_by_subject: str = Field(default="", max_length=200)
    created_at: datetime


class PlaygroundMessageDraft(BaseModel):
    """One message to append inside the session's revision-locked unit of work.

    The turn-parameter fields describe the model answer -- provider, upstream
    model, chosen reasoning effort, cached input tokens, computed cost and the
    context accounting -- so the service fills them on the assistant draft only.
    The stored projections keep the encoding next to the fields they encode.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    role: Role
    parts: tuple[MessagePart, ...] = ()
    model: str = Field(default="", max_length=200)
    provider: str = Field(default="", max_length=200)
    upstream_model: str = Field(default="", max_length=200)
    reasoning_effort: ReasoningEffort | None = None
    cached_tokens: int = Field(default=0, ge=0)
    cost: Cost | None = None
    context_usage: PlaygroundContextUsage | None = None
    trace_id: str = Field(default="", max_length=100)
    token_count: int = Field(default=0, ge=0)

    @property
    def stored_reasoning_effort(self) -> str:
        """The column value of the chosen effort; empty when none."""
        return "" if self.reasoning_effort is None else self.reasoning_effort.value

    @property
    def stored_cost(self) -> str:
        """The column value of the cost: its JSON, empty when none."""
        return "" if self.cost is None else self.cost.model_dump_json()

    @property
    def stored_context_usage(self) -> dict[str, Any] | None:
        """The column value of the context accounting: its JSON object, or none."""
        return None if self.context_usage is None else self.context_usage.to_json()


class PlaygroundAppended(BaseModel):
    """The outcome of one append: the advanced session and the new messages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: PlaygroundSession
    messages: tuple[PlaygroundMessage, ...] = ()


class PlaygroundSummaryUpdate(BaseModel):
    """Advance the compressed prefix of a session, under its revision lock."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_revision: int = Field(ge=0)
    summary: str = Field(min_length=1)
    summarized_through: str = Field(min_length=1, max_length=36)


class PlaygroundTitleUpdate(BaseModel):
    """One title write: the new title, who owns it and the revision it saw.

    The source is part of the request, not of the handler: a generated title
    may only replace a derived one, while a user edit always wins. A stated
    ``expected_revision`` is the optimistic lock of the write (a concurrent
    append makes it stale); it is optional because a rename is metadata and
    may be applied to whatever revision the page had.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1, max_length=200)
    source: PlaygroundTitleSource = PlaygroundTitleSource.USER
    expected_revision: int | None = Field(default=None, ge=0)

    @field_validator("title")
    @classmethod
    def one_line(cls, value: str) -> str:
        """A title is one non-empty line: whitespace collapsed, trimmed."""
        text = " ".join(value.split())
        if not text:
            raise ValueError("the title is required")
        return text


class TitleOutput(BaseModel):
    """The validated title a model answered with.

    The model answers in prose, so the raw text is normalized before it is
    validated: only the first non-empty line survives, whitespace collapses,
    a leading ``Title:`` label and surrounding quotes or emphasis are
    removed. What remains must be one non-empty line of at most
    ``MAX_CHARS`` characters; the prompt targets ``TARGET_CHARS``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    TARGET_CHARS: ClassVar[int] = 60
    MAX_CHARS: ClassVar[int] = 200
    PREFIX: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?:title|session title|标题)\s*[:：]\s*", re.IGNORECASE
    )
    QUOTES: ClassVar[str] = "\"'`“”‘’«»「」『』"
    EMPHASIS: ClassVar[str] = "*_"

    title: str = Field(min_length=1, max_length=MAX_CHARS)

    @field_validator("title", mode="before")
    @classmethod
    def cleaned(cls, value: object) -> object:
        """The first meaningful line, without label, quotes or emphasis."""
        if not isinstance(value, str):
            return value
        line = next((item for item in value.splitlines() if item.strip()), "")
        text = " ".join(line.split())
        for _ in range(4):
            before = text
            text = cls.PREFIX.sub("", text).strip()
            text = text.strip(cls.QUOTES + cls.EMPHASIS).strip()
            if text == before:
                break
        return text[: cls.MAX_CHARS].strip()

    @classmethod
    def from_text(cls, text: str) -> TitleOutput:
        """Validate one raw model answer; raises ``ValidationError`` when unusable."""
        return cls.model_validate({"title": text})


class PlaygroundTitlePrompt:
    """Build the chat request that names a session after its first exchange.

    The prompt is bounded on both sides (the question and the answer are
    flattened and clipped), so a long first turn costs a predictable amount.
    The model is asked for one short line in the conversation's language; the
    answer is still cleaned and validated by :class:`TitleOutput`, never
    trusted.
    """

    SYSTEM = (
        "You name conversations. Read the first question and the first answer, "
        "then reply with a title only: one line of at most 60 characters, in "
        "the language of the conversation, with no quotes, no 'Title:' prefix "
        "and no explanation."
    )
    QUESTION_CHARS: ClassVar[int] = 2000
    ANSWER_CHARS: ClassVar[int] = 2000

    @classmethod
    def bounded(cls, text: str, limit: int) -> str:
        """One flattened text clipped to *limit* characters with an ellipsis."""
        flat = " ".join(text.split())
        if len(flat) <= limit:
            return flat
        return flat[: max(limit - 1, 0)].rstrip() + "…"

    @classmethod
    def user_text(cls, question: str, answer: str) -> str:
        """The bounded user message of the title request."""
        return (
            f"First question:\n{cls.bounded(question, cls.QUESTION_CHARS)}\n\n"
            f"First answer:\n{cls.bounded(answer, cls.ANSWER_CHARS)}"
        )

    @classmethod
    def request(
        cls,
        question: str,
        answer: str,
        *,
        model: str | None = None,
        max_output_tokens: int = 64,
    ) -> ChatRequest:
        """The one chat request that produces the session title."""
        return ChatRequest(
            messages=(
                ChatMessage(
                    role="system",
                    content=(ChatTextPart(text=cls.SYSTEM),),
                ),
                ChatMessage(
                    role="user",
                    content=(ChatTextPart(text=cls.user_text(question, answer)),),
                ),
            ),
            model=model,
            max_output_tokens=max_output_tokens,
        )


class PlaygroundCompression(BaseModel):
    """What the compress action submits: the boundary before which to fold.

    An empty ``boundary`` means the last pinned message; a given id must be a
    message of the session. Messages strictly before the boundary are folded
    into the running summary and the boundary itself stays visible.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    boundary: str | None = Field(default=None, max_length=36)

    @field_validator("boundary", mode="before")
    @classmethod
    def empty_boundary(cls, value: object) -> object:
        """The form's empty choice means the pinned default."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value


class PlaygroundDiscardMode(str, Enum):
    """How the discard action picks tool results: by recency or by sequence."""

    RECENT = "recent"
    RANGE = "range"


class PlaygroundToolResultTarget(BaseModel):
    """One stored tool result selected for elision: its message and part."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    message_id: str = Field(min_length=1, max_length=36)
    seq: int = Field(ge=0)
    part: ToolResultPart


class PlaygroundToolResultDiscard(BaseModel):
    """What the discard action targets: all but the newest N, or a sequence range.

    ``recent`` keeps the most recent ``keep_recent`` tool results (in stored
    order) and discards the older ones; ``range`` discards the tool results of
    the messages whose sequence lies in ``[from_seq, to_seq]``. Only tool
    result parts are ever touched -- text, reasoning, tool calls and media stay
    as stored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: PlaygroundDiscardMode = PlaygroundDiscardMode.RECENT
    keep_recent: int = Field(default=2, ge=0, le=100)
    from_seq: int | None = Field(default=None, ge=0)
    to_seq: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_range(self) -> PlaygroundToolResultDiscard:
        if self.mode is PlaygroundDiscardMode.RANGE:
            if self.from_seq is None or self.to_seq is None:
                raise ValueError("a range discard needs both from_seq and to_seq")
            if self.from_seq > self.to_seq:
                raise ValueError("from_seq must not exceed to_seq")
        return self

    def targets(
        self,
        messages: Sequence[PlaygroundMessage],
    ) -> tuple[PlaygroundToolResultTarget, ...]:
        """The tool results this request selects, in stored order."""
        results = [
            PlaygroundToolResultTarget(message_id=message.id, seq=message.seq, part=part)
            for message in messages
            for part in message.parts
            if isinstance(part, ToolResultPart)
        ]
        if self.mode is PlaygroundDiscardMode.RANGE:
            assert self.from_seq is not None and self.to_seq is not None
            return tuple(target for target in results if self.from_seq <= target.seq <= self.to_seq)
        return tuple(results[: max(len(results) - self.keep_recent, 0)])


class PlaygroundToolResultChange(BaseModel):
    """The outcome of one elision or restore: the session and what changed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: PlaygroundSession
    changed_parts: int = Field(default=0, ge=0)
    message_ids: tuple[str, ...] = ()


class PlaygroundElision:
    """The reversible marker of an omitted tool-result body.

    The center never executes tools, so an old tool result is only ever
    *dropped from the prompt*, never deleted: the part keeps its id, call id,
    finished flag and outcome state, its body is cleared and the original part
    is recorded in the outcome's ``data`` under a namespaced key. The stored
    transcript therefore shows that the body was omitted and can restore it,
    while the context budget leaves the marker out of its plan (it is not
    readable content).
    """

    #: The reserved key inside ``ToolOutcome.data``.
    KEY: ClassVar[str] = "_llm_center_elided"
    #: Version of the marker payload.
    SCHEMA_VERSION: ClassVar[int] = 1

    @classmethod
    def is_elided(cls, part: MessagePart) -> bool:
        """Whether *part* is a tool result whose body was omitted."""
        if not isinstance(part, ToolResultPart):
            return False
        marker = part.outcome.data.get(cls.KEY)
        return isinstance(marker, Mapping) and marker.get("schema_version") == cls.SCHEMA_VERSION

    @classmethod
    def elide(cls, part: ToolResultPart) -> ToolResultPart | None:
        """The omitted form of *part*, or ``None`` when it already is.

        The outcome state (and a failure's error reason) is kept: the
        transcript still knows what happened, only the body is gone.
        """
        if cls.is_elided(part):
            return None
        outcome = part.outcome
        marker = {
            cls.KEY: {
                "schema_version": cls.SCHEMA_VERSION,
                "original": part.to_json(),
            }
        }
        return ToolResultPart(
            id=part.id,
            finished=part.finished,
            call_id=part.call_id,
            outcome=ToolOutcome(
                state=outcome.state,
                content="",
                error=outcome.error,
                data=marker,
            ),
        )

    @classmethod
    def restore(cls, part: ToolResultPart) -> ToolResultPart | None:
        """The recorded original of an omitted part, or ``None`` when none."""
        marker = part.outcome.data.get(cls.KEY)
        if not isinstance(marker, Mapping):
            return None
        if marker.get("schema_version") != cls.SCHEMA_VERSION:
            return None
        original = marker.get("original")
        if not isinstance(original, Mapping):
            return None
        return ToolResultPart.from_json(original)


class PlaygroundSummaryPrompt:
    """Build the chat request that folds a prefix into the running summary.

    The prompt is one system instruction plus one user message carrying the
    previous summary (when there is one) and the transcript to fold. Tool
    results are included as stored text -- the summarizer is the one reader
    that should see what the tools returned, including omitted bodies when
    they are still recorded.
    """

    SYSTEM = (
        "You compress an earlier part of a conversation into one summary. Keep "
        "the user's goals and constraints, decisions, open questions, tool "
        "outcomes and any facts later turns may need. Write plain prose without "
        "preamble. The summary will replace those messages in later prompts."
    )

    @classmethod
    def line(cls, part: MessagePart) -> str:
        """One part as a plain transcript line."""
        if isinstance(part, ToolCallPart):
            arguments = json.dumps(dict(part.call.arguments), sort_keys=True, ensure_ascii=False)
            return f"[tool call {part.call.call_id} {part.call.name}({arguments})]"
        if isinstance(part, ToolResultPart):
            body = part.outcome.content or part.outcome.error or ""
            if PlaygroundElision.is_elided(part):
                body = "(body omitted)"
            return f"[tool result {part.call_id} {part.outcome.state.value}] {body}".rstrip()
        if isinstance(part, (TextPart, ReasoningPart)) and part.text:
            return part.text
        return f"[{part.kind.value}] {PlaygroundTranscript.part_label(part)}"

    @classmethod
    def transcript(cls, messages: Sequence[PlaygroundMessage]) -> str:
        """The stored messages as one plain-text transcript, oldest first."""
        lines: list[str] = []
        for message in messages:
            lines.append(f"#{message.seq} {message.role.value}:")
            lines.extend(cls.line(part) for part in message.parts)
        return "\n".join(lines)

    @classmethod
    def request(
        cls,
        messages: Sequence[PlaygroundMessage],
        *,
        previous: str = "",
        model: str | None = None,
        max_output_tokens: int = 1024,
    ) -> ChatRequest:
        """The one chat request that produces the folded summary."""
        sections: list[str] = []
        if previous:
            sections.append(f"The running summary so far:\n{previous}")
        sections.append(f"The conversation to fold into it:\n{cls.transcript(messages)}")
        return ChatRequest(
            messages=(
                ChatMessage(
                    role="system",
                    content=(ChatTextPart(text=cls.SYSTEM),),
                ),
                ChatMessage(
                    role="user",
                    content=(ChatTextPart(text="\n\n".join(sections)),),
                ),
            ),
            model=model,
            max_output_tokens=max_output_tokens,
        )


class PlaygroundTurnOutcome(BaseModel):
    """One completed turn: what was stored and what the model answered."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    appended: PlaygroundAppended
    response: ChatResponse


class PlaygroundContext(BaseModel):
    """The budgeted prompt of one session and the plan that produced it.

    ``messages`` are the messages the budget kept, with the dropped parts
    removed; ``summary`` is the compressed prefix kept at the front.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    session: PlaygroundSession
    summary: str | None = None
    messages: tuple[Message, ...] = ()
    plan: ContextPlan
    budget_tokens: int = Field(ge=0)
    used_tokens: int = Field(ge=0)

    @classmethod
    def kept(
        cls,
        session: PlaygroundSession,
        summary: str | None,
        messages: Sequence[Message],
        plan: ContextPlan,
    ) -> PlaygroundContext:
        """Trim *messages* to the parts the plan kept, preserving order.

        A part id is unique across a session (the writers prefix fresh ids), so
        the kept set of the plan identifies exactly the kept parts.
        """
        kept_ids = {segment.source_id for segment in plan.segments}
        trimmed: list[Message] = []
        for message in messages:
            parts = tuple(part for part in message.parts if part.id in kept_ids)
            if parts:
                trimmed.append(Message(role=message.role, parts=parts, seq=message.seq))
        return cls(
            session=session,
            summary=summary or None,
            messages=tuple(trimmed),
            plan=plan,
            budget_tokens=plan.max_tokens,
            used_tokens=plan.total_tokens,
        )


class PlaygroundContextMeter:
    """Account one assembled prompt into assist context segments.

    The composition follows the order of the actual prompt: tool catalog,
    summary, kept conversation, current message. The summary is the leading
    system message this build assembles (there is no separate static system
    prompt, so the ``system`` source stays empty); parts of the message being
    sent are attributed to ``current``, everything kept from earlier messages
    to ``history``. ``stable`` marks the cacheable prefix: the tool catalog,
    the summary and the history the plan kept before its recent window. The
    current message and the recent tail are not stable, so a provider's prompt
    cache can only hit the prefix.

    Segments are validated as an assist ``ContextUsage`` -- the same contract
    the budget produces -- and then projected onto the stored, typed envelope.
    """

    @classmethod
    def tool_tokens(cls, tool: ChatToolDefinition, counter: TokenCounter) -> int:
        """The tokens of one declared tool: name, description and schema."""
        schema = json.dumps(
            tool.input_schema,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return counter.count(f"{tool.name}\n{tool.description}\n{schema}")

    @classmethod
    def measure(
        cls,
        context: PlaygroundContext,
        *,
        counter: TokenCounter,
        current: Message | None = None,
        tools: Sequence[ChatToolDefinition] = (),
        actual: ChatUsage | None = None,
    ) -> PlaygroundContextUsage:
        """The accounted composition of *context* plus the reported usage.

        *context* is the budgeted prompt (its plan already dropped what does
        not fit), *current* the message being sent and *tools* the catalog the
        request declares. The budget is the plan's own maximum, which the
        service derived from the selected model's context window.
        """
        current_ids = frozenset(() if current is None else (part.id for part in current.parts))
        segments: list[ContextSegment] = [
            ContextSegment(
                kind=PlaygroundContextSource.TOOLS.value,
                source_id=f"tool:{tool.name}",
                tokens=cls.tool_tokens(tool, counter),
                stable=True,
            )
            for tool in tools
        ]
        for segment in context.plan.segments:
            if segment.kind == "summary" and segment.source_id == "summary":
                segments.append(
                    ContextSegment(
                        kind=PlaygroundContextSource.SUMMARY.value,
                        source_id=segment.source_id,
                        tokens=segment.tokens,
                        stable=True,
                    )
                )
            elif segment.source_id in current_ids:
                segments.append(
                    ContextSegment(
                        kind=PlaygroundContextSource.CURRENT.value,
                        source_id=segment.source_id,
                        tokens=segment.tokens,
                        stable=False,
                    )
                )
            else:
                segments.append(
                    ContextSegment(
                        kind=PlaygroundContextSource.HISTORY.value,
                        source_id=segment.source_id,
                        tokens=segment.tokens,
                        stable=segment.stable,
                    )
                )
        usage = ContextUsage(segments=tuple(segments), budget=context.budget_tokens)
        return PlaygroundContextUsage(
            segments=tuple(PlaygroundContextSegment.of(segment) for segment in usage.segments),
            budget=usage.budget,
            actual=actual,
        )


class PlaygroundTranscript:
    """Convert assist messages to the chat contract and replies back to parts.

    Text, reasoning, tool-call and media-reference parts cross into the chat
    request; a ``FileRefPart`` becomes the contract's image part. A URL
    reference is carried as its https URL; an attachment reference is only
    convertible when the caller resolved it to an inline image part first
    (``media`` maps part ids to those parts), because the contract has no
    reference-by-id source in this build. A tool result is replayed as the tool
    message the provider protocol expects. The summary role is not a chat role;
    the summary travels as the leading system message instead. Reasoning effort
    is not forwarded: the chat contract has no such field in this build, so the
    service records it on the stored answer.
    """

    #: Detail hints a stored media part may carry, in picker order.
    MEDIA_DETAILS: tuple[MediaDetail, ...] = ("auto", "low", "high")
    #: Separator between a media part id and its stored detail hint.
    MEDIA_DETAIL_SEPARATOR = "-"

    @classmethod
    def chat_message(
        cls,
        message: Message,
        *,
        media: Mapping[str, ChatImagePart] | None = None,
    ) -> ChatMessage | None:
        """One assist message as a chat-contract message, or ``None`` to skip it."""
        if message.role is Role.SUMMARY:
            return None
        texts = tuple(
            ChatTextPart(text=part.text)
            for part in message.parts
            if isinstance(part, TextPart) and part.text
        )
        if message.role is Role.TOOL:
            result = next(
                (part for part in message.parts if isinstance(part, ToolResultPart)),
                None,
            )
            if result is None:
                return None
            content = result.outcome.content or result.outcome.error or ""
            if not content:
                return None
            return ChatMessage(
                role="tool",
                tool_call_id=result.call_id,
                content=(ChatTextPart(text=content),),
            )
        tool_calls = tuple(
            ChatToolCall(
                id=part.call.call_id,
                name=part.call.name,
                arguments=dict(part.call.arguments),
            )
            for part in message.parts
            if isinstance(part, ToolCallPart)
        )
        reasoning = tuple(
            ChatReasoningPart(text=part.text)
            for part in message.parts
            if isinstance(part, ReasoningPart) and part.text
        )
        if message.role is Role.ASSISTANT:
            if not texts and not tool_calls and not reasoning:
                return None
            return ChatMessage(
                role="assistant",
                content=texts,
                tool_calls=tool_calls,
                reasoning=reasoning,
            )
        parts: list[ChatTextPart | ChatImagePart] = []
        for part in message.parts:
            if isinstance(part, TextPart) and part.text:
                parts.append(ChatTextPart(text=part.text))
            elif isinstance(part, FileRefPart):
                parts.append(cls.chat_media_part(part, media))
        if not parts:
            return None
        return ChatMessage(role="user", content=tuple(parts))

    @classmethod
    def chat_media_part(
        cls,
        part: FileRefPart,
        media: Mapping[str, ChatImagePart] | None = None,
    ) -> ChatImagePart:
        """One stored media reference as the chat contract's image part.

        A URL reference maps to the contract's URL source; an http URL is
        stored (the form accepts http(s)) but refused here, because the
        contract's ``UrlSource`` carries https only -- the provider would
        otherwise fetch a plaintext resource. An attachment reference is the id
        of stored bytes: it is only representable when ``media`` carries the
        already-resolved inline part, and a missing resolution (deleted
        attachment, no media store) is a typed refusal, never a silent drop.
        """
        reference = part.media_id
        if PlaygroundMediaRef.is_url(reference):
            try:
                scheme = urlsplit(reference).scheme
            except ValueError as exc:
                raise InvalidRequest(
                    "the media reference is not a valid URL",
                    details={"field": "image_url"},
                ) from exc
            if scheme != "https":
                raise InvalidRequest(
                    "image URLs must use https",
                    details={"field": "image_url", "reason": "insecure_url"},
                )
            if part.media_type and not part.media_type.startswith("image/"):
                raise InvalidRequest(
                    "only image references can be sent in this build",
                    details={"field": "image_url", "media_type": part.media_type},
                )
            return ChatImagePart(source=ChatUrlSource(url=reference), detail=cls.media_detail(part))
        if part.media_type and not part.media_type.startswith("image/"):
            raise InvalidRequest(
                "only image references can be sent in this build",
                details={"field": "image_url", "media_type": part.media_type},
            )
        resolved = None if media is None else media.get(part.id)
        if resolved is None:
            raise InvalidRequest(
                "the referenced attachment is no longer available",
                details={"field": "image_url", "reason": "missing_attachment"},
            )
        return resolved

    @classmethod
    def chat_messages(
        cls,
        messages: Sequence[Message],
        *,
        media: Mapping[str, ChatImagePart] | None = None,
    ) -> tuple[ChatMessage, ...]:
        """Every convertible message, in order, skipped ones omitted."""
        converted: list[ChatMessage] = []
        for message in messages:
            item = cls.chat_message(message, media=media)
            if item is not None:
                converted.append(item)
        return tuple(converted)

    @classmethod
    def chat_request(
        cls,
        context: PlaygroundContext,
        *,
        media: Mapping[str, ChatImagePart] | None = None,
        model: str | None = None,
        max_output_tokens: int = 1024,
        tools: Sequence[ChatToolDefinition] = (),
    ) -> ChatRequest:
        """The one-turn chat request for a budgeted context.

        The summary is the leading system message; the kept conversation
        follows it. ``media`` resolves stored attachment references to inline
        image parts. ``tools`` is the enabled catalog of the session (already
        mapped to the chat contract); the center declares them but never
        executes one by itself. A request with nothing readable is refused
        before the provider is reached.
        """
        messages = list(cls.chat_messages(context.messages, media=media))
        if context.summary:
            messages.insert(
                0,
                ChatMessage(role="system", content=(ChatTextPart(text=context.summary),)),
            )
        if not messages:
            raise InvalidRequest("the session has no message the model can read")
        return ChatRequest(
            messages=tuple(messages),
            model=model,
            max_output_tokens=max_output_tokens,
            tools=tuple(tools),
        )

    @classmethod
    def parts_from_response(
        cls,
        message: AssistantMessage,
        *,
        prefix: str,
    ) -> tuple[MessagePart, ...]:
        """A provider reply as assist parts, with session-unique ids.

        *prefix* must be unique per stored message (its row id): part ids are
        the identity the context budget trims by, so they cannot repeat across
        a session.
        """
        parts: list[MessagePart] = []
        for index, reasoning in enumerate(message.reasoning):
            parts.append(ReasoningPart(id=f"{prefix}.reasoning-{index}", text=reasoning.text))
        for index, content in enumerate(message.content):
            parts.append(TextPart(id=f"{prefix}.text-{index}", text=content.text))
        for index, call in enumerate(message.tool_calls):
            arguments = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
            parts.append(
                ToolCallPart(
                    id=f"{prefix}.tool-{index}",
                    call=ToolCall(
                        call_id=call.id,
                        name=call.name,
                        arguments=dict(call.arguments),
                    ),
                    display=ToolCallDisplay.for_call(call.name, arguments),
                )
            )
        return tuple(parts)

    @staticmethod
    def text_part(part_id: str, text: str) -> TextPart:
        """One user text part with a caller-chosen unique id."""
        return TextPart(id=part_id, text=text)

    @classmethod
    def media_part(cls, part_id: str, media: PlaygroundMediaRef) -> FileRefPart:
        """One media reference as an assist ``FileRefPart``.

        The reference (a URL or an attachment id) goes to ``media_id``, the
        MIME hint to ``media_type`` and the alt text to ``name``: the framework
        reference shape has no alt or detail field, so the required description
        rides in ``name`` and the detail hint is the suffix of the
        server-generated part id (read back by :meth:`media_detail`). No bytes
        or data URL ever enters the part.
        """
        return FileRefPart(
            id=f"{part_id}{cls.MEDIA_DETAIL_SEPARATOR}{media.detail}",
            media_id=media.reference,
            media_type=media.media_type,
            name=media.alt,
        )

    @classmethod
    def media_detail(cls, part: FileRefPart) -> MediaDetail:
        """The detail hint stored on a media part id; ``auto`` when absent."""
        suffix = part.id.rsplit(cls.MEDIA_DETAIL_SEPARATOR, 1)[-1]
        return suffix if suffix in cls.MEDIA_DETAILS else "auto"

    @classmethod
    def part_label(cls, part: MessagePart) -> str:
        """One-line, never-markup description of a part for a page header."""
        if isinstance(part, ToolResultPart):
            return part.outcome.content or part.outcome.error or part.outcome.state.value
        if isinstance(part, SummaryPart):
            return part.text
        if isinstance(part, StepPart):
            return str(part.index)
        if isinstance(part, FileRefPart):
            return part.name or part.media_id
        if isinstance(part, ChangePart):
            return part.change.label
        return part.kind.value
