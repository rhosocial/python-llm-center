# src/rhosocial/llm_center/contracts/models.py

"""Provider-neutral chat contract, catalog descriptors and stream events.

Only P0 capabilities are represented: text and image input content parts,
reasoning parts, tool definitions and tool calls, explicit needs, and an
explicit extensions escape hatch. Unknown fields are rejected; unsupported
extensions, file sources and audio/video/document parts fail validation
instead of being ignored.
"""

from __future__ import annotations

import base64
import binascii
import math
from decimal import Decimal
from typing import Annotated, Any, ClassVar, Literal, TypeAlias
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import ErrorBody
from .inputs import ContractInput
from .media import MediaLimits, MediaSniffer

TOOL_NAME_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"

Role: TypeAlias = Literal["system", "user", "assistant", "tool"]
FinishReason: TypeAlias = Literal[
    "stop",
    "length",
    "tool_calls",
    "content_filter",
    "cancelled",
    "error",
]
UsageSource: TypeAlias = Literal["provider", "estimated"]
Need: TypeAlias = Literal["tool_calling"]


class TextPart(BaseModel):
    """One text content part."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["text"] = "text"
    text: str


class ReasoningPart(BaseModel):
    """One provider reasoning/thinking segment.

    ``text`` is the visible (or summarized) reasoning text; it may be empty when
    the provider only returned an opaque token. ``signature`` is an opaque
    provider token (Anthropic thinking signature, OpenAI Responses
    ``encrypted_content``, a Mistral ``ThinkChunk`` signature) that must be
    echoed back verbatim when the conversation continues. ``provider_data`` is
    an opaque provider round-trip slot: codecs may store provider-specific
    shapes there (for example an Anthropic ``redacted_thinking`` payload) and
    the center itself never interprets it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    signature: str | None = None
    provider_data: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_payload(self) -> ReasoningPart:
        if not self.text and self.signature is None and not self.provider_data:
            raise ValueError("reasoning part must carry text, a signature or provider data")
        return self


#: Input modalities a descriptor may declare. Later slices extend this literal.
InputModality: TypeAlias = Literal["text", "image"]
#: How a media payload reaches the provider.
SourceKind: TypeAlias = Literal["url", "base64", "file"]

#: MIME types accepted per media modality (the source carries the declaration).
IMAGE_MEDIA_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
AUDIO_MEDIA_TYPES = frozenset({"audio/wav", "audio/mpeg", "audio/ogg", "audio/flac", "audio/mp4"})
VIDEO_MEDIA_TYPES = frozenset({"video/mp4", "video/webm", "video/quicktime"})
DOCUMENT_MEDIA_TYPES = frozenset({"application/pdf", "text/plain", "text/markdown"})


class UrlSource(BaseModel):
    """A remote media URL: absolute https, host required, no userinfo.

    ``data:`` URIs are not URLs here: inline bytes are always expressed as a
    :class:`Base64Source`, so one concept has exactly one representation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["url"] = "url"
    url: str = Field(min_length=8, max_length=2048)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if any(character.isspace() for character in value):
            raise ValueError("url must not contain whitespace")
        try:
            parts = urlsplit(value)
        except ValueError as exc:
            raise ValueError("url is not a valid absolute URL") from exc
        if parts.scheme != "https":
            raise ValueError("url sources support only https URLs")
        if not parts.hostname:
            raise ValueError("url must name a host")
        if parts.username is not None or parts.password is not None:
            raise ValueError("url must not carry userinfo")
        return value


class Base64Source(BaseModel):
    """Inline bytes plus their declared MIME type, in strict standard base64."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["base64"] = "base64"
    media_type: str = Field(min_length=1, max_length=100)
    data: str = Field(min_length=1)

    @field_validator("data")
    @classmethod
    def validate_data(cls, value: str) -> str:
        try:
            base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("data must be strict base64") from exc
        return value

    def decoded(self) -> bytes:
        """The payload bytes (already validated as strict base64)."""
        return base64.b64decode(self.data, validate=True)


class FileSource(BaseModel):
    """A provider file reference. Modeled, but refused in this slice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["file"] = "file"
    file_id: str = Field(min_length=1, max_length=200)
    media_type: str | None = Field(default=None, max_length=100)
    filename: str | None = Field(default=None, max_length=255)


MediaSource: TypeAlias = Annotated[
    UrlSource | Base64Source | FileSource, Field(discriminator="type")
]


class MediaPart(BaseModel):
    """Common rules of one media content part.

    The declared MIME type must be in the part's allowlist, the payload must be
    strict base64 within the per-part ceiling, and its header signature must
    match the declaration. File sources are modeled but refused until a slice
    supports them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    MEDIA_TYPES: ClassVar[frozenset[str]] = frozenset()
    MAX_BYTES: ClassVar[int] = 0

    source: MediaSource

    @model_validator(mode="after")
    def validate_source(self) -> MediaPart:
        source = self.source
        if isinstance(source, FileSource):
            raise ValueError("file sources are not implemented in this slice")
        if isinstance(source, Base64Source):
            if source.media_type not in self.MEDIA_TYPES:
                raise ValueError(f"unsupported media_type {source.media_type!r} for this part")
            payload = source.decoded()
            if len(payload) > self.MAX_BYTES:
                raise ValueError(f"media payload exceeds the {self.MAX_BYTES}-byte ceiling")
            MediaSniffer.validate(source.media_type, payload)
        return self


class ImagePart(MediaPart):
    """One image content part: an https URL or inline base64 bytes."""

    type: Literal["image"] = "image"
    detail: Literal["auto", "low", "high"] = "auto"

    MEDIA_TYPES: ClassVar[frozenset[str]] = IMAGE_MEDIA_TYPES
    MAX_BYTES: ClassVar[int] = MediaLimits.IMAGE_MAX_BYTES


class AudioPart(MediaPart):
    """One audio content part. Modeled, but refused in this slice."""

    type: Literal["audio"] = "audio"

    MEDIA_TYPES: ClassVar[frozenset[str]] = AUDIO_MEDIA_TYPES
    MAX_BYTES: ClassVar[int] = MediaLimits.AUDIO_MAX_BYTES


class VideoPart(MediaPart):
    """One video content part. Modeled, but refused in this slice."""

    type: Literal["video"] = "video"

    MEDIA_TYPES: ClassVar[frozenset[str]] = VIDEO_MEDIA_TYPES
    MAX_BYTES: ClassVar[int] = MediaLimits.VIDEO_MAX_BYTES


class DocumentPart(MediaPart):
    """One document content part. Modeled, but refused in this slice."""

    type: Literal["document"] = "document"
    filename: str | None = Field(default=None, max_length=255)
    title: str | None = Field(default=None, max_length=255)

    MEDIA_TYPES: ClassVar[frozenset[str]] = DOCUMENT_MEDIA_TYPES
    MAX_BYTES: ClassVar[int] = MediaLimits.DOCUMENT_MAX_BYTES


InputPart: TypeAlias = Annotated[
    TextPart | ImagePart | AudioPart | VideoPart | DocumentPart,
    Field(discriminator="type"),
]


class ToolCall(BaseModel):
    """A completed model tool call; arguments are already parsed JSON object."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=128)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One input message with role-specific field rules.

    Only user messages may carry media; system, assistant and tool content is
    text. Only assistant messages may carry ``reasoning``, so a prior
    reasoning/thinking turn can be replayed as history. Audio, video and
    document parts are modeled but refused in this slice, and so are file
    sources (see the part classes).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    content: tuple[InputPart, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    reasoning: tuple[ReasoningPart, ...] = ()

    @model_validator(mode="after")
    def validate_role_fields(self) -> Message:
        part_types = {part.type for part in self.content}
        unsupported = part_types & {"audio", "video", "document"}
        if unsupported:
            kinds = ", ".join(sorted(unsupported))
            raise ValueError(f"{kinds} content parts are not supported in this slice")
        if self.role != "user" and "image" in part_types:
            raise ValueError(f"{self.role} message accepts text content only")
        if self.role != "assistant" and self.reasoning:
            raise ValueError(f"{self.role} message cannot carry reasoning")
        if self.role in {"system", "user"}:
            if self.tool_calls or self.tool_call_id is not None:
                raise ValueError(f"{self.role} message cannot carry tool fields")
            if not self.content:
                raise ValueError(f"{self.role} message requires content")
        elif self.role == "assistant":
            if self.tool_call_id is not None:
                raise ValueError("assistant message cannot carry tool_call_id")
            if not self.content and not self.tool_calls and not self.reasoning:
                raise ValueError("assistant message requires content, tool_calls or reasoning")
            ids = [call.id for call in self.tool_calls]
            if len(set(ids)) != len(ids):
                raise ValueError("assistant tool_calls must have unique ids")
        else:
            if self.tool_calls:
                raise ValueError("tool message cannot carry tool_calls")
            if not self.tool_call_id:
                raise ValueError("tool message requires tool_call_id")
            if not self.content:
                raise ValueError("tool message requires content")
        return self


class ToolDefinition(BaseModel):
    """A caller-supplied tool schema. The center never executes tools."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=TOOL_NAME_PATTERN)
    description: str = ""
    input_schema: dict[str, Any]

    @field_validator("input_schema")
    @classmethod
    def validate_object_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("input_schema must be a JSON Schema object")
        return value


class NamedToolChoice(BaseModel):
    """Force one declared tool by name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=TOOL_NAME_PATTERN)


ToolChoice: TypeAlias = Literal["auto", "none", "required"] | NamedToolChoice

#: Sampling parameters a model may declare support for (P1).
SamplingParameter: TypeAlias = Literal["temperature", "top_p", "seed", "stop"]
#: Structured-output shapes a model may declare support for (P1).
StructuredOutputKind: TypeAlias = Literal["json_object", "json_schema"]


class JsonSchemaFormat(BaseModel):
    """A named JSON Schema the model output must follow."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["json_schema"] = "json_schema"
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    json_schema: dict[str, Any]
    description: str = Field(default="", max_length=1000)
    strict: bool = True


ResponseFormat: TypeAlias = Literal["text", "json_object"] | JsonSchemaFormat


class ChatRequest(ContractInput):
    """The provider-neutral P0 chat request.

    ``model`` is a hard pin. ``affinity`` is a soft preference for a catalog
    model id: selection tries it first when it satisfies the request, and
    otherwise falls back to normal capability selection. An unknown affinity
    id is not an error; the binding echoes the requested affinity so a miss
    stays visible.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    needs: tuple[Need, ...] = ()
    model: str | None = Field(default=None, min_length=1, max_length=200)
    affinity: str | None = Field(default=None, min_length=1, max_length=200)
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: ToolChoice = "auto"
    max_output_tokens: int = Field(default=1024, ge=1, le=1_000_000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0)
    stop: tuple[str, ...] = ()
    response_format: ResponseFormat = "text"
    stream: bool = False
    deadline_ms: int = Field(default=30_000, ge=1, le=3_600_000)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_consistency(self) -> ChatRequest:
        if len(set(self.needs)) != len(self.needs):
            raise ValueError("needs must not contain duplicates")
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("tools must have unique names")
        if isinstance(self.tool_choice, NamedToolChoice):
            if self.tool_choice.name not in names:
                raise ValueError("named tool_choice must refer to a declared tool")
        elif self.tool_choice == "required" and not self.tools:
            raise ValueError("tool_choice='required' requires tools")
        if len(self.stop) > 4:
            raise ValueError("at most 4 stop sequences are accepted")
        if any(not item or len(item) > 256 for item in self.stop):
            raise ValueError("stop sequences must be 1..256 characters")
        if len(set(self.stop)) != len(self.stop):
            raise ValueError("stop sequences must be unique")
        if self.extensions:
            keys = ", ".join(sorted(self.extensions))
            raise ValueError(f"extensions are not supported in this build: {keys}")
        return self

    @model_validator(mode="after")
    def validate_media_limits(self) -> ChatRequest:
        total_parts = 0
        total_bytes = 0
        for index, message in enumerate(self.messages):
            media = [part for part in message.content if isinstance(part, MediaPart)]
            if len(media) > MediaLimits.MESSAGE_MEDIA_MAX_PARTS:
                raise ValueError(
                    f"messages[{index}] carries more than "
                    f"{MediaLimits.MESSAGE_MEDIA_MAX_PARTS} media parts"
                )
            total_parts += len(media)
            for part in media:
                if isinstance(part.source, Base64Source):
                    total_bytes += len(part.source.decoded())
        if total_parts > MediaLimits.REQUEST_MEDIA_MAX_PARTS:
            raise ValueError(
                f"at most {MediaLimits.REQUEST_MEDIA_MAX_PARTS} media parts are accepted"
            )
        if total_bytes > MediaLimits.REQUEST_MEDIA_MAX_BYTES:
            raise ValueError(
                "media payloads exceed the "
                f"{MediaLimits.REQUEST_MEDIA_MAX_BYTES}-byte request ceiling"
            )
        return self

    @field_validator("tools")
    @classmethod
    def validate_tool_count(cls, value: tuple[ToolDefinition, ...]) -> tuple[ToolDefinition, ...]:
        if len(value) > 128:
            raise ValueError("at most 128 tools are accepted")
        return value


class ModelCapabilities(BaseModel):
    """Capabilities declared for one model version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_calling: bool = False
    context_window: int = Field(default=8192, ge=1)
    max_output_tokens: int = Field(default=4096, ge=1)
    #: Input modalities. The name predates media support and means input; the
    #: chat family in this slice always requires "text".
    modalities: tuple[InputModality, ...] = ("text",)
    #: Source kinds accepted for image parts; empty means no image input.
    image_sources: tuple[SourceKind, ...] = ()
    #: Whether a non-default image ``detail`` hint is forwarded.
    image_detail: bool = False
    #: Whether this model version serves the embeddings operation.
    embeddings: bool = False
    #: Whether this model version serves the rerank operation.
    rerank: bool = False
    #: Sampling parameters this model accepts; anything else is refused.
    sampling: tuple[SamplingParameter, ...] = ()
    #: Structured-output shapes this model accepts.
    structured_output: tuple[StructuredOutputKind, ...] = ()

    @model_validator(mode="after")
    def validate_modalities(self) -> ModelCapabilities:
        if not self.modalities:
            raise ValueError("modalities must declare at least one input modality")
        if len(set(self.modalities)) != len(self.modalities):
            raise ValueError("modalities must not contain duplicates")
        if len(set(self.image_sources)) != len(self.image_sources):
            raise ValueError("image_sources must not contain duplicates")
        if "image" in self.modalities and not self.image_sources:
            raise ValueError("the image modality requires image_sources")
        if self.image_sources and "image" not in self.modalities:
            raise ValueError("image_sources require the image modality")
        if self.image_detail and "image" not in self.modalities:
            raise ValueError("image_detail requires the image modality")
        if len(set(self.sampling)) != len(self.sampling):
            raise ValueError("sampling must not contain duplicates")
        if len(set(self.structured_output)) != len(self.structured_output):
            raise ValueError("structured_output must not contain duplicates")
        return self


class ModelPrice(BaseModel):
    """A captured price version. Money is Decimal and serialized as string."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1, max_length=64)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)
    cached_input_per_million: Decimal | None = Field(default=None, ge=0)


class ModelDescriptor(BaseModel):
    """One selectable model version in the catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=200)
    provider: str = Field(min_length=1, max_length=64)
    upstream_model: str = Field(min_length=1, max_length=200)
    revision: str = Field(min_length=1, max_length=64)
    display_name: str = ""
    capabilities: ModelCapabilities
    price: ModelPrice


class ModelBinding(BaseModel):
    """What actually served a response, echoed to the caller.

    ``affinity`` echoes the soft preference the caller sent (``None`` when
    absent). When it differs from ``model`` the preference was not honored --
    because the id is unknown or the model could not satisfy the request --
    and the response still shows what was asked for.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    upstream_model: str
    revision: str
    price_version: str
    affinity: str | None = None


class ModelSelection(BaseModel):
    """A captured descriptor snapshot plus the echoed binding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    descriptor: ModelDescriptor
    binding: ModelBinding


class Usage(BaseModel):
    """Token accounting; source distinguishes provider-reported from estimated.

    ``cached_tokens`` and ``cache_write_tokens`` describe how the input side
    was served (cache read / cache write) and are subsets of the input the
    provider reports. ``reasoning_tokens`` is the part of the output spent on
    hidden reasoning when the provider exposes it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    source: UsageSource

    @model_validator(mode="after")
    def validate_cached_tokens(self) -> Usage:
        if self.cached_tokens > self.input_tokens:
            raise ValueError("cached_tokens cannot exceed input_tokens")
        return self

    def total_tokens(self) -> int:
        """The billable token total the provider reports."""
        return self.input_tokens + self.output_tokens


class InputUsage(BaseModel):
    """Usage of an input-only operation (embeddings, rerank).

    These operations have no output side, so this dedicated shape carries only
    the consumed input tokens instead of a ``Usage`` with a fabricated output
    count. ``source`` keeps the same provider/estimated distinction as chat.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int = Field(ge=0)
    source: UsageSource


class Cost(BaseModel):
    """Computed cost against a captured price version; never float."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    currency: str = Field(pattern=r"^[A-Z]{3}$")
    amount: Decimal = Field(ge=0)
    price_version: str = Field(min_length=1)


class AssistantMessage(BaseModel):
    """The model's normalized assistant message.

    ``reasoning`` carries the provider reasoning/thinking segments of this
    turn, separate from the visible answer in ``content``. It is kept so a
    caller can replay the turn as history and so ``finish_reason='length'``
    with an empty answer still shows where the budget went.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: tuple[TextPart, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: tuple[ReasoningPart, ...] = ()


class ChatResponse(BaseModel):
    """A completed non-streaming chat call.

    ``fallback`` lists the bindings that were attempted before the serving
    one and did not serve (at most two, see the pre-output fallback policy);
    the serving binding is ``binding``. It is empty when the first attempt
    succeeded.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: AssistantMessage
    finish_reason: FinishReason
    usage: Usage
    cost: Cost
    binding: ModelBinding
    fallback: tuple[ModelBinding, ...] = ()
    trace_id: str = ""
    #: Wall-clock time of the whole call, measured by the center.
    latency_ms: int = Field(default=0, ge=0)
    #: Time to the first output event, measured by the center; for a
    #: non-streaming call it equals ``latency_ms``.
    ttft_ms: int | None = Field(default=None, ge=0)


class ModelCatalogResponse(BaseModel):
    """The catalog listing payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models: tuple[ModelDescriptor, ...]


class EmbeddingsRequest(ContractInput):
    """The provider-neutral embeddings request.

    ``input`` is a batch of non-empty texts. ``dimensions`` and ``input_type``
    are optional hints that OpenAI-compatible endpoints implement with the
    same-named payload fields; they are forwarded, never silently dropped.
    ``input_type`` is required by some asymmetric embedding models
    (``query`` for a search query, ``passage`` for indexed text).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str | None = Field(default=None, min_length=1, max_length=200)
    input: tuple[str, ...] = Field(min_length=1, max_length=2048)
    dimensions: int | None = Field(default=None, ge=1, le=65536)
    input_type: Literal["query", "passage"] | None = None
    deadline_ms: int = Field(default=30_000, ge=1, le=3_600_000)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input")
    @classmethod
    def validate_input_texts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item for item in value):
            raise ValueError("input strings must be non-empty")
        return value

    @model_validator(mode="after")
    def validate_consistency(self) -> EmbeddingsRequest:
        if self.extensions:
            keys = ", ".join(sorted(self.extensions))
            raise ValueError(f"extensions are not supported in this build: {keys}")
        return self


class EmbeddingsResponse(BaseModel):
    """A completed embeddings call: one vector per input, in input order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    embeddings: tuple[tuple[float, ...], ...]
    usage: InputUsage
    cost: Cost
    binding: ModelBinding
    trace_id: str = ""

    @field_validator("embeddings")
    @classmethod
    def validate_embeddings(
        cls, value: tuple[tuple[float, ...], ...]
    ) -> tuple[tuple[float, ...], ...]:
        if not value:
            raise ValueError("at least one embedding is required")
        dimensions = {len(vector) for vector in value}
        if 0 in dimensions:
            raise ValueError("embedding vectors must be non-empty")
        if len(dimensions) != 1:
            raise ValueError("all embedding vectors must have the same dimension")
        if any(not math.isfinite(number) for vector in value for number in vector):
            raise ValueError("embedding values must be finite")
        return value


class RerankRequest(ContractInput):
    """The provider-neutral rerank request: one query against candidate documents."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str | None = Field(default=None, min_length=1, max_length=200)
    query: str = Field(min_length=1)
    documents: tuple[str, ...] = Field(min_length=1, max_length=1024)
    top_n: int | None = Field(default=None, ge=1)
    deadline_ms: int = Field(default=30_000, ge=1, le=3_600_000)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("documents")
    @classmethod
    def validate_documents(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item for item in value):
            raise ValueError("documents must be non-empty strings")
        return value

    @model_validator(mode="after")
    def validate_consistency(self) -> RerankRequest:
        if self.top_n is not None and self.top_n > len(self.documents):
            raise ValueError("top_n cannot exceed the number of documents")
        if self.extensions:
            keys = ", ".join(sorted(self.extensions))
            raise ValueError(f"extensions are not supported in this build: {keys}")
        return self


class RerankResult(BaseModel):
    """One ranked document: its position in the request and the provider score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    score: float

    @field_validator("score")
    @classmethod
    def validate_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("score must be finite")
        return value


class RerankResponse(BaseModel):
    """A completed rerank call; results are in rank order, best first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    results: tuple[RerankResult, ...]
    usage: InputUsage
    binding: ModelBinding

    @model_validator(mode="after")
    def validate_results(self) -> RerankResponse:
        indexes = [result.index for result in self.results]
        if len(set(indexes)) != len(indexes):
            raise ValueError("rerank results must have unique indexes")
        return self


class StreamEventBase(BaseModel):
    """Common config of the normalized stream events."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ResponseStartedEvent(StreamEventBase):
    type: Literal["response_started"] = "response_started"
    binding: ModelBinding
    trace_id: str = ""


class ReasoningDeltaEvent(StreamEventBase):
    """One increment of reasoning text or its opaque signature.

    The event vocabulary is extended additively: providers stream reasoning
    before the visible answer, so this event precedes the ``text_delta``
    events of the same turn, and a client that does not render reasoning can
    ignore it without losing answer text. ``delta`` may be empty when the
    increment is an opaque ``signature`` (the provider token that must be
    echoed back on the next turn).
    """

    type: Literal["reasoning_delta"] = "reasoning_delta"
    delta: str = ""
    signature: str | None = None

    @model_validator(mode="after")
    def validate_payload(self) -> ReasoningDeltaEvent:
        if not self.delta and not self.signature:
            raise ValueError("reasoning delta must carry text or a signature")
        return self


class TextDeltaEvent(StreamEventBase):
    type: Literal["text_delta"] = "text_delta"
    delta: str = Field(min_length=1)


class ToolCallStartedEvent(StreamEventBase):
    type: Literal["tool_call_started"] = "tool_call_started"
    id: str = Field(min_length=1)
    name: str = Field(pattern=TOOL_NAME_PATTERN)


class ToolCallArgumentsDeltaEvent(StreamEventBase):
    type: Literal["tool_call_arguments_delta"] = "tool_call_arguments_delta"
    id: str = Field(min_length=1)
    delta: str = Field(min_length=1)


class ToolCallFinishedEvent(StreamEventBase):
    type: Literal["tool_call_finished"] = "tool_call_finished"
    id: str = Field(min_length=1)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    arguments: dict[str, Any] = Field(default_factory=dict)


class UsageEvent(StreamEventBase):
    type: Literal["usage"] = "usage"
    usage: Usage


class ResponseCompletedEvent(StreamEventBase):
    type: Literal["response_completed"] = "response_completed"
    response: ChatResponse


class ErrorEvent(StreamEventBase):
    """Terminal stream event carrying a normalized error."""

    type: Literal["error"] = "error"
    error: ErrorBody


StreamEvent: TypeAlias = Annotated[
    ResponseStartedEvent
    | ReasoningDeltaEvent
    | TextDeltaEvent
    | ToolCallStartedEvent
    | ToolCallArgumentsDeltaEvent
    | ToolCallFinishedEvent
    | UsageEvent
    | ResponseCompletedEvent
    | ErrorEvent,
    Field(discriminator="type"),
]
