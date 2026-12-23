# tests/test_contracts.py

"""Provider-neutral contract, catalog, cost and deadline tests."""

from __future__ import annotations

import base64
import time
from decimal import Decimal

import pytest
from rhosocial.agentplane.errors import (
    PermissionDenied,
    RateLimited,
    RequestTimeout,
    ServiceUnavailable,
    ValidationError,
)

from rhosocial.llm_center.contracts import (
    AssistantMessage,
    Cancelled,
    ChatRequest,
    ContentFiltered,
    ContextLengthExceeded,
    CostCalculator,
    DeadlineExceeded,
    ErrorBody,
    FileSource,
    ImagePart,
    InvalidRequest,
    JsonSchemaFormat,
    MediaLimits,
    ModelCapabilities,
    ModelCatalog,
    ModelDescriptor,
    ModelPrice,
    NamedToolChoice,
    NotEntitled,
    PrincipalKey,
    QuotaExceeded,
    ReasoningPart,
    TextPart,
    TokenEstimator,
    UpstreamRateLimited,
    UpstreamTimeout,
    UpstreamUnavailable,
    Usage,
)
from rhosocial.llm_center.contracts.deadline import Deadline


def make_descriptor(
    model_id: str = "m1",
    *,
    tool_calling: bool = True,
    max_output_tokens: int = 4096,
    input_price: str = "1",
    output_price: str = "2",
    sampling: tuple[str, ...] = (),
    structured_output: tuple[str, ...] = (),
    modalities: tuple[str, ...] = ("text",),
    image_sources: tuple[str, ...] = (),
    image_detail: bool = False,
) -> ModelDescriptor:
    return ModelDescriptor(
        id=model_id,
        provider="test-provider",
        upstream_model=f"upstream-{model_id}",
        revision="1",
        capabilities=ModelCapabilities(
            tool_calling=tool_calling,
            context_window=8192,
            max_output_tokens=max_output_tokens,
            sampling=sampling,  # type: ignore[arg-type]
            structured_output=structured_output,  # type: ignore[arg-type]
            modalities=modalities,  # type: ignore[arg-type]
            image_sources=image_sources,  # type: ignore[arg-type]
            image_detail=image_detail,
        ),
        price=ModelPrice(
            version="v1",
            currency="USD",
            input_per_million=Decimal(input_price),
            output_per_million=Decimal(output_price),
        ),
    )


def user_request(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    }
    data.update(overrides)
    return data


def test_minimal_request_defaults() -> None:
    request = ChatRequest.from_protocol_data(user_request())
    assert request.model is None
    assert request.stream is False
    assert request.deadline_ms == 30_000
    assert request.max_output_tokens == 1024
    assert request.tool_choice == "auto"
    assert request.extensions == {}


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(InvalidRequest) as caught:
        ChatRequest.from_protocol_data(user_request(unknown_field=True))
    assert caught.value.code == "invalid_request"
    assert caught.value.details["errors"][0]["type"] == "extra_forbidden"


def test_non_text_content_part_is_rejected() -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": "https://x"}],
                    }
                ]
            }
        )


def test_extensions_are_explicitly_rejected() -> None:
    with pytest.raises(InvalidRequest) as caught:
        ChatRequest.from_protocol_data(user_request(extensions={"vendor": {"x": 1}}))
    assert caught.value.code == "invalid_request"
    message = caught.value.details["errors"][0]["msg"]
    assert "extensions are not supported" in message
    assert "vendor" in message


def test_role_specific_tool_field_rules() -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "s"}],
                        "tool_call_id": "c1",
                    }
                ]
            }
        )
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            {"messages": [{"role": "tool", "content": [{"type": "text", "text": "r"}]}]}
        )
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data({"messages": [{"role": "assistant"}]})

    valid = ChatRequest.from_protocol_data(
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "call it"}]},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "name": "lookup", "arguments": {"q": "x"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [{"type": "text", "text": "result"}],
                },
            ]
        }
    )
    assert len(valid.messages) == 3
    assert valid.messages[1].tool_calls[0].name == "lookup"


def test_duplicate_assistant_tool_call_ids_rejected() -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "c1", "name": "a", "arguments": {}},
                            {"id": "c1", "name": "b", "arguments": {}},
                        ],
                    }
                ]
            }
        )


def test_tool_declarations_and_choice_consistency() -> None:
    tools = [
        {
            "name": "lookup",
            "description": "look up",
            "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
        }
    ]
    request = ChatRequest.from_protocol_data(
        user_request(tools=tools, tool_choice={"name": "lookup"})
    )
    assert isinstance(request.tool_choice, NamedToolChoice)
    assert request.tool_choice.name == "lookup"

    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(user_request(tools=tools, tool_choice={"name": "other"}))
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(user_request(tool_choice="required"))
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(user_request(tools=[tools[0], tools[0]]))
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            user_request(
                tools=[
                    {
                        "name": "x",
                        "input_schema": {"type": "string"},
                    }
                ]
            )
        )


def test_tool_count_limit() -> None:
    tools = [{"name": f"tool_{index}", "input_schema": {"type": "object"}} for index in range(129)]
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(user_request(tools=tools))


def test_usage_validation() -> None:
    with pytest.raises(ValueError, match="cached_tokens"):
        Usage(input_tokens=1, output_tokens=1, cached_tokens=2, source="provider")
    with pytest.raises(ValueError):
        Usage(input_tokens=-1, output_tokens=1, source="provider")


def test_usage_statistics_fields() -> None:
    usage = Usage(
        input_tokens=10,
        output_tokens=6,
        cached_tokens=4,
        reasoning_tokens=3,
        cache_write_tokens=2,
        source="provider",
    )
    assert usage.total_tokens() == 16
    dumped = usage.model_dump(mode="json")
    assert dumped["reasoning_tokens"] == 3
    assert dumped["cache_write_tokens"] == 2
    with pytest.raises(ValueError):
        Usage(input_tokens=1, output_tokens=1, reasoning_tokens=-1, source="provider")


def test_error_vocabulary_bases_and_body() -> None:
    assert issubclass(InvalidRequest, ValidationError)
    assert issubclass(ContextLengthExceeded, ValidationError)
    assert issubclass(ContentFiltered, ValidationError)
    assert issubclass(UpstreamTimeout, RequestTimeout)
    assert issubclass(DeadlineExceeded, RequestTimeout)
    assert issubclass(Cancelled, RequestTimeout)
    assert issubclass(UpstreamUnavailable, ServiceUnavailable)
    assert issubclass(UpstreamRateLimited, RateLimited)
    assert issubclass(QuotaExceeded, RateLimited)
    assert issubclass(NotEntitled, PermissionDenied)

    error = UpstreamRateLimited("provider limited", details={"status": 429}, retry_after=2.5)
    body = ErrorBody.from_error(error)
    assert body.code == "rate_limited"
    assert body.retry_after == 2.5
    assert body.model_dump(mode="json")["details"] == {"status": 429}


def test_catalog_selection_and_capability_guards() -> None:
    catalog = ModelCatalog(
        (
            make_descriptor("cheap", tool_calling=False, max_output_tokens=1024),
            make_descriptor("smart", tool_calling=True, max_output_tokens=4096),
        )
    )
    plain = ChatRequest.from_protocol_data(user_request())
    assert catalog.select(plain).descriptor.id == "cheap"

    tools = [{"name": "lookup", "input_schema": {"type": "object"}}]
    tool_request = ChatRequest.from_protocol_data(user_request(tools=tools))
    selection = catalog.select(tool_request)
    assert selection.descriptor.id == "smart"
    assert selection.binding.model == "smart"
    assert selection.binding.price_version == "v1"

    pinned_cheap = ChatRequest.from_protocol_data(user_request(model="cheap", tools=tools))
    with pytest.raises(InvalidRequest) as caught:
        catalog.select(pinned_cheap)
    assert caught.value.details["capability"] == "tool_calling"

    with pytest.raises(InvalidRequest):
        catalog.select(ChatRequest.from_protocol_data(user_request(model="missing")))
    with pytest.raises(InvalidRequest):
        catalog.select(ChatRequest.from_protocol_data(user_request(max_output_tokens=5000)))
    pinned_small = ChatRequest.from_protocol_data(
        user_request(model="cheap", max_output_tokens=2000)
    )
    with pytest.raises(InvalidRequest) as caught:
        catalog.select(pinned_small)
    assert caught.value.details["field"] == "max_output_tokens"
    big = ChatRequest.from_protocol_data(user_request(max_output_tokens=2000))
    assert catalog.select(big).descriptor.id == "smart"


def test_affinity_prefers_without_overriding_capabilities() -> None:
    catalog = ModelCatalog(
        (
            make_descriptor("cheap", tool_calling=False, max_output_tokens=1024),
            make_descriptor("smart", tool_calling=True, max_output_tokens=4096),
            make_descriptor("other", tool_calling=True, max_output_tokens=4096),
        )
    )
    preferred = ChatRequest.from_protocol_data(user_request(affinity="other"))
    selection = catalog.select(preferred)
    assert selection.descriptor.id == "other"
    assert selection.binding.model == "other"
    assert selection.binding.affinity == "other"
    assert [descriptor.id for descriptor in catalog.candidates(preferred)] == [
        "other",
        "cheap",
        "smart",
    ]

    # An unknown affinity is not fatal: normal selection runs, the echo stays.
    unknown = ChatRequest.from_protocol_data(user_request(affinity="missing"))
    miss = catalog.select(unknown)
    assert miss.descriptor.id == "cheap"
    assert miss.binding.affinity == "missing"

    # An affinity that cannot satisfy the request falls back to capability order.
    tools = [{"name": "lookup", "input_schema": {"type": "object"}}]
    incapable = ChatRequest.from_protocol_data(user_request(affinity="cheap", tools=tools))
    assert catalog.select(incapable).descriptor.id == "smart"
    assert catalog.select(incapable).binding.affinity == "cheap"

    # A hard pin wins over affinity and stays exclusive.
    pinned = ChatRequest.from_protocol_data(user_request(model="smart", affinity="other"))
    assert catalog.select(pinned).descriptor.id == "smart"
    assert [descriptor.id for descriptor in catalog.candidates(pinned)] == ["smart"]


def test_affinity_defaults_and_validation() -> None:
    request = ChatRequest.from_protocol_data(user_request())
    assert request.affinity is None
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(user_request(affinity=""))


def test_cost_uses_decimal_and_cached_price() -> None:
    descriptor = make_descriptor(input_price="1", output_price="2")
    usage = Usage(input_tokens=3, output_tokens=2, source="provider")
    cost = CostCalculator.compute(usage, descriptor.price)
    assert cost.amount == Decimal("0.000007")
    assert cost.currency == "USD"
    assert cost.price_version == "v1"
    assert cost.model_dump(mode="json")["amount"] == "0.000007"

    cached_price = ModelPrice(
        version="v2",
        currency="USD",
        input_per_million=Decimal("1"),
        output_per_million=Decimal("2"),
        cached_input_per_million=Decimal("0.5"),
    )
    cached_usage = Usage(
        input_tokens=1_000_000,
        output_tokens=0,
        cached_tokens=500_000,
        source="provider",
    )
    assert CostCalculator.compute(cached_usage, cached_price).amount == Decimal("0.75")


def test_token_estimator_marks_estimated() -> None:
    request = ChatRequest.from_protocol_data(user_request())
    message = AssistantMessage(content=(TextPart(text="hello"),))
    usage = TokenEstimator.estimate_usage(request, message)
    assert usage.source == "estimated"
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0


def test_deadline_expiry() -> None:
    deadline = Deadline(1)
    assert deadline.remaining_for_provider() > 0
    time.sleep(0.01)
    assert deadline.expired()
    with pytest.raises(DeadlineExceeded) as caught:
        deadline.check()
    assert caught.value.code == "deadline_exceeded"
    with pytest.raises(DeadlineExceeded):
        deadline.remaining_for_provider()
    with pytest.raises(ValueError):
        Deadline(0)


def test_principal_key_from_identity() -> None:
    from rhosocial.agentplane.security.base import Principal

    user = Principal(
        "user-1",
        frozenset(),
        issuer="https://id.example",
        claims={"iss": "https://id.example"},
    )
    key = PrincipalKey.from_identity(user)
    assert key.issuer == "https://id.example"
    assert key.subject == "user-1"
    assert key.principal_type == "user"

    service = Principal(
        "service-account-1",
        frozenset(),
        issuer="https://id.example",
        client_id="billing-client",
        claims={"principal_type": "service"},
    )
    service_key = PrincipalKey.from_identity(service)
    assert service_key.principal_type == "service"
    assert service_key.subject == "billing-client"


def test_sampling_parameter_validation() -> None:
    request = ChatRequest.from_protocol_data(
        user_request(temperature=0.5, top_p=0.9, seed=7, stop=["END"])
    )
    assert request.temperature == 0.5
    assert request.top_p == 0.9
    assert request.seed == 7
    assert request.stop == ("END",)

    for invalid in (
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"seed": -1},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"stop": ["same", "same"]},
        {"stop": [""]},
    ):
        with pytest.raises(InvalidRequest):
            ChatRequest.from_protocol_data(user_request(**invalid))


def test_response_format_shapes() -> None:
    plain = ChatRequest.from_protocol_data(user_request())
    assert plain.response_format == "text"

    json_object = ChatRequest.from_protocol_data(user_request(response_format="json_object"))
    assert json_object.response_format == "json_object"

    structured = ChatRequest.from_protocol_data(
        user_request(
            response_format={
                "type": "json_schema",
                "name": "answer",
                "json_schema": {"type": "object", "properties": {"a": {"type": "string"}}},
                "strict": False,
            }
        )
    )
    assert isinstance(structured.response_format, JsonSchemaFormat)
    assert structured.response_format.name == "answer"
    assert structured.response_format.strict is False

    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            user_request(response_format={"type": "json_schema", "name": "bad name!"})
        )
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(user_request(response_format="xml"))


def test_catalog_gates_sampling_and_structured_output() -> None:
    catalog = ModelCatalog(
        (
            make_descriptor("plain"),
            make_descriptor(
                "rich",
                sampling=("temperature", "stop"),
                structured_output=("json_object",),
            ),
        )
    )
    sampled = ChatRequest.from_protocol_data(user_request(temperature=0.2))
    assert catalog.select(sampled).descriptor.id == "rich"

    unsupported = ChatRequest.from_protocol_data(user_request(top_p=0.5))
    with pytest.raises(InvalidRequest) as caught:
        catalog.select(unsupported)
    assert caught.value.details["sampling"] == ["top_p"]

    pinned = ChatRequest.from_protocol_data(user_request(model="plain", seed=1))
    with pytest.raises(InvalidRequest) as pinned_error:
        catalog.select(pinned)
    assert pinned_error.value.details["capability"] == "sampling"

    json_object = ChatRequest.from_protocol_data(user_request(response_format="json_object"))
    assert catalog.select(json_object).descriptor.id == "rich"

    json_schema = ChatRequest.from_protocol_data(
        user_request(
            response_format={
                "type": "json_schema",
                "name": "answer",
                "json_schema": {"type": "object"},
            }
        )
    )
    with pytest.raises(InvalidRequest) as caught:
        catalog.select(json_schema)
    assert caught.value.details["structured_output"] == "json_schema"

    with pytest.raises(InvalidRequest):
        catalog.select(
            ChatRequest.from_protocol_data(user_request(model="rich", temperature=0.1, top_p=0.5))
        )


TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhf"
    "DwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def image_part(
    source: dict[str, object] | None = None,
    detail: str = "auto",
    **extra: object,
) -> dict[str, object]:
    part: dict[str, object] = {
        "type": "image",
        "source": source or {"type": "url", "url": "https://example.com/cat.png"},
        "detail": detail,
    }
    part.update(extra)
    return part


def image_request(
    source: dict[str, object] | None = None,
    detail: str = "auto",
    **overrides: object,
) -> dict[str, object]:
    data: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    image_part(source, detail),
                ],
            }
        ]
    }
    data.update(overrides)
    return data


def test_image_parts_parse_url_and_base64() -> None:
    request = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/cat.png"},
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": TINY_PNG_BASE64,
                            },
                            "detail": "high",
                        },
                    ],
                }
            ]
        }
    )
    parts = request.messages[0].content
    assert [part.type for part in parts] == ["text", "image", "image"]
    assert isinstance(parts[1], ImagePart)
    assert parts[1].source.type == "url"
    assert isinstance(parts[2], ImagePart)
    assert parts[2].detail == "high"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/cat.png",
        "data:image/png;base64,AAAA",
        "ftp://example.com/cat.png",
        "file:///tmp/cat.png",
        "https://user:secret@example.com/cat.png",
        "https://",
        "https://example.com/white space.png",
    ],
)
def test_image_url_source_requires_clean_https(url: str) -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(image_request(source={"type": "url", "url": url}))


@pytest.mark.parametrize("data", ["not base64!", "aGVsbG8", "====", ""])
def test_image_base64_source_is_strict(data: str) -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            image_request(source={"type": "base64", "media_type": "image/png", "data": data})
        )


def test_image_mime_allowlist_and_signature() -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            image_request(
                source={"type": "base64", "media_type": "image/bmp", "data": TINY_PNG_BASE64}
            )
        )
    jpeg_header = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 16).decode()
    with pytest.raises(InvalidRequest) as caught:
        ChatRequest.from_protocol_data(
            image_request(source={"type": "base64", "media_type": "image/png", "data": jpeg_header})
        )
    assert "signature" in caught.value.details["errors"][0]["msg"]


def test_image_size_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ImagePart, "MAX_BYTES", 8)
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            image_request(
                source={"type": "base64", "media_type": "image/png", "data": TINY_PNG_BASE64}
            )
        )


def test_request_media_byte_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MediaLimits, "REQUEST_MEDIA_MAX_BYTES", 8)
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            image_request(
                source={"type": "base64", "media_type": "image/png", "data": TINY_PNG_BASE64}
            )
        )


def test_media_part_counts() -> None:
    image = image_part()
    too_many_in_message = {
        "messages": [
            {
                "role": "user",
                "content": [image] * (MediaLimits.MESSAGE_MEDIA_MAX_PARTS + 1),
            }
        ]
    }
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(too_many_in_message)
    per_message = MediaLimits.REQUEST_MEDIA_MAX_PARTS // MediaLimits.MESSAGE_MEDIA_MAX_PARTS + 1
    too_many_in_request = {
        "messages": [
            {"role": "user", "content": [image] * MediaLimits.MESSAGE_MEDIA_MAX_PARTS}
            for _ in range(per_message)
        ]
    }
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(too_many_in_request)


def test_media_parts_only_in_user_messages() -> None:
    image = image_part()
    for message in (
        {"role": "system", "content": [image]},
        {"role": "assistant", "content": [image]},
        {"role": "tool", "tool_call_id": "c1", "content": [image]},
    ):
        with pytest.raises(InvalidRequest):
            ChatRequest.from_protocol_data({"messages": [message]})


@pytest.mark.parametrize("part_type", ["audio", "video", "document"])
def test_audio_video_document_parts_are_rejected(part_type: str) -> None:
    with pytest.raises(InvalidRequest) as caught:
        ChatRequest.from_protocol_data(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": part_type,
                                "source": {"type": "url", "url": "https://example.com/media"},
                            }
                        ],
                    }
                ]
            }
        )
    assert "not supported in this slice" in str(caught.value.details)


def test_file_source_is_modeled_but_rejected() -> None:
    assert FileSource(file_id="file-123").file_id == "file-123"
    with pytest.raises(InvalidRequest) as caught:
        ChatRequest.from_protocol_data(
            image_request(source={"type": "file", "file_id": "file-123"})
        )
    assert "file sources" in str(caught.value.details)


def test_image_part_unknown_fields_are_rejected() -> None:
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(image_request(extra_field="x"))
    with pytest.raises(InvalidRequest):
        ChatRequest.from_protocol_data(
            image_request(
                source={
                    "type": "url",
                    "url": "https://example.com/cat.png",
                    "media_type": "image/png",
                }
            )
        )


def test_catalog_gates_image_input_and_sources() -> None:
    text_only = ModelCatalog((make_descriptor("plain"),))
    request = ChatRequest.from_protocol_data(image_request())
    with pytest.raises(InvalidRequest) as caught:
        text_only.select(request)
    assert caught.value.details["capability"] == "input.image"
    assert caught.value.details["field"] == "messages[0].content[1]"
    assert caught.value.details["model"] == "plain"

    with pytest.raises(InvalidRequest) as pinned:
        text_only.select(ChatRequest.from_protocol_data(image_request(model="plain")))
    assert pinned.value.details["capability"] == "input.image"

    vision = ModelCatalog(
        (make_descriptor("vision", modalities=("text", "image"), image_sources=("url",)),)
    )
    assert vision.select(request).descriptor.id == "vision"

    base64_request = ChatRequest.from_protocol_data(
        image_request(source={"type": "base64", "media_type": "image/png", "data": TINY_PNG_BASE64})
    )
    with pytest.raises(InvalidRequest) as source_error:
        vision.select(base64_request)
    assert source_error.value.details["capability"] == "input.image"
    assert source_error.value.details["source"] == "base64"

    detail_request = ChatRequest.from_protocol_data(image_request(detail="high"))
    with pytest.raises(InvalidRequest) as detail_error:
        vision.select(detail_request)
    assert detail_error.value.details["capability"] == "image_detail"


def test_model_capabilities_image_rules() -> None:
    with pytest.raises(ValueError):
        ModelCapabilities(modalities=("text", "image"))
    with pytest.raises(ValueError):
        ModelCapabilities(modalities=("text",), image_sources=("url",))
    with pytest.raises(ValueError):
        ModelCapabilities(modalities=("text",), image_detail=True)
    with pytest.raises(ValueError):
        ModelCapabilities(modalities=("text", "text"))
    valid = ModelCapabilities(
        modalities=("text", "image"),
        image_sources=("url", "base64"),
        image_detail=True,
    )
    assert valid.modalities == ("text", "image")


def test_config_declares_image_capabilities() -> None:
    from rhosocial.llm_center.app.config import LlmCenterConfig

    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_MODALITIES": "text,image",
            "LLM_CENTER_IMAGE_SOURCES": "url,base64",
            "LLM_CENTER_IMAGE_DETAIL": "true",
        }
    )
    capabilities = config.model_descriptor().capabilities
    assert capabilities.modalities == ("text", "image")
    assert capabilities.image_sources == ("url", "base64")
    assert capabilities.image_detail is True
    assert LlmCenterConfig.from_env({}).model_descriptor().capabilities.modalities == ("text",)


def test_reasoning_part_requires_some_payload() -> None:
    assert ReasoningPart(text="why").provider_data == {}
    assert ReasoningPart(signature="opaque").text == ""
    assert ReasoningPart(provider_data={"redacted_thinking": "x"}).signature is None
    with pytest.raises(ValueError):
        ReasoningPart()


def test_message_reasoning_is_assistant_only() -> None:
    assistant = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "assistant",
                    "reasoning": [{"text": "why", "signature": "sig"}],
                }
            ]
        }
    )
    assert assistant.messages[0].reasoning == (ReasoningPart(text="why", signature="sig"),)

    for role, extra in (
        ("user", {"content": [{"type": "text", "text": "hi"}]}),
        ("system", {"content": [{"type": "text", "text": "hi"}]}),
        ("tool", {"content": [{"type": "text", "text": "hi"}], "tool_call_id": "c1"}),
    ):
        with pytest.raises(InvalidRequest):
            ChatRequest.from_protocol_data(
                {"messages": [{"role": role, "reasoning": [{"text": "why"}], **extra}]}
            )


def test_assistant_message_reasoning_defaults_empty() -> None:
    assert AssistantMessage().reasoning == ()
    message = AssistantMessage(reasoning=(ReasoningPart(text="why"),))
    assert message.content == () and message.tool_calls == ()


def test_reasoning_delta_event_is_part_of_the_stream_vocabulary() -> None:
    from pydantic import TypeAdapter

    from rhosocial.llm_center.contracts import ReasoningDeltaEvent, StreamEvent

    adapter = TypeAdapter(StreamEvent)
    text = adapter.validate_python({"type": "reasoning_delta", "delta": "why"})
    assert isinstance(text, ReasoningDeltaEvent)
    assert text.signature is None
    signature = adapter.validate_python({"type": "reasoning_delta", "signature": "opaque"})
    assert signature.delta == ""
    with pytest.raises(ValueError):
        adapter.validate_python({"type": "reasoning_delta"})


def test_token_estimator_counts_reasoning_parts() -> None:
    message = AssistantMessage(reasoning=(ReasoningPart(text="x" * 40),))
    assert TokenEstimator.estimate_output(message) == 10

    plain = ChatRequest.from_protocol_data(
        {"messages": [{"role": "assistant", "content": [{"type": "text", "text": "hi"}]}]}
    )
    with_reasoning = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hi"}],
                    "reasoning": [{"text": "x" * 40, "signature": "sig"}],
                }
            ]
        }
    )
    assert TokenEstimator.estimate_input(with_reasoning) > TokenEstimator.estimate_input(plain)


def test_token_estimator_counts_image_parts() -> None:
    text = {"type": "text", "text": "same words here"}
    plain = ChatRequest.from_protocol_data({"messages": [{"role": "user", "content": [text]}]})
    with_image = ChatRequest.from_protocol_data(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        text,
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "https://example.com/cat.png"},
                        },
                    ],
                }
            ]
        }
    )
    assert (
        TokenEstimator.estimate_input(with_image)
        == TokenEstimator.estimate_input(plain) + TokenEstimator.IMAGE_INPUT_TOKENS
    )


# ---- principal filters of read-only queries ---------------------------------


def test_principal_filters_accept_exact_bounded_values() -> None:
    from rhosocial.llm_center.contracts.admin import UsageQuery
    from rhosocial.llm_center.contracts.content import ContentReadInput
    from rhosocial.llm_center.contracts.observability import RequestLogQuery, UsageBucketQuery

    for model in (UsageQuery, RequestLogQuery, UsageBucketQuery):
        assert model().principal_issuer is None
        parsed = model(principal_issuer="https://id.example", principal_subject="user-1")
        assert parsed.principal_issuer == "https://id.example"
        assert parsed.principal_subject == "user-1"
        assert model(principal_subject="user-1").principal_issuer is None

    content = ContentReadInput(
        request_id=1, principal_issuer="https://id.example", principal_subject="user-1"
    )
    narrowing = content.principal_filter()
    assert not narrowing.is_empty
    assert narrowing.matches(PrincipalKey(issuer="https://id.example", subject="user-1"))
    assert not narrowing.matches(PrincipalKey(issuer="https://id.example", subject="user-2"))
    assert not narrowing.matches(PrincipalKey(issuer="https://other.example", subject="user-1"))
    assert ContentReadInput(request_id=1).principal_filter().is_empty


@pytest.mark.parametrize("value", ["", "*", "user-*", "x" * 201])
@pytest.mark.parametrize("field", ["principal_issuer", "principal_subject"])
def test_principal_filters_reject_non_exact_shapes(field: str, value: str) -> None:
    from rhosocial.llm_center.contracts.admin import UsageQuery
    from rhosocial.llm_center.contracts.content import ContentReadInput
    from rhosocial.llm_center.contracts.observability import RequestLogQuery, UsageBucketQuery

    for model in (UsageQuery, RequestLogQuery, UsageBucketQuery):
        with pytest.raises(ValueError):
            model(**{field: value})
    with pytest.raises(ValueError):
        ContentReadInput(request_id=1, **{field: value})
