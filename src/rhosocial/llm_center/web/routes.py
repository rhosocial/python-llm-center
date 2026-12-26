# src/rhosocial/llm_center/web/routes.py

"""The Web surface: developer portal and administration console.

Every page is server-rendered from a Jinja template and reads through the
application's own services and repositories in-process -- a page never calls
the REST surface over HTTP. Authorization is enforced here, on the server:
each page declares the scope it needs, developers only ever see their own
data, administration pages need the administration scopes, and retained
content additionally needs a fresh authentication (step-up) and is audited by
the same ``ReadContentAction`` the REST surface uses.

The surface is optional (``LLM_CENTER_WEB_ENABLED``) and mounted on the same
FastAPI application as REST; it never changes the REST or MCP behavior.
"""

from __future__ import annotations

import hmac
import logging
import secrets
from collections.abc import Callable, Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote, urlencode, urlsplit
from uuid import UUID

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from rhosocial.agentplane import assist
from rhosocial.agentplane.actions import ActionSpec
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import AgentplaneError, NotFound, ServiceUnavailable
from rhosocial.agentplane.shell.rest.errors import status_for
from rhosocial.agentplane.shell.web.base import Page, environment, render_page
from rhosocial.webui import WebUIAssets
from starlette.datastructures import UploadFile

from ..app.actions import ReadContentAction
from ..app.config import LlmCenterConfig
from ..app.declarations import PermissionCatalogue
from ..contracts.admin import UsageQuery
from ..contracts.attempts import ProviderHealthQuery
from ..contracts.content import ContentReadInput
from ..contracts.mcp import (
    McpServerAvailability,
    McpServerRegistration,
    McpToolCatalog,
    PlaygroundSessionToolSet,
    PlaygroundToolKind,
)
from ..contracts.media import MediaLimits
from ..contracts.models import ChatRequest, ChatResponse, Message, ModelDescriptor, TextPart
from ..contracts.observability import (
    RequestLogEntry,
    RequestLogQuery,
    UsageBucketQuery,
)
from ..contracts.playground import (
    PlaygroundCompression,
    PlaygroundContextUsage,
    PlaygroundDiscardMode,
    PlaygroundElision,
    PlaygroundMediaRef,
    PlaygroundMessage,
    PlaygroundSessionCreate,
    PlaygroundSessionMode,
    PlaygroundSessionPage,
    PlaygroundSessionQuery,
    PlaygroundTitleUpdate,
    PlaygroundToolResultDiscard,
    PlaygroundTranscript,
    PlaygroundUpload,
    ReasoningEffort,
)
from ..contracts.principal import PrincipalKey
from ..contracts.scopes import Scopes
from ..contracts.skills import SkillCatalog, SkillRunRequest
from ..services.async_ import AsyncChatService
from ..services.playground import AsyncPlaygroundService
from ..services.turns import AsyncPlaygroundTurnExecutor
from ..storage.content import AsyncContentRepository
from ..storage.repositories import AsyncCatalogRepository, AsyncUsageRepository
from .charts import UsageCharts
from .csrf import CsrfProtector, CsrfRejectedError
from .i18n import WebI18n
from .identity import IdentityError, IdentityProvider, LoginTransaction, Pkce, WebIdentity
from .next_steps import PlaygroundNextSteps
from .playground import PlaygroundRunRecord, PlaygroundTurn, PlaygroundTurnResult
from .session import (
    Clock,
    LocalSessionReader,
    SessionCodec,
    SessionCookie,
    SignedCookie,
    SystemClock,
    WebSession,
)
from .turns import AsyncTurnEventStream

logger = logging.getLogger(__name__)


class LoginRequiredError(Exception):
    """The visitor has no session; send them to the identity provider."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class ForbiddenPageError(Exception):
    """The session exists but lacks the scope of this page."""

    def __init__(self, required: str) -> None:
        super().__init__(required)
        self.required = required


class StepUpRequiredError(Exception):
    """A sensitive page needs a fresh authentication (``auth_time`` too old)."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class PageError(BaseModel):
    """A safe error shown inside a page: a code and a human message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    message: str


class PlaygroundForm(BaseModel):
    """What the playground form last submitted, echoed back."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = ""
    model: str = ""
    reasoning_effort: str = ""
    image_url: str = ""
    image_alt: str = ""
    image_detail: str = ""


class ReasoningEffortOption(BaseModel):
    """One choice of the thinking-effort picker; the label is a gettext msgid."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: str
    label: str

    @classmethod
    def options(cls) -> tuple[ReasoningEffortOption, ...]:
        """Every effort, increasing, for the composer's picker."""
        return (
            cls(value=ReasoningEffort.LOW.value, label="Low"),
            cls(value=ReasoningEffort.MEDIUM.value, label="Medium"),
            cls(value=ReasoningEffort.HIGH.value, label="High"),
        )

    @classmethod
    def label_of(cls, effort: ReasoningEffort) -> str:
        """The gettext msgid of one effort, for a stored message header."""
        return next(option.label for option in cls.options() if option.value == effort.value)


class PlaygroundScript(str, Enum):
    """The built-in demo scripts of the simulated playground.

    Each preset is one fixed scripted turn: the scripted model is the only
    "provider", so a simulation never reaches a supplier and never writes
    usage, quota or audit rows.
    """

    ANSWER = "answer"
    TOOL = "tool"
    ERROR = "error"

    @property
    def label(self) -> str:
        """The gettext msgid naming this script in the picker."""
        if self is PlaygroundScript.TOOL:
            return "Tool call"
        if self is PlaygroundScript.ERROR:
            return "Error"
        return "Plain answer"

    @property
    def description(self) -> str:
        """The gettext msgid of the one-line explanation of this script."""
        if self is PlaygroundScript.TOOL:
            return "A tool call that runs and completes, then a closing answer."
        if self is PlaygroundScript.ERROR:
            return "A failed turn: the reply carries an error and the finish reason is error."
        return "A text answer with no tool calls."

    @property
    def model_id(self) -> str:
        """The stored model id of this script; a replay reads it back."""
        return f"script:{self.value}"

    @classmethod
    def from_model_id(cls, value: str) -> PlaygroundScript | None:
        """The script named by a stored model id, or ``None`` for anything else."""
        prefix = "script:"
        if not value.startswith(prefix):
            return None
        try:
            return cls(value[len(prefix) :])
        except ValueError:
            return None

    def events(self, text: PlaygroundScriptText) -> assist.ScriptedEvents:
        """The scripted turn this preset plays, with localized lines."""
        if self is PlaygroundScript.TOOL:
            events: tuple[assist.AssistantEvent, ...] = (
                assist.PartCreated(part=assist.TextPart(id="text-1", text=text.tool_preamble)),
                assist.PartFinished(part_id="text-1"),
                assist.PartCreated(
                    part=assist.ToolCallPart(
                        id="tool-1",
                        call=assist.ToolCall(
                            call_id="call-1",
                            name="weather",
                            arguments={"city": "Paris"},
                        ),
                    )
                ),
                assist.ToolStateChanged(call_id="call-1", state=assist.ToolState.RUNNING),
                assist.ToolStateChanged(
                    call_id="call-1",
                    state=assist.ToolState.COMPLETED,
                    display=assist.ToolCallDisplay.for_call(text.tool_title, text.tool_preview),
                ),
                assist.PartFinished(part_id="tool-1"),
                assist.PartCreated(part=assist.TextPart(id="text-2", text=text.tool_closing)),
                assist.PartFinished(part_id="text-2"),
            )
            return assist.ScriptedEvents(events=events, finish_reason="tool_calls")
        if self is PlaygroundScript.ERROR:
            return assist.ScriptedEvents(
                events=(
                    assist.PartCreated(part=assist.TextPart(id="text-1", text=text.error_preamble)),
                    assist.PartFinished(part_id="text-1"),
                    assist.ErrorRaised(message=text.error_message, code="upstream_unavailable"),
                ),
                finish_reason="error",
            )
        return assist.ScriptedEvents(
            events=(
                assist.PartCreated(part=assist.TextPart(id="text-1", text=text.answer)),
                assist.PartFinished(part_id="text-1"),
            ),
            finish_reason="stop",
        )


class PlaygroundScriptText(BaseModel):
    """The localized lines a demo script plays, resolved for one request.

    In this walkthrough the scripted model's output is interface copy, so it
    goes through gettext like every label: the route builds it with the
    request's translator and the script only places it into typed events.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str
    tool_preamble: str
    tool_title: str
    tool_preview: str
    tool_closing: str
    error_preamble: str
    error_message: str

    @classmethod
    def of(cls, translate: Callable[[str], str]) -> PlaygroundScriptText:
        return cls(
            answer=translate(
                "Hello! This answer comes from a scripted model: no provider was called."
            ),
            tool_preamble=translate("Let me check the weather."),
            tool_title=translate("Weather lookup"),
            tool_preview=translate("Paris: 21 °C, clear sky"),
            tool_closing=translate("It is 21 °C and clear in Paris."),
            error_preamble=translate("Trying to reach the model…"),
            error_message=translate("The scripted model failed: upstream unavailable."),
        )


class PlaygroundSimulationForm(BaseModel):
    """What the simulation form last submitted, echoed back unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = ""
    script: str = PlaygroundScript.ANSWER.value
    discard: bool = False

    @field_validator("discard", mode="before")
    @classmethod
    def checked(cls, value: object) -> object:
        """An HTML checkbox arrives as a string; absence means unchecked."""
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "on", "yes")
        return value


class PlaygroundSimulationRequest(BaseModel):
    """One validated simulation: a non-empty message, a known script and a save choice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = Field(min_length=1, max_length=8000)
    script: PlaygroundScript = PlaygroundScript.ANSWER
    save: bool = True

    @field_validator("message")
    @classmethod
    def stripped_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("the message is required")
        return stripped

    @classmethod
    def from_form(cls, form: PlaygroundSimulationForm) -> PlaygroundSimulationRequest:
        """Validate one submitted form; raises ``ValidationError`` when it cannot run."""
        return cls.model_validate(
            {"message": form.message, "script": form.script, "save": not form.discard}
        )

    @property
    def user_message(self) -> assist.Message:
        """The assist user message one playground turn sends."""
        return assist.Message(
            role=assist.Role.USER,
            parts=(assist.TextPart(id="user-1", text=self.message),),
        )


class PlaygroundSendForm(BaseModel):
    """What the session composer submits: one message and the per-turn choices.

    The image is optional and always a reference: ``media`` validates the
    http(s) URL, its bounded length and the required alt text (see
    ``PlaygroundMediaRef``). A message with an image is still a message with
    text -- the composer requires one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str = Field(min_length=1, max_length=8000)
    model: str = Field(default="", max_length=200)
    reasoning_effort: ReasoningEffort | None = None
    media: PlaygroundMediaRef | None = None

    @field_validator("message")
    @classmethod
    def stripped_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("the message is required")
        return stripped

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def optional_effort(cls, value: object) -> object:
        """The picker's empty choice means no explicit effort."""
        if value is None or value == "":
            return None
        return value

    @classmethod
    def from_form(cls, form: PlaygroundForm) -> PlaygroundSendForm:
        url = form.image_url.strip()
        return cls.model_validate(
            {
                "message": form.message,
                "model": form.model,
                "reasoning_effort": form.reasoning_effort,
                "media": (
                    None
                    if not url
                    else {
                        "reference": url,
                        "alt": form.image_alt,
                        "detail": form.image_detail,
                    }
                ),
            }
        )


class PlaygroundToolView(BaseModel):
    """The template projection of one tool call part."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str
    name: str
    state: str
    state_label: str
    title: str = ""
    preview: str = ""

    @staticmethod
    def label_for(state: assist.ToolState) -> str:
        """The gettext msgid of one tool state."""
        labels = {
            assist.ToolState.PENDING: "Pending",
            assist.ToolState.RUNNING: "Running",
            assist.ToolState.COMPLETED: "Completed",
            assist.ToolState.ERROR: "Error",
            assist.ToolState.REFUSED: "Refused",
        }
        return labels[state]

    @classmethod
    def of(cls, part: assist.ToolCallPart) -> PlaygroundToolView:
        display = part.display
        return cls(
            call_id=part.call.call_id,
            name=part.call.name,
            state=part.state.value,
            state_label=cls.label_for(part.state),
            title="" if display is None else display.title,
            preview="" if display is None else display.preview,
        )


class PlaygroundMediaView(BaseModel):
    """One stored media reference, projected for its page.

    ``kind`` decides how it renders: an image gets a thumbnail (with its alt
    text as the no-js fallback) and a link, anything else a file card. The
    reference is only ever a URL or an attachment id -- the bytes are never in
    the transcript -- so a page never reads a file to render it. An attachment
    is addressed by its owner-only serving route; if its row or file was
    deleted the browser shows the alt text and the page still renders.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    reference: str
    alt: str
    media_type: str = ""
    detail: str = ""
    src: str = ""
    href: str = ""
    deletable: bool = False

    @property
    def linkable(self) -> bool:
        """Whether the reference is an http(s) URL a browser can open."""
        return bool(self.href)

    @classmethod
    def of(cls, part: assist.FileRefPart, *, session_id: str = "") -> PlaygroundMediaView:
        reference = part.media_id
        media_type = part.media_type
        is_image = media_type.startswith("image/") or (
            not media_type
            and reference.lower().split("?")[0].endswith((".png", ".jpg", ".jpeg", ".gif", ".webp"))
        )
        is_url = reference.startswith(("http://", "https://"))
        attachment = bool(session_id) and not is_url
        href = (
            reference
            if is_url
            else (
                f"/playground/sessions/{session_id}/attachments/{reference}" if attachment else ""
            )
        )
        return cls(
            kind="image" if is_image else "file",
            reference=reference,
            # Alt is required at input; an older row may lack it, and the
            # reference is still better than an empty alt.
            alt=part.name or reference,
            media_type=media_type,
            detail=PlaygroundTranscript.media_detail(part),
            src=href if is_image else "",
            href=href,
            deletable=attachment,
        )


class PlaygroundPartView(BaseModel):
    """One part of the simulated answer, ready for the template."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    text: str = ""
    tool: PlaygroundToolView | None = None
    media: PlaygroundMediaView | None = None
    label: str = ""
    elided: bool = False

    @classmethod
    def of(cls, part: assist.MessagePart, *, session_id: str = "") -> PlaygroundPartView:
        if isinstance(part, assist.ToolCallPart):
            return cls(kind=part.kind.value, tool=PlaygroundToolView.of(part))
        if isinstance(part, assist.FileRefPart):
            return cls(
                kind=part.kind.value, media=PlaygroundMediaView.of(part, session_id=session_id)
            )
        if isinstance(part, assist.ToolResultPart):
            elided = PlaygroundElision.is_elided(part)
            return cls(
                kind=part.kind.value,
                label="" if elided else PlaygroundTranscript.part_label(part),
                elided=elided,
            )
        if isinstance(part, (assist.TextPart, assist.ReasoningPart, assist.SummaryPart)):
            return cls(kind=part.kind.value, text=part.text)
        return cls(kind=part.kind.value, label=PlaygroundTranscript.part_label(part))


class PlaygroundContextSegmentView(BaseModel):
    """One slice of a turn's stacked context bar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    source_id: str
    tokens: int
    stable: bool
    tone: str


class PlaygroundContextSourceView(BaseModel):
    """One legend row: a source's aggregated tokens and their share."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    label: str
    tokens: int
    percent: int
    tone: str
    stable: bool


class PlaygroundContextTurnView(BaseModel):
    """One bar of the per-turn chart: a turn's prompt size and its increment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int
    prompt_tokens: int
    delta: int
    height: int
    active: bool = False


class PlaygroundContextView(BaseModel):
    """One assistant turn's context panel, ready for the assist-context markup.

    The composition (bar segments and source shares) is the estimate: a
    provider reports one prompt total, not a split by source. The header
    total, the utilization and the cache hit rate prefer the provider-reported
    usage when the turn stored one, and fall back to the estimate otherwise.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segments: tuple[PlaygroundContextSegmentView, ...] = ()
    sources: tuple[PlaygroundContextSourceView, ...] = ()
    turns: tuple[PlaygroundContextTurnView, ...] = ()
    prompt_tokens: int
    estimated_tokens: int
    budget: int
    utilization: int
    cached_tokens: int
    cache_hit_percent: int
    actual: bool
    delta: int = 0
    has_delta: bool = False

    @staticmethod
    def label_for(kind: str) -> str:
        """The gettext msgid of one source kind."""
        labels = {
            "system": "System",
            "tools": "Tools",
            "summary": "Summary",
            "history": "History",
            "current": "Current message",
        }
        return labels.get(kind, kind)

    @staticmethod
    def tone_for(kind: str) -> str:
        """The webui tone token of one source kind."""
        tones = {
            "system": "ok",
            "tools": "warn",
            "summary": "muted",
            "history": "text",
            "current": "accent",
        }
        return tones.get(kind, "muted")

    @staticmethod
    def percent(tokens: int, total: int) -> int:
        """A rounded share in whole percent; an empty total is zero."""
        return 0 if total <= 0 else round(tokens * 100 / total)

    @classmethod
    def of(
        cls,
        usage: PlaygroundContextUsage,
        *,
        turns: Sequence[PlaygroundContextTurnView] = (),
        previous: int | None = None,
    ) -> PlaygroundContextView:
        """Project one stored accounting onto its panel."""
        order: list[str] = []
        totals: dict[str, int] = {}
        stable: dict[str, bool] = {}
        for segment in usage.segments:
            if segment.kind not in totals:
                order.append(segment.kind)
                totals[segment.kind] = 0
                stable[segment.kind] = True
            totals[segment.kind] += segment.tokens
            stable[segment.kind] = stable[segment.kind] and segment.stable
        accounted = usage.estimated_tokens
        return cls(
            segments=tuple(
                PlaygroundContextSegmentView(
                    kind=segment.kind,
                    source_id=segment.source_id,
                    tokens=segment.tokens,
                    stable=segment.stable,
                    tone=cls.tone_for(segment.kind),
                )
                for segment in usage.segments
            ),
            sources=tuple(
                PlaygroundContextSourceView(
                    kind=kind,
                    label=cls.label_for(kind),
                    tokens=totals[kind],
                    percent=cls.percent(totals[kind], accounted),
                    tone=cls.tone_for(kind),
                    stable=stable[kind],
                )
                for kind in order
            ),
            turns=tuple(turns),
            prompt_tokens=usage.prompt_tokens,
            estimated_tokens=accounted,
            budget=usage.budget,
            utilization=round(usage.utilization * 100),
            cached_tokens=usage.cached_tokens,
            cache_hit_percent=round(usage.cache_hit_rate * 100),
            actual=usage.actual is not None,
            delta=0 if previous is None else usage.prompt_tokens - previous,
            has_delta=previous is not None,
        )

    @classmethod
    def panels(
        cls,
        messages: Sequence[PlaygroundMessage],
    ) -> dict[str, PlaygroundContextView]:
        """Panels keyed by message id, each with the session's per-turn chart."""
        accounted = tuple(
            message
            for message in messages
            if message.role is assist.Role.ASSISTANT and message.context_usage is not None
        )
        prompts = tuple(
            message.context_usage.prompt_tokens
            for message in accounted
            if message.context_usage is not None
        )
        tallest = max(prompts, default=0)
        panels: dict[str, PlaygroundContextView] = {}
        for index, message in enumerate(accounted):
            usage = message.context_usage
            if usage is None:  # narrowed by the filter above; keeps mypy honest
                continue
            panels[message.id] = cls.of(
                usage,
                turns=tuple(
                    PlaygroundContextTurnView(
                        seq=item.seq,
                        prompt_tokens=item.context_usage.prompt_tokens,
                        delta=0 if position == 0 else prompts[position] - prompts[position - 1],
                        height=(
                            0
                            if tallest <= 0
                            else round(item.context_usage.prompt_tokens * 100 / tallest)
                        ),
                        active=item.id == message.id,
                    )
                    for position, item in enumerate(accounted)
                    if item.context_usage is not None
                ),
                previous=None if index == 0 else prompts[index - 1],
            )
        return panels


class PlaygroundStoredMessageView(BaseModel):
    """One stored session message, projected for its page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    seq: int
    role: str
    role_label: str
    model: str
    provider: str = ""
    upstream_model: str = ""
    reasoning_effort: str = ""
    reasoning_effort_label: str = ""
    cached_tokens: int = 0
    cost_amount: str = ""
    cost_currency: str = ""
    token_count: int
    created_at: datetime
    parts: tuple[PlaygroundPartView, ...]
    context: PlaygroundContextView | None = None
    pinned: bool = False

    @staticmethod
    def label_for(role: assist.Role) -> str:
        """The gettext msgid of one stored message role."""
        labels = {
            assist.Role.USER: "User",
            assist.Role.ASSISTANT: "Assistant",
            assist.Role.TOOL: "Tool",
            assist.Role.SUMMARY: "Summary",
        }
        return labels[role]

    @classmethod
    def of(
        cls,
        message: PlaygroundMessage,
        *,
        context: PlaygroundContextView | None = None,
    ) -> PlaygroundStoredMessageView:
        effort = message.reasoning_effort
        return cls(
            id=message.id,
            seq=message.seq,
            role=message.role.value,
            role_label=cls.label_for(message.role),
            model=message.model,
            provider=message.provider,
            upstream_model=message.upstream_model,
            reasoning_effort="" if effort is None else effort.value,
            reasoning_effort_label=(
                "" if effort is None else ReasoningEffortOption.label_of(effort)
            ),
            cached_tokens=message.cached_tokens,
            cost_amount="" if message.cost is None else str(message.cost.amount),
            cost_currency="" if message.cost is None else message.cost.currency,
            token_count=message.token_count,
            created_at=message.created_at,
            parts=tuple(
                PlaygroundPartView.of(part, session_id=message.session_id) for part in message.parts
            ),
            context=context,
            pinned=message.pinned,
        )

    @classmethod
    def thread(
        cls,
        messages: Sequence[PlaygroundMessage],
    ) -> tuple[PlaygroundStoredMessageView, ...]:
        """Every stored message projected, with its context panel when accounted."""
        panels = PlaygroundContextView.panels(messages)
        return tuple(cls.of(message, context=panels.get(message.id)) for message in messages)


class ModelOptionView(BaseModel):
    """One catalog model: its picker label and its parameter card.

    The label is ``display name · model id`` (the id alone when no display
    name is published), so two versions of one model never collapse in the
    dropdown. Every card value is projected from the descriptor; a capability
    the descriptor does not declare stays empty and the page shows it as
    unsupported instead of inventing it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    display_name: str = ""
    provider: str
    upstream_model: str = ""
    revision: str
    context_window: int
    max_output_tokens: int
    tool_calling: bool
    modalities: tuple[str, ...] = ()
    image_sources: tuple[str, ...] = ()
    image_detail: bool = False
    sampling: tuple[str, ...] = ()
    structured_output: tuple[str, ...] = ()
    input_per_million: str
    output_per_million: str
    cached_input_per_million: str = ""
    currency: str
    price_version: str

    @property
    def label(self) -> str:
        """The option text: display name and id, or just the id."""
        if self.display_name:
            return f"{self.display_name} · {self.id}"
        return self.id

    @classmethod
    def of(cls, descriptor: ModelDescriptor) -> ModelOptionView:
        """Project one catalog descriptor onto the picker and its card."""
        capabilities = descriptor.capabilities
        price = descriptor.price
        cached = price.cached_input_per_million
        return cls(
            id=descriptor.id,
            display_name=descriptor.display_name,
            provider=descriptor.provider,
            upstream_model=descriptor.upstream_model,
            revision=descriptor.revision,
            context_window=capabilities.context_window,
            max_output_tokens=capabilities.max_output_tokens,
            tool_calling=capabilities.tool_calling,
            modalities=tuple(capabilities.modalities),
            image_sources=tuple(capabilities.image_sources),
            image_detail=capabilities.image_detail,
            sampling=tuple(capabilities.sampling),
            structured_output=tuple(capabilities.structured_output),
            input_per_million=str(price.input_per_million),
            output_per_million=str(price.output_per_million),
            cached_input_per_million="" if cached is None else str(cached),
            currency=price.currency,
            price_version=price.version,
        )


class ModelGroupView(BaseModel):
    """Every model of one provider, in catalog order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    models: tuple[ModelOptionView, ...] = ()


class ModelPickerView(BaseModel):
    """The model dropdown's two levels and the cards behind it.

    Groups keep the catalog's own provider order (first appearance) and
    models keep catalog order inside a group, so the picker is deterministic
    and reflects the deployment's catalog instead of a hard-coded list. An
    empty catalog yields no groups; the page then says so explicitly.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    groups: tuple[ModelGroupView, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.groups

    @classmethod
    def of(cls, models: Sequence[ModelDescriptor]) -> ModelPickerView:
        """Group the catalog by provider, preserving catalog order."""
        grouped: dict[str, list[ModelOptionView]] = {}
        for descriptor in models:
            grouped.setdefault(descriptor.provider, []).append(ModelOptionView.of(descriptor))
        return cls(
            groups=tuple(
                ModelGroupView(provider=provider, models=tuple(options))
                for provider, options in grouped.items()
            )
        )

    def option(self, model_id: str) -> ModelOptionView | None:
        """The catalog entry with this id, or ``None`` when it is not listed."""
        for group in self.groups:
            for model in group.models:
                if model.id == model_id:
                    return model
        return None

    def default_option(self) -> ModelOptionView | None:
        """The first catalog entry: what an unpinned request selects by default."""
        if not self.groups or not self.groups[0].models:
            return None
        return self.groups[0].models[0]


class PlaygroundMediaCapability(BaseModel):
    """What the effective model lets the composer attach, and why not.

    The effective model is the explicitly selected one, else the session's
    default, else the first catalog entry (the service's own default for an
    unpinned request). Each ``*_reason`` is the gettext msgid shown next to a
    disabled control; an empty reason means that control is usable.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = ""
    model_label: str = ""
    supports_image: bool = False
    supports_url: bool = False
    supports_upload: bool = False
    supports_detail: bool = False
    url_reason: str = ""
    upload_reason: str = ""
    detail_reason: str = ""

    @classmethod
    def of(
        cls,
        model: ModelOptionView | None,
        *,
        uploads_enabled: bool = True,
    ) -> PlaygroundMediaCapability:
        if model is None:
            unavailable = "No model is available, so no image can be sent."
            return cls(url_reason=unavailable, upload_reason=unavailable)
        supports_image = "image" in model.modalities and bool(model.image_sources)
        supports_url = supports_image and "url" in model.image_sources
        supports_upload = uploads_enabled and supports_image and "base64" in model.image_sources
        if not supports_image:
            url_reason = upload_reason = "The selected model does not accept image input."
        else:
            url_reason = "" if supports_url else "The selected model does not accept image URLs."
            if not uploads_enabled:
                upload_reason = "Uploads are not configured in this deployment."
            elif not supports_upload:
                upload_reason = "The selected model does not accept uploaded images."
            else:
                upload_reason = ""
        return cls(
            model_id=model.id,
            model_label=model.label,
            supports_image=supports_image,
            supports_url=supports_url,
            supports_upload=supports_upload,
            supports_detail=supports_image and model.image_detail,
            url_reason=url_reason,
            upload_reason=upload_reason,
            detail_reason=(
                "The selected model does not accept an image detail hint."
                if supports_image and not model.image_detail
                else ""
            ),
        )


class PlaygroundSimulationView(BaseModel):
    """One completed simulation, projected for the page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: PlaygroundScript
    message: str
    parts: tuple[PlaygroundPartView, ...]
    errors: tuple[str, ...]
    finish_reason: str
    session_id: str = ""

    @property
    def saved(self) -> bool:
        """Whether the run was written to a session."""
        return bool(self.session_id)

    @classmethod
    def of(
        cls,
        script: PlaygroundScript,
        message: str,
        result: PlaygroundTurnResult,
        session_id: str = "",
    ) -> PlaygroundSimulationView:
        return cls(
            script=script,
            message=message,
            parts=tuple(PlaygroundPartView.of(part) for part in result.parts),
            errors=result.errors,
            finish_reason=result.finish_reason,
            session_id=session_id,
        )


class PlaygroundReplayView(BaseModel):
    """The replay action of a stored simulation: the same script and input.

    Only a ``simulate`` session replays. A chat session is a record of real
    model turns: it is viewed, never "resumed", because re-sending is a new
    request with a new answer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: PlaygroundScript
    message: str

    @classmethod
    def of(cls, page: PlaygroundSessionPage) -> PlaygroundReplayView | None:
        """The replay form of one stored page, or ``None`` when it cannot replay."""
        if page.session.mode is not PlaygroundSessionMode.SIMULATE:
            return None
        script = PlaygroundScript.from_model_id(page.session.model)
        user = next((item for item in page.messages if item.role is assist.Role.USER), None)
        message = (
            ""
            if user is None
            else "".join(part.text for part in user.parts if isinstance(part, assist.TextPart))
        )
        if script is None or not message:
            return None
        return cls(script=script, message=message)


class PlaygroundServerToolsView(BaseModel):
    """One registered MCP server as the session page shows it.

    ``availability`` is empty when discovery was not attempted, else the
    catalog's state (``available`` / ``unavailable`` / ``disabled``); an
    unavailable server keeps its bounded reason so a broken registration is
    visible instead of silently missing. Only names are shown -- never an
    environment value.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    transport: str
    enabled: bool
    selected: bool
    availability: str = ""
    error: str = ""
    tools: tuple[str, ...] = ()

    @property
    def unavailable(self) -> bool:
        return self.availability == McpServerAvailability.UNAVAILABLE.value

    @property
    def tool_count(self) -> int:
        return len(self.tools)


class PlaygroundToolsView(BaseModel):
    """The MCP section of one session page: registrations and the selection.

    ``configured`` distinguishes "no server registered in this deployment"
    from "servers registered but none selected": the first shows a hint, the
    second a checkbox list. The catalog is optional because discovery is only
    attempted where it is cheap to degrade (the GET page with a selection).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    servers: tuple[PlaygroundServerToolsView, ...] = ()
    configured: bool = False
    selected_count: int = 0

    @classmethod
    def of(
        cls,
        servers: Sequence[McpServerRegistration],
        selection: PlaygroundSessionToolSet,
        catalog: McpToolCatalog | None = None,
    ) -> PlaygroundToolsView:
        entries: list[PlaygroundServerToolsView] = []
        for server in servers:
            entry = None if catalog is None else catalog.server(server.name)
            entries.append(
                PlaygroundServerToolsView(
                    name=server.name,
                    transport=server.transport.value,
                    enabled=server.enabled,
                    selected=selection.has(PlaygroundToolKind.MCP, server.name),
                    availability="" if entry is None else entry.availability.value,
                    error="" if entry is None else entry.error,
                    tools=() if entry is None else tuple(tool.name for tool in entry.tools),
                )
            )
        return cls(
            servers=tuple(entries),
            configured=bool(servers),
            selected_count=len(selection.mcp_servers()),
        )


class PlaygroundSkillView(BaseModel):
    """One catalog skill as the session page shows it.

    ``label`` and ``description`` are gettext keys, translated by the
    template; the template itself is never part of a view.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    label: str
    description: str
    selected: bool
    required_scope: str
    tools: tuple[str, ...] = ()
    has_schema: bool = False


class PlaygroundSkillsView(BaseModel):
    """The skills section of one session page: the catalog and the selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    skills: tuple[PlaygroundSkillView, ...] = ()
    configured: bool = False
    selected_count: int = 0
    enabled_ids: tuple[str, ...] = ()

    @classmethod
    def of(
        cls,
        catalog: SkillCatalog,
        selection: PlaygroundSessionToolSet,
    ) -> PlaygroundSkillsView:
        enabled = selection.ids(PlaygroundToolKind.SKILL)
        return cls(
            skills=tuple(
                PlaygroundSkillView(
                    id=skill.id,
                    label=skill.label_key,
                    description=skill.description_key,
                    selected=skill.id in enabled,
                    required_scope=skill.required_scope,
                    tools=skill.allowed_tools,
                    has_schema=skill.output_schema is not None,
                )
                for skill in catalog.specs
            ),
            configured=bool(catalog.specs),
            selected_count=len(enabled),
            enabled_ids=enabled,
        )


class PlaygroundNotice(str, Enum):
    """The one-line result a redirected context operation shows.

    The operations answer with POST/redirect/GET (the page is read again as
    the owner), so the result travels as a query code and is rendered as
    text; an unknown code is simply ignored.
    """

    PINNED = "pinned"
    UNPINNED = "unpinned"
    DISCARDED = "discarded"
    RESTORED = "restored"
    COMPRESSED = "compressed"
    TOOLS_UPDATED = "tools"
    SKILLS_UPDATED = "skills"
    SKILL_RAN = "skill-ran"
    TITLE_UPDATED = "title"

    @property
    def label(self) -> str:
        """The gettext msgid of this result line."""
        labels = {
            PlaygroundNotice.PINNED: "The message was pinned.",
            PlaygroundNotice.UNPINNED: "The message was unpinned.",
            PlaygroundNotice.DISCARDED: "Old tool results were omitted.",
            PlaygroundNotice.RESTORED: "Omitted tool results were restored.",
            PlaygroundNotice.COMPRESSED: "The conversation was compressed.",
            PlaygroundNotice.TOOLS_UPDATED: "The session tools were updated.",
            PlaygroundNotice.SKILLS_UPDATED: "The session skills were updated.",
            PlaygroundNotice.SKILL_RAN: "The skill finished and its answer was stored.",
            PlaygroundNotice.TITLE_UPDATED: "The session title was updated.",
        }
        return labels[self]

    @classmethod
    def parse(cls, value: str | None) -> PlaygroundNotice | None:
        """The notice a query value names, or ``None`` for anything else."""
        if not value:
            return None
        try:
            return cls(value)
        except ValueError:
            return None


class PlaygroundBoundaryOption(BaseModel):
    """One choice of the compress boundary picker: a stored message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    seq: int
    role_label: str
    snippet: str = ""
    pinned: bool = False

    @classmethod
    def snippet_of(cls, message: PlaygroundMessage) -> str:
        """The first readable line of a message, shortened for an option."""
        for part in message.parts:
            if isinstance(part, (assist.TextPart, assist.ReasoningPart)) and part.text:
                return " ".join(part.text.split())[:60]
        return ""

    @classmethod
    def options(
        cls,
        messages: Sequence[PlaygroundMessage],
    ) -> tuple[PlaygroundBoundaryOption, ...]:
        """Every stored message, in order, as a boundary choice."""
        return tuple(
            cls(
                id=message.id,
                seq=message.seq,
                role_label=PlaygroundStoredMessageView.label_for(message.role),
                snippet=cls.snippet_of(message),
                pinned=message.pinned,
            )
            for message in messages
        )


class AdminSection(BaseModel):
    """One tile of the administration index; labels are gettext msgids."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    description: str
    href: str


class Pagination(BaseModel):
    """Prev/next links of one offset page, the active filters preserved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int
    offset: int
    total: int
    previous_href: str | None = None
    next_href: str | None = None

    @staticmethod
    def href(query: RequestLogQuery, offset: int, path: str) -> str:
        """One page URL: the query as parameters with the offset replaced."""
        params = query.model_dump(mode="json", exclude_none=True)
        params["offset"] = offset
        return f"{path}?{urlencode(params)}"

    @classmethod
    def of(cls, query: RequestLogQuery, total: int, path: str = "/requests") -> Pagination:
        previous = (
            cls.href(query, max(0, query.offset - query.limit), path) if query.offset > 0 else None
        )
        following = (
            cls.href(query, query.offset + query.limit, path)
            if query.offset + query.limit < total
            else None
        )
        return cls(
            limit=query.limit,
            offset=query.offset,
            total=total,
            previous_href=previous,
            next_href=following,
        )

    @classmethod
    def for_offset(
        cls,
        *,
        limit: int,
        offset: int,
        total: int,
        path: str,
        include_archived: bool = False,
        mode: str = "",
    ) -> Pagination:
        """Prev/next links of a plain offset page (the session listing)."""
        base: dict[str, Any] = {"limit": limit}
        if include_archived:
            base["archived"] = "1"
        if mode:
            base["mode"] = mode
        previous = (
            f"{path}?{urlencode({**base, 'offset': max(0, offset - limit)})}"
            if offset > 0
            else None
        )
        following = (
            f"{path}?{urlencode({**base, 'offset': offset + limit})}"
            if offset + limit < total
            else None
        )
        return cls(
            limit=limit,
            offset=offset,
            total=total,
            previous_href=previous,
            next_href=following,
        )


class WebTemplates:
    """Per-language Jinja environments over the real template directory.

    One environment per catalog, built once: installing translations mutates
    the environment, so sharing one across languages would race. Autoescaping
    is always on for HTML -- every user-supplied value is escaped.
    """

    def __init__(self, i18n: WebI18n, directory: Path | None = None) -> None:
        self._i18n = i18n
        self._directory = directory or Path(__file__).resolve().parent / "templates"
        self._environments: dict[str, Environment] = {}

    @property
    def directory(self) -> Path:
        return self._directory

    def environment(self, tag: str) -> Environment:
        code = self._i18n.catalog(tag)
        existing = self._environments.get(code)
        if existing is not None:
            return existing
        created = cast(Environment, environment(self._directory))
        cast(Any, created).install_gettext_translations(self._i18n.translations(tag), newstyle=True)
        self._environments[code] = created
        return created

    def render(
        self,
        tag: str,
        template: str,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        **context: Any,
    ) -> Page:
        return render_page(
            self.environment(tag),
            template,
            status=status,
            headers=headers,
            **context,
        )


class WebRoutes:
    """All Web endpoints of the center, mounted on the shared FastAPI app."""

    LOGIN_MAX_AGE_SECONDS = 600
    LANGUAGE_MAX_AGE_SECONDS = 31_536_000
    STATIC_PREFIX = "/static/web"
    #: Where the shared rhosocial-webui stylesheets are mounted.
    WEBUI_PREFIX = "/static/webui"
    PLAYGROUND_MAX_OUTPUT_TOKENS = 1024
    #: Query parameters each page understands; its typed model parses them.
    REQUEST_FILTERS = (
        "since",
        "until",
        "model_id",
        "status",
        "principal_issuer",
        "principal_subject",
        "limit",
        "offset",
    )
    USAGE_FILTERS = ("since", "until", "bucket", "principal_issuer", "principal_subject")
    #: Query parameters of the stored-session listing.
    PLAYGROUND_FILTERS = ("limit", "offset", "archived", "mode")
    #: Any of these opens the administration index.
    ADMIN_SCOPES = frozenset(
        {
            Scopes.PROVIDERS_READ,
            Scopes.MODELS_ADMIN,
            Scopes.USAGE_READ,
            Scopes.QUOTA_ADMIN,
            Scopes.EVALS_READ,
            Scopes.CONTENT_READ,
        }
    )

    def content_security_policy(self) -> str:
        """The page CSP; a CDN asset base is allowed in ``style-src`` only.

        Stylesheets are the only cross-origin asset the shared design system
        loads, so an explicitly configured origin widens exactly that
        directive. A relative (local) base leaves the policy unchanged.
        ``img-src`` admits https thumbnails: a stored image reference is a URL
        of the message, and the page shows it next to its alt text.
        """
        origin = self.asset_origin(self._config.web_asset_base_url)
        style_src = "'self'" if origin is None else f"'self' {origin}"
        return (
            f"default-src 'self'; style-src {style_src}; img-src 'self' data: https:; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
        )

    @staticmethod
    def asset_origin(base: str) -> str | None:
        """``scheme://host[:port]`` of an absolute asset base, else ``None``."""
        if not base.startswith(("http://", "https://")):
            return None
        parts = urlsplit(base)
        if not parts.netloc:
            return None
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def webui_base(self) -> str:
        """Where the shared stylesheets load from: the configured base or the mount."""
        return self._config.web_asset_base_url or self.WEBUI_PREFIX

    def __init__(
        self,
        *,
        config: LlmCenterConfig,
        identity: IdentityProvider | None,
        service: AsyncChatService,
        content: AsyncContentRepository | None = None,
        catalog: AsyncCatalogRepository | None = None,
        usage: AsyncUsageRepository | None = None,
        playground: AsyncPlaygroundService | None = None,
        turns: AsyncPlaygroundTurnExecutor | None = None,
        i18n: WebI18n | None = None,
        templates: WebTemplates | None = None,
        clock: Clock | None = None,
        local_session: LocalSessionReader | None = None,
        local_login_path: str | None = None,
        action_specs: tuple[ActionSpec, ...] = (),
    ) -> None:
        self._config = config
        self._identity = identity
        self._service = service
        self._content = content
        self._catalog = catalog
        self._usage = usage
        self._playground = playground
        self._turns = turns
        self._clock = clock or SystemClock()
        self._i18n = i18n or WebI18n.discover()
        self._templates = templates or WebTemplates(self._i18n)
        self._local_session = local_session
        self._local_login_path = local_login_path
        #: The mounted action declarations: the permission page derives its
        #: enforcement column from them, so the page cannot drift from the
        #: tools and routes actually exposed.
        self._action_specs = action_specs
        self._session_codec = SessionCodec(
            config.web_session_key,
            max_age_seconds=config.web_session_max_age_seconds,
            clock=self._clock,
        )
        self._secure = SessionCookie.secure_for(config.public_base_url)
        self._session_cookie = SessionCookie(
            self._session_codec, secure=self._secure, name=config.web_session_cookie
        )
        self._login_cookie = config.web_login_cookie
        self._login_signer = SignedCookie(config.web_session_key, clock=self._clock)
        self._read_content = ReadContentAction(content)

    # ---- assembly ----------------------------------------------------------

    def mount(self, app: FastAPI) -> None:
        """Register the static directories, the pages and the page-level handlers."""
        app.mount(
            self.WEBUI_PREFIX,
            StaticFiles(directory=str(WebUIAssets.static_directory())),
            name="llm-center-webui-static",
        )
        app.mount(
            self.STATIC_PREFIX,
            StaticFiles(directory=str(self.static_directory())),
            name="llm-center-web-static",
        )
        routes: tuple[tuple[str, Any, list[str]], ...] = (
            ("/health", self.health, ["GET"]),
            ("/login", self.login, ["GET"]),
            ("/callback", self.callback, ["GET"]),
            ("/logout", self.logout, ["POST"]),
            ("/language", self.language, ["GET"]),
            ("/", self.index, ["GET"]),
            ("/models", self.models, ["GET"]),
            ("/docs", self.docs, ["GET"]),
            ("/requests", self.requests, ["GET"]),
            ("/requests/{request_id}", self.request_detail, ["GET"]),
            ("/playground", self.playground, ["GET"]),
            ("/playground/chat", self.playground_chat, ["POST"]),
            ("/playground/simulate", self.playground_simulate, ["GET"]),
            ("/playground/simulate", self.playground_simulate_chat, ["POST"]),
            ("/playground/sessions", self.playground_sessions, ["GET"]),
            ("/playground/sessions", self.playground_session_create, ["POST"]),
            ("/playground/sessions/{session_id}", self.playground_session, ["GET"]),
            ("/playground/sessions/{session_id}/messages", self.playground_session_send, ["POST"]),
            (
                "/playground/sessions/{session_id}/turns/{turn_id}/events",
                self.playground_turn_events,
                ["GET"],
            ),
            (
                "/playground/sessions/{session_id}/turns/{turn_id}/cancel",
                self.playground_turn_cancel,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/title",
                self.playground_session_title,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/tools",
                self.playground_session_tools,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/skills",
                self.playground_session_skills,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/skills/{skill_id}/run",
                self.playground_skill_run,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/archive",
                self.playground_session_archive,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/delete",
                self.playground_session_delete,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/messages/{message_id}/pin",
                self.playground_message_pin,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/messages/{message_id}/unpin",
                self.playground_message_unpin,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/tool-results/discard",
                self.playground_tool_results_discard,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/tool-results/restore",
                self.playground_tool_results_restore,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/compress",
                self.playground_session_compress,
                ["POST"],
            ),
            (
                "/playground/sessions/{session_id}/attachments/{attachment_id}",
                self.playground_attachment,
                ["GET"],
            ),
            (
                "/playground/sessions/{session_id}/attachments/{attachment_id}/delete",
                self.playground_attachment_delete,
                ["POST"],
            ),
            ("/admin", self.admin, ["GET"]),
            ("/admin/permissions", self.admin_permissions, ["GET"]),
            ("/admin/usage", self.admin_usage, ["GET"]),
            ("/admin/providers", self.admin_providers, ["GET"]),
            ("/admin/content", self.admin_content_lookup, ["GET"]),
            ("/admin/content/{request_id}", self.admin_content, ["GET"]),
        )
        for path, endpoint, methods in routes:
            app.add_api_route(path, endpoint, methods=methods, include_in_schema=False)
        app.add_exception_handler(LoginRequiredError, self.login_required)
        app.add_exception_handler(ForbiddenPageError, self.forbidden)
        app.add_exception_handler(StepUpRequiredError, self.step_up_required)
        app.add_exception_handler(CsrfRejectedError, self.csrf_rejected)
        app.add_exception_handler(IdentityError, self.identity_error)
        app.add_exception_handler(AgentplaneError, self.agentplane_error)

    @staticmethod
    def static_directory() -> Path:
        return Path(__file__).resolve().parent / "static"

    # ---- health ------------------------------------------------------------

    async def health(self) -> dict[str, str]:
        """A plain liveness alias; the REST probes stay authoritative."""
        return {"status": "ok"}

    # ---- login flow --------------------------------------------------------

    async def login(
        self,
        request: Request,
        next_path: str = Query(default="/", alias="next"),
        max_age: int | None = None,
    ) -> Response:
        """Start the OIDC code flow (``max_age=0`` forces a step-up login).

        A local deployment has no issuer to redirect to: its sign-in is the
        library's own form, so this endpoint sends the browser there. A
        ``max_age=0`` request (the step-up path) also drops the current session
        cookie, because the form would otherwise skip itself for a still-valid
        session and never produce fresh authentication.
        """
        if self._local_login_path:
            target = self.safe_next(next_path)
            response = RedirectResponse(
                f"{self._local_login_path}?next={quote(target, safe='')}",
                status_code=303,
            )
            if max_age == 0:
                response.headers.append("set-cookie", self._session_cookie.clear_header())
            return response
        if self._identity is None:
            return self.error_page(
                request,
                status=503,
                code="service_unavailable",
                message=self.translate(request, "The Web identity provider is not configured."),
            )
        transaction = LoginTransaction(
            state=secrets.token_urlsafe(24),
            nonce=secrets.token_urlsafe(24),
            verifier=Pkce.generate().verifier,
            next_path=self.safe_next(next_path),
            language=self.language_tag(request),
        )
        url = await self._identity.authorization_url(
            state=transaction.state,
            nonce=transaction.nonce,
            code_challenge=Pkce(transaction.verifier).challenge,
            max_age=None if max_age is None else max(0, min(max_age, 86_400)),
        )
        response = RedirectResponse(url, status_code=303)
        response.headers.append(
            "set-cookie",
            self.cookie(
                self._login_cookie,
                self._login_signer.sign(transaction.model_dump_json().encode("utf-8")),
                max_age=self.LOGIN_MAX_AGE_SECONDS,
            ),
        )
        return response

    async def callback(
        self,
        request: Request,
        code: str = "",
        state: str = "",
        error: str = "",
    ) -> Response:
        """Verify the login transaction, exchange the code, open the session."""
        transaction = self.login_transaction(request)
        if transaction is None:
            return self.error_page(
                request,
                status=400,
                code="invalid_login",
                message=self.translate(request, "The login could not be completed. Start again."),
            )
        if error or not code or not hmac.compare_digest(state, transaction.state):
            response = self.error_page(
                request,
                status=400,
                code="invalid_login",
                message=self.translate(request, "The login could not be completed. Start again."),
            )
            response.headers.append("set-cookie", self.clear_cookie(self._login_cookie))
            return response
        if self._identity is None:
            return self.error_page(
                request,
                status=503,
                code="service_unavailable",
                message=self.translate(request, "The Web identity provider is not configured."),
            )
        identity = await self._identity.exchange(
            code=code,
            verifier=transaction.verifier,
            nonce=transaction.nonce,
        )
        session = self.new_session(identity, language=self.language_tag(request))
        response = RedirectResponse(transaction.next_path, status_code=303)
        response.headers.append("set-cookie", self._session_cookie.set_header(session))
        response.headers.append(
            "set-cookie",
            self.cookie(
                WebI18n.LANGUAGE_COOKIE,
                session.language,
                max_age=self.LANGUAGE_MAX_AGE_SECONDS,
                http_only=False,
            ),
        )
        response.headers.append("set-cookie", self.clear_cookie(self._login_cookie))
        return response

    async def logout(self, request: Request) -> Response:
        """Close the session; every state-changing request checks CSRF first."""
        session = self.session(request)
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        response = RedirectResponse("/", status_code=303)
        response.headers.append("set-cookie", self._session_cookie.clear_header())
        return response

    async def language(
        self,
        request: Request,
        lang: str = "en",
        next_path: str = Query(default="/", alias="next"),
    ) -> Response:
        """Persist an interface-language choice and return to the same page."""
        tag = self._i18n.match(lang) or "en"
        response = RedirectResponse(self.safe_next(next_path), status_code=303)
        response.headers.append(
            "set-cookie",
            self.cookie(
                WebI18n.LANGUAGE_COOKIE,
                tag,
                max_age=self.LANGUAGE_MAX_AGE_SECONDS,
                http_only=False,
            ),
        )
        return response

    def new_session(self, identity: WebIdentity, *, language: str) -> WebSession:
        now = self._clock.now()
        return WebSession(
            principal=identity.principal_key(),
            scopes=identity.scopes,
            issued_at=now,
            auth_time=identity.auth_time,
            csrf_token=CsrfProtector.issue(),
            language=language,
        )

    def login_transaction(self, request: Request) -> LoginTransaction | None:
        raw = self._login_signer.verify(
            request.cookies.get(self._login_cookie),
            max_age_seconds=self.LOGIN_MAX_AGE_SECONDS,
        )
        if raw is None:
            return None
        try:
            return LoginTransaction.model_validate_json(raw)
        except ValueError:
            return None

    # ---- developer pages ---------------------------------------------------

    async def index(self, request: Request) -> Response:
        session = self.require_session(self.session(request), next_path=request.url.path)
        usage = None
        if self._usage is not None and session.has_scope(Scopes.USAGE_READ):
            usage = await self._usage.summarize(
                UsageQuery(
                    principal_issuer=session.principal.issuer,
                    principal_subject=session.principal.subject,
                )
            )
        return self.render(request, "index.html", session=session, usage=usage)

    async def models(self, request: Request) -> Response:
        session = self.require_scope(
            self.session(request), Scopes.MODELS_READ, next_path=request.url.path
        )
        listing = self._service.list_models()
        return self.render(request, "models.html", session=session, models=listing.models)

    async def docs(self, request: Request) -> Response:
        session = self.require_session(self.session(request), next_path=request.url.path)
        return self.render(
            request,
            "docs.html",
            session=session,
            base_url=self._config.public_base_url or "",
        )

    async def requests(self, request: Request) -> Response:
        """The request log: own rows only, unless the caller may read usage.

        A caller without ``llm.usage:read`` is narrowed to their own
        principal; passing a principal filter anyway is refused (403) instead
        of being silently overridden.
        """
        session = self.require_session(self.session(request), next_path=request.url.path)
        repository = self.require_usage()
        query = RequestLogQuery.from_protocol_data(self.query_values(request, self.REQUEST_FILTERS))
        if not session.has_scope(Scopes.USAGE_READ):
            if query.principal_issuer is not None or query.principal_subject is not None:
                raise ForbiddenPageError(Scopes.USAGE_READ)
            query = query.model_copy(
                update={
                    "principal_issuer": session.principal.issuer,
                    "principal_subject": session.principal.subject,
                }
            )
        page = await repository.list_requests(query)
        return self.render(
            request,
            "requests.html",
            session=session,
            page=page,
            filters=query,
            pagination=Pagination.of(query, page.total),
            can_filter_principals=session.has_scope(Scopes.USAGE_READ),
        )

    async def request_detail(self, request: Request, request_id: int) -> Response:
        """One request's metadata; a developer only sees their own rows."""
        session = self.require_session(self.session(request), next_path=request.url.path)
        repository = self.require_usage()
        entry = await repository.get_request(request_id)
        if entry is None:
            raise NotFound("request does not exist", details={"request_id": request_id})
        if not session.has_scope(Scopes.USAGE_READ) and not self.owns(session, entry):
            raise ForbiddenPageError(Scopes.USAGE_READ)
        return self.render(request, "request_detail.html", session=session, entry=entry)

    @staticmethod
    def owns(session: WebSession, entry: RequestLogEntry) -> bool:
        """Whether the entry belongs to the session's own principal."""
        principal = session.principal
        return (
            entry.principal_issuer == principal.issuer
            and entry.principal_subject == principal.subject
            and entry.principal_type == principal.principal_type
        )

    async def playground(self, request: Request) -> Response:
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path=request.url.path
        )
        return self.playground_page(request, session)

    async def playground_chat(self, request: Request) -> Response:
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path="/playground"
        )
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        submitted = PlaygroundForm(
            message=(self.form_value(form, "message") or "").strip(),
            model=(self.form_value(form, "model") or "").strip(),
        )
        if not submitted.message:
            return self.playground_page(
                request,
                session,
                form=submitted,
                error=PageError(code="invalid_request", message="The message is required."),
            )
        chat_request = ChatRequest(
            messages=(
                Message(
                    role="user",
                    content=(TextPart(text=submitted.message),),
                ),
            ),
            model=submitted.model or None,
            max_output_tokens=self.PLAYGROUND_MAX_OUTPUT_TOKENS,
        )
        try:
            response = await self._service.complete(
                chat_request,
                trace_id=request.headers.get("x-request-id", ""),
                principal=session.principal,
            )
        except AgentplaneError as exc:
            return self.playground_page(
                request,
                session,
                form=submitted,
                error=PageError(code=exc.code, message=str(exc)),
            )
        return self.playground_page(request, session, form=submitted, response=response)

    def model_picker(self) -> ModelPickerView:
        """The catalog as the grouped dropdown and its parameter cards."""
        return ModelPickerView.of(self._service.list_models().models)

    def playground_page(
        self,
        request: Request,
        session: WebSession,
        *,
        form: PlaygroundForm | None = None,
        response: ChatResponse | None = None,
        error: PageError | None = None,
    ) -> Response:
        return self.render(
            request,
            "playground.html",
            session=session,
            picker=self.model_picker(),
            form=form or PlaygroundForm(),
            response=response,
            error=error,
        )

    # ---- simulated playground ----------------------------------------------

    async def playground_simulate(self, request: Request) -> Response:
        """The simulation form; no provider, storage or accounting is touched."""
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path=request.url.path
        )
        return self.playground_simulate_page(request, session)

    async def playground_simulate_chat(self, request: Request) -> Response:
        """Run one built-in script through ``PlaygroundTurn``, render and maybe store it.

        This is an explicit simulation: the scripted client is the only model,
        so no supplier is reached and no usage, quota or audit row is written.
        The run is stored as a ``simulate`` session of the caller (the owner
        comes from the verified principal, never the form) unless the form's
        "do not save" box is checked; a replay posts here again and therefore
        starts a new session instead of touching the old one.
        """
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path="/playground/simulate"
        )
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        echo = PlaygroundSimulationForm.model_validate(
            {
                "message": self.form_value(form, "message") or "",
                "script": self.form_value(form, "script") or PlaygroundScript.ANSWER.value,
                "discard": self.form_value(form, "discard") or "",
            }
        )
        try:
            submitted = PlaygroundSimulationRequest.from_form(echo)
        except ValidationError:
            return self.playground_simulate_page(
                request,
                session,
                form=echo,
                error=PageError(
                    code="invalid_request",
                    message=self.translate(
                        request, "Enter a message and choose one of the demo scripts."
                    ),
                ),
            )
        translations = self._i18n.translations(self.language_tag(request))
        text = PlaygroundScriptText.of(translations.gettext)
        turn = PlaygroundTurn(submitted.script.events(text))
        result = turn.run(submitted.user_message)
        session_id = ""
        error: PageError | None = None
        if submitted.save:
            session_id, error = await self.save_simulation(session.principal, submitted, result)
        return self.playground_simulate_page(
            request,
            session,
            form=echo,
            simulation=PlaygroundSimulationView.of(
                submitted.script,
                submitted.message,
                result,
                session_id=session_id,
            ),
            error=error,
        )

    async def save_simulation(
        self,
        owner: PrincipalKey,
        submitted: PlaygroundSimulationRequest,
        result: PlaygroundTurnResult,
    ) -> tuple[str, PageError | None]:
        """Store one run as a ``simulate`` session; return its id and any error.

        Without configured storage there is nothing to write to, so the run
        is simply reported as not saved. A storage failure keeps the rendered
        result on the page and reports the normalized error beside it.
        """
        service = self._playground
        if service is None:
            return "", None
        try:
            appended = await service.record_run(
                owner,
                PlaygroundSessionCreate(
                    model=submitted.script.model_id,
                    mode=PlaygroundSessionMode.SIMULATE,
                ),
                PlaygroundRunRecord.drafts(
                    script=submitted.script.model_id,
                    message=submitted.message,
                    result=result,
                ),
            )
        except AgentplaneError as exc:
            return "", PageError(code=exc.code, message=str(exc))
        return appended.session.id, None

    def playground_simulate_page(
        self,
        request: Request,
        session: WebSession,
        *,
        form: PlaygroundSimulationForm | None = None,
        simulation: PlaygroundSimulationView | None = None,
        error: PageError | None = None,
    ) -> Response:
        return self.render(
            request,
            "playground_simulate.html",
            session=session,
            scripts=tuple(PlaygroundScript),
            form=form or PlaygroundSimulationForm(),
            simulation=simulation,
            error=error,
            can_save=self._playground is not None,
        )

    # ---- stored playground sessions ----------------------------------------

    async def playground_sessions(self, request: Request) -> Response:
        """The caller's own stored sessions, newest activity first."""
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path=request.url.path
        )
        service = self.require_playground()
        values = self.query_values(request, self.PLAYGROUND_FILTERS)
        defaults = PlaygroundSessionQuery()
        try:
            query = PlaygroundSessionQuery.model_validate(
                {
                    "limit": values.get("limit", defaults.limit),
                    "offset": values.get("offset", defaults.offset),
                    "include_archived": values.get("archived", "") in ("1", "true", "on"),
                    "mode": values.get("mode") or None,
                }
            )
        except ValidationError:
            query = PlaygroundSessionQuery()
        listing = await service.list(session.principal, query)
        return self.render(
            request,
            "playground_sessions.html",
            session=session,
            listing=listing,
            filters=query,
            pagination=Pagination.for_offset(
                limit=query.limit,
                offset=query.offset,
                total=listing.total,
                path="/playground/sessions",
                include_archived=query.include_archived,
                mode="" if query.mode is None else query.mode.value,
            ),
            picker=self.model_picker(),
        )

    async def playground_session_create(self, request: Request) -> Response:
        """Start one session from the listing form; the owner is the caller."""
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path="/playground/sessions"
        )
        await self.require_csrf(request, session)
        form = await request.form()
        try:
            data = PlaygroundSessionCreate(
                title=self.form_value(form, "title") or "",
                model=self.form_value(form, "model") or "",
            )
        except ValidationError:
            return self.error_page(
                request,
                status=422,
                code="invalid_request",
                message=self.translate(request, "The session title is too long."),
                session=session,
                action_href="/playground/sessions",
                action_label=self.translate(request, "Back to the sessions"),
            )
        created = await self.require_playground().create(session.principal, data)
        return RedirectResponse(f"/playground/sessions/{created.id}", status_code=303)

    async def playground_session(self, request: Request, session_id: str) -> Response:
        """One owner session with its transcript and composer."""
        session = self.require_scope(
            self.session(request), Scopes.CHAT_INVOKE, next_path=request.url.path
        )
        page = await self.require_playground().require_page(session_id, session.principal)
        return await self.playground_session_view(request, session, page, discover=True)

    async def playground_tools_view(
        self,
        session: WebSession,
        page: PlaygroundSessionPage,
        *,
        discover: bool = False,
    ) -> PlaygroundToolsView:
        """The MCP section of one page: registrations, selection, optional tools.

        Discovery is only attempted when the session enabled at least one
        server: an idle page never starts a subprocess, and an unreachable
        server degrades to a visible entry instead of an error page.
        """
        service = self._playground
        if service is None:
            return PlaygroundToolsView()
        selection = await service.session_tools(page.session.id, session.principal)
        catalog = (
            await service.tool_catalog(page.session.id, session.principal)
            if discover and selection.mcp_servers()
            else None
        )
        return PlaygroundToolsView.of(service.registered_servers(), selection, catalog)

    async def playground_skills_view(
        self,
        session: WebSession,
        page: PlaygroundSessionPage,
    ) -> PlaygroundSkillsView:
        """The skills section of one page: the catalog and the session selection."""
        service = self._playground
        if service is None:
            return PlaygroundSkillsView()
        selection = await service.session_tools(page.session.id, session.principal)
        return PlaygroundSkillsView.of(service.skills, selection)

    async def playground_session_view(
        self,
        request: Request,
        session: WebSession,
        page: PlaygroundSessionPage,
        *,
        form: PlaygroundForm | None = None,
        error: PageError | None = None,
        status: int = 200,
        discover: bool = False,
    ) -> Response:
        composer = form or PlaygroundForm()
        picker = self.model_picker()
        selected_model = composer.model or page.session.model
        effective = picker.option(selected_model) if selected_model else picker.default_option()
        tool_results = [
            part
            for message in page.messages
            for part in message.parts
            if isinstance(part, assist.ToolResultPart)
        ]
        tools = await self.playground_tools_view(session, page, discover=discover)
        skills = await self.playground_skills_view(session, page)
        next_steps = await PlaygroundNextSteps.derive(
            messages=page.messages,
            catalog=self.require_playground().skills,
            enabled_skill_ids=skills.enabled_ids,
            has_tools=tools.selected_count > 0,
            failed=error is not None,
            submittable=(
                not page.session.archived and page.session.mode is PlaygroundSessionMode.CHAT
            ),
        )
        return self.render(
            request,
            "playground_session.html",
            status=status,
            session=session,
            page=page,
            messages=PlaygroundStoredMessageView.thread(page.messages),
            picker=picker,
            selected_model=selected_model,
            media=PlaygroundMediaCapability.of(effective, uploads_enabled=self.uploads_enabled()),
            efforts=ReasoningEffortOption.options(),
            form=composer,
            replay=PlaygroundReplayView.of(page),
            error=error,
            notice=PlaygroundNotice.parse(request.query_params.get("notice")),
            boundaries=PlaygroundBoundaryOption.options(page.messages),
            last_pinned=next(
                (message.id for message in reversed(page.messages) if message.pinned), ""
            ),
            summarized_seq=next(
                (
                    message.seq
                    for message in page.messages
                    if message.id == page.session.summarized_through
                ),
                None,
            ),
            tool_result_count=len(tool_results),
            elided_count=sum(1 for part in tool_results if PlaygroundElision.is_elided(part)),
            discard_modes=tuple(PlaygroundDiscardMode),
            discard_keep_default=AsyncPlaygroundService.DEFAULT_KEEP_TOOL_RESULTS,
            tools=tools,
            skills=skills,
            next_steps=next_steps,
        )

    def uploads_enabled(self) -> bool:
        """Whether this deployment can store uploaded media."""
        return self._playground is not None and self._playground.media is not None

    async def playground_session_send(self, request: Request, session_id: str) -> Response:
        """Send one message through the chat service and append the whole turn."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        form = await request.form()
        echo = PlaygroundForm(
            message=self.form_value(form, "message") or "",
            model=self.form_value(form, "model") or "",
            reasoning_effort=self.form_value(form, "reasoning_effort") or "",
            image_url=self.form_value(form, "image_url") or "",
            image_alt=self.form_value(form, "image_alt") or "",
            image_detail=self.form_value(form, "image_detail") or "",
        )
        service = self.require_playground()
        try:
            submitted = PlaygroundSendForm.from_form(echo)
        except ValidationError as exc:
            page = await service.require_page(session_id, session.principal)
            locations = {tuple(error.get("loc", ())) for error in exc.errors()}
            effort_invalid = ("reasoning_effort",) in locations
            if any(location[:1] == ("media",) for location in locations):
                message = "Enter an http(s) image URL with an alt text, or leave the image empty."
            elif effort_invalid:
                message = "Choose one of the offered reasoning efforts."
            else:
                message = "Enter a message to send."
            return await self.playground_session_view(
                request,
                session,
                page,
                form=echo,
                error=PageError(
                    code="invalid_request",
                    message=self.translate(request, message),
                ),
            )
        upload = form.get("image_file")
        upload_file = upload if isinstance(upload, UploadFile) else None
        has_upload = upload_file is not None and bool(upload_file.filename)
        page = await service.require_page(session_id, session.principal)
        picker = self.model_picker()
        selected = submitted.model or page.session.model
        effective = picker.option(selected) if selected else picker.default_option()
        capability = PlaygroundMediaCapability.of(effective, uploads_enabled=self.uploads_enabled())
        if submitted.media is not None and not capability.supports_url:
            return await self.playground_session_view(
                request,
                session,
                page,
                status=422,
                form=echo,
                error=PageError(code="invalid_request", message=capability.url_reason),
            )
        if has_upload and not capability.supports_upload:
            return await self.playground_session_view(
                request,
                session,
                page,
                status=422,
                form=echo,
                error=PageError(code="invalid_request", message=capability.upload_reason),
            )
        if has_upload and submitted.media is not None:
            return await self.playground_session_view(
                request,
                session,
                page,
                form=echo,
                error=PageError(
                    code="invalid_request",
                    message="Attach either an image URL or an uploaded image, not both.",
                ),
            )
        media = submitted.media
        attached: PlaygroundMediaRef | None = None
        if has_upload:
            assert upload_file is not None
            payload = await upload_file.read(MediaLimits.IMAGE_MAX_BYTES + 1)
            try:
                typed_upload = PlaygroundUpload(
                    payload=payload,
                    alt=echo.image_alt,
                    detail=echo.image_detail or "auto",  # type: ignore[arg-type]
                )
            except ValidationError as exc:
                locations = {tuple(error.get("loc", ())) for error in exc.errors()}
                upload_message = (
                    "Enter an alt text for the uploaded image."
                    if ("alt",) in locations
                    else "The uploaded file is not a supported image within the size limit."
                )
                return await self.playground_session_view(
                    request,
                    session,
                    page,
                    form=echo,
                    error=PageError(
                        code="invalid_request",
                        message=self.translate(request, upload_message),
                    ),
                )
            attached = await service.attach(session_id, session.principal, typed_upload)
            media = attached
        try:
            turns = self._turns
            if turns is None:
                await service.send(
                    session_id,
                    session.principal,
                    submitted.message,
                    media=media,
                    model=submitted.model or None,
                    reasoning_effort=submitted.reasoning_effort,
                    scopes=session.scopes,
                )
            else:
                handle = await turns.start(
                    session_id,
                    session.principal,
                    submitted.message,
                    media=media,
                    model=submitted.model or None,
                    reasoning_effort=submitted.reasoning_effort,
                    scopes=session.scopes,
                )
                # Observe the detached task: a disconnect cancels this await
                # (shielded), never the turn itself.
                result = await handle.wait()
                if result.error is not None:
                    raise result.error
        except Exception as exc:
            if attached is not None:
                await service.delete_attachment(session_id, attached.reference, session.principal)
            if not isinstance(exc, AgentplaneError):
                raise
            if isinstance(exc, NotFound):
                raise
            page = await service.require_page(session_id, session.principal)
            return await self.playground_session_view(
                request,
                session,
                page,
                form=echo,
                error=PageError(code=exc.code, message=str(exc)),
                status=status_for(exc),
            )
        return RedirectResponse(f"/playground/sessions/{session_id}", status_code=303)

    async def playground_turn_events(
        self,
        request: Request,
        session_id: str,
        turn_id: str,
    ) -> Response:
        """The resumable SSE stream of one owner turn.

        ``Last-Event-ID`` (or ``last_event_id``) is the last seq the client
        already has: stored events after it are replayed first, then the turn
        is tailed live until it is terminal and fully sent. Several clients may
        subscribe to one turn; each has its own position.
        """
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_playground().require_page(session_id, session.principal)
        turns = self.require_turns()
        record = await self.owned_turn(session_id, turn_id)
        stream = AsyncTurnEventStream(
            turns.store,
            record.turn_id,
            after=self.last_event_id(request),
            notifier=turns.notifier,
        )
        return StreamingResponse(
            stream.chunks(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def playground_turn_cancel(
        self,
        request: Request,
        session_id: str,
        turn_id: str,
    ) -> Response:
        """Cancel one owner turn explicitly; the stored events are kept."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        await self.require_playground().require_page(session_id, session.principal)
        turns = self.require_turns()
        record = await self.owned_turn(session_id, turn_id)
        await turns.cancel(record.turn_id)
        return RedirectResponse(f"/playground/sessions/{session_id}", status_code=303)

    async def owned_turn(self, session_id: str, turn_id: str) -> assist.TurnRecord:
        """One turn of this owner session; a foreign or unknown id is 404.

        The session is already checked by the caller, so a turn whose stored
        session differs is indistinguishable from a missing one -- a turn id is
        not an existence oracle across sessions.
        """
        try:
            parsed = UUID(turn_id)
        except ValueError:
            raise NotFound(
                "playground turn does not exist",
                details={"turn_id": turn_id},
            ) from None
        record = await self.require_turns().store.record(parsed)
        if record is None or str(record.session_id) != session_id:
            raise NotFound("playground turn does not exist", details={"turn_id": turn_id})
        return record

    @staticmethod
    def last_event_id(request: Request) -> int:
        """The client's resume point: SSE header, query fallback, or 0."""
        raw = (
            request.headers.get("last-event-id") or request.query_params.get("last_event_id") or "0"
        )
        try:
            value = int(raw)
        except ValueError:
            return 0
        return max(value, 0)

    async def playground_session_title(self, request: Request, session_id: str) -> Response:
        """Rename one owner session; generation never replaces it again."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        form = await request.form()
        try:
            update = PlaygroundTitleUpdate(title=self.form_value(form, "title") or "")
        except ValidationError:
            page = await self.require_playground().require_page(session_id, session.principal)
            return await self.playground_session_view(
                request,
                session,
                page,
                error=PageError(
                    code="invalid_request",
                    message=self.translate(request, "Enter a title of at most 200 characters."),
                ),
            )
        try:
            await self.require_playground().rename(session_id, session.principal, update)
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.TITLE_UPDATED)

    async def playground_session_tools(self, request: Request, session_id: str) -> Response:
        """Save which MCP servers this session enables (checkbox form)."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        form = await request.form()
        servers = tuple(
            value for value in form.getlist("server") if isinstance(value, str) and value
        )
        try:
            await self.require_playground().update_session_tools(
                session_id, session.principal, servers
            )
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.TOOLS_UPDATED)

    async def playground_session_skills(self, request: Request, session_id: str) -> Response:
        """Save which catalog skills this session enables (checkbox form)."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        form = await request.form()
        skill_ids = tuple(
            value for value in form.getlist("skill") if isinstance(value, str) and value
        )
        try:
            await self.require_playground().update_session_skills(
                session_id, session.principal, skill_ids
            )
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.SKILLS_UPDATED)

    async def playground_skill_run(
        self,
        request: Request,
        session_id: str,
        skill_id: str,
    ) -> Response:
        """Run one enabled skill and store its validated answer."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        service = self.require_playground()
        form = await request.form()
        try:
            run = SkillRunRequest(
                skill_id=skill_id,
                input=self.form_value(form, "input") or "",
            )
        except ValidationError:
            page = await service.require_page(session_id, session.principal)
            return await self.playground_session_view(
                request,
                session,
                page,
                error=PageError(
                    code="invalid_request",
                    message=self.translate(
                        request,
                        "Enter a shorter request for the skill.",
                    ),
                ),
            )
        try:
            await service.run_skill(
                session_id,
                session.principal,
                run,
                scopes=session.scopes,
            )
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.SKILL_RAN)

    async def playground_session_archive(self, request: Request, session_id: str) -> Response:
        """Archive one owner session; it becomes read-only."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        await self.require_playground().archive(session_id, session.principal)
        return RedirectResponse(f"/playground/sessions/{session_id}", status_code=303)

    async def playground_session_delete(self, request: Request, session_id: str) -> Response:
        """Delete one owner session and every message of it."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path="/playground/sessions",
        )
        await self.require_csrf(request, session)
        await self.require_playground().delete(session_id, session.principal)
        return RedirectResponse("/playground/sessions", status_code=303)

    # ---- context operations ------------------------------------------------

    def playground_redirect(
        self,
        session_id: str,
        notice: PlaygroundNotice,
    ) -> RedirectResponse:
        """Back to the owner's session page with the one-line result code."""
        return RedirectResponse(
            f"/playground/sessions/{session_id}?notice={notice.value}",
            status_code=303,
        )

    async def playground_failure(
        self,
        request: Request,
        session: WebSession,
        session_id: str,
        exc: AgentplaneError,
    ) -> Response:
        """Render the session page with a typed error, or re-raise a 404.

        A foreign session stays indistinguishable from a missing one: the
        normalized ``NotFound`` reaches the error handler instead of the page.
        """
        if isinstance(exc, NotFound):
            raise exc
        page = await self.require_playground().require_page(session_id, session.principal)
        return await self.playground_session_view(
            request,
            session,
            page,
            error=PageError(code=exc.code, message=str(exc)),
            status=status_for(exc),
        )

    async def playground_message_pin(
        self,
        request: Request,
        session_id: str,
        message_id: str,
    ) -> Response:
        """Pin one owner message: the context budget then never trims it."""
        return await self.pin_message(request, session_id, message_id, pinned=True)

    async def playground_message_unpin(
        self,
        request: Request,
        session_id: str,
        message_id: str,
    ) -> Response:
        """Unpin one owner message; it is budgeted like any other again."""
        return await self.pin_message(request, session_id, message_id, pinned=False)

    async def pin_message(
        self,
        request: Request,
        session_id: str,
        message_id: str,
        *,
        pinned: bool,
    ) -> Response:
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        try:
            await self.require_playground().set_pinned(
                session_id, session.principal, message_id, pinned
            )
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        notice = PlaygroundNotice.PINNED if pinned else PlaygroundNotice.UNPINNED
        return self.playground_redirect(session_id, notice)

    async def playground_tool_results_discard(
        self,
        request: Request,
        session_id: str,
    ) -> Response:
        """Omit old tool-result bodies (all but the newest N, or a range)."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        form = await request.form()
        try:
            discard = PlaygroundToolResultDiscard.model_validate(
                {
                    "mode": self.form_value(form, "mode") or PlaygroundDiscardMode.RECENT.value,
                    "keep_recent": self.form_value(form, "keep_recent")
                    or str(AsyncPlaygroundService.DEFAULT_KEEP_TOOL_RESULTS),
                    "from_seq": self.form_value(form, "from_seq") or None,
                    "to_seq": self.form_value(form, "to_seq") or None,
                }
            )
        except ValidationError:
            page = await self.require_playground().require_page(session_id, session.principal)
            return await self.playground_session_view(
                request,
                session,
                page,
                error=PageError(
                    code="invalid_request",
                    message=self.translate(
                        request,
                        "Enter a valid range: the first sequence must not exceed the last.",
                    ),
                ),
            )
        try:
            await self.require_playground().discard_tool_results(
                session_id, session.principal, discard
            )
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.DISCARDED)

    async def playground_tool_results_restore(
        self,
        request: Request,
        session_id: str,
    ) -> Response:
        """Restore every omitted tool result of the session from its record."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        try:
            await self.require_playground().restore_tool_results(session_id, session.principal)
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.RESTORED)

    async def playground_session_compress(
        self,
        request: Request,
        session_id: str,
    ) -> Response:
        """Fold the prefix before a boundary into the session summary."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        form = await request.form()
        try:
            compression = PlaygroundCompression(boundary=self.form_value(form, "boundary"))
        except ValidationError:
            page = await self.require_playground().require_page(session_id, session.principal)
            return await self.playground_session_view(
                request,
                session,
                page,
                error=PageError(
                    code="invalid_request",
                    message=self.translate(request, "Choose a boundary to compress up to."),
                ),
            )
        try:
            await self.require_playground().compress(session_id, session.principal, compression)
        except AgentplaneError as exc:
            return await self.playground_failure(request, session, session_id, exc)
        return self.playground_redirect(session_id, PlaygroundNotice.COMPRESSED)

    async def playground_attachment(
        self,
        request: Request,
        session_id: str,
        attachment_id: str,
    ) -> Response:
        """Serve one attachment of an owner session; 404, never 500, when gone."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        service = self.require_playground()
        row = await service.attachment(session_id, attachment_id, session.principal)
        payload = None if row is None else await service.attachment_payload(row)
        if row is None or payload is None:
            return Response(
                content=self.translate(request, "The attachment is no longer available."),
                status_code=404,
                media_type="text/plain",
            )
        return Response(
            content=payload,
            media_type=row.mime,
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    async def playground_attachment_delete(
        self,
        request: Request,
        session_id: str,
        attachment_id: str,
    ) -> Response:
        """Delete one attachment; the message part that referenced it stays."""
        session = self.require_scope(
            self.session(request),
            Scopes.CHAT_INVOKE,
            next_path=f"/playground/sessions/{session_id}",
        )
        await self.require_csrf(request, session)
        await self.require_playground().delete_attachment(
            session_id, attachment_id, session.principal
        )
        return RedirectResponse(f"/playground/sessions/{session_id}", status_code=303)

    async def require_csrf(self, request: Request, session: WebSession) -> None:
        """Check the session-bound CSRF token of one state-changing request."""
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )

    # ---- administration ----------------------------------------------------

    async def admin(self, request: Request) -> Response:
        session = self.require_any_scope(
            self.session(request), self.ADMIN_SCOPES, next_path=request.url.path
        )
        sections: list[AdminSection] = []
        if session.has_scope(Scopes.USAGE_READ):
            sections.append(
                AdminSection(
                    title="Usage",
                    description="Requests, tokens, cost and latency over time.",
                    href="/admin/usage",
                )
            )
        if session.has_scope(Scopes.PROVIDERS_READ):
            sections.append(
                AdminSection(
                    title="Provider accounts",
                    description="Registered provider endpoints, fingerprints and key versions.",
                    href="/admin/providers",
                )
            )
        sections.append(
            AdminSection(
                title="Permissions",
                description="What this application can be asked to do, and who should hold it.",
                href="/admin/permissions",
            )
        )
        return self.render(
            request,
            "admin.html",
            session=session,
            sections=sections,
            mcp_servers=self._config.playground_mcp_servers.servers,
            skills=self._config.playground_skills.specs,
        )

    async def admin_usage(self, request: Request) -> Response:
        """The usage aggregate: buckets, totals, charts and per-model/status tables."""
        session = self.require_scope(
            self.session(request), Scopes.USAGE_READ, next_path=request.url.path
        )
        repository = self.require_usage()
        query = UsageBucketQuery.from_protocol_data(self.query_values(request, self.USAGE_FILTERS))
        series = await repository.usage_series(query, now=self._clock.now())
        health = await repository.provider_health(
            ProviderHealthQuery(since=query.since, until=query.until),
            now=self._clock.now(),
        )
        return self.render(
            request,
            "admin_usage.html",
            session=session,
            series=series,
            filters=query,
            charts=UsageCharts.of(series),
            provider_health=health,
        )

    async def admin_providers(self, request: Request) -> Response:
        session = self.require_scope(
            self.session(request), Scopes.PROVIDERS_READ, next_path=request.url.path
        )
        if self._catalog is None:
            raise ServiceUnavailable("operational storage is not configured")
        accounts = await self._catalog.list_provider_accounts(limit=50, offset=0)
        return self.render(
            request,
            "admin_providers.html",
            session=session,
            accounts=accounts,
        )

    async def admin_permissions(self, request: Request) -> Response:
        """The human-readable half of the permission declaration.

        The page and the manifest are generated from one scope vocabulary: the
        rows are ``PermissionCatalogue.rows`` over the mounted action specs and
        every row's prose is the declaration's, so an action cannot appear here
        under an undeclared scope. Access follows the rest of ``/admin``: a
        signed-in caller holding any of ``ADMIN_SCOPES``; no separate
        ``*.permissions:read`` scope exists. It answers a person, reads no
        database and shows no secret; this application does not enumerate other
        applications of the deployment itself.
        """
        session = self.require_any_scope(
            self.session(request), self.ADMIN_SCOPES, next_path=request.url.path
        )
        related: dict[str, str] = {}
        issuer = self._config.identity_oauth_issuer
        if issuer:
            related["Issuer"] = issuer
        related["Sign-in"] = self._local_login_path or "/login"
        return self.render(
            request,
            "admin_permissions.html",
            session=session,
            rows=PermissionCatalogue.rows(self._action_specs),
            application={
                "id": Scopes.APP_ID,
                "purpose": (
                    "A provider-neutral LLM access center: chat, embeddings and a model "
                    "catalog with usage accounting, quota and governed retention, for the "
                    "principals this deployment authenticates. It only counts what it "
                    "serves and never decides who a caller is."
                ),
                "base": self._config.public_base_url or "",
                "scopes": len(Scopes.ALL),
            },
            related=related,
            other_apps=None,
        )

    async def admin_content_lookup(self, request: Request, request_id: int) -> Response:
        """Turn the id form into the canonical ``/admin/content/{id}`` path."""
        self.require_scope(self.session(request), Scopes.CONTENT_READ, next_path="/admin/content")
        return RedirectResponse(f"/admin/content/{request_id}", status_code=303)

    async def admin_content(
        self,
        request: Request,
        request_id: int,
        principal_issuer: str | None = None,
        principal_subject: str | None = None,
    ) -> Response:
        """A step-up, audited content read reusing the REST action and repository.

        The optional principal halves narrow the read exactly like the REST
        query; naming another principal needs ``llm.content:admin`` and is
        enforced by the action itself.
        """
        session = self.require_scope(
            self.session(request),
            Scopes.CONTENT_READ,
            next_path=f"/admin/content/{request_id}",
        )
        if not session.is_fresh(self._clock.now(), self._config.web_step_up_seconds):
            raise StepUpRequiredError(next_path=f"/admin/content/{request_id}")
        context = ActionContext(
            input=ContentReadInput(
                request_id=request_id,
                principal_issuer=principal_issuer,
                principal_subject=principal_subject,
            ),
            identity=session.to_principal(),
            trace_id=request.headers.get("x-request-id", ""),
        )
        content = await self._read_content.run(context)
        return self.render(
            request,
            "admin_content.html",
            session=session,
            content=content,
        )

    # ---- rendering ---------------------------------------------------------

    def render(
        self,
        request: Request,
        template: str,
        *,
        status: int = 200,
        session: WebSession | None = None,
        error: PageError | None = None,
        action_href: str | None = None,
        action_label: str | None = None,
        path: str | None = None,
        **context: Any,
    ) -> Response:
        """Render one real template with the language of this request."""
        tag = self.language_tag(request)
        attributes = self._i18n.html(tag)
        page = self._templates.render(
            tag,
            template,
            status=status,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": self.content_security_policy(),
            },
            app_name=self._config.name,
            lang=attributes["lang"],
            direction=attributes["dir"],
            languages=self._i18n.languages(),
            session=session,
            csrf_token=session.csrf_token if session is not None else "",
            path=path or request.url.path,
            static_prefix=self.STATIC_PREFIX,
            webui_base=self.webui_base,
            admin_scopes=self.ADMIN_SCOPES,
            error=error,
            action_href=action_href,
            action_label=action_label,
            **context,
        )
        return HTMLResponse(
            page.body,
            status_code=page.status,
            headers=dict(page.headers),
            media_type=page.content_type,
        )

    def error_page(
        self,
        request: Request,
        *,
        status: int,
        code: str,
        message: str,
        session: WebSession | None = None,
        action_href: str | None = None,
        action_label: str | None = None,
    ) -> Response:
        return self.render(
            request,
            "error.html",
            status=status,
            session=session if session is not None else self.session(request),
            code=code,
            message=message,
            action_href=action_href,
            action_label=action_label,
        )

    # ---- page-level handlers ----------------------------------------------

    async def login_required(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, LoginRequiredError)
        return RedirectResponse(
            f"/login?next={quote(exc.next_path, safe='')}",
            status_code=303,
        )

    async def forbidden(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, ForbiddenPageError)
        return self.error_page(
            request,
            status=403,
            code="forbidden",
            message=self.translate(
                request,
                "This page requires the scope: %(scope)s.",
                scope=exc.required,
            ),
        )

    async def step_up_required(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, StepUpRequiredError)
        return self.error_page(
            request,
            status=403,
            code="step_up_required",
            message=self.translate(request, "Step-up authentication is required for this page."),
            action_href=f"/login?max_age=0&next={quote(exc.next_path, safe='')}",
            action_label=self.translate(request, "Sign in again"),
        )

    async def csrf_rejected(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, CsrfRejectedError)
        return self.error_page(
            request,
            status=403,
            code="csrf_rejected",
            message=self.translate(
                request,
                "The form token is missing or does not match this session.",
            ),
        )

    async def identity_error(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, IdentityError)
        logger.warning("web login failed: %s", exc)
        return self.error_page(
            request,
            status=502,
            code="identity_error",
            message=self.translate(request, "The identity provider could not complete the login."),
        )

    async def agentplane_error(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, AgentplaneError)
        return self.error_page(
            request,
            status=status_for(exc),
            code=exc.code,
            message=str(exc),
        )

    # ---- request helpers ---------------------------------------------------

    def session(self, request: Request) -> WebSession | None:
        """The signed-in session of this request, whichever system issued it.

        ``agentplane`` mode keeps its own HMAC-signed cookie; a local
        deployment's browser cookie is verified asynchronously by the local
        gate and already published on the request by the time a page runs. The
        two formats cannot verify as each other, so trying both is not a
        fallback in the security sense -- it is one deployment accepting the
        one cookie its selected identity system is able to issue.
        """
        session = self._session_codec.verify(request.cookies.get(self._session_cookie.name))
        if session is not None:
            return session
        if self._local_session is not None:
            return self._local_session.read(request)
        return None

    def language_tag(self, request: Request) -> str:
        return self._i18n.resolve(
            cookie=request.cookies.get(WebI18n.LANGUAGE_COOKIE),
            accept_language=request.headers.get("accept-language"),
        )

    def translate(self, request: Request, msgid: str, **params: Any) -> str:
        """Translate one interface string into the request's language."""
        text = self._i18n.translations(self.language_tag(request)).gettext(msgid)
        return text % params if params else text

    def require_usage(self) -> AsyncUsageRepository:
        """The usage repository, or the normalized 503 when storage is absent."""
        if self._usage is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._usage

    def require_playground(self) -> AsyncPlaygroundService:
        """The Playground service, or the normalized 503 when storage is absent."""
        if self._playground is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._playground

    def require_turns(self) -> AsyncPlaygroundTurnExecutor:
        """The resumable-turn executor, or the normalized 503 without storage."""
        if self._turns is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._turns

    @staticmethod
    def query_values(request: Request, names: tuple[str, ...]) -> dict[str, str]:
        """The non-empty query parameters among *names*, as raw strings."""
        return {
            name: request.query_params[name] for name in names if request.query_params.get(name)
        }

    def require_session(self, session: WebSession | None, *, next_path: str) -> WebSession:
        if session is None:
            raise LoginRequiredError(next_path)
        return session

    def require_scope(
        self,
        session: WebSession | None,
        scope: str,
        *,
        next_path: str,
    ) -> WebSession:
        resolved = self.require_session(session, next_path=next_path)
        if not resolved.has_scope(scope):
            raise ForbiddenPageError(scope)
        return resolved

    def require_any_scope(
        self,
        session: WebSession | None,
        scopes: frozenset[str],
        *,
        next_path: str,
    ) -> WebSession:
        resolved = self.require_session(session, next_path=next_path)
        if not resolved.has_any_scope(scopes):
            raise ForbiddenPageError(" | ".join(sorted(scopes)))
        return resolved

    def cookie(self, name: str, value: str, *, max_age: int, http_only: bool = True) -> str:
        parts = [f"{name}={value}", "Path=/", "SameSite=Lax", f"Max-Age={max_age}"]
        if http_only:
            parts.append("HttpOnly")
        if self._secure:
            parts.append("Secure")
        return "; ".join(parts)

    def clear_cookie(self, name: str) -> str:
        return self.cookie(name, "", max_age=0)

    @staticmethod
    def form_value(form: Any, name: str) -> str | None:
        value = form.get(name)
        return None if value is None else str(value)

    @staticmethod
    def safe_next(value: str | None) -> str:
        """Only a local absolute path is a valid post-login target."""
        if (
            not value
            or not value.startswith("/")
            or value.startswith("//")
            or value.startswith("/\\")
        ):
            return "/"
        return value[:500]
