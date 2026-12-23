# src/rhosocial/llm_center/web/playground.py

"""Zero-cost playground turns over the agentplane assist contracts.

A playground turn simulates one assistant answer without a provider, without
a network call and without the center's database: ``ScriptedCompletionClient``
is the free model, answering from a script of typed assistant events, and the
same script is folded with ``AssistantReply`` so tool states and errors
survive into the typed result.

Trying it with the free scripted model::

    from rhosocial.agentplane.assist import (
        Message, PartCreated, Role, ScriptedEvents, TextPart, ToolCall,
        ToolCallDisplay, ToolCallPart, ToolState, ToolStateChanged,
    )
    from rhosocial.llm_center.web.playground import PlaygroundTurn

    script = ScriptedEvents(events=(
        PartCreated(part=TextPart(id="text-1", text="Checking the weather.")),
        PartCreated(part=ToolCallPart(
            id="tool-1",
            call=ToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"}),
        )),
        ToolStateChanged(call_id="call-1", state=ToolState.RUNNING),
        ToolStateChanged(
            call_id="call-1",
            state=ToolState.COMPLETED,
            display=ToolCallDisplay.for_call("weather", "Paris: 21 C, clear"),
        ),
    ))
    turn = PlaygroundTurn(script)
    result = turn.run(Message(
        role=Role.USER,
        parts=(TextPart(id="user-1", text="What is the weather in Paris?"),),
    ))
    result.text, result.tools, turn.requests

No real supplier is reached: the script is the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rhosocial.agentplane.assist import (
    AssistantReply,
    CompletionRequest,
    CompletionResult,
    Message,
    MessagePart,
    PartCreated,
    Role,
    ScriptedCompletionClient,
    ScriptedEntry,
    ScriptedEvents,
    TextPart,
    ToolCallPart,
    ToolState,
)

from ..contracts.playground import PlaygroundMessageDraft
from ..contracts.tokens import TokenEstimator

#: Envelope version of the playground result JSON.
PLAYGROUND_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PlaygroundToolState:
    """The final state of one tool call in a playground turn.

    It is a display-oriented projection of ``ToolCallPart``: the call key, the
    tool name, the state machine position and the optional one-line display.
    """

    call_id: str
    name: str
    state: ToolState
    title: str = ""
    preview: str = ""

    def __post_init__(self) -> None:
        if not self.call_id:
            raise ValueError("tool state needs a non-empty call_id")
        if not self.name:
            raise ValueError("tool state needs a non-empty name")
        if not isinstance(self.state, ToolState):
            raise ValueError(f"tool state must be a ToolState, got {self.state!r}")

    @classmethod
    def from_part(cls, part: ToolCallPart) -> PlaygroundToolState:
        """Project a folded tool call part onto its display state."""
        display = part.display
        return cls(
            call_id=part.call.call_id,
            name=part.call.name,
            state=part.state,
            title="" if display is None else display.title,
            preview="" if display is None else display.preview,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "state": self.state.value,
            "title": self.title,
            "preview": self.preview,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PlaygroundToolState:
        expected = {"call_id", "name", "state", "title", "preview"}
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ValueError(f"tool state JSON must have exactly the fields {sorted(expected)}")
        for field_name in ("call_id", "name", "state", "title", "preview"):
            if not isinstance(data[field_name], str):
                raise TypeError(f"tool state.{field_name} must be a string")
        return cls(
            call_id=data["call_id"],
            name=data["name"],
            state=ToolState(data["state"]),
            title=data["title"],
            preview=data["preview"],
        )


@dataclass(frozen=True)
class PlaygroundTurnResult:
    """The typed outcome of one playground turn.

    ``message`` carries the folded assistant parts, ``tools`` the final state
    of every tool call, ``errors`` what the reply fold reported (plus a
    scripted failure caught by the turn) and ``finish_reason`` the scripted
    completion's own reason.
    """

    message: Message
    tools: tuple[PlaygroundToolState, ...] = ()
    errors: tuple[str, ...] = ()
    finish_reason: str = "stop"

    def __post_init__(self) -> None:
        if not isinstance(self.message, Message):
            raise ValueError(f"turn result message must be a Message, got {self.message!r}")
        tools = tuple(self.tools)
        for tool in tools:
            if not isinstance(tool, PlaygroundToolState):
                raise ValueError(f"turn result tools must be PlaygroundToolState, got {tool!r}")
        object.__setattr__(self, "tools", tools)
        errors = tuple(self.errors)
        if any(not isinstance(error, str) for error in errors):
            raise ValueError("turn result errors must be strings")
        object.__setattr__(self, "errors", errors)
        if not self.finish_reason:
            raise ValueError("turn result needs a non-empty finish_reason")

    @property
    def parts(self) -> tuple[MessagePart, ...]:
        """The folded assistant parts, in creation order."""
        return self.message.parts

    @property
    def text(self) -> str:
        """The plain-text projection: text parts only, in order."""
        return "".join(part.text for part in self.parts if isinstance(part, TextPart))

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": PLAYGROUND_SCHEMA_VERSION,
            "message": self.message.to_json(),
            "tools": [tool.to_json() for tool in self.tools],
            "errors": list(self.errors),
            "finish_reason": self.finish_reason,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PlaygroundTurnResult:
        expected = {"schema_version", "message", "tools", "errors", "finish_reason"}
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ValueError(f"turn result JSON must have exactly the fields {sorted(expected)}")
        if data["schema_version"] != PLAYGROUND_SCHEMA_VERSION:
            raise ValueError(
                f"turn result schema_version must be {PLAYGROUND_SCHEMA_VERSION}, "
                f"got {data['schema_version']!r}"
            )
        tools = data["tools"]
        if not isinstance(tools, list):
            raise TypeError("turn result.tools must be a list")
        errors = data["errors"]
        if not isinstance(errors, list) or any(not isinstance(item, str) for item in errors):
            raise TypeError("turn result.errors must be a list of strings")
        finish_reason = data["finish_reason"]
        if not isinstance(finish_reason, str) or not finish_reason:
            raise ValueError("turn result.finish_reason must be a non-empty string")
        return cls(
            message=Message.from_json(data["message"]),
            tools=tuple(PlaygroundToolState.from_json(item) for item in tools),
            errors=tuple(errors),
            finish_reason=finish_reason,
        )


class PlaygroundTurn:
    """One zero-cost playground turn driven by a scripted model.

    ``script`` is any assist script entry: a ``ScriptedEvents`` turn (folded
    event by event), a plain ``CompletionResult`` or ``ScriptedErrorResult``
    (folded part by part), or an exception instance (reported as an error
    result instead of raised). The scripted client records every request it
    receives, so the consumed conversation stays inspectable.
    """

    def __init__(self, script: ScriptedEntry) -> None:
        self._script = script
        self._client = ScriptedCompletionClient([script])

    @property
    def requests(self) -> tuple[CompletionRequest, ...]:
        """Every completion request the scripted client received, in order."""
        return self._client.requests

    @property
    def remaining(self) -> int:
        """How many scripted answers are left."""
        return self._client.remaining

    def request(self, message: Message) -> CompletionRequest:
        """The provider-neutral request one turn sends for ``message``."""
        return CompletionRequest(messages=(message,))

    def fold(self, completion: CompletionResult) -> AssistantReply:
        """Fold the scripted answer into one assistant reply.

        An event script is replayed event by event so tool state changes and
        error events are kept; a plain result is folded part by part.
        """
        if isinstance(self._script, ScriptedEvents):
            return AssistantReply.fold(self._script.events)
        return AssistantReply.fold(PartCreated(part=part) for part in completion.message.parts)

    def run(self, message: Message) -> PlaygroundTurnResult:
        """Send one user message and return the typed turn result."""
        try:
            completion = self._client.complete(self.request(message))
        except Exception as exc:  # noqa: BLE001 - a playground reports, never crashes
            return PlaygroundTurnResult(
                message=Message(role=Role.ASSISTANT),
                errors=(str(exc) or type(exc).__name__,),
                finish_reason="error",
            )
        reply = self.fold(completion)
        return PlaygroundTurnResult(
            message=Message(role=Role.ASSISTANT, parts=reply.parts),
            tools=tuple(PlaygroundToolState.from_part(part) for part in reply.tools),
            errors=reply.errors,
            finish_reason=completion.finish_reason,
        )


class PlaygroundRunRecord:
    """Project one simulated run onto the stored Playground message drafts.

    A run becomes its own session: the user message, then the folded
    assistant message with the tool states the script produced. Errors have no
    part kind of their own in the assist contract, so each is stored as a
    trailing text part of the assistant message: the transcript keeps the
    exact text and the run stays self-describing. The script id is stored as
    the session model, which is what a replay reads back.
    """

    #: Part-id prefix of a stored error line.
    ERROR_ID_PREFIX = "run-error-"

    @classmethod
    def drafts(
        cls,
        *,
        script: str,
        message: str,
        result: PlaygroundTurnResult,
    ) -> tuple[PlaygroundMessageDraft, ...]:
        """The user and assistant drafts of one finished run."""
        parts: tuple[MessagePart, ...] = result.parts + tuple(
            TextPart(id=f"{cls.ERROR_ID_PREFIX}{index}", text=error)
            for index, error in enumerate(result.errors)
        )
        return (
            PlaygroundMessageDraft(
                role=Role.USER,
                parts=(TextPart(id="run-user", text=message),),
                token_count=TokenEstimator.from_chars(len(message)),
            ),
            PlaygroundMessageDraft(
                role=Role.ASSISTANT,
                parts=parts,
                model=script,
            ),
        )
