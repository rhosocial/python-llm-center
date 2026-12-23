# tests/test_playground_assist.py

"""Playground turns over the assist contracts, driven by the scripted model."""

from __future__ import annotations

import json

import pytest
from rhosocial.agentplane.assist import (
    CompletionRequest,
    ErrorRaised,
    Message,
    PartCreated,
    PartFinished,
    Role,
    ScriptedEvents,
    TextPart,
    ToolCall,
    ToolCallDisplay,
    ToolCallPart,
    ToolState,
    ToolStateChanged,
)

from rhosocial.llm_center.web import (
    PlaygroundToolState,
    PlaygroundTurn,
    PlaygroundTurnResult,
)

USER_MESSAGE = Message(
    role=Role.USER,
    parts=(TextPart(id="user-1", text="What is the weather in Paris?"),),
)


class Scripts:
    """The scripted model answers used by the tests."""

    @staticmethod
    def weather() -> ScriptedEvents:
        return ScriptedEvents(
            events=(
                PartCreated(part=TextPart(id="text-1", text="Checking the weather.")),
                PartCreated(
                    part=ToolCallPart(
                        id="tool-1",
                        call=ToolCall(
                            call_id="call-1",
                            name="weather",
                            arguments={"city": "Paris"},
                        ),
                    )
                ),
                ToolStateChanged(call_id="call-1", state=ToolState.RUNNING),
                ToolStateChanged(
                    call_id="call-1",
                    state=ToolState.COMPLETED,
                    display=ToolCallDisplay.for_call("weather", "Paris: 21 C, clear"),
                ),
                PartFinished(part_id="text-1"),
                PartCreated(part=TextPart(id="text-2", text="It is 21 C and clear in Paris.")),
            ),
            finish_reason="stop",
        )

    @staticmethod
    def running_tool() -> ScriptedEvents:
        return ScriptedEvents(
            events=(
                PartCreated(
                    part=ToolCallPart(
                        id="tool-1",
                        call=ToolCall(
                            call_id="call-1",
                            name="weather",
                            arguments={"city": "Paris"},
                        ),
                    )
                ),
                ToolStateChanged(call_id="call-1", state=ToolState.RUNNING),
            )
        )

    @staticmethod
    def error_event() -> ScriptedEvents:
        return ScriptedEvents(
            events=(
                PartCreated(part=TextPart(id="text-1", text="Trying.")),
                ErrorRaised(message="provider unavailable", code="upstream_unavailable"),
            ),
            finish_reason="error",
        )


def test_complete_turn_folds_text_and_tool_parts() -> None:
    result = PlaygroundTurn(Scripts.weather()).run(USER_MESSAGE)

    assert result.finish_reason == "stop"
    assert result.errors == ()
    assert result.text == "Checking the weather.It is 21 C and clear in Paris."
    assert [part.id for part in result.parts] == ["text-1", "tool-1", "text-2"]
    assert result.parts[0].finished is True
    tool_part = result.parts[1]
    assert isinstance(tool_part, ToolCallPart)
    assert tool_part.state is ToolState.COMPLETED


def test_tool_states_follow_the_state_machine() -> None:
    result = PlaygroundTurn(Scripts.weather()).run(USER_MESSAGE)

    assert result.tools == (
        PlaygroundToolState(
            call_id="call-1",
            name="weather",
            state=ToolState.COMPLETED,
            title="weather",
            preview="Paris: 21 C, clear",
        ),
    )


def test_running_tool_state_is_visible_before_completion() -> None:
    result = PlaygroundTurn(Scripts.running_tool()).run(USER_MESSAGE)

    assert len(result.tools) == 1
    assert result.tools[0].state is ToolState.RUNNING
    assert result.tools[0].title == ""


def test_request_is_recorded_by_the_scripted_client() -> None:
    turn = PlaygroundTurn(Scripts.weather())
    assert turn.remaining == 1

    turn.run(USER_MESSAGE)

    assert turn.remaining == 0
    assert turn.requests == (CompletionRequest(messages=(USER_MESSAGE,)),)


def test_error_script_surfaces_the_error_event() -> None:
    result = PlaygroundTurn(Scripts.error_event()).run(USER_MESSAGE)

    assert result.finish_reason == "error"
    assert result.errors == ("provider unavailable",)
    assert result.text == "Trying."


def test_raised_script_failure_becomes_an_error_result() -> None:
    turn = PlaygroundTurn(ValueError("script blew up"))

    result = turn.run(USER_MESSAGE)

    assert result.finish_reason == "error"
    assert result.errors == ("script blew up",)
    assert result.parts == ()
    assert len(turn.requests) == 1


def test_result_json_round_trip() -> None:
    result = PlaygroundTurn(Scripts.weather()).run(USER_MESSAGE)

    payload = json.loads(json.dumps(result.to_json()))

    assert PlaygroundTurnResult.from_json(payload) == result


def test_error_result_json_round_trip() -> None:
    result = PlaygroundTurn(Scripts.error_event()).run(USER_MESSAGE)

    assert PlaygroundTurnResult.from_json(result.to_json()) == result


def test_result_json_rejects_unknown_fields() -> None:
    payload = PlaygroundTurn(Scripts.weather()).run(USER_MESSAGE).to_json()
    payload["unexpected"] = True

    with pytest.raises(ValueError):
        PlaygroundTurnResult.from_json(payload)
