# src/rhosocial/llm_center/web/next_steps.py

"""Deterministic next-step chips of the Playground session page.

The command directory maps the skills a session enabled onto assist
``CommandSpec`` declarations -- identity, label key and scope only, never the
skill's prompt template. A fixed rule catalogue names the follow-ups a reader
may want, and assist's ``DeterministicNextStepProvider`` decides which of them
apply to the session facts: a rule fires only when its command is declared and
enabled, and only after a successful answer. No model is called, so the same
page always renders the same chips.

The chips are a view, not a write: each one is a small form that posts its
prompt to the existing send route, so a click is an ordinary user message with
the prompt visible in the transcript. Nothing is sent automatically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from pydantic import BaseModel, ConfigDict
from rhosocial.agentplane.assist import (
    CommandRegistry,
    CommandSpec,
    DeterministicNextStepProvider,
    MessagePart,
    NextStepContext,
    NextStepRule,
    NextStepSet,
    NextStepTrigger,
    Role,
    TextPart,
    ToolCallPart,
    ToolState,
)

from ..contracts.playground import PlaygroundMessage
from ..contracts.skills import SkillCatalog
from .playground import PlaygroundRunRecord


class PlaygroundAnswerState:
    """Whether one stored transcript ends in a successful assistant answer.

    The page has three failure shapes and each is read from stored data: a
    failed live turn appends nothing, so the last message stays the user's; a
    recorded simulation stores its error lines as trailing text parts; and an
    answer whose tool call never finished is not a completed turn. The page
    error of a failed POST is a separate fact the caller passes in, because it
    is rendered, never stored.
    """

    @classmethod
    def last_turn_succeeded(cls, messages: Sequence[PlaygroundMessage]) -> bool:
        """Whether the transcript's last message is a finished assistant answer."""
        if not messages:
            return False
        last = messages[-1]
        if last.role is not Role.ASSISTANT:
            return False
        if any(cls.is_error_text(part) for part in last.parts):
            return False
        return not any(cls.is_unfinished_tool(part) for part in last.parts)

    @classmethod
    def is_error_text(cls, part: MessagePart) -> bool:
        """Whether *part* is one recorded error line of a simulated run."""
        return isinstance(part, TextPart) and part.id.startswith(
            PlaygroundRunRecord.ERROR_ID_PREFIX
        )

    @classmethod
    def is_unfinished_tool(cls, part: MessagePart) -> bool:
        """Whether *part* is a tool call still pending or running."""
        return isinstance(part, ToolCallPart) and part.state in (
            ToolState.PENDING,
            ToolState.RUNNING,
        )


class PlaygroundCommandDirectory:
    """The enabled skills of one session as assist command declarations.

    Only the declaration identity crosses over: the skill's own prompt
    template stays in the skill catalog, and a mapped command carries a bare
    pass-through template that next steps never render.
    """

    #: The neutral template of a mapped skill; never the skill's own text.
    TEMPLATE: ClassVar[str] = "{input}"
    #: The mapped command never runs through this directory, so its context
    #: allowance is a fixed neutral bound rather than the skill's own.
    CONTEXT_CHARS: ClassVar[int] = 1000

    @classmethod
    def command(cls, skill_id: str, label_key: str, required_scope: str) -> CommandSpec:
        """One enabled skill as the command a next step may name."""
        return CommandSpec(
            id=skill_id,
            label_key=label_key,
            required_scope=required_scope,
            prompt_template=cls.TEMPLATE,
            tools=frozenset(),
            output_schema={},
            max_context_chars=cls.CONTEXT_CHARS,
        )

    @classmethod
    def registry(cls, catalog: SkillCatalog, enabled_ids: Sequence[str]) -> CommandRegistry:
        """The commands of the enabled ids the catalog declares, in stored order."""
        commands: list[CommandSpec] = []
        for skill_id in enabled_ids:
            spec = catalog.by_id(skill_id)
            if spec is None:
                continue
            commands.append(
                cls.command(
                    skill_id=spec.id,
                    label_key=spec.label_key,
                    required_scope=spec.required_scope,
                )
            )
        return CommandRegistry(commands=tuple(commands))


class PlaygroundNextStepRules:
    """The deterministic follow-up rules of the Playground, in chip order.

    Each rule names one command id of the directory; a rule whose command is
    not declared is dropped by :meth:`over`, so the catalogue never dangles.
    The chip label is always the command's own gettext key -- only the prompt
    a click sends lives here, which is why a rule can never ship English text
    as a label.
    """

    SUMMARIZE: ClassVar[NextStepRule] = NextStepRule(
        command_id="summarize",
        trigger=NextStepTrigger.ANSWERED,
        prompt=(
            "Summarize the conversation so far: keep the goals, decisions, open "
            "questions and any fact later turns may need."
        ),
    )
    OUTLINE: ClassVar[NextStepRule] = NextStepRule(
        command_id="outline",
        trigger=NextStepTrigger.BLOCKS,
        prompt=(
            "Turn the conversation so far into a titled outline with the key "
            "points of each section."
        ),
    )
    EXPAND: ClassVar[NextStepRule] = NextStepRule(
        command_id="expand",
        trigger=NextStepTrigger.ANSWERED,
        prompt="Continue expanding the last answer with more detail and concrete examples.",
    )
    TIGHTEN: ClassVar[NextStepRule] = NextStepRule(
        command_id="tighten",
        trigger=NextStepTrigger.LONG_SESSION,
        prompt="Tighten the last answer: keep every fact, remove repetition and make it shorter.",
    )
    ACCESSIBILITY: ClassVar[NextStepRule] = NextStepRule(
        command_id="accessibility",
        trigger=NextStepTrigger.BLOCKS,
        prompt=(
            "Check the last answer for accessibility: heading order, plain "
            "language, alt text and reading level."
        ),
    )

    @classmethod
    def all(cls) -> tuple[NextStepRule, ...]:
        """Every declared rule, in the order chips are offered."""
        return (
            cls.SUMMARIZE,
            cls.OUTLINE,
            cls.EXPAND,
            cls.TIGHTEN,
            cls.ACCESSIBILITY,
        )

    @classmethod
    def over(cls, registry: CommandRegistry) -> tuple[NextStepRule, ...]:
        """The rules whose command the directory declares."""
        return tuple(rule for rule in cls.all() if registry.find(rule.command_id) is not None)


class PlaygroundNextStepView(BaseModel):
    """One chip: its gettext label key and the prompt a click sends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    prompt: str
    command_id: str | None = None


class PlaygroundNextStepsView(BaseModel):
    """The derived chips of one page, already bounded by the assist contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suggestions: tuple[PlaygroundNextStepView, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.suggestions)

    @classmethod
    def of(cls, steps: NextStepSet) -> PlaygroundNextStepsView:
        """Project one bounded suggestion set onto the template's view."""
        return cls(
            suggestions=tuple(
                PlaygroundNextStepView(
                    label=suggestion.label,
                    prompt=suggestion.prompt,
                    command_id=suggestion.command_id,
                )
                for suggestion in steps.suggestions
            )
        )


class PlaygroundNextSteps:
    """Derive the deterministic chips of one rendered session page.

    Every ``NextStepContext`` fact comes from the page itself: the stored
    messages (presence, success of the last turn, block count), the session's
    tool selection and skill selection, and this application's own threshold
    for "long". The provider is assist's deterministic one; nothing here calls
    a model or writes anything.
    """

    #: A session with this many stored messages (or more) counts as long.
    LONG_SESSION_MESSAGES: ClassVar[int] = 20

    @classmethod
    def context(
        cls,
        *,
        messages: Sequence[PlaygroundMessage],
        enabled_command_ids: frozenset[str],
        has_tools: bool,
        failed: bool,
    ) -> NextStepContext:
        """The session facts a provider may read, each bounded by the contract."""
        blocks = sum(len(message.parts) for message in messages)
        return NextStepContext(
            has_messages=bool(messages),
            last_turn_succeeded=(
                not failed and PlaygroundAnswerState.last_turn_succeeded(messages)
            ),
            block_count=min(blocks, NextStepContext.MAX_BLOCKS),
            has_tools=has_tools,
            enabled_command_ids=enabled_command_ids,
            long_session=len(messages) >= cls.LONG_SESSION_MESSAGES,
        )

    @classmethod
    async def derive(
        cls,
        *,
        messages: Sequence[PlaygroundMessage],
        catalog: SkillCatalog,
        enabled_skill_ids: Sequence[str],
        has_tools: bool,
        failed: bool,
        submittable: bool = True,
    ) -> PlaygroundNextStepsView:
        """The chips of one page; empty when the page cannot send one back.

        ``failed`` is true when this render shows a page error (the POST that
        failed), and ``submittable`` is false where no composer exists (an
        archived session or a recorded simulation), because a chip is only a
        shortcut for the send form.
        """
        if not submittable:
            return PlaygroundNextStepsView()
        registry = PlaygroundCommandDirectory.registry(catalog, enabled_skill_ids)
        provider = DeterministicNextStepProvider(
            registry=registry,
            rules=PlaygroundNextStepRules.over(registry),
        )
        steps = await provider.suggest(
            cls.context(
                messages=messages,
                enabled_command_ids=frozenset(registry.ids),
                has_tools=has_tools,
                failed=failed,
            )
        )
        return PlaygroundNextStepsView.of(steps)
