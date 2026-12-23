# src/rhosocial/llm_center/contracts/skills.py

"""Server-owned skill declarations and the per-session resolution of their tools.

A skill is a fixed instruction pack: a prompt template, the tools it may use,
an optional JSON schema of its answer and the scope a caller needs. The
catalog is deployment configuration -- built-ins plus an optional deployment
document -- never user data: the Playground Web only ever stores *which* skill
ids a session enabled.

Loading is on demand: only a skill's id and one-line description are published
to the model (through the built-in ``skill`` tool); the template enters the
context when the model calls that tool or when the user runs the skill from the
session page. A skill's tools must be enabled in the session *and* authorized
for the caller, otherwise the load is refused. A run declares exactly the
intersection of the skill's whitelist, the session's enabled tools and the
caller's authorization, and its answer is validated against the optional
output schema before anything is stored.
"""

from __future__ import annotations

import json
import re
import string
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from rhosocial.agentplane.assist import ToolAuthorizer, ToolCall, ToolOutcome, ToolSpec

from .errors import UpstreamUnavailable
from .mcp import McpDiscoveredTool, McpToolCatalog
from .models import ChatResponse
from .playground import PlaygroundAppended
from .scopes import Scopes

#: Skill ids are stable lowercase keys, also usable as a form value.
SKILL_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
#: A whitelisted tool is one declared name (MCP qualified names included).
SKILL_TOOL_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class JsonSchemaCheck:
    """Validate one decoded JSON value against the schema subset skills use.

    A skill's schema is a server declaration, not untrusted input, so only the
    documented keywords are interpreted and an unknown keyword is ignored
    instead of trusted: ``type`` (one name or a list), ``properties``,
    ``required``, ``additionalProperties`` (bool or schema), ``items``,
    ``enum``, ``minLength``, ``maxLength``, ``minimum`` and ``maximum``.
    """

    TYPE_NAMES: ClassVar[Mapping[str, tuple[type, ...]]] = {
        "object": (dict,),
        "array": (list,),
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "null": (type(None),),
    }

    @classmethod
    def problems(
        cls,
        value: Any,
        schema: Mapping[str, Any],
        *,
        where: str = "$",
    ) -> tuple[str, ...]:
        """Every mismatch of *value* against *schema*, as bounded one-liners."""
        found: list[str] = []
        expected = schema.get("type")
        if expected is not None:
            names = (expected,) if isinstance(expected, str) else tuple(expected)
            if not cls.matches(value, names):
                return (f"{where}: expected {' or '.join(names)}",)
        allowed = schema.get("enum")
        if isinstance(allowed, list) and value not in allowed:
            found.append(f"{where}: not one of the allowed values")
        if isinstance(value, str):
            minimum_length = schema.get("minLength")
            if isinstance(minimum_length, int) and len(value) < minimum_length:
                found.append(f"{where}: shorter than {minimum_length}")
            maximum_length = schema.get("maxLength")
            if isinstance(maximum_length, int) and len(value) > maximum_length:
                found.append(f"{where}: longer than {maximum_length}")
        if isinstance(value, dict):
            found.extend(cls.object_problems(value, schema, where=where))
        elif isinstance(value, list):
            found.extend(cls.array_problems(value, schema, where=where))
        elif not isinstance(value, bool) and isinstance(value, (int, float)):
            found.extend(cls.number_problems(value, schema, where=where))
        return tuple(found)

    @classmethod
    def matches(cls, value: Any, names: Sequence[str]) -> bool:
        """Whether *value* is one of the named JSON types (bool is not a number)."""
        for name in names:
            types = cls.TYPE_NAMES.get(name)
            if types is None:
                continue
            if name in ("integer", "number") and isinstance(value, bool):
                continue
            if isinstance(value, types):
                return True
        return False

    @classmethod
    def object_problems(
        cls,
        value: Mapping[str, Any],
        schema: Mapping[str, Any],
        *,
        where: str,
    ) -> tuple[str, ...]:
        """Required fields, known properties and the additional-properties policy."""
        found: list[str] = []
        required = schema.get("required")
        if isinstance(required, (list, tuple)):
            for name in required:
                if name not in value:
                    found.append(f"{where}: missing {name}")
        properties = schema.get("properties")
        declared = properties if isinstance(properties, Mapping) else {}
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            child = f"{where}.{name}"
            if name in declared:
                found.extend(cls.problems(item, declared[name], where=child))
            elif additional is False:
                found.append(f"{child}: unexpected field")
            elif isinstance(additional, Mapping):
                found.extend(cls.problems(item, additional, where=child))
        return tuple(found)

    @classmethod
    def array_problems(
        cls,
        value: Sequence[Any],
        schema: Mapping[str, Any],
        *,
        where: str,
    ) -> tuple[str, ...]:
        """Validate every item against the declared ``items`` schema."""
        items = schema.get("items")
        if not isinstance(items, Mapping):
            return ()
        found: list[str] = []
        for index, item in enumerate(value):
            found.extend(cls.problems(item, items, where=f"{where}[{index}]"))
        return tuple(found)

    @classmethod
    def number_problems(
        cls,
        value: int | float,
        schema: Mapping[str, Any],
        *,
        where: str,
    ) -> tuple[str, ...]:
        """The inclusive bounds of a number."""
        found: list[str] = []
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and value < minimum:
            found.append(f"{where}: below {minimum}")
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            found.append(f"{where}: above {maximum}")
        return tuple(found)


class SkillSpec(BaseModel):
    """One fixed skill of the deployment's catalog.

    The declaration is server-owned: ``label_key`` and ``description_key`` are
    gettext keys (their msgid is the English text), ``prompt_template`` uses at
    most the ``{conversation}`` and ``{input}`` placeholders, ``allowed_tools``
    is the whitelist of declared tool names and ``output_schema`` the optional
    JSON schema the answer must match. A user can enable or disable a skill in
    a session, never add one or rewrite its template.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The placeholders a template may use; any other brace must be escaped.
    PLACEHOLDERS: ClassVar[frozenset[str]] = frozenset({"conversation", "input"})
    #: Marker of a conversation clipped to the skill's context allowance.
    CLIP_MARKER: ClassVar[str] = "[... earlier material omitted ...]\n"

    id: str = Field(pattern=SKILL_ID_PATTERN.pattern)
    label_key: str = Field(min_length=1, max_length=200)
    description_key: str = Field(min_length=1, max_length=300)
    prompt_template: str = Field(min_length=1)
    allowed_tools: tuple[str, ...] = ()
    output_schema: dict[str, Any] | None = None
    required_scope: str = Field(default=Scopes.CHAT_INVOKE, min_length=1, max_length=200)
    max_context_chars: int = Field(default=4000, ge=100, le=100_000)

    @field_validator("prompt_template")
    @classmethod
    def validate_template(cls, value: str) -> str:
        """Refuse a template that names a placeholder the renderer cannot fill."""
        if not value.strip():
            raise ValueError("a skill template must not be blank")
        try:
            parsed = tuple(string.Formatter().parse(value))
        except ValueError as exc:
            raise ValueError(f"the skill template is not a valid format string: {exc}") from exc
        names = {name for _, name, _, _ in parsed if name}
        unknown = names - cls.PLACEHOLDERS
        if unknown:
            raise ValueError(
                f"unknown template placeholders {sorted(unknown)}; "
                f"allowed are {sorted(cls.PLACEHOLDERS)}"
            )
        return value

    @field_validator("allowed_tools")
    @classmethod
    def validate_allowed_tools(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for name in value:
            if not SKILL_TOOL_PATTERN.match(name):
                raise ValueError(f"allowed tool names must match {SKILL_TOOL_PATTERN.pattern}")
        if len(set(value)) != len(value):
            raise ValueError("allowed tool names must be unique")
        return value

    @model_validator(mode="after")
    def validate_output_schema(self) -> SkillSpec:
        if self.output_schema is not None and self.output_schema.get("type") != "object":
            raise ValueError("a skill output schema must describe an object")
        return self

    def render(self, *, conversation: str = "", instruction: str = "") -> str:
        """The prompt of one run: the template with both slots filled."""
        return self.prompt_template.format(conversation=conversation, input=instruction)

    def preview(self) -> str:
        """The template as loaded on demand: slots are described, not filled.

        This is what the ``skill`` tool returns to the model; it names what
        each slot will carry without sending the conversation a second time.
        """
        return self.render(
            conversation="(the conversation so far)",
            instruction="(the user's request, if any)",
        )

    def bounded(self, *, conversation: str, instruction: str = "") -> str:
        """The rendered prompt with the conversation clipped to the allowance.

        The tail of the conversation is kept (the newest turns are what a
        skill works on) and the clip is marked, so a long session still fits
        the skill's own context budget.
        """
        skeleton = len(self.render(conversation="", instruction=instruction))
        room = max(self.max_context_chars - skeleton, 0)
        kept = conversation
        if len(kept) > room:
            marker = len(self.CLIP_MARKER)
            keep = max(room - marker, 0)
            kept = self.CLIP_MARKER + (kept[-keep:] if keep else "")
        return self.render(conversation=kept, instruction=instruction)

    def invocation(self, instruction: str = "") -> str:
        """The user-side line stored next to a run's answer."""
        text = instruction.strip()
        return f"[skill:{self.id}]" if not text else f"[skill:{self.id}] {text}"

    def validate_output(self, text: str) -> str:
        """The model answer, checked against the optional schema.

        An empty answer or a schema mismatch is ``upstream_unavailable`` (a
        malformed reply), never stored: the caller writes nothing on failure.
        """
        answer = text.strip()
        if not answer:
            raise UpstreamUnavailable(
                "the skill returned no answer",
                details={"skill_id": self.id, "reason": "empty_output"},
            )
        if self.output_schema is None:
            return answer
        try:
            decoded = json.loads(answer)
        except ValueError as exc:
            raise UpstreamUnavailable(
                "the skill answer is not JSON",
                details={"skill_id": self.id, "reason": "output_schema"},
            ) from exc
        problems = JsonSchemaCheck.problems(decoded, self.output_schema)
        if problems:
            raise UpstreamUnavailable(
                "the skill answer does not match its output schema",
                details={
                    "skill_id": self.id,
                    "reason": "output_schema",
                    "problems": list(problems[:5]),
                },
            )
        return answer


class SkillCatalog(BaseModel):
    """The server-owned skill directory of one deployment, keyed by id.

    Built-ins are always present; a deployment document may add skills but can
    never rewrite a built-in (a colliding id is refused at parse time). No Web
    form ever constructs a spec -- the session page only submits ids.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    specs: tuple[SkillSpec, ...] = ()

    @model_validator(mode="after")
    def validate_unique_ids(self) -> SkillCatalog:
        ids = [spec.id for spec in self.specs]
        if len(set(ids)) != len(ids):
            raise ValueError("skill ids must be unique")
        return self

    def __bool__(self) -> bool:
        return bool(self.specs)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(spec.id for spec in self.specs)

    def by_id(self, skill_id: str) -> SkillSpec | None:
        """One skill by its stable id, or ``None``."""
        return next((spec for spec in self.specs if spec.id == skill_id), None)

    @classmethod
    def summarize_spec(cls) -> SkillSpec:
        """The built-in ``summarize`` skill: a compact summary, free text."""
        return SkillSpec(
            id="summarize",
            label_key="Summarize",
            description_key="Fold the conversation or an article into a short summary.",
            prompt_template=(
                "Summarize the material below. Keep the reader's goals, decisions, "
                "open questions and any fact later turns may need; write plain "
                "prose without preamble.\n\n"
                "The conversation so far:\n{conversation}\n\n"
                "The user's request:\n{input}"
            ),
        )

    @classmethod
    def outline_spec(cls) -> SkillSpec:
        """The built-in ``outline`` skill: a structured outline of its material."""
        return SkillSpec(
            id="outline",
            label_key="Outline",
            description_key="Shape the conversation or an article into a titled outline.",
            prompt_template=(
                "Outline the material below. Answer with one JSON object: a "
                "title and the sections in reading order, each with a heading "
                "and its key points.\n\n"
                "The conversation so far:\n{conversation}\n\n"
                "The user's request:\n{input}"
            ),
            output_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "sections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string", "minLength": 1},
                                "points": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["heading"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["title", "sections"],
                "additionalProperties": False,
            },
        )

    @classmethod
    def builtin(cls) -> SkillCatalog:
        """The catalog every deployment offers."""
        return cls(specs=(cls.summarize_spec(), cls.outline_spec()))

    @classmethod
    def parse(cls, raw: str | Sequence[Mapping[str, Any]]) -> SkillCatalog:
        """Read a deployment document of additional skills over the built-ins.

        An empty document is the built-in catalog. An id that collides with a
        built-in is refused: a deployment may add a skill, never replace the
        template of one it did not declare.
        """
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return cls.builtin()
            decoded: object = json.loads(text)
        else:
            decoded = list(raw)
        if not isinstance(decoded, list):
            raise ValueError("skill declarations must be a JSON array")
        base = cls.builtin()
        extra = tuple(SkillSpec.model_validate(item) for item in decoded)
        reserved = {spec.id for spec in base.specs} & {spec.id for spec in extra}
        if reserved:
            raise ValueError(f"skill ids are reserved by the built-in catalog: {sorted(reserved)}")
        return cls(specs=base.specs + extra)


class SkillGrant(BaseModel):
    """One enabled skill resolved against the session's authorized tools.

    ``tools`` is exactly the intersection that may be declared to the model:
    the skill's whitelist, the tools of the session's enabled MCP servers and
    the caller's authorization (server whitelist plus required scope).
    ``missing`` are whitelisted names outside it; a non-empty tuple means the
    skill cannot run as declared and both loading and running refuse it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    skill: SkillSpec
    tools: tuple[McpDiscoveredTool, ...] = ()
    missing: tuple[str, ...] = ()

    @property
    def satisfied(self) -> bool:
        return not self.missing

    @classmethod
    def resolve(
        cls,
        skill: SkillSpec,
        catalog: McpToolCatalog,
        authorizer: ToolAuthorizer | None,
        *,
        subject: str,
        scopes: frozenset[str],
    ) -> SkillGrant:
        """Filter the session catalog to the tools this skill may use."""
        granted: list[McpDiscoveredTool] = []
        for tool in catalog.tools:
            if tool.name not in skill.allowed_tools:
                continue
            spec = tool.spec()
            if spec.required_scope is not None and spec.required_scope not in scopes:
                continue
            if authorizer is None or not authorizer.permits(spec, subject=subject, scopes=scopes):
                continue
            granted.append(tool)
        names = {tool.name for tool in granted}
        missing = tuple(name for name in skill.allowed_tools if name not in names)
        return cls(skill=skill, tools=tuple(granted), missing=missing)


class SkillContext(BaseModel):
    """The skills enabled in one session, each resolved against its tools."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    grants: tuple[SkillGrant, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.grants)

    @property
    def skills(self) -> tuple[SkillSpec, ...]:
        """The enabled skills, in stored order (the only thing published)."""
        return tuple(grant.skill for grant in self.grants)

    def grant(self, skill_id: str) -> SkillGrant | None:
        return next((grant for grant in self.grants if grant.skill.id == skill_id), None)

    @classmethod
    def resolve(
        cls,
        catalog: SkillCatalog,
        enabled_ids: Sequence[str],
        tools: McpToolCatalog,
        authorizer: ToolAuthorizer | None,
        *,
        subject: str,
        scopes: frozenset[str],
    ) -> SkillContext:
        """Resolve every enabled id that the catalog knows, in stored order."""
        grants: list[SkillGrant] = []
        for skill_id in enabled_ids:
            spec = catalog.by_id(skill_id)
            if spec is None:
                continue
            grants.append(
                SkillGrant.resolve(spec, tools, authorizer, subject=subject, scopes=scopes)
            )
        return cls(grants=tuple(grants))


class SkillTool:
    """The built-in ``skill`` tool: on-demand loading of one enabled skill.

    The declaration publishes only each skill's id and one-line description;
    the template is returned as the tool result when the model asks for it, so
    it enters the context of the following rounds and of nothing else.
    """

    NAME: ClassVar[str] = "skill"
    ARGUMENT: ClassVar[str] = "id"
    HEADER: ClassVar[str] = "Load one skill's instructions into this conversation before using it."
    AVAILABLE: ClassVar[str] = "Available skills:"

    @classmethod
    def spec(cls, available: Sequence[SkillSpec]) -> ToolSpec:
        """The declaration of the loader over the session's enabled skills."""
        lines = "\n".join(f"- {skill.id}: {skill.description_key}" for skill in available)
        return ToolSpec(
            name=cls.NAME,
            description=f"{cls.HEADER}\n{cls.AVAILABLE}\n{lines}",
            schema={
                "type": "object",
                "properties": {
                    cls.ARGUMENT: {
                        "type": "string",
                        "enum": [skill.id for skill in available],
                    }
                },
                "required": [cls.ARGUMENT],
                "additionalProperties": False,
            },
        )

    @classmethod
    def invoke(
        cls,
        context: SkillContext,
        call: ToolCall,
        *,
        scopes: frozenset[str],
    ) -> ToolOutcome:
        """Load one skill, or refuse it without naming a permission."""
        raw = call.arguments.get(cls.ARGUMENT, "")
        skill_id = raw if isinstance(raw, str) else ""
        grant = context.grant(skill_id)
        if grant is None:
            return ToolOutcome.refused("that skill is not enabled in this session")
        if grant.skill.required_scope not in scopes:
            return ToolOutcome.refused(f"skill {skill_id} is not available to this caller")
        if not grant.satisfied:
            return ToolOutcome.refused(f"skill {skill_id} needs tools this caller cannot use")
        return ToolOutcome.ok(
            f"Skill {skill_id} loaded.\n\n{grant.skill.preview()}",
            data={"skill": skill_id},
        )


class SkillRunRequest(BaseModel):
    """What the session page submits to run one enabled skill."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    MAX_INPUT_CHARS: ClassVar[int] = 4000

    skill_id: str = Field(pattern=SKILL_ID_PATTERN.pattern)
    input: str = Field(default="", max_length=MAX_INPUT_CHARS)

    @field_validator("input")
    @classmethod
    def stripped(cls, value: str) -> str:
        return value.strip()


class PlaygroundSkillOutcome(BaseModel):
    """One completed skill run: what was stored and what the model answered."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    skill: SkillSpec
    appended: PlaygroundAppended
    response: ChatResponse


__all__ = [
    "JsonSchemaCheck",
    "PlaygroundSkillOutcome",
    "SKILL_ID_PATTERN",
    "SkillCatalog",
    "SkillContext",
    "SkillGrant",
    "SkillRunRequest",
    "SkillSpec",
    "SkillTool",
]
