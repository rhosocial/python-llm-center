# src/rhosocial/llm_center/services/playground.py

"""Playground session service: persist conversations and budget their prompts.

The service is the one place a Playground turn is orchestrated: it reads the
owner-scoped session, plans the prompt with assist's ``ContextBudget`` (counting
through this center's ``TokenCounter``), asks the configured ``AsyncChatService``
for the answer and appends the user and assistant messages in one
revision-locked unit of work. A failed model call appends nothing, so a session
never holds half a turn.

Listening is deliberately not here: an archived session is read-only, the
owner check is the repository's, and the summary advance is an explicit call,
not something a turn does behind the reader's back.
"""

from __future__ import annotations

import base64
import logging
import uuid
from collections.abc import Mapping, MutableSequence, Sequence
from datetime import datetime

from rhosocial.agentplane.assist import (
    ContextBudget,
    ContextPlan,
    ContextSegment,
    FileRefPart,
    Message,
    MessagePart,
    Role,
    TextPart,
    ToolBudget,
    ToolCall,
    ToolOutcome,
    ToolRegistry,
    ToolResultPart,
    ToolSpec,
)
from rhosocial.agentplane.errors import NotFound, StateConflict

from ..contracts.errors import InvalidRequest, NotEntitled, UpstreamUnavailable
from ..contracts.mcp import (
    McpServerRegistration,
    McpToolCatalog,
    PlaygroundSessionToolSet,
    PlaygroundToolKind,
)
from ..contracts.models import AssistantMessage as ChatAssistantMessage
from ..contracts.models import Base64Source, ChatRequest, ChatResponse, ImagePart
from ..contracts.models import Message as ChatMessage
from ..contracts.models import ReasoningPart as ChatReasoningPart
from ..contracts.models import TextPart as ChatTextPart
from ..contracts.models import ToolCall as ChatToolCall
from ..contracts.models import ToolDefinition as ChatToolDefinition
from ..contracts.playground import (
    PlaygroundAppended,
    PlaygroundAttachment,
    PlaygroundCompression,
    PlaygroundContext,
    PlaygroundContextMeter,
    PlaygroundContextUsage,
    PlaygroundElision,
    PlaygroundMediaRef,
    PlaygroundMessage,
    PlaygroundMessageDraft,
    PlaygroundSession,
    PlaygroundSessionCreate,
    PlaygroundSessionList,
    PlaygroundSessionPage,
    PlaygroundSessionQuery,
    PlaygroundSummaryPrompt,
    PlaygroundSummaryUpdate,
    PlaygroundTitlePrompt,
    PlaygroundTitleSource,
    PlaygroundTitleUpdate,
    PlaygroundToolResultChange,
    PlaygroundToolResultDiscard,
    PlaygroundTranscript,
    PlaygroundTurnOutcome,
    PlaygroundUpload,
    ReasoningEffort,
    TitleOutput,
)
from ..contracts.principal import PrincipalKey
from ..contracts.skills import (
    PlaygroundSkillOutcome,
    SkillCatalog,
    SkillContext,
    SkillGrant,
    SkillRunRequest,
    SkillTool,
)
from ..contracts.tokens import TokenCounter, TokenEstimator
from ..storage.media import AsyncLocalMediaStore
from ..storage.playground import (
    AsyncPlaygroundAttachmentRepository,
    AsyncPlaygroundRepository,
    AsyncPlaygroundSessionToolRepository,
)
from .async_ import AsyncChatService
from .mcp import AsyncMcpToolDiscovery, AsyncMcpToolExecutor, McpToolAuthorizer

logger = logging.getLogger(__name__)


class AsyncPlaygroundService:
    """Own the Playground session use cases over one storage seam."""

    DEFAULT_MAX_CONTEXT_TOKENS = 4000
    DEFAULT_RECENT_MESSAGES = 8
    DEFAULT_KEEP_TOOL_RESULTS = 2
    DEFAULT_MAX_OUTPUT_TOKENS = 1024
    MAX_MESSAGE_CHARS = 8000
    #: Model calls one turn may make when the model asks for tools.
    DEFAULT_MAX_TOOL_ROUNDS = 4
    #: Bytes-like character ceiling of one stored tool result.
    DEFAULT_TOOL_RESULT_CHARS = 8000
    #: Output cap of the one title call: a title is a few dozen characters.
    TITLE_MAX_OUTPUT_TOKENS = 64

    def __init__(
        self,
        repository: AsyncPlaygroundRepository,
        chat: AsyncChatService,
        *,
        budget: ContextBudget | None = None,
        counter: TokenCounter | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        attachments: AsyncPlaygroundAttachmentRepository | None = None,
        media: AsyncLocalMediaStore | None = None,
        tools: AsyncPlaygroundSessionToolRepository | None = None,
        mcp: AsyncMcpToolDiscovery | None = None,
        skills: SkillCatalog | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        tool_result_chars: int = DEFAULT_TOOL_RESULT_CHARS,
        tool_timeout_seconds: float = AsyncMcpToolExecutor.DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._repository = repository
        self._chat = chat
        self._budget = budget or ContextBudget(
            max_tokens=self.DEFAULT_MAX_CONTEXT_TOKENS,
            recent_messages=self.DEFAULT_RECENT_MESSAGES,
            keep_tool_results=self.DEFAULT_KEEP_TOOL_RESULTS,
        )
        self._counter = counter or TokenCounter()
        self._max_output_tokens = max_output_tokens
        self._attachments = attachments
        self._media = media
        self._tools = tools
        self._mcp = mcp
        self._skills = SkillCatalog.builtin() if skills is None else skills
        self._max_tool_rounds = max_tool_rounds
        self._tool_result_chars = tool_result_chars
        self._tool_timeout_seconds = tool_timeout_seconds

    @property
    def repository(self) -> AsyncPlaygroundRepository:
        return self._repository

    @property
    def chat(self) -> AsyncChatService:
        return self._chat

    @property
    def budget(self) -> ContextBudget:
        return self._budget

    @property
    def counter(self) -> TokenCounter:
        return self._counter

    @property
    def max_output_tokens(self) -> int:
        return self._max_output_tokens

    @property
    def attachments(self) -> AsyncPlaygroundAttachmentRepository | None:
        """The attachment repository, or ``None`` in a deployment without one."""
        return self._attachments

    @property
    def media(self) -> AsyncLocalMediaStore | None:
        """The local media store, or ``None`` when uploads are not configured."""
        return self._media

    @property
    def tools(self) -> AsyncPlaygroundSessionToolRepository | None:
        """The session tool selection repository, or ``None`` without one."""
        return self._tools

    @property
    def mcp(self) -> AsyncMcpToolDiscovery | None:
        """The MCP discovery seam, or ``None`` when no server is wired."""
        return self._mcp

    @property
    def skills(self) -> SkillCatalog:
        """The server-owned skill catalog this deployment offers."""
        return self._skills

    @property
    def max_tool_rounds(self) -> int:
        return self._max_tool_rounds

    # ---- attachments -------------------------------------------------------

    async def attach(
        self,
        session_id: str,
        owner: PrincipalKey,
        upload: PlaygroundUpload,
        *,
        now: datetime | None = None,
    ) -> PlaygroundMediaRef:
        """Store one uploaded image and return the reference a message keeps.

        The payload is validated (size, sniffed image type) before this call;
        the file gets a server-generated key and the row records its digest and
        size. Nothing of the original filename is kept. The session must be the
        owner's and writable.
        """
        if self._attachments is None or self._media is None:
            raise InvalidRequest(
                "media storage is not configured in this deployment",
                details={"field": "image_file"},
            )
        page = await self.require_page(session_id, owner)
        if page.session.archived:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        stored = await self._media.save(upload.payload)
        try:
            row = await self._attachments.create(
                session_id,
                owner,
                mime=upload.media_type,
                byte_size=stored.byte_size,
                sha256=stored.sha256,
                storage_key=stored.key,
                alt=upload.alt,
                now=now,
            )
        except Exception:
            await self._media.delete(stored.key)
            raise
        return PlaygroundMediaRef.for_attachment(
            row.id,
            media_type=row.mime,
            alt=row.alt,
            detail=upload.detail,
        )

    async def attachment(
        self,
        session_id: str,
        attachment_id: str,
        owner: PrincipalKey,
    ) -> PlaygroundAttachment | None:
        """One attachment of an owner session; ``None`` for missing or foreign ids."""
        if self._attachments is None:
            return None
        row = await self._attachments.get(attachment_id, owner)
        if row is None or row.session_id != session_id:
            return None
        return row

    async def attachment_payload(self, row: PlaygroundAttachment) -> bytes | None:
        """The stored bytes of one attachment, or ``None`` when the file is gone."""
        if self._media is None:
            return None
        return await self._media.read(row.storage_key)

    async def delete_attachment(
        self,
        session_id: str,
        attachment_id: str,
        owner: PrincipalKey,
    ) -> bool:
        """Delete one attachment row and its file; whether it existed.

        The message parts that referenced it stay: a later render shows the
        alt text with no image, never an error.
        """
        if self._attachments is None:
            return False
        row = await self.attachment(session_id, attachment_id, owner)
        if row is None:
            return False
        if not await self._attachments.delete(attachment_id, owner):
            return False
        if self._media is not None:
            await self._media.delete(row.storage_key)
        return True

    # ---- lifecycle ---------------------------------------------------------

    async def create(
        self,
        owner: PrincipalKey,
        data: PlaygroundSessionCreate,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Start one empty session owned by *owner*."""
        return await self._repository.create(owner, data, now=now)

    async def record_run(
        self,
        owner: PrincipalKey,
        data: PlaygroundSessionCreate,
        drafts: Sequence[PlaygroundMessageDraft],
        *,
        now: datetime | None = None,
    ) -> PlaygroundAppended:
        """Store one completed run (session + messages) as a single unit.

        A simulated run reuses the conversation tables: the session is
        created with its ``mode`` and the drafts are written under the same
        transaction, so a run is locatable, replayable and deletable exactly
        like a chat session. The owner always comes from the verified
        principal, never from a form.
        """
        return await self._repository.create_run(owner, data, drafts, now=now)

    async def list(
        self,
        owner: PrincipalKey,
        query: PlaygroundSessionQuery,
    ) -> PlaygroundSessionList:
        """One bounded page of *owner*'s sessions."""
        return await self._repository.list_sessions(owner, query)

    async def page(self, session_id: str, owner: PrincipalKey) -> PlaygroundSessionPage | None:
        """One owner session with its messages; ``None`` for missing or foreign ids."""
        return await self._repository.page(session_id, owner)

    async def require_page(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> PlaygroundSessionPage:
        """Like :meth:`page` but a foreign id is ``not_found``, never ``None``."""
        page = await self.page(session_id, owner)
        if page is None:
            raise NotFound(
                "playground session does not exist",
                details={"session_id": session_id},
            )
        return page

    async def archive(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Archive one owner session; a foreign id is ``not_found``."""
        record = await self._repository.archive(session_id, owner, now=now)
        if record is None:
            raise NotFound(
                "playground session does not exist",
                details={"session_id": session_id},
            )
        return record

    async def delete(self, session_id: str, owner: PrincipalKey) -> None:
        """Delete one owner session and its messages; a foreign id is ``not_found``."""
        if not await self._repository.delete(session_id, owner):
            raise NotFound(
                "playground session does not exist",
                details={"session_id": session_id},
            )

    async def advance_summary(
        self,
        session_id: str,
        owner: PrincipalKey,
        update: PlaygroundSummaryUpdate,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Move the compressed prefix forward under the revision lock."""
        return await self._repository.advance_summary(session_id, owner, update, now=now)

    async def purge_expired(self, cutoff: datetime) -> int:
        """Delete archived sessions older than *cutoff*; the optional TTL."""
        return await self._repository.purge_expired(cutoff)

    # ---- title -------------------------------------------------------------

    @classmethod
    def text_of(cls, message: PlaygroundMessage) -> str:
        """The readable text of one stored message, flattened."""
        return " ".join(
            part.text for part in message.parts if isinstance(part, TextPart) and part.text
        ).strip()

    @classmethod
    def first_exchange(
        cls,
        messages: Sequence[PlaygroundMessage],
    ) -> tuple[str, str] | None:
        """The first user question and the first answer after it, if any."""
        question = ""
        for message in messages:
            text = cls.text_of(message)
            if not question:
                if message.role is Role.USER and text:
                    question = text
                continue
            if message.role is Role.ASSISTANT and text:
                return question, text
        return None

    async def generate_title(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession | None:
        """Name a session from its first exchange, once, best effort.

        It runs after the first turn is stored and only while the title is
        still the derived fallback: a ``generated`` or ``user`` title is left
        alone. The answer is cleaned and validated by ``TitleOutput`` and
        written under the session revision, so a concurrent append or a user
        rename wins. Any model, validation or storage failure is logged and
        keeps the current title -- naming a session never fails a turn.
        """
        page = await self.require_page(session_id, owner)
        if page.session.title_source is not PlaygroundTitleSource.DERIVED:
            return None
        exchange = self.first_exchange(page.messages)
        if exchange is None:
            return None
        request = PlaygroundTitlePrompt.request(
            *exchange,
            model=page.session.model or None,
            max_output_tokens=self.TITLE_MAX_OUTPUT_TOKENS,
        )
        try:
            response = await self._chat.complete(request, principal=owner)
            text = "\n".join(part.text for part in response.message.content)
            output = TitleOutput.from_text(text)
            return await self._repository.update_title(
                session_id,
                owner,
                PlaygroundTitleUpdate(
                    title=output.title,
                    source=PlaygroundTitleSource.GENERATED,
                    expected_revision=page.session.revision,
                ),
                now=now,
            )
        except Exception as exc:  # noqa: BLE001 - a title never fails the turn
            logger.warning("playground title generation failed for %s: %s", session_id, exc)
            return None

    async def rename(
        self,
        session_id: str,
        owner: PrincipalKey,
        update: PlaygroundTitleUpdate,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Set a title the user wrote; generation never replaces it again."""
        return await self._repository.update_title(
            session_id,
            owner,
            update.model_copy(update={"source": PlaygroundTitleSource.USER}),
            now=now,
        )

    # ---- context -----------------------------------------------------------

    def visible(self, page: PlaygroundSessionPage) -> tuple[Message, ...]:
        """The messages after the summarized prefix, as assist messages."""
        through: int | None = None
        if page.session.summarized_through:
            through = next(
                (item.seq for item in page.messages if item.id == page.session.summarized_through),
                None,
            )
        return tuple(
            item.to_assist() for item in page.messages if through is None or item.seq > through
        )

    def context_for(
        self,
        page: PlaygroundSessionPage,
        *,
        pending: Sequence[Message] = (),
        budget: ContextBudget | None = None,
    ) -> PlaygroundContext:
        """The budgeted prompt of one stored page and the plan that produced it.

        *pending* messages (the one being sent) are planned with the history,
        so the budget protects the newest message instead of ignoring it.
        *budget* overrides the service policy for this plan -- a turn derives
        it from the selected model's context window -- while an explicit
        service budget stays the default for readers that do not.

        Two owner decisions override the trimming policy: a pinned message is
        never trimmed (the plan restores it after the budget dropped it) and an
        omitted tool result is left out of the plan entirely (its body is
        already gone from the prompt).
        """
        messages = self.visible(page) + tuple(pending)
        summary = page.session.context_summary or None
        effective = budget or self._budget
        plan = self.plan(messages, summary, effective, pinned=self.pinned_seqs(page))
        return PlaygroundContext.kept(page.session, summary, messages, plan)

    @staticmethod
    def pinned_seqs(page: PlaygroundSessionPage) -> frozenset[int]:
        """The sequences of the session's pinned messages."""
        return frozenset(message.seq for message in page.messages if message.pinned)

    def plan(
        self,
        messages: Sequence[Message],
        summary: str | None,
        budget: ContextBudget,
        *,
        pinned: frozenset[int] = frozenset(),
    ) -> ContextPlan:
        """Plan one prompt, protecting every pinned message from trimming.

        The budget itself has no pin concept, so the protection is applied
        here, in the service: plan normally (omitted tool results excluded),
        then put the pinned parts back. Their stable flag stays the budget's
        own, so the plan's stable prefix keeps its meaning.
        """
        plannable = self.plannable(messages)
        plan = budget.plan(plannable, summary, counter=self._counter)
        return self.protected(plan, plannable, pinned)

    @classmethod
    def plannable(cls, messages: Sequence[Message]) -> tuple[Message, ...]:
        """The messages a budget may see: omitted tool results are not content."""
        projected: list[Message] = []
        for message in messages:
            parts = tuple(part for part in message.parts if not PlaygroundElision.is_elided(part))
            if message.parts and not parts:
                continue
            projected.append(Message(role=message.role, parts=parts, seq=message.seq))
        return tuple(projected)

    @classmethod
    def protected(
        cls,
        plan: ContextPlan,
        messages: Sequence[Message],
        pinned: frozenset[int],
    ) -> ContextPlan:
        """The plan with every pinned message's parts restored in place.

        A restored part keeps the segment the budget computed (its tokens and
        stable flag); only its dropped flag is overridden. The total may end
        above the budget -- that is exactly what pinning means.
        """
        if not pinned:
            return plan
        segments = {
            segment.source_id: segment for segment in (*plan.stable, *plan.tail, *plan.dropped)
        }
        kept = {segment.source_id for segment in (*plan.stable, *plan.tail)}
        protected = {
            part.id or f"message-{index}.part-{part_index}"
            for index, message in enumerate(messages)
            if message.seq in pinned
            for part_index, part in enumerate(message.parts)
        }
        ordered: list[ContextSegment] = [
            segment for segment in plan.stable if segment.source_id == "summary"
        ]
        seen = {segment.source_id for segment in ordered}
        for index, message in enumerate(messages):
            for part_index, part in enumerate(message.parts):
                source = part.id or f"message-{index}.part-{part_index}"
                segment = segments.get(source)
                if segment is None or source in seen:
                    continue
                if source in kept or source in protected:
                    ordered.append(segment)
                    seen.add(source)
        return ContextPlan(
            stable=tuple(segment for segment in ordered if segment.stable),
            tail=tuple(segment for segment in ordered if not segment.stable),
            dropped=tuple(segment for segment in plan.dropped if segment.source_id not in seen),
            max_tokens=plan.max_tokens,
        )

    def context_window(self, model_id: str = "") -> int:
        """The context window of the selected model, else the service default.

        The catalog is the authority. An empty id means the deployment default,
        which is the first catalog entry -- the model an unpinned request
        selects when it satisfies the request. An unknown id (a stale session
        model) falls back to the service default instead of failing the turn.
        """
        models = self._chat.list_models().models
        if model_id:
            for descriptor in models:
                if descriptor.id == model_id:
                    return descriptor.capabilities.context_window
            return self.DEFAULT_MAX_CONTEXT_TOKENS
        return models[0].capabilities.context_window if models else self.DEFAULT_MAX_CONTEXT_TOKENS

    def budget_for(self, model_id: str = "") -> ContextBudget:
        """The service trimming policy with the selected model's context window."""
        return ContextBudget(
            max_tokens=self.context_window(model_id),
            recent_messages=self._budget.recent_messages,
            keep_tool_results=self._budget.keep_tool_results,
        )

    async def context(self, session_id: str, owner: PrincipalKey) -> PlaygroundContext:
        """Read one owner session and plan its prompt."""
        return self.context_for(await self.require_page(session_id, owner))

    # ---- context operations ------------------------------------------------

    async def set_pinned(
        self,
        session_id: str,
        owner: PrincipalKey,
        message_id: str,
        pinned: bool,
        *,
        now: datetime | None = None,
    ) -> PlaygroundMessage:
        """Pin or unpin one owner message; a foreign id is ``not_found``."""
        return await self._repository.set_pinned(session_id, owner, message_id, pinned, now=now)

    async def discard_tool_results(
        self,
        session_id: str,
        owner: PrincipalKey,
        discard: PlaygroundToolResultDiscard,
        *,
        now: datetime | None = None,
    ) -> PlaygroundToolResultChange:
        """Omit the selected tool-result bodies; the originals are recorded."""
        return await self._repository.discard_tool_results(session_id, owner, discard, now=now)

    async def restore_tool_results(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> PlaygroundToolResultChange:
        """Undo every omission of one session, restoring the recorded bodies."""
        return await self._repository.restore_tool_results(session_id, owner, now=now)

    async def compress(
        self,
        session_id: str,
        owner: PrincipalKey,
        compression: PlaygroundCompression | None = None,
        *,
        now: datetime | None = None,
    ) -> PlaygroundSession:
        """Fold the messages before a boundary into the running summary.

        The boundary is the explicitly chosen message, else the last pinned
        one. Only the prefix after the stored ``summarized_through`` and
        before the boundary is folded, and the boundary itself stays visible.
        The summarization is one chat request; only a successful answer
        advances ``context_summary`` and ``summarized_through`` in one
        revision-locked write, so a failed call leaves the session unchanged.
        """
        page = await self.require_page(session_id, owner)
        if page.session.archived:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        boundary = self.compression_boundary(
            page, None if compression is None else compression.boundary
        )
        covered = self.compression_prefix(page, boundary)
        if not covered:
            raise InvalidRequest(
                "there is nothing to compress before the boundary",
                details={"field": "boundary", "session_id": session_id},
            )
        summary = await self.summarize(page, covered, owner)
        return await self._repository.advance_summary(
            session_id,
            owner,
            PlaygroundSummaryUpdate(
                expected_revision=page.session.revision,
                summary=summary,
                summarized_through=covered[-1].id,
            ),
            now=now,
        )

    @classmethod
    def compression_boundary(
        cls,
        page: PlaygroundSessionPage,
        requested: str | None,
    ) -> PlaygroundMessage:
        """The message before which to fold: the requested one or the last pin."""
        if requested:
            match = next((item for item in page.messages if item.id == requested), None)
            if match is None:
                raise NotFound(
                    "message does not exist in this session",
                    details={"session_id": page.session.id},
                )
            return match
        pinned = [item for item in page.messages if item.pinned]
        if not pinned:
            raise InvalidRequest(
                "pin a message or choose a boundary to compress up to",
                details={"field": "boundary"},
            )
        return pinned[-1]

    @classmethod
    def compression_prefix(
        cls,
        page: PlaygroundSessionPage,
        boundary: PlaygroundMessage,
    ) -> tuple[PlaygroundMessage, ...]:
        """The visible messages strictly before *boundary*, after the summary."""
        through = -1
        if page.session.summarized_through:
            through = next(
                (item.seq for item in page.messages if item.id == page.session.summarized_through),
                -1,
            )
        return tuple(item for item in page.messages if through < item.seq < boundary.seq)

    async def summarize(
        self,
        page: PlaygroundSessionPage,
        covered: Sequence[PlaygroundMessage],
        owner: PrincipalKey,
    ) -> str:
        """Ask the chat service for one folded summary of *covered*.

        The previous summary is folded in, so the stored text is cumulative.
        An empty answer is a typed upstream error, never an empty summary
        written over the old one.
        """
        request = PlaygroundSummaryPrompt.request(
            covered,
            previous=page.session.context_summary,
            model=page.session.model or None,
            max_output_tokens=self._max_output_tokens,
        )
        response = await self._chat.complete(request, principal=owner)
        text = "\n".join(part.text for part in response.message.content).strip()
        if not text:
            raise UpstreamUnavailable("the model returned no summary text")
        return text

    # ---- MCP tools ---------------------------------------------------------

    async def session_tools(
        self,
        session_id: str,
        owner: PrincipalKey,
    ) -> PlaygroundSessionToolSet:
        """The tools one owner session enabled; empty without a tool store."""
        await self.require_page(session_id, owner)
        if self._tools is None:
            return PlaygroundSessionToolSet(session_id=session_id)
        return await self._tools.list(session_id, owner)

    async def update_session_tools(
        self,
        session_id: str,
        owner: PrincipalKey,
        servers: Sequence[str],
        *,
        now: datetime | None = None,
    ) -> PlaygroundSessionToolSet:
        """Replace the session's enabled MCP servers.

        Only servers this deployment registered *and* enabled can be enabled;
        the session check is the owner's, so a foreign id stays ``not_found``.
        The stored ids are opaque server names; discovery filters out whatever
        is no longer registered.
        """
        page = await self.require_page(session_id, owner)
        if page.session.archived:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        if self._tools is None:
            if servers:
                raise InvalidRequest(
                    "session tools are not configured in this deployment",
                    details={"field": "servers"},
                )
            return PlaygroundSessionToolSet(session_id=session_id)
        registered = frozenset(server.name for server in self.registered_servers())
        unknown = tuple(name for name in servers if name not in registered)
        if unknown:
            raise InvalidRequest(
                "only registered MCP servers can be enabled",
                details={"servers": list(unknown)},
            )
        return await self._tools.replace(
            session_id,
            owner,
            PlaygroundToolKind.MCP,
            servers,
            now=now,
        )

    def registered_servers(self) -> tuple[McpServerRegistration, ...]:
        """The deployment's enabled MCP registrations (possibly none)."""
        return () if self._mcp is None else self._mcp.registry.enabled()

    async def update_session_skills(
        self,
        session_id: str,
        owner: PrincipalKey,
        skill_ids: Sequence[str],
        *,
        now: datetime | None = None,
    ) -> PlaygroundSessionToolSet:
        """Replace the session's enabled skills.

        Only ids of the server-owned catalog can be enabled -- a form can
        never introduce or rewrite one -- and the session check is the
        owner's, so a foreign id stays ``not_found``. The rows are the same
        ``llm_playground_session_tools`` rows as MCP servers, with ``kind``
        ``skill``; MCP selections survive the write.
        """
        page = await self.require_page(session_id, owner)
        if page.session.archived:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        if self._tools is None:
            if skill_ids:
                raise InvalidRequest(
                    "session tools are not configured in this deployment",
                    details={"field": "skills"},
                )
            return PlaygroundSessionToolSet(session_id=session_id)
        unknown = tuple(skill_id for skill_id in skill_ids if self._skills.by_id(skill_id) is None)
        if unknown:
            raise InvalidRequest(
                "only catalog skills can be enabled",
                details={"skills": list(unknown)},
            )
        return await self._tools.replace(
            session_id,
            owner,
            PlaygroundToolKind.SKILL,
            skill_ids,
            now=now,
        )

    async def skill_context(
        self,
        session_id: str,
        owner: PrincipalKey,
        *,
        scopes: frozenset[str] = frozenset(),
    ) -> SkillContext:
        """The session's enabled skills resolved against its authorized tools.

        Nothing is discovered beyond what the session already enabled: the
        MCP catalog is exactly the tools of its selected servers, and the
        authorizer is the server-side decision of each one.
        """
        selection = await self.session_tools(session_id, owner)
        catalog = await self.tool_catalog(session_id, owner)
        authorizer = None if catalog.empty else McpToolAuthorizer(catalog)
        return SkillContext.resolve(
            self._skills,
            selection.ids(PlaygroundToolKind.SKILL),
            catalog,
            authorizer,
            subject=self.subject(owner),
            scopes=scopes,
        )

    async def tool_catalog(self, session_id: str, owner: PrincipalKey) -> McpToolCatalog:
        """The discovered tools of the servers this session enabled."""
        if self._mcp is None:
            return McpToolCatalog()
        enabled = (await self.session_tools(session_id, owner)).mcp_servers()
        if not enabled:
            return McpToolCatalog()
        return await self._mcp.discover(servers=enabled)

    @classmethod
    def tool_definitions(cls, catalog: McpToolCatalog) -> tuple[ChatToolDefinition, ...]:
        """The chat-contract declarations of one catalog, in catalog order."""
        definitions: list[ChatToolDefinition] = []
        for tool in catalog.tools:
            definition = cls.chat_tool(tool.spec())
            if definition is not None:
                definitions.append(definition)
        return tuple(definitions)

    @classmethod
    def chat_tool(cls, spec: ToolSpec) -> ChatToolDefinition | None:
        """One assist spec as the chat contract's declaration.

        The contract requires an object schema; a server advertising anything
        else has no representable declaration, so that tool is left out
        instead of failing the whole turn.
        """
        schema = dict(spec.schema)
        if "type" not in schema:
            schema["type"] = "object"
        if schema.get("type") != "object":
            return None
        return ChatToolDefinition(
            name=spec.name,
            description=spec.description,
            input_schema=schema,
        )

    @classmethod
    def tool_registry(cls, catalog: McpToolCatalog) -> ToolRegistry | None:
        """The declared specs plus the server-side authorizer, or ``None``."""
        specs = catalog.specs
        if not specs:
            return None
        return ToolRegistry(specs=specs, authorizer=McpToolAuthorizer(catalog))

    def tool_executor(self, catalog: McpToolCatalog) -> AsyncMcpToolExecutor | None:
        """The executor of one catalog, or ``None`` when MCP is not wired."""
        if self._mcp is None:
            return None
        return AsyncMcpToolExecutor(
            self._mcp,
            catalog,
            timeout_seconds=self._tool_timeout_seconds,
            budget=ToolBudget(result_chars=self._tool_result_chars),
        )

    @classmethod
    def skill_tool_definition(cls, skills: SkillContext) -> ChatToolDefinition | None:
        """The built-in ``skill`` loader declaration, or ``None`` without skills."""
        if not skills:
            return None
        return cls.chat_tool(SkillTool.spec(skills.skills))

    @classmethod
    def granted_definitions(cls, grant: SkillGrant) -> tuple[ChatToolDefinition, ...]:
        """The chat declarations of exactly the tools a skill grant allows."""
        definitions: list[ChatToolDefinition] = []
        for tool in grant.tools:
            definition = cls.chat_tool(tool.spec())
            if definition is not None:
                definitions.append(definition)
        return tuple(definitions)

    @classmethod
    def skill_authorizer(cls, catalog: McpToolCatalog) -> McpToolAuthorizer | None:
        """The server-side authorizer of one catalog, or ``None`` when empty."""
        return None if catalog.empty else McpToolAuthorizer(catalog)

    @staticmethod
    def subject(owner: PrincipalKey) -> str:
        """The opaque subject string the authorizer sees."""
        return f"{owner.issuer}#{owner.subject}"

    @classmethod
    def assistant_message(cls, response: ChatResponse) -> ChatMessage:
        """The model's own tool-call turn replayed as chat history."""
        message: ChatAssistantMessage = response.message
        return ChatMessage(
            role="assistant",
            content=tuple(ChatTextPart(text=part.text) for part in message.content),
            tool_calls=tuple(
                ChatToolCall(id=call.id, name=call.name, arguments=dict(call.arguments))
                for call in message.tool_calls
            ),
            reasoning=tuple(
                ChatReasoningPart(text=part.text) for part in message.reasoning if part.text
            ),
        )

    @classmethod
    def tool_message(cls, call_id: str, outcome: ToolOutcome) -> ChatMessage:
        """One tool outcome as the tool message the provider protocol expects."""
        content = outcome.content or outcome.error or "(no output)"
        return ChatMessage(
            role="tool",
            tool_call_id=call_id,
            content=(ChatTextPart(text=content),),
        )

    @classmethod
    def tool_result_draft(
        cls,
        response: ChatResponse,
        outcome: ToolOutcome,
        *,
        prefix: str,
        call_id: str,
    ) -> PlaygroundMessageDraft:
        """One stored tool result with the facts of the answer that requested it."""
        return PlaygroundMessageDraft(
            role=Role.TOOL,
            parts=(ToolResultPart(id=prefix, call_id=call_id, outcome=outcome),),
            model=response.binding.model,
            provider=response.binding.provider,
            upstream_model=response.binding.upstream_model,
            trace_id=response.trace_id,
            token_count=TokenEstimator.from_chars(len(outcome.content)),
        )

    @classmethod
    def answer_draft(
        cls,
        response: ChatResponse,
        *,
        prefix: str,
        reasoning_effort: ReasoningEffort | None = None,
        context_usage: PlaygroundContextUsage | None = None,
    ) -> PlaygroundMessageDraft:
        """One assistant reply as a stored draft with its per-turn facts."""
        return PlaygroundMessageDraft(
            role=Role.ASSISTANT,
            parts=PlaygroundTranscript.parts_from_response(response.message, prefix=prefix),
            model=response.binding.model,
            provider=response.binding.provider,
            upstream_model=response.binding.upstream_model,
            reasoning_effort=reasoning_effort,
            cached_tokens=response.usage.cached_tokens,
            cost=response.cost,
            context_usage=context_usage,
            trace_id=response.trace_id,
            token_count=response.usage.output_tokens,
        )

    async def tool_rounds(
        self,
        request: ChatRequest,
        response: ChatResponse,
        owner: PrincipalKey,
        *,
        catalog: McpToolCatalog,
        scopes: frozenset[str],
        drafts: MutableSequence[PlaygroundMessageDraft],
        reasoning_effort: ReasoningEffort | None = None,
        skills: SkillContext | None = None,
    ) -> tuple[ChatRequest, ChatResponse]:
        """Execute requested tools and ask again, bounded by rounds.

        Every call is authorized server-side by :class:`McpToolAuthorizer` --
        a model's request is never approved implicitly -- and its typed outcome
        (ok, error, refused, truncated) is stored as a tool result part before
        it is sent back to the model. A ``skill`` call is answered by the
        loader instead of a server: its result carries the skill's template,
        which is how it enters the following rounds' context. A turn that
        exhausts the round budget keeps the pending calls in its transcript
        instead of looping forever.
        """
        registry = self.tool_registry(catalog)
        executor = self.tool_executor(catalog)
        rounds = 0
        while (
            response.message.tool_calls
            and (registry is not None or executor is not None or skills)
            and rounds < self._max_tool_rounds
        ):
            rounds += 1
            messages = list(request.messages)
            messages.append(self.assistant_message(response))
            round_prefix = uuid.uuid4().hex
            for index, call in enumerate(response.message.tool_calls):
                outcome = await self.tool_call_outcome(
                    call,
                    owner=owner,
                    scopes=scopes,
                    registry=registry,
                    executor=executor,
                    skills=skills,
                )
                drafts.append(
                    self.tool_result_draft(
                        response,
                        outcome,
                        prefix=f"{round_prefix}.result-{index}",
                        call_id=call.id,
                    )
                )
                messages.append(self.tool_message(call.id, outcome))
            request = request.model_copy(update={"messages": tuple(messages)})
            response = await self._chat.complete(request, principal=owner)
            drafts.append(
                self.answer_draft(
                    response,
                    prefix=f"{uuid.uuid4().hex}.reply",
                    reasoning_effort=reasoning_effort,
                )
            )
        return request, response

    async def tool_call_outcome(
        self,
        call: ChatToolCall,
        *,
        owner: PrincipalKey,
        scopes: frozenset[str],
        registry: ToolRegistry | None,
        executor: AsyncMcpToolExecutor | None,
        skills: SkillContext | None,
    ) -> ToolOutcome:
        """One requested call: the skill loader or one authorized MCP tool."""
        assist_call = ToolCall(
            call_id=call.id,
            name=call.name,
            arguments=dict(call.arguments),
        )
        if skills is not None and call.name == SkillTool.NAME:
            return SkillTool.invoke(skills, assist_call, scopes=scopes)
        authorized = registry is not None and registry.permits(
            call.name,
            subject=self.subject(owner),
            scopes=scopes,
        )
        if executor is None:
            return ToolOutcome.refused(f"tool {call.name} is not available in this session")
        return await executor.execute(assist_call, authorized=authorized)

    # ---- one turn ----------------------------------------------------------

    async def send(
        self,
        session_id: str,
        owner: PrincipalKey,
        message: str,
        *,
        media: PlaygroundMediaRef | None = None,
        model: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        scopes: frozenset[str] = frozenset(),
        now: datetime | None = None,
    ) -> PlaygroundTurnOutcome:
        """Ask the model for one answer and append the whole turn.

        The prompt is the budgeted history plus the new message, planned
        against the selected model's context window; the answer and the user
        message are appended together under the session's revision, so a
        concurrent turn loses with ``StateConflict`` instead of interleaving.
        The assembled prompt is accounted (one segment per source, the stable
        prefix marked) and stored on the answer together with the
        provider-reported usage. A provider failure appends nothing and
        propagates its normalized error.

        ``model`` overrides the session's default for this turn only; the
        session keeps its own model. ``reasoning_effort`` is recorded on the
        stored answer: the chat contract of this build has no reasoning-effort
        field, so it is never forwarded as a vendor parameter. ``media`` is a
        reference (URL, MIME hint, alt) stored as a ``FileRefPart`` next to the
        text; the bytes stay at the URL's origin.

        The tools of the MCP servers this session enabled are declared to the
        model, and ``scopes`` (the caller's presented permissions) decide
        whether a requested call may run: the server's whitelist and required
        scope are checked for every call, never inferred from the request.
        """
        text = message.strip()
        if not text:
            raise InvalidRequest("the message is required", details={"field": "message"})
        if len(text) > self.MAX_MESSAGE_CHARS:
            raise InvalidRequest(
                f"the message exceeds {self.MAX_MESSAGE_CHARS} characters",
                details={"field": "message", "max_length": self.MAX_MESSAGE_CHARS},
            )
        page = await self.require_page(session_id, owner)
        if page.session.archived:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        prefix = uuid.uuid4().hex
        user_parts: list[MessagePart] = [PlaygroundTranscript.text_part(f"{prefix}.user", text)]
        if media is not None:
            user_parts.append(PlaygroundTranscript.media_part(f"{prefix}.image", media))
        user_message = Message(role=Role.USER, parts=tuple(user_parts))
        effective_model = model or page.session.model
        context = self.context_for(
            page,
            pending=(user_message,),
            budget=self.budget_for(effective_model),
        )
        catalog = await self.tool_catalog(session_id, owner)
        skills = await self.skill_context(session_id, owner, scopes=scopes)
        tools = self.tool_definitions(catalog)
        skill_tool = self.skill_tool_definition(skills)
        if skill_tool is not None:
            tools = tools + (skill_tool,)
        request = PlaygroundTranscript.chat_request(
            context,
            media=await self.resolve_media(context.messages, owner),
            model=effective_model or None,
            max_output_tokens=self._max_output_tokens,
            tools=tools,
        )
        response = await self._chat.complete(request, principal=owner)
        context_usage = PlaygroundContextMeter.measure(
            context,
            counter=self._counter,
            current=user_message,
            tools=request.tools,
            actual=response.usage,
        )
        image_tokens = 0 if media is None else TokenEstimator.IMAGE_INPUT_TOKENS
        drafts: list[PlaygroundMessageDraft] = [
            PlaygroundMessageDraft(
                role=Role.USER,
                parts=user_message.parts,
                model=model or page.session.model,
                token_count=TokenEstimator.from_chars(len(text)) + image_tokens,
            ),
            self.answer_draft(
                response,
                prefix=f"{prefix}.reply",
                reasoning_effort=reasoning_effort,
                context_usage=context_usage,
            ),
        ]
        request, response = await self.tool_rounds(
            request,
            response,
            owner,
            catalog=catalog,
            scopes=scopes,
            drafts=drafts,
            reasoning_effort=reasoning_effort,
            skills=skills,
        )
        appended: PlaygroundAppended = await self._repository.append(
            session_id,
            owner,
            page.session.revision,
            tuple(drafts),
            now=now,
        )
        # The turn is stored; naming the session is a separate, best-effort
        # step, so a slow or failing title model never costs the answer.
        titled: PlaygroundSession | None = None
        try:
            titled = await self.generate_title(session_id, owner, now=now)
        except Exception as exc:  # noqa: BLE001 - a title never fails the turn
            logger.warning("playground title generation failed for %s: %s", session_id, exc)
        if titled is not None:
            appended = appended.model_copy(update={"session": titled})
        return PlaygroundTurnOutcome(appended=appended, response=response)

    async def run_skill(
        self,
        session_id: str,
        owner: PrincipalKey,
        run: SkillRunRequest,
        *,
        model: str | None = None,
        scopes: frozenset[str] = frozenset(),
        now: datetime | None = None,
    ) -> PlaygroundSkillOutcome:
        """Run one enabled skill as one restricted chat call and store its answer.

        The skill must be enabled in the session (the owner's selection) and
        the caller must present its required scope. The request declares
        exactly the whitelist intersection -- the skill's allowed tools, the
        tools of the session's enabled MCP servers and the ones this caller is
        authorized to use -- and the answer is validated against the optional
        output schema before anything is written. The prompt and the answer are
        appended together under the session's revision, so a provider or
        schema failure leaves the session untouched (no half turn).
        """
        page = await self.require_page(session_id, owner)
        if page.session.archived:
            raise StateConflict(
                "playground session is archived",
                details={"session_id": session_id, "state": "archived"},
            )
        skill = self._skills.by_id(run.skill_id)
        if skill is None:
            raise InvalidRequest(
                "unknown skill",
                details={"field": "skill_id", "skill_id": run.skill_id},
            )
        selection = await self.session_tools(session_id, owner)
        if not selection.has(PlaygroundToolKind.SKILL, skill.id):
            raise InvalidRequest(
                "the skill is not enabled in this session",
                details={"field": "skill_id", "skill_id": skill.id, "reason": "not_enabled"},
            )
        if skill.required_scope not in scopes:
            raise NotEntitled(
                "the skill needs a scope this caller does not present",
                details={"skill_id": skill.id},
            )
        catalog = await self.tool_catalog(session_id, owner)
        context = SkillContext.resolve(
            self._skills,
            selection.ids(PlaygroundToolKind.SKILL),
            catalog,
            self.skill_authorizer(catalog),
            subject=self.subject(owner),
            scopes=scopes,
        )
        grant = context.grant(skill.id)
        assert grant is not None  # the selection was checked above
        effective_model = model or page.session.model
        request = ChatRequest(
            messages=(
                ChatMessage(
                    role="user",
                    content=(
                        ChatTextPart(
                            text=skill.bounded(
                                conversation=PlaygroundSummaryPrompt.transcript(page.messages),
                                instruction=run.input,
                            )
                        ),
                    ),
                ),
            ),
            model=effective_model or None,
            max_output_tokens=self._max_output_tokens,
            tools=self.granted_definitions(grant),
        )
        response = await self._chat.complete(request, principal=owner)
        answer = "\n".join(part.text for part in response.message.content)
        skill.validate_output(answer)
        prefix = uuid.uuid4().hex
        drafts: tuple[PlaygroundMessageDraft, ...] = (
            PlaygroundMessageDraft(
                role=Role.USER,
                parts=(
                    PlaygroundTranscript.text_part(
                        f"{prefix}.skill",
                        skill.invocation(run.input),
                    ),
                ),
                model=effective_model,
                token_count=TokenEstimator.from_chars(len(run.input)),
            ),
            self.answer_draft(response, prefix=f"{prefix}.reply"),
        )
        appended = await self._repository.append(
            session_id,
            owner,
            page.session.revision,
            drafts,
            now=now,
        )
        return PlaygroundSkillOutcome(skill=skill, appended=appended, response=response)

    async def resolve_media(
        self,
        messages: Sequence[Message],
        owner: PrincipalKey,
    ) -> Mapping[str, ImagePart]:
        """Inline image parts for the attachment references of *messages*.

        A URL reference needs no resolution (the chat contract carries the
        URL); an attachment reference is read from the local media store and
        sent as strict base64, because the contract has no reference-by-id
        source in this build. A deleted attachment or a missing file is a typed
        refusal, never a silent drop.
        """
        resolved: dict[str, ImagePart] = {}
        for message in messages:
            for part in message.parts:
                if not isinstance(part, FileRefPart):
                    continue
                if PlaygroundMediaRef.is_url(part.media_id):
                    continue
                if self._attachments is None or self._media is None:
                    raise InvalidRequest(
                        "media storage is not configured in this deployment",
                        details={"field": "image_url"},
                    )
                row = await self._attachments.get(part.media_id, owner)
                if row is None:
                    raise InvalidRequest(
                        "the referenced attachment no longer exists",
                        details={"field": "image_url", "reason": "missing_attachment"},
                    )
                payload = await self._media.read(row.storage_key)
                if payload is None:
                    raise InvalidRequest(
                        "the referenced attachment file is missing",
                        details={"field": "image_url", "reason": "missing_payload"},
                    )
                resolved[part.id] = ImagePart(
                    source=Base64Source(
                        media_type=row.mime,
                        data=base64.b64encode(payload).decode("ascii"),
                    ),
                    detail=PlaygroundTranscript.media_detail(part),
                )
        return resolved
