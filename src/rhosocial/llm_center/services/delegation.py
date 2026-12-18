# src/rhosocial/llm_center/services/delegation.py

"""The delegated-access use cases over links and usage.

What a delegated token may show is decided here, once, for every surface:
the Web page, the REST route and the MCP tool all call this service, so the
semantics of a token cannot drift between protocols. The plaintext token is
hashed inside the repository; this service only passes it through and never
puts it into an error, a detail or a log line.

Async-only on purpose: it is consumed by the async dispatch path and depends
on the async storage seam, which has no sync twin (see ``AGENTS.md``).
"""

from __future__ import annotations

from datetime import datetime

from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.admin import UsageQuery
from ..contracts.delegation import (
    DelegatedChannel,
    DelegatedLinkCreated,
    DelegatedLinkCreateInput,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkView,
    DelegatedScopePolicy,
    DelegatedUsageView,
    DelegatedUseOutcome,
)
from ..contracts.errors import InvalidRequest, LlmCenterError, NotEntitled
from ..contracts.observability import RequestLogQuery
from ..contracts.principal import PrincipalKey
from ..storage.repositories import AsyncDelegatedLinkRepository, AsyncUsageRepository


class AsyncDelegatedAccessService:
    """Issue delegated links and redeem them into one principal's usage view.

    Redemption is the only operation a token holder can reach: it counts one
    use (atomically, in the repository), requires the link to grant
    ``llm.usage:read``, and reads the delegated principal's usage summary and
    recent request metadata. No content is ever read, and no end-user token is
    forwarded anywhere -- the delegated token is the whole credential.
    """

    #: How many recent requests one delegated view lists.
    RECENT_REQUESTS = 25

    def __init__(
        self,
        links: AsyncDelegatedLinkRepository | None,
        usage: AsyncUsageRepository | None,
    ) -> None:
        self._links = links
        self._usage = usage

    @property
    def links(self) -> AsyncDelegatedLinkRepository | None:
        return self._links

    @property
    def usage(self) -> AsyncUsageRepository | None:
        return self._usage

    def require_links(self) -> AsyncDelegatedLinkRepository:
        """The link repository, or the normalized 503 when storage is absent."""
        if self._links is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._links

    def require_usage(self) -> AsyncUsageRepository:
        """The usage repository, or the normalized 503 when storage is absent."""
        if self._usage is None:
            raise ServiceUnavailable("operational storage is not configured")
        return self._usage

    async def create(
        self,
        data: DelegatedLinkCreateInput,
        *,
        web_base_url: str | None = None,
        now: datetime | None = None,
    ) -> DelegatedLinkCreated:
        """Issue one link; the answer carries the only copy of the token."""
        issued = await self.require_links().create(data, now=now)
        return DelegatedLinkCreated.from_issue(issued, web_base_url=web_base_url)

    async def list(self, query: DelegatedLinkQuery) -> DelegatedLinkList:
        """One page of links, metadata only, never a token."""
        return await self.require_links().list(query)

    async def revoke(self, link_id: int) -> DelegatedLinkView:
        """Revoke one link; a second revoke is idempotent."""
        return await self.require_links().revoke(link_id)

    async def redeem_usage(
        self,
        token: str,
        *,
        channel: DelegatedChannel,
        actor: PrincipalKey | None = None,
        now: datetime | None = None,
    ) -> DelegatedUsageView:
        """Spend one use of *token* and return the delegated principal's usage.

        Unknown tokens are ``invalid_request`` (the presented value is not a
        credential the center knows); a known but expired, revoked or
        exhausted link is ``not_entitled`` with the reason in ``details``. No
        error repeats the token.
        """
        redemption = await self.require_links().redeem(
            token,
            channel=channel,
            actor=actor,
            now=now,
        )
        if not redemption.granted:
            raise self.refusal_error(redemption.outcome)
        link = redemption.link
        if link is None:  # pragma: no cover - a grant always carries its view
            raise ServiceUnavailable("delegated redemption returned no link")
        if not DelegatedScopePolicy.grants_usage(link.scopes):
            raise NotEntitled(
                "the delegated link does not grant usage access",
                details={"reason": "missing_scope"},
            )
        principal = link.principal
        summary = await self.require_usage().summarize(
            UsageQuery(
                principal_issuer=principal.issuer,
                principal_subject=principal.subject,
            )
        )
        requests = await self.require_usage().list_requests(
            RequestLogQuery(
                principal_issuer=principal.issuer,
                principal_subject=principal.subject,
                limit=self.RECENT_REQUESTS,
            )
        )
        return DelegatedUsageView(principal=principal, usage=summary, requests=requests)

    @staticmethod
    def refusal_error(outcome: DelegatedUseOutcome) -> LlmCenterError:
        """Map a refused redemption onto the normalized error vocabulary."""
        if outcome == "invalid":
            return InvalidRequest("the delegated token is not recognized")
        messages = {
            "expired": "the delegated link has expired",
            "revoked": "the delegated link was revoked",
            "exhausted": "the delegated link has no uses left",
        }
        return NotEntitled(
            messages.get(outcome, "the delegated link cannot be used"),
            details={"reason": outcome},
        )
