# src/rhosocial/llm_center/app/verification.py

"""The single credential verifier of this deployment, shared by REST and MCP.

One deployment has one answer to "who is this token's owner", and both surfaces
must ask the same object: a REST call and an MCP tool call carrying the same
bearer credential are the same principal. Two verifiers would mean two JWKS
caches, two ``aud`` decisions and two answers to the row-owner question, and the
first symptom would be a usage row attributed to a different principal on one
surface than on the other.

In ``agentplane`` mode the verification itself is ``JwtTokenVerifier``:
signature, issuer, audience and expiry checked locally against an
``AsyncJwksCache``, with no round trip to the issuer. What is added here is the
method name the REST seam uses. The agentplane access feature resolves a
principal through ``resolve``; the MCP transport verifies a credential through
``verify``. Both are the same operation on the same object.

In ``local`` mode there is no issuer to verify against, and this module
deliberately builds nothing: the one verifier is
:class:`~rhosocial.llm_center.app.local_identity.LocalTokenCredentialSource`,
which answers the same two seams from the deployment's own token table.
"""

from __future__ import annotations

from typing import Any, cast

from mcp.server.auth.provider import AccessToken
from rhosocial.agentplane.errors import Unauthenticated
from rhosocial.agentplane.security.base import Principal
from rhosocial.agentplane.security.credentials import CredentialSource
from rhosocial.agentplane.security.jwks import AsyncJwksCache
from rhosocial.agentplane.security.scopes import ScopeSet
from rhosocial.agentplane.security.verifier import JwtTokenVerifier, resolve_for_sdk

from ..contracts.scopes import Scopes
from .config import LlmCenterConfig


class LlmCenterVerifier(JwtTokenVerifier):
    """A JWKS-backed verifier that answers both agentplane seams.

    Nothing about the verification is reimplemented: this subclass supplies the
    configuration (issuer, audience, the MCP resource identifier and the center's
    closed scope vocabulary) and the REST track's ``resolve`` spelling. A scope
    a token carries that this center has never heard of is dropped, not grounds
    for refusing a token issued for several resources.

    Async only, like the MCP transport it serves: every caller (the REST access
    feature, the MCP middleware and the SDK's own backend) is an ASGI coroutine,
    so a synchronous twin would be a second implementation with nothing to run it.
    """

    @classmethod
    def from_config(
        cls,
        config: LlmCenterConfig,
        *,
        jwks_cache: AsyncJwksCache | None = None,
    ) -> LlmCenterVerifier:
        """Build the deployment verifier from the canonical identity block.

        ``jwks_cache`` lets a test (or an embedder with its own transport) supply
        the key source; the deployment creates one over the configured URI.
        """
        issuer = config.identity_oauth_issuer
        if not issuer:
            raise ValueError("LLM_CENTER_IDENTITY_OAUTH_ISSUER is required to verify JWTs")
        return cls(
            jwks_cache or AsyncJwksCache(config.oauth_jwks_uri_value()),
            issuer=issuer,
            resource=config.credential_resource(),
            audience=[config.identity_oauth_audience],
            scope_set=ScopeSet(Scopes.ALL),
        )

    async def resolve(self, credential: str | None) -> Principal | None:
        """The REST seam's name for :meth:`verify`.

        A credential that parses but is unusable becomes ``None`` here, because
        the REST shell answers one 401 for every unusable credential and must
        not turn a recognised-but-expired token into a 500. The MCP seam gets
        the raised form straight from :meth:`verify`, where
        ``resolve_for_sdk`` logs it and answers the SDK's own ``None``.
        """
        if not credential:
            return None
        try:
            return await self.verify(credential)
        except Unauthenticated:
            return None


class ResolverCredentialSource:
    """A credential source over an injected principal resolver.

    A test or an embedder supplies its own resolver (``AsyncInMemoryUserDirectory``
    in the test suite) instead of a JWKS verifier. The two seams still have to
    be served by one object, so the resolver's ``resolve`` is adapted to the
    ``verify`` the MCP transport calls. There is no authorization server behind
    such a resolver, so it advertises no discovery document.
    """

    def __init__(self, resolver: Any) -> None:
        self._resolver = resolver

    @property
    def resolver(self) -> Any:
        return self._resolver

    def metadata(self) -> dict[str, Any] | None:
        return None

    async def resolve(self, credential: str | None) -> Principal | None:
        return cast(Principal | None, await self._resolver.resolve(credential))

    async def verify(self, token: str) -> Principal | None:
        return await self.resolve(token)

    async def verify_token(self, token: str) -> AccessToken | None:
        return await resolve_for_sdk(self, token)


class CredentialSources:
    """Selection and normalization of the one verifier of a process."""

    @classmethod
    def for_config(cls, config: LlmCenterConfig) -> Any | None:
        """The centrally issued-JWT verifier, or ``None`` in ``local`` mode.

        ``local`` means no central issuer is configured; its credential is an
        opaque token this deployment issued, verified by
        :class:`~rhosocial.llm_center.app.local_identity.LocalTokenCredentialSource`
        over the account table -- never by this JWKS verifier. The local
        verifier is built by the composition root because it needs storage,
        which a configuration object does not have.
        """
        if config.identity_enabled():
            return LlmCenterVerifier.from_config(config)
        return None

    @classmethod
    def normalize(cls, resolver: Any) -> Any:
        """The same resolver when it already speaks both seams, else an adapter."""
        if isinstance(resolver, CredentialSource):
            return resolver
        return ResolverCredentialSource(resolver)
