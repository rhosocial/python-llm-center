# src/rhosocial/llm_center/web/__init__.py

"""The server-rendered Web surface: developer portal and administration console.

The package is optional: it is imported only when ``LLM_CENTER_WEB_ENABLED``
is set, and its third-party needs (Jinja2, Babel) live in the ``web`` extra.
"""

from __future__ import annotations

from .csrf import CsrfProtector, CsrfRejectedError
from .i18n import WebI18n
from .identity import (
    IdentityError,
    IdentityProvider,
    KeycloakIdentityProvider,
    LoginTransaction,
    Pkce,
    WebIdentity,
)
from .playground import PlaygroundToolState, PlaygroundTurn, PlaygroundTurnResult
from .session import (
    Clock,
    FixedClock,
    SessionCodec,
    SessionCookie,
    SignedCookie,
    SystemClock,
    WebSession,
)

__all__ = [
    "Clock",
    "CsrfProtector",
    "CsrfRejectedError",
    "FixedClock",
    "IdentityError",
    "IdentityProvider",
    "KeycloakIdentityProvider",
    "LoginTransaction",
    "Pkce",
    "PlaygroundToolState",
    "PlaygroundTurn",
    "PlaygroundTurnResult",
    "SessionCodec",
    "SessionCookie",
    "SignedCookie",
    "SystemClock",
    "WebI18n",
    "WebIdentity",
    "WebSession",
]
