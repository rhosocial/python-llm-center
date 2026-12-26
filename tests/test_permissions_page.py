# tests/test_permissions_page.py

"""The permission declaration, checked against the tables it mirrors.

Two properties matter and neither needs a browser: every scope the application
defines is declared exactly once, and every tool is gated by a declared scope.
Rendering the page then proves the declaration reaches a person, in the six
shipped languages.
"""

from __future__ import annotations

from typing import Any

import pytest
from babel.messages.pofile import read_po

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.app.declarations import (
    HOLDERS,
    RISKS,
    PermissionCatalogue,
)
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.web.i18n import WebI18n
from rhosocial.llm_center.web.routes import WebRoutes, WebTemplates

MINIMAL_ENV = {
    "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
    "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
    "LLM_CENTER_PUBLIC_URL": "https://llm.example.test/",
}

PAGE_MSGIDS = (
    "Permissions",
    "What this application can be asked to do, and what each permission means. "
    "The same table is published machine-readably in the application manifest.",
    "This application",
    "Scopes",
    "Scope",
    "What it allows",
    "Suggested holder",
    "Risk",
    "Enforced on",
    "Related systems",
    "Other applications",
    "No related systems are configured.",
    "Not enumerated by this application",
    "Sign-in",
    "Who may view this page: signed-in callers holding any of %(scopes)s, the same gate "
    "as /admin. Read-only, no database lookup and no secret.",
    *HOLDERS,
    *RISKS,
)

ACCESS_LINE = (
    "Who may view this page: signed-in callers holding any of "
    + ", ".join(sorted(WebRoutes.ADMIN_SCOPES))
    + ", the same gate as /admin. Read-only, no database lookup and no secret."
)


def build_center() -> LlmCenterApp:
    return LlmCenterApp.build(config=LlmCenterConfig.from_env(MINIMAL_ENV))


def render_page(tag: str, **context: Any) -> str:
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    resolved = i18n.match(tag) or "en"
    defaults: dict[str, Any] = {
        "app_name": "LLM Center",
        "lang": resolved,
        "direction": i18n.direction(resolved),
        "languages": i18n.languages(),
        "session": None,
        "csrf_token": "",
        "path": "/admin/permissions",
        "static_prefix": "/static/web",
        "webui_base": "/static/webui",
        "admin_scopes": frozenset(),
    }
    defaults.update(context)
    return templates.render(resolved, "admin_permissions.html", **defaults).body


def test_every_scope_is_declared_exactly_once() -> None:
    declared = [item.scope for item in PermissionCatalogue.declarations()]
    assert len(declared) == len(set(declared))
    assert set(declared) == set(Scopes.ALL)


def test_every_action_uses_a_declared_scope_and_every_declaration_applies() -> None:
    center = build_center()
    specs = tuple(mounted.spec for mounted in center.application.actions)
    declared = {item.scope for item in PermissionCatalogue.declarations()}
    used = {scope for spec in specs for scope in spec.scopes}
    assert used <= declared
    rows = PermissionCatalogue.rows(specs)
    for row in rows:
        assert row.enforced_on or row.surfaces, f"{row.scope} applies nowhere"
        assert row.holder in HOLDERS
        assert row.risk in RISKS


def test_every_mcp_tool_is_gated_by_a_declared_scope() -> None:
    center = build_center()
    mapping = center.mcp_tool_scopes()
    declared = {item.scope for item in PermissionCatalogue.declarations()}
    assert set(mapping.values()) <= declared
    exposed = {
        mounted.spec.mcp.tool
        for mounted in center.application.actions
        if mounted.spec.mcp is not None and "mcp" in mounted.spec.surfaces
    }
    assert set(mapping) == exposed


def test_the_page_names_the_application_its_risks_and_its_tools() -> None:
    center = build_center()
    rows = PermissionCatalogue.rows(tuple(mounted.spec for mounted in center.application.actions))
    page = render_page(
        "en",
        rows=rows,
        application={
            "id": Scopes.APP_ID,
            "purpose": "Serve models and count what is served.",
            "base": "https://llm.example.test",
            "scopes": len(Scopes.ALL),
        },
        related={"Sign-in": "/auth/login"},
        other_apps=None,
        admin_scopes=WebRoutes.ADMIN_SCOPES,
    )
    assert ACCESS_LINE in page
    assert "llm.chat:invoke" in page
    assert "llm_chat" in page
    assert "POST /v1/chat" in page
    assert "https://llm.example.test" in page
    assert "/auth/login" in page
    assert "Not enumerated by this application" in page
    # The declaration never leaks a credential-shaped value.
    assert "sk-" not in page
    assert "Bearer" not in page


def test_the_arabic_page_declares_right_to_left() -> None:
    page = render_page(
        "ar",
        rows=(),
        application={"id": Scopes.APP_ID, "purpose": "—", "base": "", "scopes": 13},
        related={},
        other_apps=None,
    )
    assert 'dir="rtl"' in page
    assert 'lang="ar"' in page


@pytest.mark.parametrize("code", ["zh_CN", "ar", "fr", "ru", "es"])
def test_every_catalog_carries_the_declaration_strings(code: str) -> None:
    path = WebI18n.discover().locales_dir / code / "LC_MESSAGES" / "messages.po"
    with path.open("rb") as stream:
        catalog = read_po(stream)
    for msgid in PAGE_MSGIDS:
        assert msgid in catalog, f"{code} is missing {msgid!r}"
        assert catalog.get(msgid).string, f"{code} has an empty translation for {msgid!r}"
    # The one long sentence must really be translated, not copy the source.
    long_msgid = PAGE_MSGIDS[1]
    assert catalog.get(long_msgid).string != long_msgid
