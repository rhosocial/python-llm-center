# tests/test_local_identity.py

"""The standalone (``local``) identity system: browsers, REST and both MCP surfaces.

One deployment, one answer to "who is this caller". A browser signs in with the
``rhosocial.user`` login surface and carries its signed cookie; an API caller
presents an opaque local token; the Web pages and the REST/MCP shells all resolve
to the same opaque principal key. Nothing here needs Keycloak, a network call or
a running server: the account rows live in an in-process SQLite database and the
transports are driven with ``TestClient``.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from ddl_support import SchemaApplier
from fastapi.testclient import TestClient
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl
from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect
from rhosocial.activerecord.backend.named_expression import resolve_named_expression
from rhosocial.agentplane.errors import ConfigurationError
from rhosocial.agentplane.shell.mcp import PROTOCOL_REVISION
from rhosocial.user.models.identity.models import AsyncUser
from rhosocial.user.models.identity.password import set_password_async
from rhosocial.user.models.identity.profile import AsyncProfileRecord
from rhosocial.user.identity.session import ACTIVE_STATUS, DISABLED_STATUS
from rhosocial.user.models.identity.token import (
    AsyncLocalTokenIssuer,
    AsyncLocalTokenVerifier,
)

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.app.local_identity import (
    LocalIdentity,
    LocalTokenCredentialSource,
)
from rhosocial.llm_center.app.verification import LlmCenterVerifier
from rhosocial.llm_center.contracts.principal import PrincipalKey
from rhosocial.llm_center.contracts.scopes import Scopes
from rhosocial.llm_center.models.impl.postgres import migration, schema
from rhosocial.llm_center.storage.module import LlmStorageModule

PUBLIC = "https://llm.example.test"
WEB_KEY = "local-web-session-key-0123456789"
PASSWORD = "correct horse battery staple"
#: The login name of every account a test creates: the profile's ``username``.
USERNAME = "operator"

#: The deployment's CSRF cookie (``LLM_CENTER_WEB_LOGIN_COOKIE``'s default).
CSRF_COOKIE = "LLM_CENTER_WEB_LOGIN"
#: The deployment's session cookie (``LLM_CENTER_WEB_SESSION_COOKIE``'s default).
SESSION_COOKIE = "LLM_CENTER_WEB_SESSION"

ISSUER = "https://id.example.test/realms/rhosocial"

LOCAL: dict[str, str] = {
    "LLM_CENTER_IDENTITY_SYSTEM": "local",
    "LLM_CENTER_PUBLIC_URL": PUBLIC,
    "LLM_CENTER_WEB_ENABLED": "true",
    "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
}

AGENTPLANE: dict[str, str] = {
    "LLM_CENTER_IDENTITY_SYSTEM": "agentplane",
    "LLM_CENTER_IDENTITY_OAUTH_ISSUER": ISSUER,
    "LLM_CENTER_PUBLIC_URL": PUBLIC,
    "LLM_CENTER_WEB_ENABLED": "true",
    "LLM_CENTER_WEB_SESSION_KEY": WEB_KEY,
}

TEST_TRANSPORT = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["testserver", "127.0.0.1:*", "localhost:*"],
    allowed_origins=["http://testserver"],
)

POSTGRES = PostgresDialect((14, 0, 0))


class NoProvider:
    """A provider that must never be reached: these surfaces only identify callers."""

    async def complete(self, call: Any) -> Any:
        raise AssertionError("a local identity test never calls a provider")

    async def stream(self, call: Any) -> AsyncIterator[Any]:
        raise AssertionError("a local identity test never calls a provider")
        yield  # pragma: no cover - keeps the function an async generator


def tool_call(name: str) -> dict[str, Any]:
    """A ``tools/call`` in the modern single-exchange shape."""
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": {},
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": PROTOCOL_REVISION,
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }


def call_headers(name: str, token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "mcp-protocol-version": PROTOCOL_REVISION,
        "mcp-method": "tools/call",
        "mcp-name": name,
    }


@pytest.fixture
async def storage(tmp_path: Path) -> AsyncIterator[LlmStorageModule]:
    """An in-process SQLite database provisioned by the application's own plan."""
    module = await LlmStorageModule.create(
        lambda: AsyncSQLiteBackend(SQLiteConnectionConfig(database=str(tmp_path / "local.db"))),
        schema=None,
    )
    try:
        await SchemaApplier.provision_module(module)
        yield module
    finally:
        await module.close()


def local_app(storage: LlmStorageModule | None = None, **env: str) -> LlmCenterApp:
    """One local deployment; the identity switch is the only thing under test."""
    return LlmCenterApp.build(
        config=LlmCenterConfig.from_env({**LOCAL, **env}),
        provider=NoProvider(),
        storage=storage,
    )


def agentplane_app(storage: LlmStorageModule | None = None) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=LlmCenterConfig.from_env(AGENTPLANE),
        provider=NoProvider(),
        storage=storage,
    )


async def create_account(
    storage: LlmStorageModule,
    username: str = USERNAME,
    status: str = ACTIVE_STATUS,
) -> int:
    """One local account with a profile and a password: what the sign-in form checks.

    The account is the library's pair -- the identity row and its profile row --
    created in one transaction by the library's own helper, so the login name
    (``user_infos.username``) and the status the session and token verifiers read
    exist exactly as a real deployment provisions them.
    """
    async with storage.connection():
        user = await AsyncProfileRecord.create(
            username,
            f"{username}@example.test",
            status=status,
        )
        await set_password_async(user, PASSWORD)
        return int(user.id or 0)


async def set_status(storage: LlmStorageModule, user_id: int, status: str) -> None:
    """What an operator's disable does: the profile row stops being active."""
    async with storage.connection():
        user = await AsyncUser.find_one(user_id)
        assert user is not None
        await AsyncProfileRecord.update(user, status=status)


async def issue_token(storage: LlmStorageModule, user_id: int, scopes: tuple[str, ...]) -> str:
    async with storage.connection():
        issued = await AsyncLocalTokenIssuer.issue(user_id, scopes)
    return issued.token


async def revoke_token(storage: LlmStorageModule, token: str) -> None:
    async with storage.connection():
        await AsyncLocalTokenIssuer.revoke(token=token)


async def rotate_password(storage: LlmStorageModule, user_id: int) -> None:
    """What a password change does: the account's ``session_epoch`` moves on."""
    async with storage.connection():
        user = await AsyncUser.find_one(user_id)
        assert user is not None
        await set_password_async(user, "another password")


def web_client(app: LlmCenterApp) -> TestClient:
    """A browser speaking https, so the deployment's ``Secure`` cookies come back."""
    return TestClient(app.fastapi(), base_url="https://testserver")


def sign_in(client: TestClient, username: str = USERNAME, password: str = PASSWORD) -> Any:
    """GET the form (to receive the CSRF cookie), then submit it."""
    form = client.get("/auth/login")
    assert form.status_code == 200
    assert "username" in form.text
    csrf = client.cookies.get(CSRF_COOKIE)
    assert csrf
    return client.post(
        "/auth/login",
        data={
            "username": username,
            "password": password,
            "csrf_token": csrf,
            "next": "/",
        },
        follow_redirects=True,
    )


# ---- storage: the identity tables belong to this deployment -----------------

SQLITE = SQLiteDialect()

#: A qualified name as PostgreSQL renders it, whichever quoting the dialect uses.
QUALIFIED_USERS = re.compile(r'(?:"llm"|llm)\."users"')

#: What the provisioning plan hands every identity statement.
IDENTITY_SCHEMA = schema.SCHEMA


async def test_the_provisioning_plan_creates_the_local_identity_tables(
    storage: LlmStorageModule,
) -> None:
    async with storage.connection() as backend:
        for table in schema.LOCAL_IDENTITY_TABLES:
            assert await backend.introspector.table_exists(table), table
        token_indexes = {
            info.name for info in await backend.introspector.list_indexes("local_tokens")
        }
        profile_indexes = {
            info.name for info in await backend.introspector.list_indexes("user_infos")
        }
    assert {"idx_local_tokens_user"} <= token_indexes
    assert {"idx_user_infos_status"} <= profile_indexes
    # They are the library's declarations, not a second copy in this module.
    assert schema.LlmLocalIdentityDdl.TABLES == (
        "users",
        "user_infos",
        "password_auths",
        "local_tokens",
    )


def test_the_provisioning_plan_qualifies_the_identity_statements() -> None:
    """The library's DDL names the deployment schema, references included.

    The library's named queries take ``schema``, so the identity tables (and
    every foreign key they declare) are bound to ``llm`` explicitly instead of
    inheriting the provisioning connection's ``search_path``. That is what keeps
    a ``REFERENCES "users"`` from binding to another schema's table.
    """
    planned = {
        params["table"]: params
        for definition, params in migration.LlmSchemaPlan.provision_steps(schema=IDENTITY_SCHEMA)
        if definition.endswith(".create_local_identity_table")
    }
    assert planned["user_infos"] == {"table": "user_infos", "schema": IDENTITY_SCHEMA}

    def rendered(definition: str, **params: Any) -> str:
        """The statement the provisioning plan emits, as PostgreSQL renders it."""
        return resolve_named_expression(
            migration.LlmSchemaPlan.qualify(definition),
            POSTGRES,
            {**params, "schema": IDENTITY_SCHEMA},
        ).to_sql()[0]

    users = rendered("create_local_identity_table", table="users")
    assert users.startswith('CREATE TABLE IF NOT EXISTS "llm"."users"')

    infos = rendered("create_local_identity_table", table="user_infos")
    assert infos.startswith('CREATE TABLE IF NOT EXISTS "llm"."user_infos"')
    assert re.search(r'REFERENCES\s+(?:"llm"|llm)\."users"', infos)
    assert '"uq_user_infos_username"' in infos

    tokens = rendered("create_local_identity_table", table="local_tokens")
    assert re.search(r'REFERENCES\s+(?:"llm"|llm)\."users"', tokens)

    status_index = rendered(
        "create_local_identity_index", table="user_infos", index="idx_user_infos_status"
    )
    assert status_index.startswith('CREATE INDEX IF NOT EXISTS "idx_user_infos_status"')
    assert 'ON "llm"."user_infos"' in status_index

    dropped = rendered("drop_local_identity_table", table="user_infos")
    assert dropped.startswith('DROP TABLE IF EXISTS "llm"."user_infos"')

    # A dialect with no schema namespace keeps the plain name: SQLite refuses a
    # qualified one, and there the database *is* the namespace.
    plain = schema.create_local_identity_table(
        SQLITE, table="user_infos", schema=IDENTITY_SCHEMA
    ).to_sql()[0]
    assert plain.startswith('CREATE TABLE IF NOT EXISTS "user_infos"')
    assert '"llm"' not in plain


def test_the_identity_ddl_without_a_schema_leaves_the_names_unqualified() -> None:
    """``schema=None`` is the previous statement: the caller's own resolution."""
    plain = schema.create_local_identity_table(POSTGRES, table="users").to_sql()[0]
    assert plain.startswith('CREATE TABLE IF NOT EXISTS "users"')
    assert QUALIFIED_USERS.search(plain) is None


# ---- browsers: the sign-in form, its cookie and the Web session -------------


async def test_the_local_identity_does_not_need_an_authorization_server(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    assert isinstance(app.local_identity, LocalIdentity)
    assert app.credential_source is app.local_identity.verifier
    assert app.credential_source.metadata() is None
    assert app.resolver is app.credential_source


async def test_a_local_deployment_without_storage_refuses_the_storage_only_surfaces() -> None:
    app = local_app()
    assert app.credential_source is None
    with pytest.raises(ConfigurationError):
        app.mcp_server()


async def test_login_sets_the_browser_session_and_the_pages_believe_it(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    await create_account(storage)
    client = web_client(app)

    anonymous = client.get("/", follow_redirects=False)
    assert anonymous.status_code == 303
    assert anonymous.headers["location"].startswith("/login")

    signed_in = sign_in(client)
    assert signed_in.status_code == 200
    assert "Sign out" in signed_in.text
    assert client.cookies.get(SESSION_COOKIE)

    # The session carries this center's scope vocabulary, so a page that
    # requires a scope answers instead of refusing.
    models = client.get("/models")
    assert models.status_code == 200


async def test_a_wrong_password_is_refused_without_a_session(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    await create_account(storage)
    client = web_client(app)
    answered = sign_in(client, password="not the password")
    assert answered.status_code == 401
    assert client.cookies.get(SESSION_COOKIE) is None


async def test_the_login_name_is_the_profile_username_and_not_the_numeric_id(
    storage: LlmStorageModule,
) -> None:
    """The form asks for ``user_infos.username``: the id is an internal key.

    ``users`` carries no name, so the deployment's profile row is what a browser
    types. Signing in with the account id is not a weaker spelling of the same
    thing -- it is simply not a name, and the surface refuses it exactly like an
    unknown username (same work, same answer).
    """
    app = local_app(storage)
    user_id = await create_account(storage)
    client = web_client(app)

    refused = sign_in(client, username=str(user_id))
    assert refused.status_code == 401
    assert client.cookies.get(SESSION_COOKIE) is None

    signed_in = sign_in(client, username=USERNAME)
    assert signed_in.status_code == 200
    assert client.cookies.get(SESSION_COOKIE)


async def test_a_disabled_profile_cannot_sign_in(storage: LlmStorageModule) -> None:
    """``user_infos.status`` is the switch: a disabled account gets no cookie."""
    app = local_app(storage)
    user_id = await create_account(storage)
    await set_status(storage, user_id, DISABLED_STATUS)
    client = web_client(app)

    refused = sign_in(client)
    assert refused.status_code == 403
    assert client.cookies.get(SESSION_COOKIE) is None
    assert client.get("/", follow_redirects=False).status_code == 303


async def test_a_disabled_profile_revokes_the_session_it_already_had(
    storage: LlmStorageModule,
) -> None:
    """Disabling an account invalidates a cookie issued while it was active."""
    app = local_app(storage)
    user_id = await create_account(storage)
    client = web_client(app)
    assert sign_in(client).status_code == 200
    assert client.get("/models").status_code == 200

    await set_status(storage, user_id, DISABLED_STATUS)
    stale = client.get("/", follow_redirects=False)
    assert stale.status_code == 303
    assert stale.headers["location"].startswith("/login")


async def test_a_disabled_profile_revokes_its_api_tokens(storage: LlmStorageModule) -> None:
    """The token verifier re-reads the same status row the form does."""
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    client = TestClient(app.fastapi())
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    await set_status(storage, user_id, DISABLED_STATUS)
    refused = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert refused.status_code == 401


async def test_sign_out_clears_the_browser_session(storage: LlmStorageModule) -> None:
    app = local_app(storage)
    await create_account(storage)
    client = web_client(app)
    page = sign_in(client)
    assert page.status_code == 200

    match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
    assert match is not None
    signed_out = client.post("/logout", data={"csrf_token": match.group(1)}, follow_redirects=False)
    assert signed_out.status_code == 303
    assert client.get("/", follow_redirects=False).status_code == 303


async def test_the_login_page_renders_in_the_host_shell(storage: LlmStorageModule) -> None:
    """The library's page extends this application's base shell, in six languages."""
    app = local_app(storage)
    client = web_client(app)

    english = client.get("/auth/login", headers={"accept-language": "en"})
    assert english.status_code == 200
    assert '<html lang="en" dir="ltr">' in english.text
    assert 'action="/auth/login"' in english.text
    assert 'name="csrf_token"' in english.text
    assert "Sign in" in english.text
    assert "/static/web/app.css" in english.text

    arabic = client.get("/auth/login", headers={"accept-language": "ar"})
    assert arabic.status_code == 200
    assert 'dir="rtl"' in arabic.text


async def test_the_browser_session_names_the_same_principal_as_a_token(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    token_principal = await app.credential_source.resolve(token)
    assert token_principal is not None
    token_key = PrincipalKey.from_identity(token_principal)

    assert LocalIdentity.principal_key(str(user_id)) == token_key
    assert token_key.issuer == "local"
    assert token_key.subject == str(user_id)


async def test_a_rotation_revokes_the_browser_session(storage: LlmStorageModule) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    client = web_client(app)
    assert sign_in(client).status_code == 200

    await rotate_password(storage, user_id)
    stale = client.get("/", follow_redirects=False)
    assert stale.status_code == 303
    assert stale.headers["location"].startswith("/login")


# ---- API callers: one verifier for REST and both MCP surfaces ---------------


async def test_a_local_token_authorises_rest(storage: LlmStorageModule) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    client = TestClient(app.fastapi())
    response = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200


async def test_a_revoked_token_is_unauthorised_on_rest(storage: LlmStorageModule) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    await revoke_token(storage, token)
    client = TestClient(app.fastapi())
    response = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


async def test_a_token_without_the_scope_is_refused_on_rest(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.USAGE_READ,))
    client = TestClient(app.fastapi())
    response = client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 403


async def test_local_tokens_authorise_the_full_mcp_surface(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    assert app.mcp_server()._token_verifier is app.credential_source

    with TestClient(app.mcp_asgi_app(transport_security=TEST_TRANSPORT)) as client:
        allowed = client.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", token),
        )
    assert allowed.status_code == 200, allowed.text
    assert "models" in allowed.text


async def test_local_tokens_authorise_the_self_service_mcp_surface(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    assert app.self_service_mcp_server()._token_verifier is app.credential_source

    with TestClient(app.self_service_mcp_asgi_app(transport_security=TEST_TRANSPORT)) as client:
        allowed = client.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", token),
        )
    assert allowed.status_code == 200, allowed.text
    assert "models" in allowed.text


async def test_a_revoked_token_is_unauthorised_on_the_mcp_surface(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    await revoke_token(storage, token)
    with TestClient(app.mcp_asgi_app(transport_security=TEST_TRANSPORT)) as client:
        response = client.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", token),
        )
    assert response.status_code == 401


async def test_the_token_verifier_is_one_instance_across_all_surfaces(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    source = app.credential_source
    assert app.mcp_server()._token_verifier is source
    assert app.self_service_mcp_server()._token_verifier is source
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))

    principal = await source.verify(token)
    assert principal is not None
    sdk_view = await source.verify_token(token)
    assert isinstance(sdk_view, AccessToken)
    assert sdk_view.resource == f"{PUBLIC}/mcp"
    assert sdk_view.subject == str(user_id)
    assert sdk_view.scopes == [Scopes.MODELS_READ]


async def test_the_resource_is_emitted_by_the_library_verifier(
    storage: LlmStorageModule,
) -> None:
    """The resource rides on the verifier's own answer; no adapter stamps it.

    ``AsyncLocalTokenVerifier`` is constructed with the deployment's resource and
    reports it on both answers, so nothing between the verifier and the surfaces
    has to rewrite a token's ``resource``.
    """
    app = local_app(storage)
    verifier = app.local_identity.verifier.verifier
    assert verifier.resource == f"{PUBLIC}/mcp"
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))

    async with storage.connection():
        principal = await verifier.verify(token)
    assert principal is not None
    assert principal.resource == f"{PUBLIC}/mcp"

    sdk_view = await app.credential_source.verify_token(token)
    assert sdk_view is not None
    assert sdk_view.resource == principal.resource


async def test_the_mcp_transport_accepts_a_local_token_with_the_sdk_resource_check_on(
    storage: LlmStorageModule,
) -> None:
    """The SDK's resource validation passes on the verifier's answer alone.

    An MCP server built with the SDK's own ``validate_token_resource=True``
    refuses a token whose ``resource`` is not its ``resource_server_url``. A
    local token carries the resource because the verifier stamped it, so the
    scope-owning credential source needs no resource patch for this transport to
    admit the caller. The second server below proves the check is actually in
    force: the same token, wrapped the same way, is refused when the verifier was
    told a different resource.
    """
    app = local_app(storage)
    user_id = await create_account(storage)
    token = await issue_token(storage, user_id, (Scopes.MODELS_READ,))
    settings = AuthSettings(
        issuer_url=AnyHttpUrl(PUBLIC),
        resource_server_url=AnyHttpUrl(f"{PUBLIC}/mcp"),
        required_scopes=[],
        validate_token_resource=True,
    )
    server = MCPServer(
        "local identity",
        auth=settings,
        token_verifier=app.credential_source,
    )
    elsewhere = LocalTokenCredentialSource(
        storage=storage,
        verifier=AsyncLocalTokenVerifier(
            app.local_identity.seams, resource="https://other.test/mcp"
        ),
        scopes=frozenset(Scopes.ALL),
    )
    mismatched = MCPServer(
        "another resource",
        auth=settings,
        token_verifier=elsewhere,
    )
    with TestClient(server.streamable_http_app(transport_security=TEST_TRANSPORT)) as client:
        accepted = client.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", token),
        )
        strangers = client.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", "not-a-local-token"),
        )
    with TestClient(mismatched.streamable_http_app(transport_security=TEST_TRANSPORT)) as client:
        wrong_resource = client.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", token),
        )
    assert accepted.status_code == 200, accepted.text
    assert strangers.status_code == 401
    assert wrong_resource.status_code == 401


# ---- discovery: nothing to discover in local mode ---------------------------


async def test_the_protected_resource_document_is_a_404_in_local_mode(
    storage: LlmStorageModule,
) -> None:
    app = local_app(storage)
    full = TestClient(app.mcp_asgi_app(transport_security=TEST_TRANSPORT))
    assert full.get("/.well-known/oauth-protected-resource").status_code == 404
    with TestClient(
        app.self_service_mcp_asgi_app(transport_security=TEST_TRANSPORT)
    ) as self_service:
        document = self_service.get("/.well-known/oauth-protected-resource")
    assert document.status_code == 404
    assert document.json() == {"error": "not_found"}


# ---- agentplane mode is untouched by all of this ---------------------------


async def test_agentplane_mode_builds_the_jwks_verifier_and_never_a_local_one(
    storage: LlmStorageModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(cls: Any, **kwargs: Any) -> Any:
        raise AssertionError("the local identity system was constructed in agentplane mode")

    monkeypatch.setattr(LocalIdentity, "build", classmethod(refuse))
    app = agentplane_app(storage)
    assert app.local_identity is None
    assert isinstance(app.credential_source, LlmCenterVerifier)
    assert app.credential_source.metadata() == {
        "authorization_servers": [ISSUER],
        "jwks_uri": f"{ISSUER}/protocol/openid-connect/certs",
    }
    for surface in (
        app.mcp_asgi_app(transport_security=TEST_TRANSPORT),
        app.self_service_mcp_asgi_app(transport_security=TEST_TRANSPORT),
    ):
        with TestClient(surface) as client:
            assert client.get("/.well-known/oauth-protected-resource").status_code == 200

    client = web_client(app)
    assert (
        client.get("/v1/models", headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    )
