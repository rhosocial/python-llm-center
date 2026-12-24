# tests/test_identity_mcp.py

"""The identity switch and the MCP surface it wires.

Two things are checked here: the canonical ``LLM_CENTER_IDENTITY_*`` block
selects exactly one identity system and derives its defaults, and the MCP
transport is actually assembled around the verifier REST uses — with the RFC 9728
document at the origin root and one scope per tool enforced from the same
declarations.
"""

from __future__ import annotations

import json
import time
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from mcp.server.transport_security import TransportSecuritySettings
from rhosocial.agentplane.errors import ConfigurationError
from rhosocial.agentplane.security.base import Principal
from rhosocial.agentplane.security.jwks import AsyncJwksCache
from rhosocial.agentplane.shell.mcp import PROTOCOL_REVISION

from rhosocial.llm_center.app.application import LlmCenterApp
from rhosocial.llm_center.app.config import LlmCenterConfig
from rhosocial.llm_center.app.verification import LlmCenterVerifier
from rhosocial.llm_center.contracts.scopes import Scopes

ISSUER = "https://id.example.test/realms/rhosocial"
PUBLIC = "https://llm.example.test"

CANONICAL: dict[str, str] = {
    "LLM_CENTER_IDENTITY_SYSTEM": "agentplane",
    "LLM_CENTER_IDENTITY_OAUTH_ISSUER": ISSUER,
    "LLM_CENTER_PUBLIC_URL": PUBLIC,
}

#: The scopes at least one MCP tool requires; a declared scope backing no tool
#: is deliberately not advertised.
MCP_USED_SCOPES = {
    Scopes.CHAT_INVOKE,
    Scopes.EMBEDDINGS_INVOKE,
    Scopes.MODELS_READ,
    Scopes.PROVIDERS_READ,
    Scopes.PROVIDERS_ADMIN,
    Scopes.MODELS_ADMIN,
    Scopes.USAGE_READ,
    Scopes.EVALS_ADMIN,
    Scopes.EVALS_READ,
}


#: The Host/Origin allowlist a test client dials; the deployment's own list
#: comes from ``LLM_CENTER_PUBLIC_URL`` and names the public host instead.
TEST_TRANSPORT = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["testserver", "127.0.0.1:*", "localhost:*"],
    allowed_origins=["http://testserver"],
)


class TokenResolver:
    """One fixed bearer token on top of one principal, for the transport tests."""

    def __init__(self, principal: Principal) -> None:
        self._principal = principal

    async def resolve(self, credential: str | None) -> Principal | None:
        return self._principal if credential == "token" else None


def build_app(env: dict[str, str], *, resolver: Any = None) -> LlmCenterApp:
    return LlmCenterApp.build(
        config=LlmCenterConfig.from_env(env),
        resolver=resolver,
    )


def agentplane_app() -> LlmCenterApp:
    return build_app(CANONICAL)


def tool_call(name: str) -> dict[str, Any]:
    """A ``tools/call`` in the modern (2026-07-28) single-exchange shape."""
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
    """The bearer plus the routing headers the SDK checks against the body."""
    return {
        "Authorization": f"Bearer {token}",
        "mcp-protocol-version": PROTOCOL_REVISION,
        "mcp-method": "tools/call",
        "mcp-name": name,
    }


# ---- the identity switch --------------------------------------------------


def test_the_canonical_block_selects_agentplane_and_derives_its_defaults() -> None:
    config = LlmCenterConfig.from_env(CANONICAL)
    assert config.identity_system == "agentplane"
    assert config.identity_enabled() is True
    assert config.public_base_url == PUBLIC
    assert config.identity_oauth_audience == "llm-center"
    assert config.oauth_jwks_uri_value() == f"{ISSUER}/protocol/openid-connect/certs"
    assert config.mcp_resource_url() == f"{PUBLIC}/mcp"


def test_explicit_coordinates_win_over_derived_ones() -> None:
    config = LlmCenterConfig.from_env(
        {
            **CANONICAL,
            "LLM_CENTER_IDENTITY_OAUTH_AUDIENCE": "llm",
            "LLM_CENTER_IDENTITY_OAUTH_JWKS_URI": "https://keys.example.test/certs",
            "LLM_CENTER_IDENTITY_RESOURCE": "https://api.example.test/mcp",
        }
    )
    assert config.identity_oauth_audience == "llm"
    assert config.oauth_jwks_uri_value() == "https://keys.example.test/certs"
    assert config.mcp_resource_url() == "https://api.example.test/mcp"


def test_the_legacy_keycloak_names_are_aliases_read_after_the_canonical_block() -> None:
    legacy = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_KEYCLOAK_ISSUER": ISSUER,
            "LLM_CENTER_KEYCLOAK_AUDIENCE": "legacy",
            "LLM_CENTER_PUBLIC_BASE_URL": PUBLIC,
        }
    )
    assert legacy.identity_system == "agentplane"
    assert legacy.identity_oauth_issuer == ISSUER
    assert legacy.identity_oauth_audience == "legacy"
    assert legacy.public_base_url == PUBLIC

    canonical = LlmCenterConfig.from_env(
        {
            **CANONICAL,
            "LLM_CENTER_IDENTITY_OAUTH_AUDIENCE": "llm-center",
            "LLM_CENTER_IDENTITY_OAUTH_JWKS_URI": "https://keys.example.test/certs",
            "LLM_CENTER_KEYCLOAK_ISSUER": "https://legacy-issuer.example.test",
            "LLM_CENTER_KEYCLOAK_AUDIENCE": "legacy",
            "LLM_CENTER_KEYCLOAK_JWKS_URI": "https://legacy-keys.example.test/certs",
            "LLM_CENTER_PUBLIC_BASE_URL": "https://legacy.example.test",
        }
    )
    assert canonical.identity_oauth_issuer == ISSUER
    assert canonical.identity_oauth_audience == "llm-center"
    assert canonical.oauth_jwks_uri_value() == "https://keys.example.test/certs"
    assert canonical.public_base_url == PUBLIC


def test_an_issuer_alone_selects_agentplane_and_nothing_selects_local() -> None:
    derived = LlmCenterConfig.from_env({"LLM_CENTER_KEYCLOAK_ISSUER": ISSUER})
    assert derived.identity_system == "agentplane"

    local = LlmCenterConfig.from_env({})
    assert local.identity_system == "local"
    assert local.identity_enabled() is False


def test_one_deployment_refuses_the_other_systems_coordinates() -> None:
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "agentplane",
                "LLM_CENTER_PUBLIC_URL": PUBLIC,
            }
        )
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "agentplane",
                "LLM_CENTER_IDENTITY_OAUTH_ISSUER": "http://id.example.test",
            }
        )
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "local",
                "LLM_CENTER_IDENTITY_OAUTH_ISSUER": ISSUER,
            }
        )
    with pytest.raises(ValueError):
        LlmCenterConfig.from_env(
            {
                "LLM_CENTER_IDENTITY_SYSTEM": "local",
                "LLM_CENTER_IDENTITY_OAUTH_JWKS_URI": "https://keys.example.test/certs",
            }
        )


def test_loopback_http_issuers_are_accepted_for_development() -> None:
    config = LlmCenterConfig.from_env(
        {
            "LLM_CENTER_IDENTITY_SYSTEM": "agentplane",
            "LLM_CENTER_IDENTITY_OAUTH_ISSUER": "http://localhost:8080/realms/rhosocial",
            "LLM_CENTER_PUBLIC_URL": "http://localhost:8000",
        }
    )
    assert config.identity_oauth_issuer == "http://localhost:8080/realms/rhosocial"


# ---- one verifier, two surfaces ------------------------------------------


def test_rest_and_mcp_are_served_by_the_same_verifier() -> None:
    app = agentplane_app()
    assert isinstance(app.credential_source, LlmCenterVerifier)
    assert app.resolver is app.credential_source

    server = app.mcp_server()
    assert server._token_verifier is app.credential_source
    assert server.settings.auth is not None
    assert str(server.settings.auth.issuer_url).rstrip("/") == ISSUER
    assert str(server.settings.auth.resource_server_url).rstrip("/") == f"{PUBLIC}/mcp"


def test_rest_rejects_an_unusable_credential_with_the_shared_verifier() -> None:
    client = TestClient(agentplane_app().fastapi())
    response = client.get("/v1/models", headers={"Authorization": "Bearer not-a-jwt"})
    assert response.status_code == 401


def test_local_mode_refuses_to_serve_mcp_without_a_verifier() -> None:
    app = build_app({"LLM_CENTER_PUBLIC_URL": PUBLIC})
    assert app.credential_source is None
    with pytest.raises(ConfigurationError):
        app.mcp_server()


def signing_key() -> tuple[Any, dict[str, Any]]:
    """One RSA key pair and the JWKS document that publishes it."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    published: dict[str, Any] = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    published.update({"kid": "test-key", "use": "sig", "alg": "RS256"})
    return key, {"keys": [published]}


def signed_token(key: Any, scopes: str) -> str:
    """A token the configured issuer would mint for this deployment."""
    now = int(time.time())
    return jwt.encode(
        {
            "iss": ISSUER,
            "aud": "llm-center",
            "sub": "user-1",
            "client_id": "agent",
            "scope": scopes,
            "iat": now,
            "exp": now + 300,
        },
        key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )


def test_the_shared_verifier_admits_a_signed_token_on_both_surfaces() -> None:
    key, document = signing_key()
    config = LlmCenterConfig.from_env(CANONICAL)

    async def fetch(uri: str) -> Any:
        return document

    verifier = LlmCenterVerifier.from_config(
        config,
        jwks_cache=AsyncJwksCache(config.oauth_jwks_uri_value(), fetch=fetch),
    )
    app = LlmCenterApp.build(config=config, resolver=verifier)
    assert app.resolver is verifier
    assert app.credential_source is verifier

    token = signed_token(key, Scopes.MODELS_READ)
    rest = TestClient(app.fastapi()).get("/v1/models", headers={"Authorization": f"Bearer {token}"})
    assert rest.status_code == 200

    mcp = TestClient(app.mcp_asgi_app(transport_security=TEST_TRANSPORT))
    denied = mcp.post(
        "/mcp",
        json=tool_call("llm_chat"),
        headers=call_headers("llm_chat", signed_token(key, Scopes.MODELS_READ)),
    )
    assert denied.status_code == 403
    assert denied.json()["error"] == "insufficient_scope"
    # The SDK's own session manager needs the ASGI lifespan, which the context
    # manager runs; the 403 above is answered before the SDK is reached.
    with TestClient(app.mcp_asgi_app(transport_security=TEST_TRANSPORT)) as session:
        allowed = session.post(
            "/mcp",
            json=tool_call("llm_models_list"),
            headers=call_headers("llm_models_list", signed_token(key, Scopes.MODELS_READ)),
        )
    assert allowed.status_code == 200, allowed.text
    assert "models" in allowed.text


# ---- the transport assembly ----------------------------------------------


def test_the_protected_resource_document_is_served_at_the_origin_root() -> None:
    client = TestClient(agentplane_app().mcp_asgi_app())
    document = client.get("/.well-known/oauth-protected-resource")
    assert document.status_code == 200
    payload = document.json()
    assert payload["resource"] == f"{PUBLIC}/mcp"
    assert payload["authorization_servers"] == [ISSUER]
    assert payload["jwks_uri"] == f"{ISSUER}/protocol/openid-connect/certs"
    assert payload["bearer_methods_supported"] == ["header"]
    assert payload["resource_name"] == "LLM Center"
    assert set(payload["scopes_supported"]) == MCP_USED_SCOPES

    # RFC 9728 locates the document by inserting the well-known suffix before
    # the resource path; both spellings must answer.
    under_path = client.get("/.well-known/oauth-protected-resource/mcp")
    assert under_path.status_code == 200
    assert under_path.json() == payload


def test_every_mounted_tool_has_its_declared_scope() -> None:
    app = agentplane_app()
    mounted = set(app.mcp_server()._tool_manager._tools)
    mapping = app.mcp_tool_scopes()
    assert set(mapping) == mounted
    assert mapping["llm_chat"] == Scopes.CHAT_INVOKE
    assert mapping["llm_models_list"] == Scopes.MODELS_READ
    assert mapping["llm_embeddings"] == Scopes.EMBEDDINGS_INVOKE
    # The delegated token in the arguments is the credential, so this tool
    # deliberately requires no scope.
    assert mapping["llm_delegated_usage"] == ""
    assert {scope for scope in mapping.values() if scope} == MCP_USED_SCOPES


def test_a_token_without_the_tools_scope_is_a_403() -> None:
    principal = Principal("user-1", frozenset({Scopes.MODELS_READ}), client_id="agent")
    app = build_app(CANONICAL, resolver=TokenResolver(principal))
    client = TestClient(app.mcp_asgi_app(transport_security=TEST_TRANSPORT))
    response = client.post(
        "/mcp",
        json=tool_call("llm_chat"),
        headers=call_headers("llm_chat", "token"),
    )
    assert response.status_code == 403
    assert response.json()["error"] == "insufficient_scope"
    challenge = response.headers["www-authenticate"]
    assert 'error="insufficient_scope"' in challenge
    assert f'scope="{Scopes.CHAT_INVOKE}"' in challenge


def test_the_zero_argument_mcp_factory_serves_the_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in CANONICAL.items():
        monkeypatch.setenv(name, value)
    from rhosocial.llm_center.serve import create_mcp_asgi

    client = TestClient(create_mcp_asgi())
    document = client.get("/.well-known/oauth-protected-resource")
    assert document.status_code == 200
    assert document.json()["resource"] == f"{PUBLIC}/mcp"
