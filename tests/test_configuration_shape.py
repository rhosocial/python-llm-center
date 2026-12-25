# tests/test_configuration_shape.py
"""Deployment values are configuration by SHAPE, not by value.

Three structural invariants (see deploy/CONFIGURATION-POLICY.md):

1. One reader: `os.environ` / `os.getenv` appears only in the modules that own
   configuration (settings / config / serve).
2. No default outside settings: a parameter that carries a deployment value
   (cookie, issuer, audience, resource, login/public URL, domain, bind
   host/port, schema, secret, certificate path) may not have a default unless
   it is declared in a settings module.
5. Names are owned by the platform: every environment name is
   `<BRAND>_<APP>_<FIELD>`, composed from the one `APP_BRAND` bootstrap
   variable. A settings module therefore never names the environment with a
   literal that lacks the brand, never spells a branded name out (it would
   ignore the operator's brand), and keeps an old name only in the retired
   alias slot of the one accessor.

All are independent of the literal, so a future hardcoded value fails the
guard wherever it appears, whatever it says.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from rhosocial.llm_center.app.config import DeploymentNames, LlmCenterConfig

SRC = Path(__file__).resolve().parents[1] / "src"

#: Modules allowed to read the environment (rule 1).
ENV_READERS = ("config", "settings", "serve", "cli")

#: The bootstrap variable and the brand a deployment gets by default (rule 5).
BRAND_VARIABLE = "APP_BRAND"
DEFAULT_BRAND = "RHOSOCIAL"

#: One environment-name-shaped literal: upper case, at least two segments.
ENVIRONMENT_NAME = re.compile(r"[A-Z][A-Z0-9]*_[A-Z0-9_]*\Z")

#: The un-branded spelling every retired alias keeps (rule 5).
RETIRED_PREFIX = "LLM_CENTER_"

#: Parameter names that carry a deployment value (rule 2).
VALUE_NAME_PARTS = (
    "cookie",
    "issuer",
    "audience",
    "resource",
    "jwks",
    "login_url",
    "public_url",
    "domain",
    "bind_host",
    "bind_port",
    "schema",
    "secret",
    "cert",
    "samesite",
)


class Module:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.text = path.read_text(encoding="utf-8-sig")
        self.tree = ast.parse(self.text)

    @property
    def is_env_reader(self) -> bool:
        return self.path.stem.startswith(ENV_READERS)

    def environment_reads(self) -> list[int]:
        accesses: list[int] = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                if isinstance(node.value, ast.Name) and node.value.id == "os":
                    accesses.append(node.lineno)
            elif isinstance(node, ast.Name) and node.id == "environ":
                accesses.append(node.lineno)
        return accesses

    def environment_lookup_literals(self) -> list[tuple[str, int]]:
        """Environment names written out and handed to a mapping lookup."""
        found: list[tuple[str, int]] = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function = node.func
            if not isinstance(function, ast.Attribute) or function.attr not in (
                "get",
                "getenv",
            ):
                continue
            key = node.args[0]
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                continue
            if ENVIRONMENT_NAME.match(key.value):
                found.append((key.value, key.lineno))
        return found

    def bootstrap_reads(self) -> list[int]:
        """The one bootstrap read, by literal name or through its constant."""
        found: list[int] = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            key = node.args[0]
            if (isinstance(key, ast.Constant) and key.value == BRAND_VARIABLE) or (
                isinstance(key, ast.Attribute) and key.attr == "BRAND_VARIABLE"
            ):
                found.append(node.lineno)
        return found

    def retired_aliases(self) -> list[tuple[str, int]]:
        """Old names kept for one release: the ``retired=`` slot of the accessor."""
        found: list[tuple[str, int]] = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != "retired":
                    continue
                for value in ast.walk(keyword.value):
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        found.append((value.value, value.lineno))
        return found

    def string_constants(self) -> list[tuple[str, int]]:
        """Every string literal in code (docstrings are prose and are ignored)."""
        return [
            (node.value, node.lineno)
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]

    def defaulted_deployment_parameters(self) -> list[tuple[str, int]]:
        found: list[tuple[str, int]] = []
        for node in ast.walk(self.tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = node.args
            positional = list(arguments.posonlyargs) + list(arguments.args)
            defaults = [None] * (len(positional) - len(arguments.defaults))
            defaults += list(arguments.defaults)
            for parameter, default in zip(positional, defaults, strict=False):
                if self._carries_a_value(default) and self._is_deployment_value(parameter.arg):
                    found.append((parameter.arg, parameter.lineno))
            for parameter, default in zip(
                arguments.kwonlyargs, arguments.kw_defaults, strict=False
            ):
                if self._carries_a_value(default) and self._is_deployment_value(parameter.arg):
                    found.append((parameter.arg, parameter.lineno))
        return found

    @staticmethod
    def _carries_a_value(default) -> bool:
        """A default counts when it is a real value, not "unset"."""
        if isinstance(default, ast.Constant):
            return default.value not in (None, "", Ellipsis)
        return default is not None

    @staticmethod
    def _is_deployment_value(name: str) -> bool:
        return any(part in name for part in VALUE_NAME_PARTS)


class SourceScan:
    def __init__(self, path: Path = SRC) -> None:
        self._path = path

    def modules(self) -> list[Module]:
        return [
            Module(item) for item in self._path.rglob("*.py") if "__pycache__" not in item.parts
        ]


class TestConfigurationShape:
    def test_only_a_settings_module_reads_the_environment(self) -> None:
        offenders = [
            (module.path, module.environment_reads())
            for module in SourceScan().modules()
            if not module.is_env_reader and module.environment_reads()
        ]

        assert offenders == [], f"environment read outside a settings module: {offenders}"

    def test_no_deployment_parameter_has_a_default_outside_settings(self) -> None:
        offenders = [
            (module.path, name, line)
            for module in SourceScan().modules()
            if not module.is_env_reader
            for name, line in module.defaulted_deployment_parameters()
        ]

        assert offenders == [], f"defaulted deployment parameter: {offenders}"


class TestBrandedEnvironmentNames:
    """Rule 5: `<BRAND>_<APP>_<FIELD>`, composed from one `APP_BRAND` read."""

    def test_an_environment_name_is_branded_or_the_bootstrap(self) -> None:
        offenders = [
            (module.path, name, line)
            for module in SourceScan().modules()
            if module.is_env_reader
            for name, line in module.environment_lookup_literals()
            if name != BRAND_VARIABLE and not name.startswith(f"{DEFAULT_BRAND}_")
        ]

        assert offenders == [], f"environment name without a brand segment: {offenders}"

    def test_a_branded_name_is_composed_and_never_written_out(self) -> None:
        offenders = [
            (module.path, value, line)
            for module in SourceScan().modules()
            for value, line in module.string_constants()
            if value.startswith(f"{DEFAULT_BRAND}_")
        ]

        assert offenders == [], f"branded name written out instead of composed: {offenders}"

    def test_the_default_brand_lives_in_one_constant(self) -> None:
        declarations = [
            (module.path, line)
            for module in SourceScan().modules()
            for value, line in module.string_constants()
            if value == DEFAULT_BRAND
        ]

        assert len(declarations) == 1, declarations

    def test_the_bootstrap_brand_is_read_once(self) -> None:
        reads = [
            (module.path, line)
            for module in SourceScan().modules()
            if module.is_env_reader
            for line in module.bootstrap_reads()
        ]

        assert len(reads) == 1, reads
        assert reads[0][0].stem == "config", reads

    def test_an_old_name_only_lives_in_the_retired_alias_slot(self) -> None:
        aliases = [
            (module.path, name, line)
            for module in SourceScan().modules()
            if module.is_env_reader
            for name, line in module.retired_aliases()
        ]

        assert aliases != [], "the alias slot must keep the old names readable"
        for _, name, _line in aliases:
            assert name.startswith(
                RETIRED_PREFIX
            ), f"a retired alias is the un-branded old name: {name}"


ISSUER = "https://id.example.test/realms/rhosocial"
PUBLIC = "https://llm.example.test"


def test_a_brand_composes_every_name_from_the_bootstrap() -> None:
    names = DeploymentNames.from_environment({"APP_BRAND": "acme"})
    assert names.brand == "ACME"
    assert names.key("IDENTITY_OAUTH_ISSUER") == "ACME_LLM_CENTER_IDENTITY_OAUTH_ISSUER"
    assert names.key("WEB_SESSION_KEY") == "ACME_LLM_CENTER_WEB_SESSION_KEY"
    assert names.key("DB_HOST") == "ACME_LLM_CENTER_DB_HOST"
    default = DeploymentNames.from_environment({})
    assert default.brand == DeploymentNames.DEFAULT_BRAND
    assert (
        default.key("IDENTITY_OAUTH_ISSUER")
        == f"{DeploymentNames.DEFAULT_BRAND}_LLM_CENTER_IDENTITY_OAUTH_ISSUER"
    )


def test_the_branded_issuer_name_is_read_and_the_alias_still_works_alone() -> None:
    branded = LlmCenterConfig.from_env(
        {
            "APP_BRAND": "ACME",
            "ACME_LLM_CENTER_IDENTITY_OAUTH_ISSUER": ISSUER,
        }
    )
    assert branded.identity_system == "agentplane"
    assert branded.identity_oauth_issuer == ISSUER

    alias = LlmCenterConfig.from_env({"LLM_CENTER_IDENTITY_OAUTH_ISSUER": ISSUER})
    assert alias.identity_system == "agentplane"
    assert alias.identity_oauth_issuer == ISSUER

    branded_wins = LlmCenterConfig.from_env(
        {
            "APP_BRAND": "ACME",
            "ACME_LLM_CENTER_IDENTITY_OAUTH_ISSUER": ISSUER,
            "LLM_CENTER_IDENTITY_OAUTH_ISSUER": "https://legacy.example.test",
        }
    )
    assert branded_wins.identity_oauth_issuer == ISSUER


def test_a_brand_leaves_the_documented_defaults_unchanged() -> None:
    default = LlmCenterConfig.from_env({})
    branded = LlmCenterConfig.from_env({"APP_BRAND": "ACME"})
    for brand_config in (default, branded):
        assert brand_config.name == "LLM Center"
        assert brand_config.provider_name == "openai-compatible"
        assert brand_config.identity_system == "local"
        assert brand_config.web_session_cookie == "LLM_CENTER_WEB_SESSION"
        assert brand_config.web_login_cookie == "LLM_CENTER_WEB_LOGIN"
        assert brand_config.web_config_session_cookie == "LLM_CENTER_CONFIG_SESSION"


def test_the_database_and_public_url_blocks_are_branded_too() -> None:
    # Imported here so the static checks above stay independent of storage.
    from rhosocial.llm_center.storage.settings import PostgresSettings

    settings = PostgresSettings.from_env(
        {
            "APP_BRAND": "ACME",
            "ACME_LLM_CENTER_DB_HOST": "db.acme.test",
            "ACME_LLM_CENTER_DB_SCHEMA": "llm",
        }
    )
    assert settings.host == "db.acme.test"
    assert settings.search_path() == "llm,public"

    legacy = LlmCenterConfig.from_env({"LLM_CENTER_PUBLIC_BASE_URL": PUBLIC})
    assert legacy.public_base_url == PUBLIC
