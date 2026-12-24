# src/rhosocial/llm_center/cli/lightweight.py

"""Standalone lightweight CLI: single request and interactive multi-turn chat.

The CLI talks to a provider directly through the same normalized contracts and
sync provider adapter as the service. It never touches the center database,
never enters center quota/audit paths, never persists credentials, and never
prints the API key. Provider settings come from CLI options and environment
variables; the API key is read only from the named environment variable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TextIO

from pydantic import SecretStr
from pydantic import ValidationError as PydanticValidationError
from rhosocial.agentplane.errors import AgentplaneError

from ..app.config import LlmCenterConfig
from ..contracts.errors import LlmCenterError
from ..contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Cost,
    ErrorEvent,
    ResponseCompletedEvent,
    TextDeltaEvent,
    ToolCallFinishedEvent,
    Usage,
    UsageEvent,
)
from ..providers.base import ChatProvider
from ..providers.registry import ProviderRegistry
from ..services.chat import ChatService

if TYPE_CHECKING:
    from ..contracts.config import ConfigSessionStarted, IpAllowlist
    from ..storage.config import AsyncConfigSessionRepository
    from ..storage.module import LlmStorageModule


class LightweightCli:
    """A no-database, sync-only demonstration CLI over :class:`ChatService`."""

    PROG = "llm-center"
    EXIT_CODES = {
        "invalid_request": 2,
        "context_length_exceeded": 2,
        "content_filtered": 2,
        "not_entitled": 3,
        "rate_limited": 6,
        "quota_exceeded": 6,
        "deadline_exceeded": 7,
        "upstream_timeout": 7,
        "upstream_unavailable": 7,
        "cancelled": 130,
    }

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        stdin: TextIO | None = None,
        out: TextIO | None = None,
        err: TextIO | None = None,
        provider: ChatProvider | None = None,
        storage: LlmStorageModule | None = None,
        master_key: SecretStr | None = None,
        poll_interval: float = 1.0,
    ) -> None:
        self._env: Mapping[str, str] = LlmCenterConfig.process_environment() if env is None else env
        self._stdin = stdin or sys.stdin
        self._out = out or sys.stdout
        self._err = err or sys.stderr
        self._provider = provider
        self._storage = storage
        self._master_key = master_key
        self._poll_interval = poll_interval

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog=self.PROG,
            description=(
                "Lightweight provider demo: single request or interactive chat. "
                "No center database, no center auth; never pass credentials on the command line."
            ),
        )
        parser.add_argument(
            "--base-url",
            default=None,
            help="OpenAI-compatible base URL (default: env LLM_CENTER_PROVIDER_BASE_URL)",
        )
        parser.add_argument(
            "--model",
            default=None,
            help="upstream model name (default: env LLM_CENTER_UPSTREAM_MODEL)",
        )
        parser.add_argument(
            "--api-key-env",
            default="LLM_CENTER_PROVIDER_API_KEY",
            help="environment variable holding the provider API key (never printed)",
        )
        parser.add_argument("--system", default=None, help="optional system message")
        parser.add_argument(
            "--stream",
            action="store_true",
            default=False,
            help="stream text deltas using the normalized event stream",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            default=False,
            help="emit JSON for a completion or NDJSON stream events",
        )
        parser.add_argument(
            "--manifest",
            action="store_true",
            default=False,
            help="print the agent app manifest and exit",
        )
        parser.add_argument(
            "--doctor",
            action="store_true",
            default=False,
            help="check manifest/config consistency and exit",
        )
        parser.add_argument(
            "--configure",
            action="store_true",
            default=False,
            help=(
                "start a Web configuration session and print its rotating code "
                "until it is completed, expires or is interrupted"
            ),
        )
        parser.add_argument(
            "--configure-once",
            action="store_true",
            default=False,
            help="print one configuration code and exit (tests and scripts)",
        )
        parser.add_argument(
            "--allow-ip",
            action="append",
            metavar="CIDR",
            default=None,
            help=(
                "IP address or CIDR allowed to open the configuration page "
                "(repeatable; default: loopback only)"
            ),
        )
        parser.add_argument("--deadline-ms", type=int, default=30_000, help="end-to-end deadline")
        parser.add_argument(
            "--max-output-tokens",
            type=int,
            default=1024,
            help="maximum output tokens",
        )
        parser.add_argument("--temperature", type=float, default=None)
        parser.add_argument("--top-p", type=float, default=None)
        parser.add_argument("--seed", type=int, default=None)
        parser.add_argument(
            "--response-format",
            choices=("text", "json_object"),
            default="text",
        )
        parser.add_argument(
            "prompt",
            nargs="*",
            help="single prompt; omit to start interactive mode",
        )
        return parser

    def settings_for(self, args: argparse.Namespace) -> LlmCenterConfig:
        base = LlmCenterConfig.from_env(self._env)
        data = base.model_dump()
        if args.base_url is not None:
            data["base_url"] = args.base_url
        if args.model is not None:
            data["upstream_model"] = args.model
        data["api_key"] = self._env.get(args.api_key_env, "")
        return LlmCenterConfig.model_validate(data)

    def diagnose(self, args: argparse.Namespace, config: LlmCenterConfig) -> int:
        """Print the manifest or the consistency report; no provider call."""
        from ..app.application import LlmCenterApp
        from ..app.manifest import ManifestDoctor

        app = LlmCenterApp.build(config=config)
        if args.manifest:
            mapping = app.manifest.to_mapping()
            self._out.write(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n")
            self._out.flush()
            return 0
        report = ManifestDoctor.check(
            config,
            app.manifest,
            tuple(mounted.spec for mounted in app.application.actions),
        )
        if args.json:
            self._out.write(json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n")
        else:
            for check in report.checks:
                state = "ok" if check.ok else "FAIL"
                self._out.write(f"[{state}] {check.name}: {check.detail}\n")
        self._out.flush()
        return report.exit_code

    def now(self) -> datetime:
        """The current UTC moment; the code windows are derived from it."""
        return datetime.now(timezone.utc)

    async def configure(self, args: argparse.Namespace) -> int:
        """Create a configuration session and print its rotating code.

        This is the one explicit operator path of the lightweight CLI that
        touches the center database: it needs storage and a master key. The
        chat path keeps its no-database boundary untouched.
        """
        from ..contracts.config import IpAllowlist
        from ..storage.config import (
            AsyncConfigSessionRepository,
            AsyncSettingsRepository,
            SettingsCipher,
        )

        config = LlmCenterConfig.from_env(self._env)
        master_key = self._master_key or config.master_key
        try:
            cipher = SettingsCipher.from_secret(master_key)
            allowlist = IpAllowlist.parse(args.allow_ip)
        except ValueError as exc:
            self._err.write(f"invalid_request: {exc}\n")
            self._err.flush()
            return 2
        if cipher is None:
            self._err.write(
                "a master key is required: set LLM_CENTER_MASTER_KEY (32+ characters)\n"
            )
            self._err.flush()
            return 2
        owns_storage = self._storage is None
        storage = self._storage if self._storage is not None else await self.open_storage()
        try:
            settings = AsyncSettingsRepository(storage, cipher)
            # Database settings win over the environment for the keys they
            # carry; the environment stays the fallback.
            config = config.with_overrides(await settings.read_all())
            sessions = AsyncConfigSessionRepository(storage, cipher)
            started = await sessions.create(
                ip_allowlist=allowlist,
                ttl_seconds=config.config_session_ttl_seconds,
                now=self.now(),
            )
            self.write_session_intro(config, started, allowlist)
            if args.configure_once:
                self.write_code(started.code_secret.get_secret_value())
                return 0
            return await self.watch_session(
                sessions,
                started.session.id,
                started.code_secret.get_secret_value(),
            )
        except AgentplaneError as exc:
            self.write_error(exc, as_json=bool(getattr(args, "json", False)))
            return self.exit_code(exc)
        finally:
            if owns_storage:
                await storage.close()

    async def open_storage(self) -> LlmStorageModule:
        """The PostgreSQL storage the deployment variables describe."""
        from ..storage.module import LlmStorageModule
        from ..storage.settings import PostgresSettings

        settings = PostgresSettings.from_env(self._env)

        def factory() -> Any:
            from rhosocial.activerecord.backend.impl.postgres.backend import (
                AsyncPostgresBackend,
            )

            return AsyncPostgresBackend(connection_config=settings.connection_config())

        return await LlmStorageModule.create(factory, schema=settings.schema_name)

    def configuration_url(self, config: LlmCenterConfig, session_id: str) -> str:
        """The Web page a browser opens; loopback when no public URL is set."""
        base = (config.public_base_url or "http://127.0.0.1:8000").rstrip("/")
        return f"{base}/config?session={session_id}"

    def write_session_intro(
        self,
        config: LlmCenterConfig,
        started: ConfigSessionStarted,
        allowlist: IpAllowlist,
    ) -> None:
        session = started.session
        self._out.write("Configuration session started.\n")
        self._out.write(f"Open: {self.configuration_url(config, session.id)}\n")
        self._out.write(f"Allowed sources: {allowlist.serialize()}\n")
        self._out.write(f"Expires at: {session.expires_at.isoformat()}\n")
        self._out.flush()

    def write_code(self, code_secret: str) -> str:
        """Print the code of the current window and return it."""
        from ..contracts.config import ConfigSessionCode

        code = ConfigSessionCode.code(code_secret, self.now())
        self._out.write(f"Code: {code}  (rotates every 30 seconds)\n")
        self._out.flush()
        return code

    async def watch_session(
        self,
        sessions: AsyncConfigSessionRepository,
        session_id: str,
        code_secret: str,
    ) -> int:
        """Print each new code until the session completes, expires or is interrupted."""
        from ..contracts.config import ConfigSessionCode, ConfigSessionStatus

        last_window: int | None = None
        try:
            while True:
                status = await sessions.status(session_id, now=self.now())
                if status is None:
                    self._err.write("configuration session not found\n")
                    self._err.flush()
                    return 1
                if status is ConfigSessionStatus.COMPLETED:
                    self._out.write("Configuration session completed.\n")
                    self._out.flush()
                    return 0
                if status is ConfigSessionStatus.EXPIRED:
                    self._err.write("configuration session expired\n")
                    self._err.flush()
                    return 1
                window = ConfigSessionCode.window(self.now())
                if window != last_window:
                    self.write_code(code_secret)
                    last_window = window
                await asyncio.sleep(self._poll_interval)
        except KeyboardInterrupt:
            self._err.write("configuration session interrupted\n")
            self._err.flush()
            return 130

    def service_for(self, config: LlmCenterConfig) -> ChatService:
        provider: ChatProvider
        if self._provider is not None:
            provider = self._provider
        else:
            provider = ProviderRegistry.sync_provider(
                config.provider_protocol,
                config.provider_settings(),
            )
        return ChatService(config.catalog(), provider, protocol=config.provider_protocol)

    def main(self, argv: Sequence[str] | None = None) -> int:
        parser = self.build_parser()
        try:
            args = parser.parse_args(list(argv) if argv is not None else None)
        except SystemExit as exc:
            return int(exc.code or 0)
        try:
            config = self.settings_for(args)
        except (PydanticValidationError, ValueError) as exc:
            self._err.write(f"invalid_request: {exc}\n")
            self._err.flush()
            return 2
        except LlmCenterError as exc:
            self.write_error(exc, as_json=bool(args.json))
            return self.exit_code(exc)
        if args.configure or args.configure_once:
            from .database import DatabaseCli

            return int(DatabaseCli.run_loop(self.configure(args)) or 0)
        if args.manifest or args.doctor:
            return self.diagnose(args, config)
        service = self.service_for(config)
        prompt = " ".join(args.prompt).strip()
        if prompt:
            return self.run_single(service, args, config, prompt)
        return self.run_interactive(service, args, config)

    def request_for(
        self,
        config: LlmCenterConfig,
        args: argparse.Namespace,
        history: list[dict[str, object]],
    ) -> ChatRequest:
        data: dict[str, object] = {
            "model": config.model_id,
            "messages": list(history),
            "stream": bool(args.stream),
            "deadline_ms": args.deadline_ms,
            "max_output_tokens": args.max_output_tokens,
        }
        if args.temperature is not None:
            data["temperature"] = args.temperature
        if args.top_p is not None:
            data["top_p"] = args.top_p
        if args.seed is not None:
            data["seed"] = args.seed
        if args.response_format != "text":
            data["response_format"] = args.response_format
        return ChatRequest.from_protocol_data(data)

    def user_message(self, text: str) -> dict[str, object]:
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def system_message(self, text: str) -> dict[str, object]:
        return {"role": "system", "content": [{"type": "text", "text": text}]}

    def run_single(
        self,
        service: ChatService,
        args: argparse.Namespace,
        config: LlmCenterConfig,
        prompt: str,
    ) -> int:
        history: list[dict[str, object]] = []
        if args.system:
            history.append(self.system_message(str(args.system)))
        history.append(self.user_message(prompt))
        try:
            request = self.request_for(config, args, history)
        except LlmCenterError as exc:
            self.write_error(exc, as_json=bool(args.json))
            return self.exit_code(exc)
        if request.stream:
            code, _ = self.stream_turn(service, request, as_json=bool(args.json))
            return code
        code, _ = self.complete_turn(service, request, as_json=bool(args.json))
        return code

    def run_interactive(
        self,
        service: ChatService,
        args: argparse.Namespace,
        config: LlmCenterConfig,
    ) -> int:
        history: list[dict[str, object]] = []
        if args.system:
            history.append(self.system_message(str(args.system)))
        self._out.write(
            "LLM Center lightweight CLI (no database, no center auth). "
            "Type /help for commands.\n"
        )
        self._out.flush()
        while True:
            self._out.write("you> ")
            self._out.flush()
            line = self._stdin.readline()
            if not line:
                self._out.write("\n")
                self._out.flush()
                break
            text = line.strip()
            if not text:
                continue
            if text in {"/exit", "/quit"}:
                break
            if text == "/clear":
                history = []
                if args.system:
                    history.append(self.system_message(str(args.system)))
                self._out.write("history cleared\n")
                self._out.flush()
                continue
            if text == "/help":
                self._out.write("commands: /help, /clear, /exit, /quit\n")
                self._out.flush()
                continue
            history.append(self.user_message(text))
            try:
                request = self.request_for(config, args, history)
            except LlmCenterError as exc:
                history.pop()
                self.write_error(exc, as_json=bool(args.json))
                continue
            if request.stream:
                code, message = self.stream_turn(
                    service,
                    request,
                    as_json=bool(args.json),
                    label="assistant> ",
                )
            else:
                code, message = self.complete_turn(
                    service,
                    request,
                    as_json=bool(args.json),
                    label="assistant> ",
                )
            if message is None or code != 0:
                history.pop()
                continue
            history.append({"role": "assistant", **message.model_dump()})
        return 0

    def complete_turn(
        self,
        service: ChatService,
        request: ChatRequest,
        *,
        as_json: bool,
        label: str = "",
    ) -> tuple[int, AssistantMessage | None]:
        try:
            response = service.complete(request)
        except AgentplaneError as exc:
            self.write_error(exc, as_json=as_json)
            return self.exit_code(exc), None
        if as_json:
            self._out.write(response.model_dump_json(indent=2) + "\n")
            self._out.flush()
            return 0, response.message
        text = "".join(part.text for part in response.message.content)
        self._out.write(label)
        self._out.write(text)
        self.write_tool_calls_human(response)
        self._out.write("\n")
        self._out.flush()
        self.write_usage(response.usage, response.cost)
        return 0, response.message

    def stream_turn(
        self,
        service: ChatService,
        request: ChatRequest,
        *,
        as_json: bool,
        label: str = "",
    ) -> tuple[int, AssistantMessage | None]:
        printed_prefix = False
        printed_text = False
        usage: Usage | None = None
        response: ChatResponse | None = None
        try:
            iterator = service.stream(request)
            for event in iterator:
                if as_json:
                    self._out.write(
                        json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n"
                    )
                    self._out.flush()
                elif isinstance(event, TextDeltaEvent):
                    if label and not printed_prefix:
                        self._out.write(label)
                        printed_prefix = True
                    self._out.write(event.delta)
                    self._out.flush()
                    printed_text = True
                elif isinstance(event, ToolCallFinishedEvent):
                    if label and not printed_prefix:
                        self._out.write(label + "\n")
                        printed_prefix = True
                    arguments = json.dumps(event.arguments, ensure_ascii=False)
                    self._out.write(f"[tool_call {event.name} {arguments}]\n")
                    self._out.flush()
                if isinstance(event, UsageEvent):
                    usage = event.usage
                if isinstance(event, ResponseCompletedEvent):
                    response = event.response
                if isinstance(event, ErrorEvent):
                    if not as_json and printed_text:
                        self._out.write("\n")
                        self._out.flush()
                    self._err.write(f"{event.error.code}: {event.error.message}\n")
                    self._err.flush()
                    return self.exit_code_for_code(event.error.code), None
            if not as_json:
                if label and not printed_prefix:
                    self._out.write(label)
                self._out.write("\n")
                self._out.flush()
                if usage is not None:
                    self.write_usage(usage, response.cost if response is not None else None)
        except AgentplaneError as exc:
            self.write_error(exc, as_json=as_json)
            return self.exit_code(exc), None
        if response is not None:
            return 0, response.message
        return 0, None

    def write_tool_calls_human(self, response: ChatResponse) -> None:
        for call in response.message.tool_calls:
            arguments = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)
            self._out.write(f"\n[tool_call {call.name} {arguments}]")

    def write_usage(self, usage: Usage, cost: Cost | None) -> None:
        line = (
            f"usage: input={usage.input_tokens} output={usage.output_tokens} "
            f"cached={usage.cached_tokens} source={usage.source}"
        )
        if cost is not None:
            line += f" cost={cost.amount} {cost.currency} price={cost.price_version}"
        self._err.write(line + "\n")
        self._err.flush()

    def write_error(self, exc: AgentplaneError, *, as_json: bool) -> None:
        if as_json:
            payload = {"error": exc.as_dict()}
            self._err.write(json.dumps(payload, ensure_ascii=False) + "\n")
        else:
            self._err.write(f"{exc.code}: {exc}\n")
        self._err.flush()

    def exit_code(self, exc: AgentplaneError) -> int:
        return self.exit_code_for_code(str(exc.code))

    def exit_code_for_code(self, code: str) -> int:
        return self.EXIT_CODES.get(code, 1)
