# tests/test_lightweight_cli.py

"""Standalone lightweight CLI tests: single request, streaming and interactive mode."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from decimal import Decimal

from rhosocial.llm_center.cli.lightweight import LightweightCli
from rhosocial.llm_center.contracts.errors import UpstreamUnavailable
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatResponse,
    TextPart,
    Usage,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderFinished,
    ProviderReply,
    ProviderTextDelta,
)

ENV = {
    "LLM_CENTER_PROVIDER_API_KEY": "sk-secret-never-printed",
    "LLM_CENTER_INPUT_PRICE_PER_MILLION": "1",
    "LLM_CENTER_OUTPUT_PRICE_PER_MILLION": "2",
}


class SyncFakeProvider:
    def __init__(
        self,
        *,
        reply: ProviderReply | None = None,
        deltas: tuple[ProviderDelta, ...] = (),
        error: Exception | None = None,
    ) -> None:
        self.reply = reply or ProviderReply(
            message=AssistantMessage(content=(TextPart(text="hello"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        )
        self.deltas = deltas
        self.error = error
        self.calls: list[ProviderCall] = []

    def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return self.reply

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        yield from self.deltas


def run_cli(
    argv: list[str],
    *,
    provider: SyncFakeProvider,
    stdin_text: str = "",
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    cli = LightweightCli(
        env=ENV if env is None else env,
        stdin=io.StringIO(stdin_text),
        out=out,
        err=err,
        provider=provider,
    )
    code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def test_single_prompt_human_output() -> None:
    provider = SyncFakeProvider()
    code, out, err = run_cli(["hello", "world"], provider=provider)
    assert code == 0
    assert out == "hello\n"
    assert "usage: input=3 output=2 cached=0 source=provider" in err
    assert "cost=0.000007 USD price=v1" in err
    assert "sk-secret-never-printed" not in out + err
    request = provider.calls[0].request
    assert request.messages[0].content[0].text == "hello world"
    assert request.stream is False


def test_single_prompt_json_output_and_system_message() -> None:
    provider = SyncFakeProvider()
    code, out, err = run_cli(
        ["--json", "--system", "be brief", "--deadline-ms", "5000", "hi"],
        provider=provider,
    )
    assert code == 0
    response = ChatResponse.model_validate_json(out)
    assert response.cost.amount == Decimal("0.000007")
    assert response.trace_id == ""
    assert response.binding.price_version == "v1"
    messages = provider.calls[0].request.messages
    assert [message.role for message in messages] == ["system", "user"]
    assert provider.calls[0].request.deadline_ms == 5000
    assert err == ""


def test_stream_human_and_ndjson() -> None:
    deltas: tuple[ProviderDelta, ...] = (
        ProviderTextDelta(text="he"),
        ProviderTextDelta(text="llo"),
        ProviderFinished(
            finish_reason="stop",
            usage=Usage(input_tokens=3, output_tokens=2, source="provider"),
        ),
    )
    code, out, err = run_cli(["--stream", "hi"], provider=SyncFakeProvider(deltas=deltas))
    assert code == 0
    assert out == "hello\n"
    assert "source=provider" in err

    code, out, err = run_cli(["--stream", "--json", "hi"], provider=SyncFakeProvider(deltas=deltas))
    assert code == 0
    events = [json.loads(line) for line in out.splitlines()]
    assert [event["type"] for event in events] == [
        "response_started",
        "text_delta",
        "text_delta",
        "usage",
        "response_completed",
    ]
    assert err == ""


def test_interactive_multi_turn_keeps_history() -> None:
    provider = SyncFakeProvider()
    code, out, err = run_cli(
        [],
        provider=provider,
        stdin_text="first\nsecond\n/exit\n",
    )
    assert code == 0
    assert "you> " in out
    assert out.count("assistant> hello") == 2
    assert err.count("usage:") == 2
    assert len(provider.calls) == 2
    second_messages = provider.calls[1].request.messages
    assert [message.role for message in second_messages] == ["user", "assistant", "user"]
    assert second_messages[0].content[0].text == "first"
    assert second_messages[1].content[0].text == "hello"
    assert second_messages[2].content[0].text == "second"


def test_interactive_commands_and_eof() -> None:
    provider = SyncFakeProvider()
    code, out, err = run_cli(
        ["--system", "sys"],
        provider=provider,
        stdin_text="hello\n/help\n/clear\n/exit\n",
    )
    assert code == 0
    assert "commands: /help, /clear, /exit, /quit" in out
    assert "history cleared" in out
    assert len(provider.calls) == 1

    code, out, _ = run_cli([], provider=SyncFakeProvider(), stdin_text="")
    assert code == 0
    assert "you> " in out


def test_invalid_request_and_provider_error_exit_codes() -> None:
    provider = SyncFakeProvider()
    code, out, err = run_cli(["--deadline-ms", "0", "hi"], provider=provider)
    assert code == 2
    assert "invalid_request" in err
    assert provider.calls == []

    code, out, err = run_cli(["hi"], provider=SyncFakeProvider(error=UpstreamUnavailable("down")))
    assert code == 7
    assert "upstream_unavailable" in err

    code, out, err = run_cli(
        ["--json", "hi"], provider=SyncFakeProvider(error=UpstreamUnavailable("down"))
    )
    assert code == 7
    assert json.loads(err)["error"]["code"] == "upstream_unavailable"


def test_bad_environment_is_rejected() -> None:
    env = {**ENV, "LLM_CENTER_INPUT_PRICE_PER_MILLION": "not-a-number"}
    code, out, err = run_cli(["hi"], provider=SyncFakeProvider(), env=env)
    assert code == 2
    assert "invalid_request" in err


def test_settings_reads_named_env_and_cli_overrides() -> None:
    env = {
        **ENV,
        "MY_PROVIDER_KEY": "sk-other",
        "LLM_CENTER_PROVIDER_BASE_URL": "https://default.example/v1",
        "LLM_CENTER_UPSTREAM_MODEL": "default-model",
    }
    cli = LightweightCli(env=env)
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "--base-url",
            "https://override.example/v1/",
            "--model",
            "override-model",
            "--api-key-env",
            "MY_PROVIDER_KEY",
            "hi",
        ]
    )
    settings = cli.settings_for(args)
    assert settings.base_url == "https://override.example/v1"
    assert settings.upstream_model == "override-model"
    assert settings.api_key.get_secret_value() == "sk-other"
    assert settings.openai_settings().has_api_key() is True


def test_app_attribution_env_reaches_provider_headers() -> None:
    env = {
        **ENV,
        "LLM_CENTER_APP_NAME": "python-llm-center",
        "LLM_CENTER_APP_URL": "https://github.com/rhosocial/python-llm-center",
    }
    cli = LightweightCli(env=env)
    settings = cli.settings_for(cli.build_parser().parse_args(["hi"]))
    headers = settings.openai_settings().request_headers()
    assert headers["X-Title"] == "python-llm-center"
    assert headers["HTTP-Referer"] == "https://github.com/rhosocial/python-llm-center"

    plain = LightweightCli(env=ENV)
    default = plain.settings_for(plain.build_parser().parse_args(["hi"]))
    assert default.openai_settings().request_headers().get("X-Title") == "LLM Center"
    assert "HTTP-Referer" not in default.openai_settings().request_headers()
    assert "sk-other" not in settings.model_dump_json()


def test_provider_secret_is_not_in_config_dump() -> None:
    env = {**ENV, "LLM_CENTER_NAME": "Test Center"}
    cli = LightweightCli(env=env)
    config = cli.settings_for(cli.build_parser().parse_args(["hi"]))
    assert "sk-secret-never-printed" not in config.model_dump_json()


def test_sampling_and_response_format_flags_reach_the_request() -> None:
    env = {
        **ENV,
        "LLM_CENTER_SAMPLING": "temperature,top_p,seed",
        "LLM_CENTER_STRUCTURED_OUTPUT": "json_object",
    }
    provider = SyncFakeProvider()
    code, _, err = run_cli(
        [
            "--temperature",
            "0.4",
            "--top-p",
            "0.7",
            "--seed",
            "3",
            "--response-format",
            "json_object",
            "hi",
        ],
        provider=provider,
        env=env,
    )
    assert code == 0, err
    request = provider.calls[0].request
    assert request.temperature == 0.4
    assert request.top_p == 0.7
    assert request.seed == 3
    assert request.response_format == "json_object"


def test_sampling_flag_is_refused_without_capability() -> None:
    provider = SyncFakeProvider()
    code, _, err = run_cli(["--temperature", "0.4", "hi"], provider=provider)
    assert code == 2
    assert "invalid_request" in err
    assert provider.calls == []


def test_manifest_and_doctor_flags() -> None:
    import json as json_module

    code, out, err = run_cli(["--doctor"], provider=SyncFakeProvider())
    assert code == 0, err
    assert "[ok] app_id" in out
    assert "[ok] surfaces" in out

    code, out, err = run_cli(["--doctor", "--json"], provider=SyncFakeProvider())
    assert code == 0
    report = json_module.loads(out)
    assert report["ok"] is True
    assert len(report["checks"]) == 6

    code, out, _ = run_cli(["--manifest"], provider=SyncFakeProvider())
    assert code == 0
    manifest = json_module.loads(out)
    assert manifest["app_id"] == "llm"
    assert "permissions" in manifest
