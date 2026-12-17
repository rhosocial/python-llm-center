# Code style rules

- First line of every `.py` file is a path comment: `# src/rhosocial/llm_center/...` or
  `# tests/...`.
- Line width 100 (ruff/black/isort). LF line endings. `from __future__ import annotations`.
  Python 3.10-compatible typing (`X | Y` works with future annotations; avoid 3.11+ runtime
  features such as `asyncio.timeout`).
- Typed I/O: Pydantic models on every protocol boundary (requests, responses, stream
  events, errors, config, provider call/reply/deltas). No raw dict plumbing into execution
  logic. Unknown fields use `extra="forbid"`.
- Validation belongs in the model (`Field`, `field_validator`, `model_validator`), not in
  handlers or services. `ContractInput.from_protocol_data` raises `InvalidRequest` with
  JSON-safe error details (`ContractInput.validation_errors`).
- Fully object-oriented: no module-level free functions, no `global`, no mutable module
  state. Put logic on classes (`@classmethod` / `@staticmethod` / instance methods) or in
  small value objects. Exceptions: `__all__`, module constants, and `main` in
  `__main__.py` / CLI entry modules.
- Sync/async parity: I/O classes exist as `X` / `AsyncX` with identical public method names.
  Tracks must not import each other. Shared pure translation belongs in a codec/value class.
- Money uses `Decimal`; never float. Usage counts are non-negative integers.
- Errors: use normalized vocabulary classes in `contracts/errors.py` (named after wire
  codes, inheriting agentplane semantic bases). Avoid generic exceptions for expected
  protocol failures.
- Secrets: use `SecretStr` for API keys; never interpolate secrets into messages, details,
  logs, `repr` output or tests' asserted output.
- Formatting tools: run `isort` then `black`; use `ruff check` for lint only. Never run
  `ruff format` (it fights black's 100-column formatting).
- Test code follows the same lint/format rules (ruff checks `src` and `tests`). Avoid
  `type: ignore`; prefer real typing in tests as well.
- Storage seam exception: `storage/` is deliberately async-only (async dispatch and
  async PostgreSQL pool; the CLI has no DB). Any new asymmetry must be written in the
  class docstring and in `AGENTS.md`, never left implicit.
