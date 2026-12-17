# src/rhosocial/llm_center/cli/__main__.py

"""Console entry point for the lightweight CLI."""

from __future__ import annotations

from collections.abc import Sequence

from .lightweight import LightweightCli


def main(argv: Sequence[str] | None = None) -> int:
    return LightweightCli().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
