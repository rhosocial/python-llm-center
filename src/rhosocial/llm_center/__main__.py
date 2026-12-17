# src/rhosocial/llm_center/__main__.py

"""``python -m rhosocial.llm_center`` runs the lightweight standalone CLI."""

from __future__ import annotations

from .cli.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
