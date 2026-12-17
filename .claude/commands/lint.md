---
description: Run lint and type checks for python-llm-center
---

```powershell
.\.venv3.14\Scripts\ruff.exe check src tests
.\.venv3.14\Scripts\black.exe --check src tests
.\.venv3.14\Scripts\isort.exe --check-only src tests
.\.venv3.14\Scripts\mypy.exe src
```

If formatting is needed, run `isort` and `black` (never `ruff format`). Do not suppress lint
or mypy findings without fixing the root cause in typed code.
