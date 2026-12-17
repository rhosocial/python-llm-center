---
description: Run targeted tests for python-llm-center
---

Run the project test suite with the project virtual environment:

```powershell
.\.venv3.14\Scripts\python.exe -m pytest tests -q
```

For a focused change, pass specific test files or node ids and keep the command under 180
seconds. Never hit real provider endpoints or Keycloak; all tests use fake providers and
`httpx.MockTransport`. Report failures with the failing test names and short tracebacks.
