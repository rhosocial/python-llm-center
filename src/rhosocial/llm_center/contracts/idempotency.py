# src/rhosocial/llm_center/contracts/idempotency.py

"""The value object a storage claim returns, shared by ports and repositories.

The repository reports what it found; the accounting layer decides whether that
is a conflict, a replay or a new execution. Keeping the decision out of
storage is what lets retention be optional.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class IdempotencyClaim(BaseModel):
    """One idempotency key lookup: fresh claim, in flight or completed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: int | None = None
    state: str = "claimed"
    request_id: int | None = None

    @property
    def active(self) -> bool:
        return self.claim_id is not None

    @property
    def completed(self) -> bool:
        return self.state == "completed"

    @property
    def in_progress(self) -> bool:
        return self.state == "in_progress"
