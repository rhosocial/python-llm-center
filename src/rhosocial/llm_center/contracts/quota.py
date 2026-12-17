# src/rhosocial/llm_center/contracts/quota.py

"""Quota window policy: fixed UTC windows and the retry hint they imply."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .principal import PrincipalKey

WindowKind = Literal["minute", "hour", "day"]

#: Seconds per supported window kind.
WINDOW_SECONDS: dict[str, int] = {"minute": 60, "hour": 3600, "day": 86400}


class QuotaPolicy(BaseModel):
    """Per-principal token allowance over one fixed window.

    ``window_tokens == 0`` disables quota enforcement (usage is still
    recorded). Windows are UTC-aligned and fixed, so the retry hint is simply
    the time left in the current window.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_kind: WindowKind = "minute"
    window_tokens: int = Field(default=0, ge=0)

    @property
    def enabled(self) -> bool:
        return self.window_tokens > 0

    def window_seconds(self) -> int:
        return WINDOW_SECONDS[self.window_kind]

    def window_start(self, moment: datetime) -> datetime:
        """Floor a moment to the start of its window, as naive UTC."""
        current = moment.astimezone(timezone.utc).replace(tzinfo=None)
        if self.window_kind == "minute":
            return current.replace(second=0, microsecond=0)
        if self.window_kind == "hour":
            return current.replace(minute=0, second=0, microsecond=0)
        return current.replace(hour=0, minute=0, second=0, microsecond=0)

    def window_end(self, window_start: datetime) -> datetime:
        return window_start + timedelta(seconds=self.window_seconds())

    def retry_after(self, moment: datetime) -> float:
        """Seconds until the current window rolls over."""
        aware = moment.astimezone(timezone.utc)
        end = self.window_end(self.window_start(aware)).replace(tzinfo=timezone.utc)
        return max(0.0, (end - aware).total_seconds())


class QuotaReservation(BaseModel):
    """What a quota reservation remembers until it is settled or released."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: PrincipalKey | None = None
    window_id: int | None = None
    window_kind: str = ""
    window_start: datetime | None = None
    tokens: int = 0
    price_version: str = ""

    @property
    def active(self) -> bool:
        """Whether a real window was reserved."""
        return self.window_id is not None and self.tokens > 0
