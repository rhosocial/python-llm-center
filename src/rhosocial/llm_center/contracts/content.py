# src/rhosocial/llm_center/contracts/content.py

"""Content-retention policy and the typed administration views over it.

Retention is off by default. When a deployment enables it, the policy decides
which side is kept (``response`` for replay only, ``both`` for request and
response), the TTL, the size ceiling and optional redaction patterns. Content
never travels through the metadata contract: this module only carries the
policy and the explicit read surface.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .inputs import ContractInput
from .models import ChatRequest, ChatResponse
from .principal import PrincipalKey

RetentionMode = Literal["off", "response", "both"]


class ContentPolicy(BaseModel):
    """How long and how much content a deployment keeps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: RetentionMode = "off"
    ttl_seconds: int = Field(default=604_800, ge=60, le=31_536_000)
    max_bytes: int = Field(default=1_048_576, ge=1_024)
    redact_patterns: tuple[str, ...] = ()

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def keeps_request(self) -> bool:
        return self.mode == "both"

    @property
    def keeps_response(self) -> bool:
        return self.mode in {"response", "both"}


class ContentReadInput(ContractInput):
    """One request id to read content for."""

    request_id: int = Field(ge=1)


class ContentView(BaseModel):
    """Decrypted content plus the principal that owns it.

    Returned only to the owning principal or to a ``llm.content:admin``
    caller, and every read is audited.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: int
    principal: PrincipalKey
    request: ChatRequest | None = None
    response: ChatResponse | None = None
    expires_at: datetime | None = None
