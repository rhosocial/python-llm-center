# src/rhosocial/llm_center/contracts/inputs.py

"""Protocol-neutral input parsing shared by public request models.

The core contract models are Pydantic models. This base turns Pydantic's
validation error into the normalized ``invalid_request`` error envelope (which
is also the agentplane ``ValidationError`` the shells map to their own protocol
status) and keeps the ``InputModel`` contract used by ActionSpecs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, TypeVar

from pydantic import ConfigDict
from pydantic import ValidationError as PydanticValidationError
from rhosocial.agentplane.extras.pydantic import PydanticInput

from .errors import InvalidRequest

InputT = TypeVar("InputT", bound="ContractInput")


class ContractInput(PydanticInput):
    """Base of public request models: strict fields, normalized parse errors."""

    model_config = ConfigDict(extra="forbid")

    @staticmethod
    def validation_errors(exc: PydanticValidationError) -> list[dict[str, Any]]:
        """Render Pydantic error details as JSON-safe dicts (no exception objects)."""
        errors: list[dict[str, Any]] = json.loads(
            exc.json(include_url=False, include_input=False, include_context=False)
        )
        return errors

    @classmethod
    def from_protocol_data(cls: type[InputT], raw: Mapping[str, Any]) -> InputT:
        """Validate raw protocol data and raise ``invalid_request`` on failure."""
        try:
            return cls.model_validate(dict(raw))
        except PydanticValidationError as exc:
            raise InvalidRequest(
                "request validation failed",
                details={"errors": cls.validation_errors(exc)},
            ) from exc

    @classmethod
    def coerce(cls: type[InputT], value: Any) -> InputT:
        """Accept an already-parsed instance or parse raw mapping data."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls.from_protocol_data(value)
        raise InvalidRequest(
            f"{cls.__name__} input must be a mapping or an instance",
            details={"type": type(value).__name__},
        )
