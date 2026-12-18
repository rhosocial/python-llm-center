# src/rhosocial/llm_center/services/routing.py

"""Bounded pre-output fallback policy shared by both execution tracks.

A fallback is only allowed while the request has produced no output yet and
the deadline budget still has time. The retryable set is deliberately closed:
a failure outside it is terminal even if another catalog model might answer.
"""

from __future__ import annotations

from ..contracts.deadline import Deadline
from ..contracts.errors import DeadlineExceeded, LlmCenterError, UpstreamTimeout
from ..contracts.models import ChatRequest, ModelDescriptor
from ..contracts.tokens import TokenEstimator


class FallbackPolicy:
    """Decide whether one failed attempt may reroute to another catalog model.

    Only ``rate_limited``, ``upstream_timeout``, ``upstream_unavailable`` and
    ``context_length_exceeded`` may reroute. ``content_filtered``,
    ``quota_exceeded``, ``deadline_exceeded``, ``not_entitled``,
    ``invalid_request`` and ``cancelled`` never do. A context-length failure
    reroutes only to a candidate whose context window fits the request
    estimate (input estimate plus the requested maximum output); the others
    reroute whenever the deadline budget remains.
    """

    #: One initial attempt plus at most two fallbacks.
    MAX_ATTEMPTS = 3
    RETRYABLE_CODES = frozenset(
        {
            "rate_limited",
            "upstream_timeout",
            "upstream_unavailable",
            "context_length_exceeded",
        }
    )

    @classmethod
    def retryable(cls, code: str) -> bool:
        """Whether a normalized error code belongs to the pre-output fallback set."""
        return code in cls.RETRYABLE_CODES

    @classmethod
    def normalized(
        cls,
        error: BaseException,
        deadline: Deadline,
        request: ChatRequest,
    ) -> LlmCenterError | None:
        """Project a provider failure onto the error that will be reported.

        An ``upstream_timeout`` whose deadline is exhausted is reported as
        ``deadline_exceeded`` (as before). Anything that is not a normalized
        LLM-center error is not routable and is returned as ``None``.
        """
        if isinstance(error, UpstreamTimeout):
            if deadline.expired():
                return DeadlineExceeded(
                    "deadline_ms budget is exhausted",
                    details={"deadline_ms": request.deadline_ms},
                )
            return error
        if isinstance(error, LlmCenterError):
            return error
        return None

    @classmethod
    def next_candidate(
        cls,
        error: LlmCenterError,
        request: ChatRequest,
        candidates: tuple[ModelDescriptor, ...],
        index: int,
        deadline: Deadline,
    ) -> int | None:
        """The next eligible candidate position after a failed attempt, if any.

        ``index`` is the position of the attempt that just failed. A
        context-length failure skips candidates whose context window is too
        small instead of wasting an attempt on them; every retryable code
        still requires remaining budget.
        """
        if error.code not in cls.RETRYABLE_CODES:
            return None
        if deadline.expired():
            return None
        for position in range(index + 1, len(candidates)):
            candidate = candidates[position]
            if error.code == "context_length_exceeded" and not cls.fits_context(candidate, request):
                continue
            return position
        return None

    @classmethod
    def fits_context(cls, descriptor: ModelDescriptor, request: ChatRequest) -> bool:
        """Whether the model's context window fits the request estimate."""
        required = TokenEstimator.estimate_input(request) + request.max_output_tokens
        return descriptor.capabilities.context_window >= required
