# src/rhosocial/llm_center/contracts/cost.py

"""Decimal cost calculation against a captured price version."""

from __future__ import annotations

from decimal import Decimal

from .models import Cost, InputUsage, ModelPrice, Usage


class CostCalculator:
    """Compute cost from usage and the price snapshot captured at selection."""

    MILLION = Decimal(1_000_000)

    @classmethod
    def compute(cls, usage: Usage, price: ModelPrice) -> Cost:
        cached_price = (
            price.cached_input_per_million
            if price.cached_input_per_million is not None
            else price.input_per_million
        )
        uncached = usage.input_tokens - usage.cached_tokens
        amount = (
            Decimal(uncached) * price.input_per_million
            + Decimal(usage.cached_tokens) * cached_price
            + Decimal(usage.output_tokens) * price.output_per_million
        ) / cls.MILLION
        return Cost(currency=price.currency, amount=amount, price_version=price.version)

    @classmethod
    def compute_input(cls, usage: InputUsage, price: ModelPrice) -> Cost:
        """Cost of an input-only operation: input tokens at the input price.

        There is no output side and no cached-input distinction to bill, so
        only ``input_per_million`` applies.
        """
        amount = Decimal(usage.input_tokens) * price.input_per_million / cls.MILLION
        return Cost(currency=price.currency, amount=amount, price_version=price.version)
