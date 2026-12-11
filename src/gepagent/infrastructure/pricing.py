"""OpenAI API prices, US dollars per million tokens (standard tier, 30-minute cache writes)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class Tier:
    input: Decimal
    cached_input: Decimal
    cache_write: Decimal
    output: Decimal


@dataclass(frozen=True, slots=True)
class ModelPrice:
    standard: Tier
    long_context_threshold: int | None = None  # a request over this input is priced at ``long``
    long: Tier | None = None

    def tier(self, input_tokens: int) -> Tier:
        threshold = self.long_context_threshold
        if self.long is not None and threshold is not None and input_tokens > threshold:
            return self.long
        return self.standard


def _tier(input: str, cached: str, write: str, output: str) -> Tier:
    return Tier(Decimal(input), Decimal(cached), Decimal(write), Decimal(output))


PRICES: dict[str, ModelPrice] = {
    "gpt-6-luna": ModelPrice(
        standard=_tier("0.10", "0.01", "0.125", "0.50"),
        long_context_threshold=272_000,
        long=_tier("0.20", "0.02", "0.25", "0.75"),
    ),
    "gpt-6.2-sol": ModelPrice(standard=_tier("2.00", "0.20", "2.50", "10.00")),
}


def cost(
    model: str,
    *,
    input_tokens: int,
    cached_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
) -> Decimal:
    """One call's price. Reported input includes cached and cache-written input."""

    if model not in PRICES:
        raise KeyError(f"no price for {model!r}; add it to gepagent.infrastructure.pricing.PRICES")
    total = max(0, input_tokens)
    cached = min(max(0, cached_tokens), total)
    written = min(max(0, cache_write_tokens), total - cached)
    tier = PRICES[model].tier(total)
    return (
        (total - cached - written) * tier.input
        + cached * tier.cached_input
        + written * tier.cache_write
        + max(0, output_tokens) * tier.output
    ) / _MILLION
