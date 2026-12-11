"""The OpenAI Responses API behind ``ModelGateway``: retries, price and the run's ledger.

The key comes from ``OPENAI_API_KEY``. Rate limits, dropped connections and server errors are
tried again, at most three times, after 5, 10 and 20 seconds; anything else fails the call. A call
that did not complete is priced and logged, then raised.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError

from gepagent.application.ports import Ledger
from gepagent.application.store import BudgetGuard
from gepagent.infrastructure.pricing import cost

RETRIES = 3


class OpenAIGateway:
    def __init__(self, ledger: Ledger, guard: BudgetGuard | None = None) -> None:
        self.ledger = ledger
        self.guard = guard
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(max_retries=0, timeout=900)
        return self._client

    async def _create(self, request: Mapping[str, Any]) -> Any:
        attempt = 0
        while True:
            try:
                return await self.client.responses.create(**request)
            except (RateLimitError, APIConnectionError, APIStatusError) as failure:
                transient = (
                    not isinstance(failure, APIStatusError)
                    or isinstance(failure, RateLimitError)
                    or failure.status_code >= 500
                )
                if not transient or attempt == RETRIES:
                    raise
                await asyncio.sleep(5 * 2**attempt)
                attempt += 1

    async def create(
        self, request: Mapping[str, Any], *, kind: str, detail: Mapping[str, Any]
    ) -> tuple[Any, Decimal]:
        if self.guard is not None:
            self.guard.check()
        response = await self._create(request)
        usage = response.usage
        counts = {
            "input_tokens": usage.input_tokens,
            "cached_tokens": usage.input_tokens_details.cached_tokens or 0,
            "cache_write_tokens": getattr(usage.input_tokens_details, "cache_write_tokens", 0) or 0,
            "output_tokens": usage.output_tokens,
            "reasoning_tokens": usage.output_tokens_details.reasoning_tokens or 0,
        }
        model = str(request["model"])
        price = cost(
            model,
            input_tokens=counts["input_tokens"],
            cached_tokens=counts["cached_tokens"],
            cache_write_tokens=counts["cache_write_tokens"],
            output_tokens=counts["output_tokens"],
        )
        self.ledger.record(kind, model, price, {**detail, **counts})
        if response.status != "completed":
            raise RuntimeError(
                f"{kind} stopped early: {response.status} {response.incomplete_details}"
            )
        return response, price

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
