"""Every rollout of a run, kept by purpose, instance and the prompt texts the instance used.

A rollout depends only on the prompts its instance uses (``Benchmark.prompts_used``), so the key
holds those prompts' digests: a candidate shares the rollouts of every prompt it did not change
with the candidate it came from. A rollout whose every attempt failed is logged and counted
against the budget but never kept, so it is run again when asked for again.
"""

from __future__ import annotations

import asyncio
import hashlib
import traceback
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal

from gepagent.application.ports import (
    BudgetExceededError,
    Instance,
    Ledger,
    Rollout,
    RolloutLog,
    Task,
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class BudgetGuard:
    """Raises ``BudgetExceededError`` once the run's ledger reaches the USD cap."""

    def __init__(self, ledger: Ledger, cap: float | None) -> None:
        self.ledger = ledger
        self.cap = None if cap is None else Decimal(str(cap))

    def check(self) -> None:
        if self.cap is None:
            return
        spent = self.ledger.spent()
        if spent >= self.cap:
            raise BudgetExceededError(f"API spend ${spent:.2f} reached the cap of ${self.cap:.2f}")


class RolloutStore[I: Instance]:
    def __init__(
        self,
        task: Task[I],
        log: RolloutLog,
        prompts_used: Callable[[I], tuple[str, ...]],
        *,
        workers: int,
        attempts: int,
        guard: BudgetGuard | None = None,
    ) -> None:
        self.task = task
        self.log = log
        self.prompts_used = prompts_used
        self.slots = asyncio.Semaphore(workers)
        self.lock = asyncio.Lock()
        self.attempts = attempts
        self.guard = guard
        self.rows: dict[str, Rollout] = {}
        self.count = 0  # every rollout written, failed ones too: the budget counts them
        for rollout in log.load():
            self.count += 1
            if rollout.score is not None:
                self.rows[rollout.key] = rollout

    def key(self, purpose: str, instance: I, prompts: Mapping[str, str]) -> str:
        used = "|".join(digest(prompts[name]) for name in self.prompts_used(instance))
        return f"{purpose}|{instance.id}|{used}"

    def get(self, purpose: str, instance: I, prompts: Mapping[str, str]) -> Rollout | None:
        return self.rows.get(self.key(purpose, instance, prompts))

    async def _execute(self, purpose: str, instance: I, prompts: Mapping[str, str]) -> Rollout:
        key = self.key(purpose, instance, prompts)
        rollout = Rollout(key=key, purpose=purpose, instance=instance.id, score=None)
        for attempt in range(self.attempts):
            if self.guard is not None:
                self.guard.check()
            try:
                async with self.slots:
                    outcome = await self.task.run(instance, prompts)
                rollout = Rollout(
                    key=key,
                    purpose=purpose,
                    instance=instance.id,
                    score=outcome.score,
                    usd=str(outcome.usd),
                    data=dict(outcome.data),
                )
                break
            except BudgetExceededError:
                raise
            except Exception:
                rollout = Rollout(
                    key=key,
                    purpose=purpose,
                    instance=instance.id,
                    score=None,
                    error=traceback.format_exc(limit=2)[-800:],
                    attempt=attempt,
                )
        return rollout

    async def _one(self, purpose: str, instance: I, prompts: Mapping[str, str]) -> Rollout:
        rollout = await self._execute(purpose, instance, prompts)
        async with self.lock:
            self.count += 1
            self.log.append(rollout)
            if rollout.score is not None:
                self.rows[rollout.key] = rollout
        return rollout

    async def run(
        self, purpose: str, instances: Sequence[I], prompts: Mapping[str, str]
    ) -> dict[str, Rollout]:
        """Each instance's rollout, run unless one is kept. Failed ones are left out."""

        async def one(instance: I) -> tuple[str, Rollout]:
            kept = self.get(purpose, instance, prompts)
            return instance.id, kept if kept is not None else await self._one(
                purpose, instance, prompts
            )

        done = await asyncio.gather(*(one(instance) for instance in instances))
        return {iid: rollout for iid, rollout in done if rollout.score is not None}
