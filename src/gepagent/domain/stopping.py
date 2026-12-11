"""When the loop stops. (Strategy; the first rule that fires names the reason.)"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from gepagent.domain.candidate import Mutation

_RISE_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class Progress:
    rollouts: int
    mutations: Sequence[Mutation]


class StopRule(Protocol):
    def reason(self, progress: Progress) -> str | None: ...


def stall(mutations: Sequence[Mutation]) -> int:
    """Mutations since the best D_pareto mean last rose."""

    best = float("-inf")
    since = 0
    for mutation in mutations:
        value = mutation.best_pareto_mean
        if value is not None and value > best + _RISE_EPS:
            best, since = value, 0
        else:
            since += 1
    return since


@dataclass(frozen=True, slots=True)
class RolloutBudget:
    limit: int

    def reason(self, progress: Progress) -> str | None:
        return "rollout_budget" if progress.rollouts >= self.limit else None


@dataclass(frozen=True, slots=True)
class StallLimit:
    """Ours: stop after ``limit`` mutations in a row with no rise in the best D_pareto mean."""

    limit: int

    def reason(self, progress: Progress) -> str | None:
        return "stall" if stall(progress.mutations) >= self.limit else None


@dataclass(frozen=True, slots=True)
class MaxSteps:
    limit: int

    def reason(self, progress: Progress) -> str | None:
        return "max_steps" if len(progress.mutations) >= self.limit else None


@dataclass(frozen=True, slots=True)
class FirstOf:
    rules: tuple[StopRule, ...]

    def reason(self, progress: Progress) -> str | None:
        for rule in self.rules:
            if (found := rule.reason(progress)) is not None:
                return found
        return None
