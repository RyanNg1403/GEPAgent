"""Acceptance rules: does a child beat its parent on paired minibatch scores? (Strategy)"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from gepagent.domain.stats import t_critical


@dataclass(frozen=True, slots=True)
class AcceptanceCheck:
    accepted: bool
    delta: float | None  # mean paired change, child minus parent
    threshold: float | None  # what the change had to pass
    se: float | None  # standard error of the change, for the t-test
    n: int


class AcceptanceRule(Protocol):
    def decide(
        self, parent: Mapping[str, float], child: Mapping[str, float], ids: Sequence[str]
    ) -> AcceptanceCheck: ...

    def describe(self, check: AcceptanceCheck) -> str:
        """The gate in words, for the verdict the reflection agent reads."""
        ...


def _paired(
    parent: Mapping[str, float], child: Mapping[str, float], ids: Sequence[str]
) -> list[str]:
    return [key for key in ids if key in parent and key in child]


@dataclass(frozen=True, slots=True)
class StrictImprovement:
    """GEPA as its library ships it: keep the child when its minibatch sum is strictly higher."""

    def decide(
        self, parent: Mapping[str, float], child: Mapping[str, float], ids: Sequence[str]
    ) -> AcceptanceCheck:
        shared = _paired(parent, child, ids)
        new = sum(child[key] for key in shared)
        old = sum(parent[key] for key in shared)
        delta = sum(child[k] - parent[k] for k in shared) / len(shared) if shared else None
        return AcceptanceCheck(bool(shared) and new > old, delta, 0.0, None, len(shared))

    def describe(self, check: AcceptanceCheck) -> str:
        return "acceptance margin of 0.0"


@dataclass(frozen=True, slots=True)
class FixedMargin:
    """Keep the child when its mean paired change is above a fixed margin."""

    margin: float

    def decide(
        self, parent: Mapping[str, float], child: Mapping[str, float], ids: Sequence[str]
    ) -> AcceptanceCheck:
        diffs = [child[k] - parent[k] for k in _paired(parent, child, ids)]
        if not diffs:
            return AcceptanceCheck(False, None, self.margin, None, 0)
        delta = sum(diffs) / len(diffs)
        return AcceptanceCheck(delta > self.margin, delta, self.margin, None, len(diffs))

    def describe(self, check: AcceptanceCheck) -> str:
        return f"acceptance margin of {self.margin}"


@dataclass(frozen=True, slots=True)
class PairedTTest:
    """Ours: keep the child when its mean paired change passes a one-sided paired t-test,
    ``mean(d) > t_{1 - alpha, n - 1} * SE(d)``, so a child is never kept for a lucky draw."""

    alpha: float = 0.05

    def decide(
        self, parent: Mapping[str, float], child: Mapping[str, float], ids: Sequence[str]
    ) -> AcceptanceCheck:
        diffs = [child[k] - parent[k] for k in _paired(parent, child, ids)]
        n = len(diffs)
        if n == 0:
            return AcceptanceCheck(False, None, None, None, 0)
        delta = sum(diffs) / n
        if n < 2:
            return AcceptanceCheck(delta > 0.0, delta, 0.0, 0.0, n)
        variance = sum((d - delta) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(variance / n)
        threshold = t_critical(n - 1, self.alpha) * se
        return AcceptanceCheck(delta > threshold, delta, threshold, se, n)

    def describe(self, check: AcceptanceCheck) -> str:
        threshold = "unknown" if check.threshold is None else f"{check.threshold:.3f}"
        se = "" if check.se is None else f", SE={check.se:.3f}"
        level = f"{(1 - self.alpha) * 100:g}%"
        return f"paired t-test threshold of {threshold} (one-sided {level}{se})"
