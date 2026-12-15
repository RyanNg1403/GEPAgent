"""Parent selection with per-instance additive ε-dominance and GEPA's round robin.

Each instance has a front of candidates within ``epsilon_dominance`` of its best score.
Candidates whose instances are all covered by other remaining candidates are dominated and
removed, as in GEPA (Agrawal et al., 2025), the weakest by mean first. The parent is drawn in
proportion to the number of instances each remaining candidate is best on. With probability
``best_mean_probability`` draw uniformly from the ``top_n`` candidates with the best
mean over D_pareto.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from gepagent.domain.candidate import SEED_ID, Mutation, mean_score

type PoolScores = Mapping[str, Mapping[str, float]]  # candidate id -> instance id -> score

_ROUNDING_TOLERANCE = 1e-12


def fronts(scores: PoolScores, epsilon_dominance: float) -> dict[str, set[str]]:
    """Return the candidates within ``epsilon_dominance`` of each instance's top score."""

    instances = {instance for by_instance in scores.values() for instance in by_instance}
    out: dict[str, set[str]] = {}
    for instance in sorted(instances):
        here = {c: s[instance] for c, s in scores.items() if instance in s}
        top = max(here.values())
        out[instance] = {
            c for c, value in here.items() if value >= top - epsilon_dominance - _ROUNDING_TOLERANCE
        }
    return out


def non_dominated(scores: PoolScores, by_instance: Mapping[str, set[str]]) -> set[str]:
    """The candidates on some front that no others cover on every instance they are best on."""

    remaining: set[str] = set().union(*by_instance.values()) if by_instance else set()
    changed = True
    while changed:
        changed = False
        for candidate in sorted(remaining, key=lambda c: (mean_score(scores[c]), c)):
            others = remaining - {candidate}
            mine = [front for front in by_instance.values() if candidate in front]
            if others and all(front & others for front in mine):
                remaining.remove(candidate)
                changed = True
                break
    return remaining


def pareto_front(scores: PoolScores, epsilon_dominance: float) -> set[str]:
    return non_dominated(scores, fronts(scores, epsilon_dominance))


def best_by_mean(scores: PoolScores, top_n: int) -> list[str]:
    return sorted(scores, key=lambda c: (-mean_score(scores[c]), c))[:top_n]


class ParentSelector(Protocol):
    def select(self, scores: PoolScores, rng: random.Random) -> tuple[str, str]:
        """The parent's id and how it was picked."""
        ...


@dataclass(frozen=True, slots=True)
class ParetoSelector:
    """Use ε-dominance for Pareto draws. The separate best-mean probability is p."""

    epsilon_dominance: float = 0.0
    best_mean_probability: float = 0.0
    top_n: int = 1

    def select(self, scores: PoolScores, rng: random.Random) -> tuple[str, str]:
        if rng.random() < self.best_mean_probability:
            return rng.choice(best_by_mean(scores, self.top_n)), "best_mean"
        by_instance = fronts(scores, self.epsilon_dominance)
        remaining = non_dominated(scores, by_instance)
        weights = {
            c: sum(1 for front in by_instance.values() if c in front) for c in sorted(remaining)
        }
        return rng.choices(list(weights), weights=list(weights.values()))[0], "pareto"


def round_robin_index(
    mutations: Sequence[Mutation], parent_id: str, n_components: int, seed_id: str = SEED_ID
) -> int:
    """The next component index for ``parent_id``, as GEPA's round-robin component selector.

    Each candidate keeps a pointer into the component list: the seed starts at 0, every mutation
    of a parent advances that parent's pointer, and an accepted child inherits the parent's
    already-advanced pointer.
    """

    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    pointers: dict[str, int] = {seed_id: 0}
    for mutation in mutations:
        following = (pointers.get(mutation.parent_id, 0) + 1) % n_components
        pointers[mutation.parent_id] = following
        if mutation.accepted:
            pointers[mutation.id] = following
    return pointers.get(parent_id, 0)
