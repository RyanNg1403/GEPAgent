"""Which D_feedback instances a mutation sees (its minibatch) and which decide it (the unseen
acceptance minibatch). (Strategy)

Both walk a seeded shuffle of the pool, a new shuffle per pass, so every instance is drawn once
per pass before any is drawn again.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Protocol

from gepagent.application.ports import Instance
from gepagent.domain.candidate import Mutation


class MinibatchSampler[I: Instance](Protocol):
    def draw(
        self, step: int, component: str, mutations: Sequence[Mutation]
    ) -> tuple[list[I], list[I]]:
        """The minibatch the reflector sees, then the unseen acceptance minibatch."""
        ...


def _walk[I: Instance](pool: list[I], start: int, size: int, seed: Callable[[int], str]) -> list[I]:
    out: list[I] = []
    while len(out) < size:
        epoch, offset = divmod(start + len(out), len(pool))
        order = pool[:]
        random.Random(seed(epoch)).shuffle(order)
        out.append(order[offset])
    return out


class PerComponentSampler[I: Instance]:
    """Each component draws from the instances that use it, in its own shuffle, advanced by one
    draw each time that component is mutated."""

    def __init__(
        self,
        feedback: Sequence[I],
        uses: Callable[[I], tuple[str, ...]],
        *,
        seed: int,
        minibatch: int,
        acceptance_minibatch: int,
    ) -> None:
        self.feedback = feedback
        self.uses = uses
        self.seed = seed
        self.minibatch = minibatch
        self.acceptance_minibatch = acceptance_minibatch

    def draw(
        self, step: int, component: str, mutations: Sequence[Mutation]
    ) -> tuple[list[I], list[I]]:
        pool = sorted((i for i in self.feedback if component in self.uses(i)), key=lambda i: i.id)
        size = min(self.minibatch + self.acceptance_minibatch, len(pool))
        start = sum(1 for m in mutations if m.component == component) * size
        drawn = _walk(pool, start, size, lambda epoch: f"{self.seed}-{component}-{epoch}")
        return drawn[: self.minibatch], drawn[self.minibatch :]


class SharedSampler[I: Instance]:
    """All components share one shuffle of D_feedback, advanced by one draw per step."""

    def __init__(
        self, feedback: Sequence[I], *, seed: int, minibatch: int, acceptance_minibatch: int
    ) -> None:
        self.pool = sorted(feedback, key=lambda i: i.id)
        self.seed = seed
        self.minibatch = minibatch
        self.acceptance_minibatch = acceptance_minibatch

    def draw(
        self, step: int, component: str, mutations: Sequence[Mutation]
    ) -> tuple[list[I], list[I]]:
        size = min(self.minibatch + self.acceptance_minibatch, len(self.pool))
        drawn = _walk(self.pool, step * size, size, lambda epoch: f"{self.seed}-fb-{epoch}")
        return drawn[: self.minibatch], drawn[self.minibatch :]
