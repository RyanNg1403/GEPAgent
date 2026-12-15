"""Draw the reflection and acceptance minibatches together from D_feedback.

The reported runs use independent shuffles per pass. A draw crossing a pass boundary
can repeat an instance unless distinct sampling is enabled.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Collection, Sequence
from typing import Protocol

from gepagent.application.ports import Instance
from gepagent.domain.candidate import Mutation


class MinibatchSampler[I: Instance](Protocol):
    def draw(
        self, step: int, component: str, mutations: Sequence[Mutation]
    ) -> tuple[list[I], list[I]]:
        """The minibatch the reflector sees, then the acceptance minibatch."""
        ...


def _walk[I: Instance](
    pool: list[I], draw: int, size: int, seed: Callable[[int], str], *, distinct: bool
) -> list[I]:
    if distinct:
        pool = list({item.id: item for item in pool}.values())
    size = min(size, len(pool))
    if size <= 0:
        return []
    start = draw * size
    end = start + size
    # A partial draw constrains the next shuffle. Reconstruct from the most recent
    # aligned boundary so resuming or requesting a step out of order gives the same draw.
    first = start - start % math.lcm(size, len(pool)) if distinct else start
    tail: set[str] = set()
    out: list[I] = []
    for epoch in range(first // len(pool), (end - 1) // len(pool) + 1):
        base = epoch * len(pool)
        order = pool[:]
        random.Random(seed(epoch)).shuffle(order)
        if tail:
            # Only the prefix completing the previous draw must avoid its IDs.
            head = [item for item in order if item.id not in tail][: size - len(tail)]
            chosen = {item.id for item in head}
            order = head + [item for item in order if item.id not in chosen]
        if distinct:
            remainder = (base + len(pool)) % size
            tail = {item.id for item in order[len(pool) - remainder :]}
        out.extend(order[max(0, start - base) : end - base])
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
        distinct_sampling: bool = False,
    ) -> None:
        self.feedback = feedback
        self.uses = uses
        self.seed = seed
        self.minibatch = minibatch
        self.acceptance_minibatch = acceptance_minibatch
        self.distinct_sampling = distinct_sampling

    def draw(
        self, step: int, component: str, mutations: Sequence[Mutation]
    ) -> tuple[list[I], list[I]]:
        pool = sorted((i for i in self.feedback if component in self.uses(i)), key=lambda i: i.id)
        drawn = _walk(
            pool,
            sum(1 for m in mutations if m.component == component),
            self.minibatch + self.acceptance_minibatch,
            lambda epoch: f"{self.seed}-{component}-{epoch}",
            distinct=self.distinct_sampling,
        )
        return drawn[: self.minibatch], drawn[self.minibatch :]


class SharedSampler[I: Instance]:
    """All components share one shuffle of D_feedback, advanced by one draw per step."""

    def __init__(
        self,
        feedback: Sequence[I],
        *,
        seed: int,
        minibatch: int,
        acceptance_minibatch: int,
        distinct_sampling: bool = False,
    ) -> None:
        self.pool = sorted(feedback, key=lambda i: i.id)
        self.distinct_sampling = distinct_sampling
        self.seed = seed
        self.minibatch = minibatch
        self.acceptance_minibatch = acceptance_minibatch

    def draw(
        self, step: int, component: str, mutations: Sequence[Mutation]
    ) -> tuple[list[I], list[I]]:
        drawn = _walk(
            self.pool,
            step,
            self.minibatch + self.acceptance_minibatch,
            lambda epoch: f"{self.seed}-fb-{epoch}",
            distinct=self.distinct_sampling,
        )
        return drawn[: self.minibatch], drawn[self.minibatch :]

    def draw_for_edits(
        self,
        step: int,
        edited: Collection[str],
        exclude_ids: Collection[str],
        uses: Callable[[I], tuple[str, ...]],
    ) -> list[I]:
        """Draw ``acceptance_minibatch`` samples that execute at least one edited prompt,
        disjoint from ``exclude_ids`` (B_r). When every pool instance touches ``edited``,
        returns the standard SharedSampler held slice."""

        if self.acceptance_minibatch <= 0 or not edited:
            return []
        edited_set = set(edited)
        eligible = [i for i in self.pool if edited_set.intersection(uses(i))]
        if len(eligible) == len(self.pool):
            _, held = self.draw(step, "*", ())
            return held
        excluded = set(exclude_ids)
        order = [i for i in eligible if i.id not in excluded]
        rng = random.Random(f"{self.seed}-accept-{step}-{'|'.join(sorted(edited_set))}")
        rng.shuffle(order)
        return order[: self.acceptance_minibatch]
