"""Candidates (a full set of component prompts) and the record of each mutation step."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

SEED_ID = "c0"

type Prompts = Mapping[str, str]  # component name -> prompt text
type Scores = Mapping[str, float]  # instance id -> score


@dataclass(frozen=True, slots=True)
class Candidate:
    """One point of the search: every component's prompt.

    ``component`` is the prompt this candidate changed from its parent; the seed has none.
    """

    id: str
    parent_id: str | None
    prompts: dict[str, str]
    component: str | None = None
    reason: str = ""
    components: tuple[str, ...] = ()

    @property
    def changed_components(self) -> tuple[str, ...]:
        if self.components:
            return self.components
        return (self.component,) if self.component else ()

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(raw: Mapping[str, Any]) -> Candidate:
        return Candidate(
            id=raw["id"],
            parent_id=raw.get("parent_id"),
            prompts=dict(raw["prompts"]),
            component=raw.get("component"),
            reason=raw.get("reason", ""),
            components=tuple(raw.get("components") or ()),
        )

    def child(self, child_id: str, component: str, prompt: str, reason: str) -> Candidate:
        return self.child_many(child_id, {component: prompt}, reason)

    def child_many(
        self, child_id: str, edits: Mapping[str, str], reason: str
    ) -> Candidate:
        changed = tuple(edits)
        label = changed[0] if len(changed) == 1 else ",".join(changed) if changed else None
        return Candidate(
            child_id,
            self.id,
            {**self.prompts, **edits},
            label,
            reason,
            changed,
        )


@dataclass(slots=True)
class Mutation:
    """One step of the loop: parent, component, minibatch, verdict and cost."""

    id: str
    parent_id: str
    selected_by: str
    component: str
    minibatch: list[str]
    parent_scores: dict[str, float] = field(default_factory=dict)
    child_scores: dict[str, float] = field(default_factory=dict)
    acceptance: list[str] = field(default_factory=list)  # the unseen acceptance minibatch
    parent_acceptance: dict[str, float] = field(default_factory=dict)
    child_acceptance: dict[str, float] = field(default_factory=dict)
    accepted: bool = False
    outcome: str = ""
    prompt: str | None = None
    prompts: dict[str, str] = field(default_factory=dict)
    components: list[str] = field(default_factory=list)
    reason: str = ""
    tool_calls: int = 0
    usd: str = "0"
    rollouts: int = 0
    best_pareto_mean: float | None = None

    @property
    def edited_components(self) -> tuple[str, ...]:
        if self.components:
            return tuple(self.components)
        return (self.component,) if self.component and self.component != "*" else ()

    def deciding_scores(self) -> tuple[list[str], dict[str, float], dict[str, float]]:
        """The ids and paired scores the acceptance verdict was taken on."""

        if self.acceptance:
            return self.acceptance, self.parent_acceptance, self.child_acceptance
        return self.minibatch, self.parent_scores, self.child_scores

    @property
    def delta(self) -> float | None:
        """The child's mean change on the minibatch that decides acceptance."""

        ids, parent, child = self.deciding_scores()
        shared = [key for key in ids if key in parent and key in child]
        if not shared:
            return None
        return sum(child[key] - parent[key] for key in shared) / len(shared)

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "delta": self.delta}

    @staticmethod
    def from_json(raw: Mapping[str, Any]) -> Mutation:
        known = set(Mutation.__dataclass_fields__)
        return Mutation(**{key: value for key, value in raw.items() if key in known})


def mean_score(scores: Scores) -> float:
    """The mean over instances; ``-inf`` for a candidate with no scores yet."""

    return sum(scores.values()) / len(scores) if scores else float("-inf")
