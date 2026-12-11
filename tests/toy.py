"""A made-up benchmark for the engine's tests: two components, each instance uses one, and a
seeded fake task whose score depends on the instance and the prompt it used."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from gepagent.application.ports import (
    Ledger,
    LineageTexts,
    ModelGateway,
    MutationView,
    Outcome,
    Rollout,
    Task,
)
from gepagent.domain.settings import Settings, Variant


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    component: str


def items(prefix: str, n: int) -> list[Item]:
    return [Item(f"{prefix}{k:03d}", "a" if k % 2 == 0 else "b") for k in range(n)]


class ToyTask:
    async def run(self, instance: Item, prompts: Mapping[str, str]) -> Outcome:
        rng = random.Random(f"{instance.id}-{prompts[instance.component]}")
        return Outcome(round(rng.random(), 3), Decimal("0.001"), {"reply": f"reply {instance.id}"})

    async def aclose(self) -> None:
        return None


class ToyProfile:
    multimodal = False

    def instructions(self, settings: Settings) -> str:
        return "Improve the prompt."

    def memory_instructions(self, settings: Settings) -> str:
        return " Keep notes."

    def tools(self, settings: Settings) -> list[dict[str, Any]]:
        return []

    def edit_memory_tool(self, settings: Settings) -> dict[str, Any]:
        return {}

    def submit_tool(self) -> dict[str, Any]:
        return {}

    def opening(self, context: MutationView[Item], lineage: str) -> str:
        return f"Change {context.component}.\n{lineage}"

    def lineage_texts(self) -> LineageTexts:
        return LineageTexts("Ancestors:", "- none", "Rejected:", "change")

    def read_block(self, instance: Item, rollout: Rollout) -> str:
        return f"{instance.id}: {rollout.data['reply']} scored {rollout.score}"

    def images(self, instance: Item) -> list[str]:
        return []

    def replay_entry(
        self, instance: Item, run: int, rollout: Rollout | None, parent: Rollout | None
    ) -> dict[str, Any]:
        return {"sample": instance.id, "run": run, "score": rollout and rollout.score}

    def oneshot_example(
        self, number: int, instance: Item, rollout: Rollout, component: str, images: list[str]
    ) -> str:
        return f"# Example {number}\n{rollout.data['reply']}"

    def acceptance_where(self, held: int) -> str:
        return f"{held} unseen samples"

    def metric_summary(
        self,
        shared: Sequence[str],
        instances: Mapping[str, Item],
        parent: Mapping[str, Rollout],
        child: Mapping[str, Rollout],
    ) -> str:
        return ""

    def verdict_tail(self, settings: Settings) -> str:
        return "Update the memory."


class Toy:
    name = "toy"
    short_name = "toy"
    components: tuple[str, ...] = ("a", "b")
    seed_prompts: Mapping[str, str] = {"a": "Answer A.", "b": "Answer B."}

    def __init__(self, directory: Path) -> None:
        self.data_directory = directory
        self.splits = {"feedback": items("f", 60), "pareto": items("p", 12), "test": items("t", 30)}

    def load_split(self, name: str) -> list[Item]:
        return list(self.splits[name])

    def prompts_used(self, instance: Item) -> tuple[str, ...]:
        return (instance.component,)

    def limit_pareto(self, instances: list[Item], limit: int) -> list[Item]:
        return instances[:limit]

    def default_task_settings(self) -> dict[str, Any]:
        return {}

    def task(self, gateway: ModelGateway | None, settings: Settings, ledger: Ledger) -> Task[Item]:
        return ToyTask()

    def profile(self) -> ToyProfile:
        return ToyProfile()

    def test_metrics(self, rollouts: Sequence[Rollout]) -> dict[str, float]:
        return {}

    def preset(self, variant: Variant | str, **overrides: Any) -> Settings:
        base = Settings.preset(variant, minibatch=4, workers=4, dry=True, rollout_budget=400)
        if base.acceptance_minibatch:
            base = replace(base, acceptance_minibatch=4)
        return replace(base, **overrides)
