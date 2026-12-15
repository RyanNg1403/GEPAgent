"""HoVer: the GEPA paper's 3-hop retrieval program over 2017 Wikipedia abstracts, four prompts,
scored by whether every gold article was retrieved. Each instance uses all four prompts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from gepagent.adapters.hover.data import Sample, load
from gepagent.adapters.hover.profile import HoverProfile
from gepagent.adapters.hover.task import (
    SEED_PROMPTS,
    TASK_SETTINGS,
    FakeHoverTask,
    HoverTask,
    open_retriever,
)
from gepagent.adapters.paths import data_directory
from gepagent.application.ports import Ledger, ModelGateway, Rollout, Task
from gepagent.domain.settings import (
    Acceptance,
    ComponentSelection,
    MinibatchStream,
    ReflectionSettings,
    ReflectorKind,
    Settings,
    Variant,
)

# Both variants: 7,000 rollouts (the GEPA paper used 7,051 on HoVer), a $50 API cap, 16 workers,
# minibatches of 20 from one shuffled D_feedback order shared by all four prompts. Original GEPA
# uses round-robin component selection; GEPAgent defaults to multi-component editing per step with
# distinct sampling.
COMMON: dict[str, Any] = {
    "seed": 20261210,
    "minibatch": 20,
    "minibatch_stream": MinibatchStream.SHARED,
    "rollout_budget": 7_000,
    "usd_budget": 50.0,
    "workers": 16,
}
AGENT = ReflectionSettings(
    kind=ReflectorKind.AGENT,
    tool_call_budget=10,
    max_turns=10,
    max_read_batch=5,
    budget_notices=True,
    lineage_reason_characters=500,
)
PRESETS: dict[Variant, dict[str, Any]] = {
    Variant.ORIGINAL: dict(
        COMMON,
        component_selection=ComponentSelection.ROUND_ROBIN,
        distinct_sampling=False,
        acceptance_minibatch=0,
        acceptance=Acceptance.STRICT,
        epsilon_dominance=0.0,
        best_mean_probability=0.0,
        stall_limit=None,
        memory=False,
        reflection=ReflectionSettings(kind=ReflectorKind.ONESHOT),
    ),
    Variant.AGENTIC: dict(
        COMMON,
        component_selection=ComponentSelection.MULTI,
        distinct_sampling=True,
        acceptance_minibatch=40,
        acceptance=Acceptance.T_TEST,
        acceptance_alpha=0.05,
        epsilon_dominance=0.0,
        best_mean_probability=0.2,
        stall_limit=10,
        memory=True,
        memory_characters=4_000,
        reflection=AGENT,
    ),
}
WIKI = "wiki"  # the corpus and BM25 index, under the data directory


class Hover:
    name = "hover"
    short_name = "hv"
    components: tuple[str, ...] = tuple(SEED_PROMPTS)
    seed_prompts: Mapping[str, str] = SEED_PROMPTS

    def __init__(self, directory: Path | None = None) -> None:
        self.data_directory = directory or data_directory(self.name)
        self._profile = HoverProfile()

    def load_split(self, name: str) -> list[Sample]:
        return load(self.data_directory / f"{name}.jsonl")

    def prompts_used(self, instance: Sample) -> tuple[str, ...]:
        return self.components

    def limit_pareto(self, instances: list[Sample], limit: int) -> list[Sample]:
        return instances[:limit]

    def default_task_settings(self) -> dict[str, Any]:
        return dict(TASK_SETTINGS)

    def task(
        self, gateway: ModelGateway | None, settings: Settings, ledger: Ledger
    ) -> Task[Sample]:
        if gateway is None:
            return FakeHoverTask(ledger)
        return HoverTask(gateway, settings.task, open_retriever(self.data_directory / WIKI))

    def profile(self) -> HoverProfile:
        return self._profile

    def test_metrics(self, rollouts: Sequence[Rollout]) -> dict[str, float]:
        n = len(rollouts)
        return {"all_found": sum(float(r.score or 0.0) for r in rollouts) / n if n else 0.0}

    def preset(self, variant: Variant | str, **overrides: Any) -> Settings:
        variant = Variant(variant)
        base = replace(Settings(variant=variant), **PRESETS[variant])
        return replace(base, task=self.default_task_settings(), **overrides)
