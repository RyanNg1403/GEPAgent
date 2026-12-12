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
    MinibatchStream,
    ReflectionSettings,
    ReflectorKind,
    Settings,
    Variant,
)

# Both variants: 7,000 rollouts (the GEPA paper used 7,051 on HoVer), a $50 API cap, 16 workers,
# minibatches of 20 from one shuffled D_feedback order shared by all four prompts. The agentic
# settings are IFBench's: an unseen acceptance minibatch of 40 decided by the paired t-test, and
# the agent with 10 tool calls, 10 turns, 5 samples per read and budget notices.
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
        acceptance_minibatch=0,
        acceptance=Acceptance.STRICT,
        tie_margin=0.0,
        epsilon=0.0,
        stall_limit=None,
        final_top=1,
        memory=False,
        reflection=ReflectionSettings(kind=ReflectorKind.ONESHOT),
    ),
    Variant.AGENTIC: dict(
        COMMON,
        acceptance_minibatch=40,
        acceptance=Acceptance.T_TEST,
        acceptance_alpha=0.05,
        tie_margin=0.0,
        epsilon=0.2,
        stall_limit=10,
        final_top=1,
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
        if not n:
            return {"all_found": 0.0, "recall": 0.0}
        return {
            "all_found": sum(float(r.score or 0.0) for r in rollouts) / n,
            "recall": sum(float(r.data["recall"]) for r in rollouts) / n,
        }

    def preset(self, variant: Variant | str, **overrides: Any) -> Settings:
        variant = Variant(variant)
        base = replace(Settings(variant=variant), **PRESETS[variant])
        return replace(base, task=self.default_task_settings(), **overrides)
