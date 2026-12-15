"""IFBench (AllenAI): the GEPA paper's two-stage pipeline, two prompts, scored by deterministic
verifiers. Each instance uses both prompts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from gepagent.adapters.ifbench.data import Sample, load
from gepagent.adapters.ifbench.profile import IFBenchProfile
from gepagent.adapters.ifbench.task import SEED_PROMPTS, TASK_SETTINGS, FakeIFBenchTask, IFBenchTask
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

# Both variants: 3,600 rollouts (the GEPA paper's IFBench budget), a $30 API cap, 16 workers,
# minibatches of 20 from one shuffled D_feedback order shared by both prompts. Original GEPA uses
# round-robin component selection; GEPAgent defaults to multi-component editing per step with
# distinct sampling.
COMMON: dict[str, Any] = {
    "seed": 20261210,
    "minibatch": 20,
    "minibatch_stream": MinibatchStream.SHARED,
    "rollout_budget": 3_600,
    "usd_budget": 30.0,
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
METRICS = ("prompt_strict", "prompt_loose", "inst_strict", "inst_loose")


class IFBench:
    name = "ifbench"
    short_name = "if"
    components: tuple[str, ...] = tuple(SEED_PROMPTS)
    seed_prompts: Mapping[str, str] = SEED_PROMPTS

    def __init__(self, directory: Path | None = None) -> None:
        self.data_directory = directory or data_directory(self.name)
        self._profile = IFBenchProfile()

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
            return FakeIFBenchTask(ledger)
        return IFBenchTask(gateway, settings.task)

    def profile(self) -> IFBenchProfile:
        return self._profile

    def test_metrics(self, rollouts: Sequence[Rollout]) -> dict[str, float]:
        n = len(rollouts)
        return {key: sum(float(r.data[key]) for r in rollouts) / n if n else 0.0 for key in METRICS}

    def preset(self, variant: Variant | str, **overrides: Any) -> Settings:
        variant = Variant(variant)
        base = replace(Settings(variant=variant), **PRESETS[variant])
        return replace(base, task=self.default_task_settings(), **overrides)
