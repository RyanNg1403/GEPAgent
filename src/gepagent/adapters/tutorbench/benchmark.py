"""TutorBench (ScaleAI): an AI tutor's six system prompts, one per use case and modality, scored
by a rubric judge. Each instance uses one prompt."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from gepagent.adapters.paths import data_directory
from gepagent.adapters.tutorbench.data import Sample, load
from gepagent.adapters.tutorbench.profile import TutorBenchProfile
from gepagent.adapters.tutorbench.task import (
    SEED_PROMPTS,
    TASK_SETTINGS,
    FakeTutorBenchTask,
    TutorBenchTask,
)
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

# Both variants: 5,000 rollouts, 12 workers, minibatches of 20. Original GEPA uses round-robin
# component selection with per-component sampling. GEPAgent defaults to multi-component editing
# per step over a shared distinct minibatch stream, with unified reflection caps (10 turns,
# 10 tool calls, 5 samples per read, budget notices).
COMMON: dict[str, Any] = {
    "seed": 20261210,
    "minibatch": 20,
    "rollout_budget": 5_000,
    "workers": 12,
    "usd_budget": None,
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
        minibatch_stream=MinibatchStream.PER_COMPONENT,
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
        minibatch_stream=MinibatchStream.SHARED,
        distinct_sampling=True,
        acceptance_minibatch=20,
        acceptance=Acceptance.T_TEST,
        acceptance_alpha=0.05,
        epsilon_dominance=0.09,
        best_mean_probability=0.2,
        stall_limit=10,
        memory=True,
        memory_characters=4_000,
        reflection=AGENT,
    ),
}


class TutorBench:
    name = "tutorbench"
    short_name = "tb"
    components: tuple[str, ...] = tuple(SEED_PROMPTS)
    seed_prompts: Mapping[str, str] = SEED_PROMPTS

    def __init__(self, directory: Path | None = None) -> None:
        self.data_directory = directory or data_directory(self.name)
        self._profile = TutorBenchProfile()

    def load_split(self, name: str) -> list[Sample]:
        return load(self.data_directory / f"{name}.jsonl")

    def prompts_used(self, instance: Sample) -> tuple[str, ...]:
        return (instance.component,)

    def limit_pareto(self, instances: list[Sample], limit: int) -> list[Sample]:
        kept: list[Sample] = []
        for component in self.components:
            kept += [s for s in instances if s.component == component][:limit]
        return kept

    def default_task_settings(self) -> dict[str, Any]:
        return dict(TASK_SETTINGS)

    def task(
        self, gateway: ModelGateway | None, settings: Settings, ledger: Ledger
    ) -> Task[Sample]:
        if gateway is None:
            return FakeTutorBenchTask(ledger)
        return TutorBenchTask(gateway, settings.task)

    def profile(self) -> TutorBenchProfile:
        return self._profile

    def test_metrics(self, rollouts: Sequence[Rollout]) -> dict[str, float]:
        return {}

    def preset(self, variant: Variant | str, **overrides: Any) -> Settings:
        variant = Variant(variant)
        base = replace(Settings(variant=variant), **PRESETS[variant])
        return replace(base, task=self.default_task_settings(), **overrides)
