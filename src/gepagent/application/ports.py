"""What the engine needs from the outside world (ports), and what a benchmark must provide.

A benchmark adapter is the only place that knows what an instance is, how the system under
optimisation runs on it, how it is scored and how it is shown to the reflector. The engine only
sees instance ids, component prompts and scores in [0, 1], so it is benchmark- and
metric-agnostic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from gepagent.domain.candidate import Candidate, Mutation
from gepagent.domain.memory import MemoryStore
from gepagent.domain.settings import Settings


class Instance(Protocol):
    @property
    def id(self) -> str: ...


class BudgetExceededError(RuntimeError):
    """The run's API spend reached its cap."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """One rollout's result: the score the search optimises and what the reflector may read."""

    score: float
    usd: Decimal
    data: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Rollout:
    """One rollout as kept in the run's log. ``score`` is None when every attempt failed."""

    key: str
    purpose: str
    instance: str
    score: float | None
    usd: str = "0"
    error: str | None = None
    attempt: int | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "purpose": self.purpose,
            "instance": self.instance,
            "score": self.score,
            "usd": self.usd,
            "error": self.error,
            "attempt": self.attempt,
            "data": self.data,
        }

    @staticmethod
    def from_json(raw: Mapping[str, Any]) -> Rollout:
        return Rollout(
            key=raw["key"],
            purpose=raw["purpose"],
            instance=raw["instance"],
            score=raw.get("score"),
            usd=raw.get("usd", "0"),
            error=raw.get("error"),
            attempt=raw.get("attempt"),
            data=dict(raw.get("data") or {}),
        )


# Outbound ports ------------------------------------------------------------------------------


class Ledger(Protocol):
    """Every model call's tokens and price."""

    def record(self, kind: str, model: str, usd: Decimal, detail: Mapping[str, Any]) -> None: ...

    def spent(self) -> Decimal: ...


class RolloutLog(Protocol):
    def load(self) -> list[Rollout]: ...

    def append(self, rollout: Rollout) -> None: ...


class RunRepository(Protocol):
    """A run's folder: settings, candidates, mutations, state, memory, logs and transcripts."""

    @property
    def directory(self) -> Path: ...

    @property
    def name(self) -> str: ...

    def load_candidates(self) -> dict[str, Candidate]: ...

    def save_candidate(self, candidate: Candidate) -> None: ...

    def load_mutations(self) -> list[Mutation]: ...

    def append_mutation(self, mutation: Mutation) -> None: ...

    def save_state(self, state: Mapping[str, Any]) -> None: ...

    def transcript(self, mutation_id: str) -> Transcript:
        """A fresh, empty transcript for the mutation."""
        ...

    def memory_store(self) -> MemoryStore: ...

    def rollout_log(self) -> RolloutLog: ...

    def ledger(self, file: str = "spend.jsonl") -> Ledger: ...


class Transcript(Protocol):
    def write(self, entry: Mapping[str, Any]) -> None: ...


class ModelGateway(Protocol):
    """One OpenAI Responses API call, priced and written to the ledger."""

    async def create(
        self, request: Mapping[str, Any], *, kind: str, detail: Mapping[str, Any]
    ) -> tuple[Any, Decimal]: ...

    async def aclose(self) -> None: ...


# The benchmark adapter -----------------------------------------------------------------------


class Task[I: Instance](Protocol):
    """The system under optimisation, run on one instance and scored."""

    async def run(self, instance: I, prompts: Mapping[str, str]) -> Outcome: ...

    async def aclose(self) -> None: ...


class ReflectionProfile[I: Instance](Protocol):
    """How a benchmark's instances, rollouts and goal are shown to the reflectors. Every text the
    model reads comes from here, so a benchmark keeps its own wording; the mechanics are the
    engine's."""

    multimodal: bool  # GEPA's one-shot call sends a list of content parts with images

    def instructions(self, settings: Settings) -> str:
        """The agent's developer message, without the memory part."""
        ...

    def memory_instructions(self, settings: Settings) -> str: ...

    def tools(self, settings: Settings) -> list[dict[str, Any]]:
        """Tool specs of read_sample or read_samples, replay, read_prompt and edit_prompt."""
        ...

    def edit_memory_tool(self, settings: Settings) -> dict[str, Any]: ...

    def submit_tool(self) -> dict[str, Any]: ...

    def opening(self, context: MutationView[I], lineage: str) -> str:
        """The agent's first user message, before the memory block."""
        ...

    def lineage_texts(self) -> LineageTexts: ...

    def read_block(self, instance: I, rollout: Rollout) -> str:
        """One instance as a read tool shows it: input, the parent's output and its feedback."""
        ...

    def images(self, instance: I) -> list[str]:
        """Image URLs that go to the model with this instance."""
        ...

    def replay_entry(
        self, instance: I, run: int, rollout: Rollout | None, parent: Rollout | None
    ) -> dict[str, Any]:
        """One replay result; ``rollout`` is None when every attempt failed."""
        ...

    def oneshot_example(
        self, number: int, instance: I, rollout: Rollout, component: str, images: list[str]
    ) -> str:
        """One example for GEPA's proposal prompt; appends the instance's images to ``images``."""
        ...

    def acceptance_where(self, held: int) -> str:
        """Where the verdict was taken, when an unseen acceptance minibatch decides."""
        ...

    def metric_summary(
        self,
        shared: Sequence[str],
        instances: Mapping[str, I],
        parent: Mapping[str, Rollout],
        child: Mapping[str, Rollout],
    ) -> str:
        """The benchmark's own metrics, parent -> child, for the verdict."""
        ...

    def verdict_tail(self, settings: Settings) -> str:
        """What the agent is asked to do with the verdict (the memory update)."""
        ...


@dataclass(frozen=True, slots=True)
class LineageTexts:
    ancestors_header: str
    no_ancestors: str
    rejected_header: str
    change_label: str


class Benchmark[I: Instance](Protocol):
    """A benchmark adapter: data, components, the task and the reflection profile."""

    name: str  # also the ledger's kind prefix
    short_name: str  # for prompt cache keys
    components: tuple[str, ...]
    seed_prompts: Mapping[str, str]
    data_directory: Path  # the split files

    def load_split(self, name: str) -> list[I]:
        """``feedback``, ``pareto`` or ``test``."""
        ...

    def prompts_used(self, instance: I) -> tuple[str, ...]:
        """The components a rollout on this instance depends on, in a fixed order."""
        ...

    def limit_pareto(self, instances: list[I], limit: int) -> list[I]: ...

    def default_task_settings(self) -> dict[str, Any]: ...

    def task(self, gateway: ModelGateway | None, settings: Settings, ledger: Ledger) -> Task[I]:
        """The real task, or a seeded fake one when ``gateway`` is None (dry runs); the fake
        writes token counts to ``ledger`` so a dry run's reports have numbers."""
        ...

    def profile(self) -> ReflectionProfile[I]: ...

    def test_metrics(self, rollouts: Sequence[Rollout]) -> dict[str, float]:
        """Extra means reported for the test split."""
        ...

    def preset(self, variant: str, **overrides: Any) -> Settings:  # variant: Variant or str
        """The exact settings this benchmark's reported runs used."""
        ...


class MutationView[I: Instance](Protocol):
    """What the reflection profile may read about the mutation in progress."""

    @property
    def mutation_id(self) -> str: ...

    @property
    def parent(self) -> Candidate: ...

    @property
    def component(self) -> str | None: ...

    @property
    def components(self) -> tuple[str, ...]: ...

    @property
    def batch(self) -> Sequence[I]: ...

    @property
    def parent_rows(self) -> Mapping[str, Rollout]: ...

    @property
    def settings(self) -> Settings: ...
