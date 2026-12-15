"""Every hyperparameter of a run, in one frozen object saved with the run.

The defaults are the values our GEPAgent runs use. ``Settings.preset`` gives the two variants:

- ``original``: GEPA as its library ships it. Pareto parent with exact ties, the child kept when
  its minibatch sum is strictly higher than the parent's, one reflection call per mutation, no
  memory, stop on the rollout budget alone, pick the best D_pareto mean.
- ``agentic``: ours. Per-instance ε-dominance, a tool-using reflection agent with ``MEMORY.md``, a
  separate acceptance minibatch judged by a one-sided paired t-test, and an early stop
  when the best D_pareto mean stops rising.

Each benchmark adapter pins the exact values its reported runs used on top of a preset.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from typing import Any, get_type_hints


class Variant(StrEnum):
    ORIGINAL = "original"
    AGENTIC = "agentic"


class Acceptance(StrEnum):
    STRICT = "strict"  # child minibatch sum > parent's (GEPA)
    T_TEST = "t_test"  # one-sided paired t-test at ``acceptance_alpha`` (ours)
    MARGIN = "margin"  # mean paired change > ``acceptance_margin``


class MinibatchStream(StrEnum):
    # Each component draws from the D_feedback instances that use it, in its own shuffled order.
    PER_COMPONENT = "per_component"
    # All components share one shuffled order of D_feedback, advanced by one slice per step.
    SHARED = "shared"


class ComponentSelection(StrEnum):
    # The reflection agent sees all editable prompts and may edit one or more per step.
    MULTI = "multi"
    # The outer loop picks one component per step in per-candidate round-robin order (GEPA).
    ROUND_ROBIN = "round_robin"


class ReflectorKind(StrEnum):
    ONESHOT = "oneshot"  # GEPA's instruction-proposal call
    AGENT = "agent"  # ours: tools, replays and memory


@dataclass(frozen=True, slots=True, kw_only=True)
class ReflectionSettings:
    kind: ReflectorKind = ReflectorKind.AGENT
    model: str = "gpt-6.2-sol"
    effort: str = "high"
    max_output_tokens: int = 64_000
    prompt_characters: int = 3_000  # a component prompt longer than this is refused
    # The agent
    tool_call_budget: int = 10
    max_turns: int | None = 10  # LLM turns per mutation; None: only the tool-call budget limits
    max_read_batch: int = 5  # instances per read call; a profile may offer a one-instance tool at 1
    # True: budget notices in tool results, and the last turns allow only submit. False: our
    # first agent, told once that its tool calls are used up before the forced submit.
    budget_notices: bool = True
    nudges: int = 2  # turns without a tool call before only submit is allowed
    final_turns: int = 2  # submit-only turns before the mutation ends with no child
    memory_turns: int = 5  # turns after the verdict to update MEMORY.md
    replay_rollouts: int = 20  # replay rollouts per mutation, instances times runs
    replay_max_times: int = 3  # runs per instance in one replay call
    last_rejections: int = 5  # the parent's rejected mutations shown in the first message
    lineage_reason_characters: int = 600
    result_characters: int = 40_000  # a tool result is cut here
    # GEPA's one-shot call
    length_retries: int = 2  # asks again when the new prompt is over the limit
    length_target: int = 2_600  # the length asked for on a retry


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    variant: Variant = Variant.AGENTIC
    seed: int = 20261210
    # Minibatches & component selection
    component_selection: ComponentSelection = ComponentSelection.MULTI
    minibatch: int = 20  # instances the reflector sees
    acceptance_minibatch: int = 20  # second batch for acceptance; 0 = decide on minibatch
    minibatch_stream: MinibatchStream = MinibatchStream.SHARED
    distinct_sampling: bool = True  # unique instance IDs across both batches of a draw
    skip_perfect: bool = True  # skip a minibatch the parent already aces, as GEPA does
    perfect_score: float = 1.0
    # Acceptance
    acceptance: Acceptance = Acceptance.T_TEST
    acceptance_alpha: float = 0.05
    acceptance_margin: float = 0.0
    # Parent selection
    epsilon_dominance: float = 0.0  # additive tolerance ε below the instance maximum
    best_mean_probability: float = 0.2  # probability p of a best-mean draw
    top_n: int = 1
    # Stopping and the pick
    rollout_budget: int = 5_000
    stall_limit: int | None = 10  # None: no early stop
    usd_budget: float | None = None  # API spend cap for the run's ledger
    max_steps: int | None = None  # smoke runs only
    pareto_limit: int | None = None  # a D_pareto subset, smoke runs only
    # Memory
    memory: bool = True
    memory_characters: int = 4_000
    # Execution
    rollout_attempts: int = 2  # a failed rollout is tried once more
    workers: int = 12  # rollouts at once
    dry: bool = False  # fake task and scripted reflector, no model calls
    reflection: ReflectionSettings = ReflectionSettings()
    # The benchmark task's own settings (models, efforts, output limits); each adapter knows
    # its keys and fills its defaults.
    task: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def preset(variant: Variant | str, **overrides: Any) -> Settings:
        variant = Variant(variant)
        base: dict[str, Any] = {}
        if variant is Variant.ORIGINAL:
            base = {
                "component_selection": ComponentSelection.ROUND_ROBIN,
                "minibatch_stream": MinibatchStream.PER_COMPONENT,
                "distinct_sampling": False,
                "acceptance_minibatch": 0,
                "acceptance": Acceptance.STRICT,
                "epsilon_dominance": 0.0,
                "best_mean_probability": 0.0,
                "stall_limit": None,
                "memory": False,
                "reflection": ReflectionSettings(kind=ReflectorKind.ONESHOT),
            }
        return replace(Settings(variant=variant), **{**base, **overrides})

    def with_overrides(self, assignments: dict[str, str]) -> Settings:
        """Apply ``name=value`` strings; ``reflection.<name>`` reaches the reflection block."""

        top: dict[str, Any] = {}
        nested: dict[str, Any] = {}
        task = dict(self.task)
        for key, text in assignments.items():
            if key.startswith("reflection."):
                name = key.removeprefix("reflection.")
                nested[name] = _parse(ReflectionSettings, name, text)
            elif key.startswith("task."):
                name = key.removeprefix("task.")
                if name not in task:
                    raise KeyError(f"no task setting {name!r}; the task takes {sorted(task)}")
                task[name] = _free(text, task[name])
            else:
                top[key] = _parse(Settings, key, text)
        if nested:
            top["reflection"] = replace(self.reflection, **nested)
        return replace(self, **top, task=task)

    # JSON --------------------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))  # type: ignore[no-any-return]

    @staticmethod
    def from_json(raw: dict[str, Any]) -> Settings:
        # Archived settings.json files written before multi-component / distinct_sampling existed.
        if "component_selection" not in raw:
            raw = {**raw, "component_selection": ComponentSelection.ROUND_ROBIN.value}
        if "distinct_sampling" not in raw:
            raw = {**raw, "distinct_sampling": False}
        if "minibatch_stream" not in raw:
            raw = {**raw, "minibatch_stream": MinibatchStream.PER_COMPONENT.value}
        reflection = ReflectionSettings(**_known(ReflectionSettings, raw.get("reflection") or {}))
        top = _known(Settings, {k: v for k, v in raw.items() if k not in ("reflection", "task")})
        return Settings(**top, reflection=reflection, task=dict(raw.get("task") or {}))


def _known(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    hints = get_type_hints(cls)
    out: dict[str, Any] = {}
    for item in fields(cls):
        if item.name in raw:
            out[item.name] = _coerce(hints[item.name], raw[item.name])
    return out


def _coerce(hint: Any, value: Any) -> Any:
    for enum in (Variant, Acceptance, MinibatchStream, ComponentSelection, ReflectorKind):
        if hint is enum:
            return enum(value)
    return value


def _free(text: str, current: Any) -> Any:
    """A task value parsed to the type of the value it replaces."""

    if isinstance(current, bool):
        if text.lower() not in ("true", "false"):
            raise ValueError("takes true or false")
        return text.lower() == "true"
    if isinstance(current, int):
        return int(text)
    if isinstance(current, float):
        return float(text)
    return text


def _parse(cls: type, name: str, text: str) -> Any:
    hints = get_type_hints(cls)
    if name not in hints:
        raise KeyError(f"no setting {name!r}")
    hint = hints[name]
    if text.lower() in ("none", "null"):
        return None
    for kind in (bool, int, float):
        if hint is kind or hint == kind | None:
            if kind is bool:
                if text.lower() not in ("true", "false"):
                    raise ValueError(f"{name} takes true or false")
                return text.lower() == "true"
            return kind(text)
    return _coerce(hint, text)
