"""The composition root: settings in, a wired optimizer out. The only place that picks concrete
strategies and infrastructure."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gepagent.application.context import Reflector
from gepagent.application.evaluation import evaluate
from gepagent.application.optimizer import Optimizer
from gepagent.application.ports import Benchmark, Instance, ModelGateway
from gepagent.application.reflection.agent import AgentReflector
from gepagent.application.reflection.oneshot import OneShotReflector
from gepagent.application.reflection.scripted import ScriptedReflector
from gepagent.application.sampling import MinibatchSampler, PerComponentSampler, SharedSampler
from gepagent.application.store import BudgetGuard, RolloutStore
from gepagent.domain.acceptance import AcceptanceRule, FixedMargin, PairedTTest, StrictImprovement
from gepagent.domain.memory import Memory
from gepagent.domain.selection import ParetoSelector
from gepagent.domain.settings import (
    Acceptance,
    ComponentSelection,
    MinibatchStream,
    ReflectorKind,
    Settings,
)
from gepagent.domain.stopping import FirstOf, MaxSteps, RolloutBudget, StallLimit, StopRule
from gepagent.infrastructure.files import RunFolder
from gepagent.infrastructure.openai_gateway import OpenAIGateway


def acceptance_rule(settings: Settings) -> AcceptanceRule:
    match settings.acceptance:
        case Acceptance.STRICT:
            return StrictImprovement()
        case Acceptance.T_TEST:
            return PairedTTest(settings.acceptance_alpha)
        case Acceptance.MARGIN:
            return FixedMargin(settings.acceptance_margin)


def stop_rule(settings: Settings) -> StopRule:
    rules: list[StopRule] = [RolloutBudget(settings.rollout_budget)]
    if settings.stall_limit is not None:
        rules.append(StallLimit(settings.stall_limit))
    if settings.max_steps is not None:
        rules.append(MaxSteps(settings.max_steps))
    return FirstOf(tuple(rules))


def sampler[I: Instance](
    benchmark: Benchmark[I], settings: Settings, feedback: list[I]
) -> MinibatchSampler[I]:
    if (
        settings.component_selection is ComponentSelection.MULTI
        or settings.minibatch_stream is MinibatchStream.SHARED
    ):
        return SharedSampler(
            feedback,
            seed=settings.seed,
            minibatch=settings.minibatch,
            acceptance_minibatch=settings.acceptance_minibatch,
            distinct_sampling=settings.distinct_sampling,
        )
    return PerComponentSampler(
        feedback,
        benchmark.prompts_used,
        seed=settings.seed,
        minibatch=settings.minibatch,
        acceptance_minibatch=settings.acceptance_minibatch,
        distinct_sampling=settings.distinct_sampling,
    )


def reflector[I: Instance](settings: Settings, gateway: ModelGateway | None) -> Reflector[I]:
    agent = settings.reflection.kind is ReflectorKind.AGENT
    if gateway is None:
        return ScriptedReflector(tools=agent)
    return AgentReflector(gateway) if agent else OneShotReflector(gateway)


@dataclass(slots=True)
class Wired[I: Instance]:
    optimizer: Optimizer[I]
    gateway: ModelGateway | None


def build_run(
    benchmark: Benchmark[Any], settings: Settings, directory: Path, *, echo: bool = True
) -> Wired[Any]:
    """A new or resumed run in ``directory``; its settings file wins when it exists."""

    folder = RunFolder(directory)
    saved = folder.load_settings()
    if saved is not None:
        name, settings = saved
        if name != benchmark.name:
            raise ValueError(f"{directory} is a {name} run, not {benchmark.name}")
    else:
        folder.save_settings(benchmark.name, settings)
    ledger = folder.ledger()
    guard = BudgetGuard(ledger, settings.usd_budget) if settings.usd_budget is not None else None
    gateway: ModelGateway | None = None if settings.dry else OpenAIGateway(ledger, guard)
    store = RolloutStore(
        benchmark.task(gateway, settings, ledger),
        folder.rollout_log(),
        benchmark.prompts_used,
        workers=settings.workers,
        attempts=settings.rollout_attempts,
        guard=guard,
    )
    feedback = benchmark.load_split("feedback")
    pareto = benchmark.load_split("pareto")
    if settings.pareto_limit is not None:
        pareto = benchmark.limit_pareto(pareto, settings.pareto_limit)
    memory = Memory(folder.memory_store(), settings.memory_characters) if settings.memory else None
    optimizer = Optimizer(
        benchmark=benchmark,
        settings=settings,
        repository=folder,
        store=store,
        reflector=reflector(settings, gateway),
        selector=ParetoSelector(
            settings.epsilon_dominance, settings.best_mean_probability, settings.top_n
        ),
        sampler=sampler(benchmark, settings, feedback),
        acceptance=acceptance_rule(settings),
        stop=stop_rule(settings),
        feedback=feedback,
        pareto=pareto,
        memory=memory,
        guard=guard,
        echo=echo,
    )
    return Wired(optimizer, gateway)


async def run_test(
    benchmark: Benchmark[Any],
    directory: Path,
    picks: dict[str, dict[str, str]],
    *,
    workers: int,
    seed: int,
    dry: bool,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score the seed and ``picks`` on D_test; rollouts and spend go to ``directory``."""

    folder = RunFolder(directory)
    ledger = folder.ledger("test-spend.jsonl")
    settings = Settings(task=benchmark.default_task_settings(), dry=dry)
    gateway: ModelGateway | None = None if dry else OpenAIGateway(ledger)
    store = RolloutStore(
        benchmark.task(gateway, settings, ledger),
        folder.rollout_log(),
        benchmark.prompts_used,
        workers=workers,
        attempts=settings.rollout_attempts,
    )
    test = benchmark.load_split("test")
    if limit is not None:
        test = test[:limit]
    try:
        return await evaluate(benchmark, store, test, picks, seed)
    finally:
        if gateway is not None:
            await gateway.aclose()
