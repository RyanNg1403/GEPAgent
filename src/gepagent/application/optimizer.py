"""The GEPA loop (Template Method: the steps are fixed, the strategies plug in).

Each step picks a parent from the candidate pool, a component in round robin, and a minibatch;
the reflector proposes a new prompt for that component; the child is judged against the parent
and, when kept, scored on D_pareto. The loop stops on the first stop rule that fires, then picks
the best candidate on D_pareto (optionally after scoring the top few again).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from gepagent.application.context import MutationContext, Reflector
from gepagent.application.ports import (
    Benchmark,
    BudgetExceededError,
    Instance,
    Rollout,
    RunRepository,
)
from gepagent.application.sampling import MinibatchSampler, SharedSampler
from gepagent.application.store import BudgetGuard, RolloutStore
from gepagent.application.verdict import verdict_text
from gepagent.domain.acceptance import AcceptanceRule
from gepagent.domain.candidate import SEED_ID, Candidate, Mutation, mean_score
from gepagent.domain.memory import Memory
from gepagent.domain.selection import ParentSelector, round_robin_index
from gepagent.domain.settings import ComponentSelection, Settings
from gepagent.domain.stopping import Progress, StopRule, stall


class Optimizer[I: Instance]:
    def __init__(
        self,
        *,
        benchmark: Benchmark[I],
        settings: Settings,
        repository: RunRepository,
        store: RolloutStore[I],
        reflector: Reflector[I],
        selector: ParentSelector,
        sampler: MinibatchSampler[I],
        acceptance: AcceptanceRule,
        stop: StopRule,
        feedback: Sequence[I],
        pareto: Sequence[I],
        memory: Memory | None,
        guard: BudgetGuard | None = None,
        echo: bool = True,
    ) -> None:
        self.benchmark = benchmark
        self.settings = settings
        self.repository = repository
        self.store = store
        self.reflector = reflector
        self.selector = selector
        self.sampler = sampler
        self.acceptance = acceptance
        self.stop = stop
        self.instances = {i.id: i for i in feedback}
        self.pareto = list(pareto)
        self.memory = memory
        self.guard = guard
        self.echo = echo
        self.candidates = repository.load_candidates()
        if SEED_ID not in self.candidates:
            seed = Candidate(SEED_ID, None, dict(benchmark.seed_prompts))
            repository.save_candidate(seed)
            self.candidates[SEED_ID] = seed
        self.mutations = repository.load_mutations()

    # Scores -----------------------------------------------------------------------------------

    def pool(self) -> list[str]:
        return [SEED_ID, *(m.id for m in self.mutations if m.accepted)]

    def pareto_scores(self, purposes: tuple[str, ...] = ("pareto",)) -> dict[str, dict[str, float]]:
        """Each pooled candidate's D_pareto scores, averaged over ``purposes``."""

        out: dict[str, dict[str, float]] = {}
        for cid in self.pool():
            prompts = self.candidates[cid].prompts
            values: dict[str, list[float]] = {}
            for purpose in purposes:
                for instance in self.pareto:
                    row = self.store.get(purpose, instance, prompts)
                    if row is not None and row.score is not None:
                        values.setdefault(instance.id, []).append(row.score)
            out[cid] = {k: sum(v) / len(v) for k, v in values.items()}
        return out

    async def score_pareto(self, cid: str, purpose: str = "pareto") -> None:
        await self.store.run(purpose, self.pareto, self.candidates[cid].prompts)

    def best_mean(self) -> float:
        return max(mean_score(v) for v in self.pareto_scores().values())

    # The loop ---------------------------------------------------------------------------------

    async def run(self) -> dict[str, Any]:
        await self.score_pareto(SEED_ID)
        self.save_state(None)
        reason: str | None = None
        try:
            while True:
                if self.guard is not None:
                    self.guard.check()
                reason = self.stop.reason(Progress(self.store.count, self.mutations))
                if reason is not None:
                    break
                await self.step(len(self.mutations))
                self.save_state(None)
        except BudgetExceededError as exceeded:
            self._say(f"Stopping early: {exceeded}")
            reason = "usd_budget"
        return await self.finish(reason)

    async def step(self, step: int) -> Mutation:
        settings = self.settings
        mutation_id = f"m{step + 1}"
        rng = random.Random(f"{settings.seed}-parent-{step}")
        parent_id, selected_by = self.selector.select(self.pareto_scores(), rng)
        parent = self.candidates[parent_id]
        components = self.benchmark.components
        if settings.component_selection is ComponentSelection.MULTI:
            component: str | None = None
            batch, held = self.sampler.draw(step, "*", self.mutations)
            mutation = Mutation(mutation_id, parent_id, selected_by, "*", [i.id for i in batch])
        else:
            component = components[round_robin_index(self.mutations, parent_id, len(components))]
            batch, held = self.sampler.draw(step, component, self.mutations)
            mutation = Mutation(
                mutation_id, parent_id, selected_by, component, [i.id for i in batch]
            )
        mutation.acceptance = [i.id for i in held]
        before = self.store.count
        parent_rows = await self.store.run(f"minibatch:{mutation_id}", batch, parent.prompts)
        mutation.parent_scores = _scores(parent_rows)
        if (
            settings.skip_perfect
            and parent_rows
            and all(
                r.score is not None and r.score >= settings.perfect_score
                for r in parent_rows.values()
            )
        ):
            mutation.outcome = "perfect"  # GEPA skips a minibatch the parent already aces
            return self.record(mutation, before)
        context = MutationContext(
            mutation_id=mutation_id,
            parent=parent,
            component=component,
            batch=batch,
            parent_rows=parent_rows,
            settings=settings,
            run_name=self.repository.name,
            benchmark=self.benchmark,
            instances=self.instances,
            candidates=self.candidates,
            mutations=list(self.mutations),
            memory=self.memory,
            store=self.store,
            transcript=self.repository.transcript(mutation_id),
        )
        try:
            proposal = await self.reflector.propose(context)
        except BudgetExceededError:
            raise
        except Exception as failure:
            context.log({"type": "error", "error": repr(failure)})
            mutation.outcome = "error"
            return self.record(mutation, before)
        mutation.tool_calls = proposal.tool_calls
        mutation.usd = str(proposal.usd)
        mutation.reason = proposal.reason
        edits = {
            name: text
            for name, text in proposal.edits.items()
            if name in parent.prompts and text != parent.prompts[name]
        }
        if not edits:
            mutation.outcome = proposal.outcome if not proposal.edits else "no_change"
            return self.record(mutation, before)
        mutation.components = list(edits)
        mutation.prompts = dict(edits)
        mutation.prompt = next(iter(edits.values())) if len(edits) == 1 else None
        mutation.component = (
            next(iter(edits)) if len(edits) == 1 else ",".join(edits)
        )
        if (
            settings.component_selection is ComponentSelection.MULTI
            and settings.acceptance_minibatch > 0
            and isinstance(self.sampler, SharedSampler)
        ):
            held = self.sampler.draw_for_edits(
                step, edits, [i.id for i in batch], self.benchmark.prompts_used
            )
            mutation.acceptance = [i.id for i in held]
        child_prompts = {**parent.prompts, **edits}
        if held:
            judged = held
            parent_eval, child_eval = await asyncio.gather(
                self.store.run(f"accept:{mutation_id}", held, parent.prompts),
                self.store.run(f"accept:{mutation_id}", held, child_prompts),
            )
            mutation.parent_acceptance = _scores(parent_eval)
            mutation.child_acceptance = _scores(child_eval)
        else:
            judged = batch
            parent_eval = parent_rows
            child_eval = await self.store.run(f"minibatch:{mutation_id}", batch, child_prompts)
            mutation.child_scores = _scores(child_eval)
        shared = [i.id for i in judged if i.id in parent_eval and i.id in child_eval]
        check = self.acceptance.decide(_scores(parent_eval), _scores(child_eval), shared)
        mutation.accepted = check.accepted
        mutation.outcome = "accepted" if mutation.accepted else "rejected"
        if self.memory is not None:
            verdict = verdict_text(
                mutation=mutation,
                judged=judged,
                instances=self.instances,
                parent=parent_eval,
                child=child_eval,
                rule=self.acceptance,
                check=check,
                profile=self.benchmark.profile(),
                settings=settings,
            )
            try:
                spent = await self.reflector.remember(context, proposal, verdict)
                mutation.usd = str(Decimal(mutation.usd) + spent)
            except BudgetExceededError:
                raise
            except Exception as failure:  # a failed memory update leaves the last valid file
                context.log({"type": "memory_error", "error": repr(failure)})
        if mutation.accepted:
            child = parent.child_many(mutation_id, edits, proposal.reason)
            self.repository.save_candidate(child)
            self.candidates[child.id] = child
            await self.score_pareto(child.id)
        return self.record(mutation, before)

    def record(self, mutation: Mutation, before: int) -> Mutation:
        mutation.rollouts = self.store.count - before
        self.mutations.append(mutation)
        mutation.best_pareto_mean = self.best_mean()
        self.repository.append_mutation(mutation)
        delta = mutation.delta
        self._say(
            f"{mutation.id}: parent {mutation.parent_id} ({mutation.selected_by}), "
            f"{mutation.component}, {mutation.outcome}, change "
            f"{'-' if delta is None else f'{delta:+.3f}'}, best {mutation.best_pareto_mean:.3f}, "
            f"rollouts {self.store.count}"
        )
        return mutation

    async def finish(self, reason: str) -> dict[str, Any]:
        """The pick: the candidate with the highest D_pareto mean."""

        scores = self.pareto_scores()
        picked = sorted(self.pool(), key=lambda c: (-mean_score(scores[c]), c))[0]
        result = {
            "stopped_by": reason,
            "picked": picked,
            "final": [
                {
                    "candidate_id": picked,
                    "pareto_mean": mean_score(scores[picked]),
                }
            ],
        }
        self.save_state(result)
        return result

    def save_state(self, final: Mapping[str, Any] | None) -> None:
        scores = self.pareto_scores()
        self.repository.save_state(
            {
                "benchmark": self.benchmark.name,
                "settings": self.settings.to_json(),
                "rollouts": self.store.count,
                "mutations": len(self.mutations),
                "accepted": sum(m.accepted for m in self.mutations),
                "stall": stall(self.mutations),
                "pool": {
                    c: {"pareto_mean": mean_score(scores[c]), "pareto_samples": len(scores[c])}
                    for c in self.pool()
                },
                "final": final,
            }
        )

    def _say(self, text: str) -> None:
        if self.echo:
            print(text, flush=True)


def _scores(rows: Mapping[str, Rollout]) -> dict[str, float]:
    return {k: r.score for k, r in rows.items() if r.score is not None}
