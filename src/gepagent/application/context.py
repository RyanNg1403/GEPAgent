"""One mutation's view of the run, handed to the reflectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol

from gepagent.application.ports import Benchmark, Instance, Rollout, Transcript
from gepagent.application.store import RolloutStore
from gepagent.domain.candidate import Candidate, Mutation
from gepagent.domain.memory import Memory
from gepagent.domain.settings import Settings


@dataclass(slots=True)
class MutationContext[I: Instance]:
    mutation_id: str
    parent: Candidate
    component: str
    batch: Sequence[I]
    parent_rows: Mapping[str, Rollout]
    settings: Settings
    run_name: str
    benchmark: Benchmark[I]
    instances: Mapping[str, I]  # D_feedback by id
    candidates: Mapping[str, Candidate]
    mutations: Sequence[Mutation]  # the ones before this
    memory: Memory | None
    store: RolloutStore[I]
    transcript: Transcript

    def log(self, entry: Mapping[str, Any]) -> None:
        self.transcript.write(entry)

    @property
    def parent_prompt(self) -> str:
        return self.parent.prompts[self.component]


@dataclass(slots=True)
class Proposal:
    prompt: str | None  # None: no child
    outcome: str  # submitted, no_edits, refused
    reason: str = ""
    tool_calls: int = 0
    usd: Decimal = Decimal(0)
    transcript: list[Any] | None = None  # the agent's items, for the memory turns


class Reflector[I: Instance](Protocol):
    async def propose(self, context: MutationContext[I]) -> Proposal: ...

    async def remember(
        self, context: MutationContext[I], proposal: Proposal, verdict: str
    ) -> Decimal:
        """The memory turns after the verdict; returns their cost."""
        ...

    async def aclose(self) -> None: ...


def lineage[I: Instance](context: MutationContext[I]) -> str:
    """The parent's ancestors that changed this component, and its last rejected mutations of it."""

    texts = context.benchmark.profile().lineage_texts()
    reflection = context.settings.reflection
    cut = reflection.lineage_reason_characters
    chain: list[Candidate] = []
    cid: str | None = context.parent.id
    while cid is not None:
        chain.append(context.candidates[cid])
        cid = context.candidates[cid].parent_id
    by_id = {m.id: m for m in context.mutations}
    lines = [texts.ancestors_header]
    for candidate in reversed(chain):
        if candidate.component != context.component:
            continue
        mutation = by_id.get(candidate.id)
        delta = mutation.delta if mutation else None
        change = "" if delta is None else f", {texts.change_label} {delta:+.3f}"
        lines.append(f"- {candidate.id}{change}: {candidate.reason[:cut]}")
    if len(lines) == 1:
        lines.append(texts.no_ancestors)
    rejected = (
        [
            m
            for m in context.mutations
            if m.parent_id == context.parent.id
            and m.component == context.component
            and not m.accepted
        ][-reflection.last_rejections :]
        if reflection.last_rejections > 0
        else []
    )
    lines.append(f"\n{texts.rejected_header}")
    for m in rejected:
        change = "-" if m.delta is None else f"{m.delta:+.3f}"
        lines.append(f"- {m.id}, {m.outcome}, {texts.change_label} {change}: {m.reason[:cut]}")
    if not rejected:
        lines.append("- none")
    return "\n".join(lines)


def memory_block(memory: Memory) -> str:
    return (
        f'\n\n<memory characters="{memory.characters}" limit="{memory.limit}">\n'
        f"{memory.text}</memory>"
    )
