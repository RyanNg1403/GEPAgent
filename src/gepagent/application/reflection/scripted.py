"""The dry run's reflector: no model calls. As the agent, it reads, edits, replays and submits
through the same ``Session``, then adds a memory entry; as GEPA's call, it only edits."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from gepagent.application.context import MutationContext, Proposal
from gepagent.application.ports import Instance
from gepagent.application.reflection.agent import Session

MARK = "\n\n[dry run edit "


class ScriptedReflector[I: Instance]:
    def __init__(self, tools: bool) -> None:
        self.tools = tools

    async def aclose(self) -> None:
        return None

    @staticmethod
    def _edit(context: MutationContext[I]) -> str:
        text = context.parent_prompt.split(MARK)[0]
        return f"{text}{MARK}{context.mutation_id}]"

    async def propose(self, context: MutationContext[I]) -> Proposal:
        if not self.tools:
            return Proposal(self._edit(context), "submitted", "dry run")
        session = Session(context)
        ids = [i.id for i in context.batch if i.id in context.parent_rows]
        read: tuple[str, dict[str, Any]] = (
            ("read_sample", {"sample_id": ids[0]})
            if context.settings.reflection.max_read_batch == 1
            else ("read_samples", {"sample_ids": ids[:2]})
        )
        calls = [
            read,
            ("edit_prompt", {"text": self._edit(context)}),
            ("replay", {"sample_ids": ids[:2], "times": 2}),
            ("replay", {"sample_ids": ids[:20], "times": 1}),  # over the cap: refused
            ("submit", {"reason": "dry run"}),
        ]
        transcript: list[Any] = []
        for name, arguments in calls:
            result = await session.call(name, arguments)
            context.log({"type": "tool", "name": name, "output": result[:500]})
            transcript.append({"name": name, "output": result[:200]})
        assert session.ended is not None
        prompt, outcome, reason = session.ended
        return Proposal(prompt, outcome, reason, len(calls), Decimal(0), transcript)

    async def remember(
        self, context: MutationContext[I], proposal: Proposal, verdict: str
    ) -> Decimal:
        if context.memory is not None:
            context.log({"type": "verdict", "content": verdict})
            context.memory.edit(
                "add", section="Dry run", text=f"{context.mutation_id}: {verdict.splitlines()[0]}"
            )
        return Decimal(0)
