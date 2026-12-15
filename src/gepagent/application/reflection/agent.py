"""Our reflector: an agent loop that reads instances, replays drafts on its own minibatch, edits
the one component being changed and submits, with the run's ``MEMORY.md`` in its first message
and memory turns after the verdict.

Two loop styles, chosen by ``ReflectionSettings.budget_notices``:

- with notices: each tool result carries the calls (and turns) left at fixed points, and the
  last turns allow only submit;
- without: no notices; once the tool calls are used up the agent is told so and only submit is
  allowed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from gepagent.application.context import MutationContext, Proposal, lineage, memory_block
from gepagent.application.ports import Instance, ModelGateway
from gepagent.domain.memory import MemoryRefusedError
from gepagent.domain.settings import ReflectionSettings


def error(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


class Session[I: Instance]:
    """One mutation's tools."""

    def __init__(self, context: MutationContext[I]) -> None:
        self.context = context
        self.reflection = context.settings.reflection
        self.profile = context.benchmark.profile()
        self.drafts: dict[str, str] = {}
        self.replays = 0
        self.replayed = 0
        self.ended: tuple[dict[str, str], str, str] | None = None  # edits, outcome, reason
        self.images: list[tuple[str, str]] = []

    def opening(self) -> str:
        text = self.profile.opening(self.context, lineage(self.context))
        if self.context.memory is not None:
            text += memory_block(self.context.memory)
        return text

    async def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        handler = getattr(self, f"_t_{name}", None)
        if handler is None:
            return error(f"no tool {name}")
        try:
            result = handler(**arguments)
            if hasattr(result, "__await__"):
                result = await result
        except (MemoryRefusedError, LookupError, ValueError, TypeError) as failure:
            return error(str(failure))
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        cap = self.reflection.result_characters
        if len(text) > cap:
            text = text[:cap] + f"\n[cut at {cap} characters]"
        return text

    def _instance(self, instance_id: str) -> I:
        instance = self.context.instances.get(instance_id)
        if instance is None or instance_id not in self.context.parent_rows:
            raise LookupError(f"{instance_id} is not a sample of your minibatch")
        return instance

    def _read(self, instance_id: str) -> str:
        instance = self._instance(instance_id)
        for url in self.profile.images(instance):
            self.images.append((instance_id, url))
        return self.profile.read_block(instance, self.context.parent_rows[instance_id])

    def _t_read_sample(self, sample_id: str) -> str:
        return self._read(sample_id)

    def _t_read_samples(self, sample_ids: list[str]) -> str:
        ids = list(dict.fromkeys(sample_ids))
        if not ids:
            raise ValueError("sample_ids must not be empty")
        cap = self.reflection.max_read_batch
        if len(ids) > cap:
            raise ValueError(f"at most {cap} sample_ids per call (got {len(ids)})")
        return "\n\n".join(self._read(i) for i in ids)

    def _t_read_prompt(self, id: str, component: str | None = None) -> str:
        if component is None and not self.context.is_multi:
            component = self.context.component
        candidate = self.context.candidates.get(id)
        if component is None:
            if candidate is not None:
                return "\n\n".join(
                    f"[{name}]\n{candidate.prompts[name]}"
                    for name in self.context.benchmark.components
                    if name in candidate.prompts
                )
            for m in self.context.mutations:
                if m.id == id:
                    if m.prompts:
                        return "\n\n".join(f"[{k}]\n{v}" for k, v in m.prompts.items())
                    if m.prompt:
                        return f"[{m.component}]\n{m.prompt}"
            raise LookupError(f"no prompts recorded for {id}")
        if candidate is not None and component in candidate.prompts:
            return candidate.prompts[component]
        for m in self.context.mutations:
            if m.id == id:
                if component in m.prompts:
                    return m.prompts[component]
                if m.component == component and m.prompt:
                    return m.prompt
        raise LookupError(f"no prompt of {id} for {component}")

    def _t_edit_prompt(self, text: str, component: str | None = None) -> dict[str, Any]:
        if self.context.is_multi:
            valid = list(self.context.benchmark.components)
            if not component:
                raise ValueError(f"component is required; choose one of {valid}")
            if component not in valid:
                raise ValueError(f"unknown component {component!r}; valid: {valid}")
            target = component
        else:
            assert self.context.component is not None
            if component is not None and component != self.context.component:
                raise ValueError(
                    f"only {self.context.component!r} can be edited in this round-robin step"
                )
            target = self.context.component
        text = text.strip()
        limit = self.reflection.prompt_characters
        if not text:
            raise ValueError("the prompt is empty")
        if len(text) > limit:
            raise ValueError(f"refused: {len(text)} characters, over the limit of {limit}")
        self.drafts[target] = text
        return {
            "component": target,
            "characters": len(text),
            "limit": limit,
            "edited_components": sorted(self.drafts),
        }

    async def _t_replay(self, sample_ids: list[str], times: int = 1) -> dict[str, Any]:
        reflection = self.reflection
        times = max(1, min(reflection.replay_max_times, int(times)))
        instances = [self._instance(i) for i in dict.fromkeys(sample_ids)]
        left = reflection.replay_rollouts - self.replayed
        if not instances or len(instances) * times > left:
            raise ValueError(
                f"{len(instances)} samples times {times} runs is over the {left} replay "
                "rollouts left"
            )
        self.replays += 1
        self.replayed += len(instances) * times
        context = self.context
        prompts = {**context.parent.prompts, **self.drafts}
        out = []
        for t in range(times):
            purpose = f"replay:{context.mutation_id}:{self.replays}:{t}"
            rows = await context.store.run(purpose, instances, prompts)
            for instance in instances:
                out.append(
                    self.profile.replay_entry(
                        instance, t, rows.get(instance.id), context.parent_rows.get(instance.id)
                    )
                )
        return {
            "prompt": "draft" if self.drafts else "parent",
            "edited_components": sorted(self.drafts),
            "replay_rollouts_left": reflection.replay_rollouts - self.replayed,
            "results": out,
        }

    def _t_edit_memory(
        self, action: str, number: int | None = None, section: str = "", text: str = ""
    ) -> dict[str, object]:
        if self.context.memory is None:
            raise ValueError("this run has no memory")
        return self.context.memory.edit(action, number=number, section=section, text=text)

    def _t_submit(self, reason: str) -> dict[str, Any]:
        changed = {
            k: v for k, v in self.drafts.items() if v != self.context.parent.prompts[k]
        }
        if not changed:
            self.ended = ({}, "no_edits", reason)
            return {"ended": True, "child": False}
        self.ended = (changed, "submitted", reason)
        return {
            "ended": True,
            "child": True,
            "edited_components": sorted(changed),
            "characters": {k: len(v) for k, v in changed.items()},
        }


class Notices:
    """The budget notices of the notice loop style."""

    def __init__(self, reflection: ReflectionSettings) -> None:
        budget, turns = reflection.tool_call_budget, reflection.max_turns
        self.budget, self.turns = budget, turns
        self.calls_at = tuple(
            sorted(
                x
                for x in {round(0.60 * budget), round(0.80 * budget), budget - 2}
                if 1 <= x < budget
            )
        )
        self.turns_at: tuple[int, ...] = ()
        if turns is not None:
            self.turns_at = tuple(
                sorted(
                    x
                    for x in {round(0.60 * turns), round(0.80 * turns), turns - 2, turns - 1}
                    if 1 <= x < turns
                )
            )

    def call(self, calls: int) -> str | None:
        if calls not in self.calls_at:
            return None
        left, budget = self.budget - calls, self.budget
        if calls == self.calls_at[-1]:
            return f"{left} tool calls left ({calls}/{budget} used; save your draft before submit)"
        return f"{left} tool calls left ({calls}/{budget} used)"

    def turn(self, turns: int, calls: int) -> str | None:
        budget, most = self.budget, self.turns
        if calls >= budget:
            return (
                f"0 tool calls left ({calls}/{budget} used; "
                "next turn is final and only allows submit)"
            )
        if most is None:
            return None
        if turns == most - 1:
            return (
                f"1 LLM turn left ({turns}/{most} used; next turn is final and only allows submit)"
            )
        if turns == most - 2:
            return (
                f"2 LLM turns left ({turns}/{most} used; turn {most - 1} is your last "
                f"turn to edit/save your draft before turn {most} forces submit)"
            )
        if turns in self.turns_at:
            left = most - turns
            return f"{left} LLM turns left ({turns}/{most} used; turn {most} only allows submit)"
        return None

    @staticmethod
    def append(text: str, parts: list[str]) -> str:
        return f"{text}\n[Budget: {' | '.join(parts)}]" if parts else text


class AgentReflector[I: Instance]:
    def __init__(self, gateway: ModelGateway) -> None:
        self.gateway = gateway

    async def aclose(self) -> None:
        return None

    def _tools(self, context: MutationContext[I]) -> list[dict[str, Any]]:
        profile, settings = context.benchmark.profile(), context.settings
        tools = profile.tools(settings)
        if context.memory is not None:
            tools.append(profile.edit_memory_tool(settings))
        return [*tools, profile.submit_tool()]

    async def _create(
        self, context: MutationContext[I], items: list[Any], choice: Any, tools: list[Any]
    ) -> tuple[Any, Decimal]:
        reflection = context.settings.reflection
        benchmark = context.benchmark
        request = {
            "model": reflection.model,
            "reasoning": {"effort": reflection.effort},
            "input": items,
            "tools": tools,
            "tool_choice": choice,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": reflection.max_output_tokens,
            "prompt_cache_key": (
                f"{benchmark.short_name}-reflection-{context.run_name}-{context.mutation_id}"
            ),
        }
        return await self.gateway.create(
            request, kind=f"{benchmark.name}-reflection", detail={"mutation": context.mutation_id}
        )

    async def propose(self, context: MutationContext[I]) -> Proposal:
        reflection = context.settings.reflection
        profile = context.benchmark.profile()
        session = Session(context)
        instructions = profile.instructions(context.settings)
        if context.memory is not None:
            instructions += profile.memory_instructions(context.settings)
        items: list[Any] = [
            {"role": "developer", "content": instructions},
            {"role": "user", "content": session.opening()},
        ]
        context.log({"type": "start", "input": items})
        tools = self._tools(context)
        notices = Notices(reflection) if reflection.budget_notices else None
        budget, most = reflection.tool_call_budget, reflection.max_turns
        turns = calls = nudges = final_turns = 0
        usd = Decimal(0)
        while True:
            turns += 1
            final = (
                (most is not None and turns >= most)
                or calls >= budget
                or nudges > reflection.nudges
            )
            if final:
                final_turns += 1
                if final_turns > reflection.final_turns:
                    return Proposal({}, "refused", "", calls, usd)
                if notices is None:
                    items.append(
                        {
                            "role": "user",
                            "content": "The tool calls are used up. Submit now with your draft.",
                        }
                    )
            choice = {"type": "function", "name": "submit"} if final else "auto"
            response, cost = await self._create(context, items, choice, tools)
            usd += cost
            output = [item.model_dump(exclude_none=True, mode="json") for item in response.output]
            items.extend(output)
            context.log({"type": "response", "usd": str(cost), "output": output})
            function_calls = [item for item in response.output if item.type == "function_call"]
            if not function_calls:
                nudges += 1
                message = "Use the tools, and finish with submit."
                if notices is not None:
                    notice = (
                        "next turn is final and only allows submit"
                        if nudges > reflection.nudges or final
                        else notices.turn(turns, calls)
                    )
                    message = Notices.append(message, [notice] if notice else [])
                items.append({"role": "user", "content": message})
                continue
            last = len(function_calls) - 1
            for index, item in enumerate(function_calls):
                ran = False
                if notices is not None and session.ended is not None:
                    result = error("already submitted")
                elif item.name != "submit" and (calls >= budget or (notices is not None and final)):
                    result = error("the tool-call budget is used up; only submit is left")
                else:
                    calls += 1
                    ran = True
                    try:
                        arguments = json.loads(item.arguments or "{}")
                        result = await session.call(item.name, arguments)
                    except json.JSONDecodeError as failure:
                        result = error(f"the arguments are not JSON: {failure}")
                if notices is not None and session.ended is None:
                    parts: list[str] = []
                    note = notices.call(calls) if ran and item.name != "submit" else None
                    if note:
                        parts.append(note)
                    if index == last:
                        turn_note = (
                            "final submit retry — fix the submit call now"
                            if final
                            else notices.turn(turns, calls)
                        )
                        if turn_note:
                            parts.append(turn_note)
                    result = Notices.append(result, parts)
                context.log(
                    {"type": "tool", "name": item.name, "call_id": item.call_id, "output": result}
                )
                items.append(
                    {"type": "function_call_output", "call_id": item.call_id, "output": result}
                )
            if session.images:
                content: list[dict[str, Any]] = []
                for instance_id, url in session.images:
                    content.append({"type": "input_text", "text": f"The image of {instance_id}:"})
                    content.append({"type": "input_image", "image_url": url})
                items.append({"role": "user", "content": content})
                context.log({"type": "images", "samples": [s for s, _ in session.images]})
                session.images = []
            if session.ended is not None:
                edits, outcome, reason = session.ended
                return Proposal(edits, outcome, reason, calls, usd, items)

    async def remember(
        self, context: MutationContext[I], proposal: Proposal, verdict: str
    ) -> Decimal:
        if context.memory is None or proposal.transcript is None:
            return Decimal(0)
        session = Session(context)
        items = proposal.transcript
        items.append({"role": "user", "content": verdict})
        context.log({"type": "verdict", "content": verdict})
        tools = self._tools(context)
        choice = {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [
                {"type": "function", "name": "edit_memory"},
                {"type": "function", "name": "submit"},
            ],
        }
        usd = Decimal(0)
        for _ in range(context.settings.reflection.memory_turns):
            response, cost = await self._create(context, items, choice, tools)
            usd += cost
            output = [item.model_dump(exclude_none=True, mode="json") for item in response.output]
            items.extend(output)
            context.log({"type": "memory_response", "usd": str(cost), "output": output})
            function_calls = [item for item in response.output if item.type == "function_call"]
            if not function_calls:
                break
            ended = False
            for item in function_calls:
                if item.name == "submit":
                    result = json.dumps({"ended": True})
                    ended = True
                elif item.name == "edit_memory":
                    try:
                        result = await session.call(item.name, json.loads(item.arguments or "{}"))
                    except json.JSONDecodeError as failure:
                        result = error(f"the arguments are not JSON: {failure}")
                else:
                    result = error("only edit_memory and submit can be called now")
                context.log(
                    {
                        "type": "memory_tool",
                        "name": item.name,
                        "call_id": item.call_id,
                        "output": result,
                    }
                )
                items.append(
                    {"type": "function_call_output", "call_id": item.call_id, "output": result}
                )
            if ended:
                break
        return usd
