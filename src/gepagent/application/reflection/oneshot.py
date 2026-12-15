"""GEPA's own reflection: one call with the library's default instruction-proposal prompt, the
parent's prompt and the minibatch as examples, the new prompt read from between the first and
last ``` fence. A prompt over the limit is asked for again, with a shorter target."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from gepagent.application.context import MutationContext, Proposal
from gepagent.application.ports import Instance, ModelGateway

# InstructionProposalSignature.default_prompt_template in gepa-ai/gepa, verbatim.
GEPA_TEMPLATE = (
    "I provided an assistant with the following instructions to perform a task for me:\n"
    "```\n"
    "<curr_param>\n"
    "```\n"
    "\n"
    "The following are examples of different task inputs provided to the assistant along with "
    "the assistant's response for each of them, and some feedback on how the assistant's "
    "response could be better:\n"
    "```\n"
    "<side_info>\n"
    "```\n"
    "\n"
    "Your task is to write a new instruction for the assistant.\n"
    "\n"
    "Read the inputs carefully and identify the input format and infer detailed task "
    "description about the task I wish to solve with the assistant.\n"
    "\n"
    "Read all the assistant responses and the corresponding feedback. Identify all niche and "
    "domain specific factual information about the task and include it in the instruction, as "
    "a lot of it may not be available to the assistant in the future. The assistant may have "
    "utilized a generalizable strategy to solve the task, if so, include that in the "
    "instruction as well.\n"
    "\n"
    "Provide the new instructions within ``` blocks."
)


def gepa_parse(text: str) -> str:
    """The text between the first and last ``` fence, its language tag dropped, as GEPA does."""

    out = text.strip()
    first, last = out.find("```"), out.rfind("```")
    if first + 3 < last:
        inner = out[first + 3 : last]
        head, _, rest = inner.partition("\n")
        if head.strip() and " " not in head.strip():
            inner = rest
        return inner.strip()
    return out.strip("`").strip()


class OneShotReflector[I: Instance]:
    def __init__(self, gateway: ModelGateway) -> None:
        self.gateway = gateway

    async def aclose(self) -> None:
        return None

    async def remember(
        self, context: MutationContext[I], proposal: Proposal, verdict: str
    ) -> Decimal:
        return Decimal(0)

    def prompt(self, context: MutationContext[I]) -> tuple[str, list[str]]:
        assert context.component is not None, "OneShotReflector requires single-component mode"
        profile = context.benchmark.profile()
        images: list[str] = []
        examples = []
        for number, instance in enumerate(context.batch, 1):
            row = context.parent_rows.get(instance.id)
            if row is None:
                continue
            examples.append(
                profile.oneshot_example(number, instance, row, context.component, images)
            )
        text = GEPA_TEMPLATE.replace("<curr_param>", context.parent_prompt)
        text = text.replace("<side_info>", "\n\n".join(examples))
        if images:
            text = (
                f"The evaluation data below includes visual content ({len(images)} image(s)). "
                "Analyze both the text and images when suggesting improvements.\n\n" + text
            )
        return text, images

    async def propose(self, context: MutationContext[I]) -> Proposal:
        reflection = context.settings.reflection
        benchmark = context.benchmark
        text, images = self.prompt(context)
        content: Any = text
        if benchmark.profile().multimodal:
            content = [{"type": "input_text", "text": text}]
            content += [{"type": "input_image", "image_url": url} for url in images]
            context.log({"type": "start", "input_text": text, "images": len(images)})
        else:
            context.log({"type": "start", "input_text": text})
        items: list[Any] = [{"role": "user", "content": content}]
        limit = reflection.prompt_characters
        usd = Decimal(0)
        for attempt in range(reflection.length_retries + 1):
            response, cost = await self.gateway.create(
                {
                    "model": reflection.model,
                    "reasoning": {"effort": reflection.effort},
                    "input": items,
                    "store": False,
                    "include": ["reasoning.encrypted_content"],
                    "max_output_tokens": reflection.max_output_tokens,
                },
                kind=f"{benchmark.name}-reflection",
                detail={"mutation": context.mutation_id},
            )
            usd += cost
            output_text = response.output_text
            context.log({"type": "response", "attempt": attempt, "output_text": output_text})
            new = gepa_parse(output_text)
            if not new:
                return Proposal({}, "refused", "empty reflection output", 0, usd)
            if len(new) <= limit:
                assert context.component is not None
                return Proposal({context.component: new}, "submitted", "", 0, usd)
            items += [item.model_dump(exclude_none=True, mode="json") for item in response.output]
            items.append(
                {
                    "role": "user",
                    "content": f"The new instruction has {len(new)} characters; the limit is "
                    f"{limit}. Write it again in at most {reflection.length_target} characters, "
                    "within ``` blocks.",
                }
            )
        return Proposal({}, "refused", "over the character limit", 0, usd)
