"""The two-stage IFBench pipeline of the GEPA paper, scored by AllenAI's verifiers.

Stage 1 (``generate_response``) drafts an answer to the user query. Stage 2
(``ensure_correct_response``) rewrites the draft so every constraint holds. The score is
``0.5 * (prompt_strict + prompt_loose)``.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from gepagent.adapters.ifbench.data import Sample
from gepagent.adapters.ifbench.verify import verify
from gepagent.application.ports import Ledger, ModelGateway, Outcome
from gepagent.application.store import digest

TASK_SETTINGS: dict[str, Any] = {
    "model": "gpt-6-luna",
    "effort": "medium",
    "max_output_tokens": 16_000,
}
TOKEN_FIELDS = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")

# The GEPA paper's seed prompts (arXiv:2507.19457, Appendix L.3 and L.4), kept as written.
SEED_PROMPTS: dict[str, str] = {
    "generate_response": "Respond to the query",
    "ensure_correct_response": (
        "Ensure the response is correct and adheres to the given constraints. "
        "Your response will be used as the final response."
    ),
}


def stage2_input(prompt: str, draft: str) -> str:
    return f"Query:\n{prompt}\n\nInitial Response:\n{draft}"


class IFBenchTask:
    def __init__(self, gateway: ModelGateway, settings: Mapping[str, Any]) -> None:
        self.gateway = gateway
        self.s = {**TASK_SETTINGS, **settings}

    async def _call(
        self, kind: str, instructions: str, user_text: str, sample: Sample
    ) -> tuple[str, Decimal]:
        request = {
            "model": self.s["model"],
            "reasoning": {"effort": self.s["effort"]},
            "input": [
                {"role": "developer", "content": instructions},
                {"role": "user", "content": user_text},
            ],
            "max_output_tokens": self.s["max_output_tokens"],
            "store": False,
        }
        response, usd = await self.gateway.create(request, kind=kind, detail={"sample": sample.id})
        text = str(response.output_text).strip()
        if not text:
            raise RuntimeError(f"{kind} returned an empty response")
        return text, usd

    async def run(self, instance: Sample, prompts: Mapping[str, str]) -> Outcome:
        draft, usd1 = await self._call(
            "ifbench-stage1", prompts["generate_response"], instance.prompt, instance
        )
        final, usd2 = await self._call(
            "ifbench-stage2",
            prompts["ensure_correct_response"],
            stage2_input(instance.prompt, draft),
            instance,
        )
        result = verify(
            source=instance.source,
            prompt=instance.prompt,
            instruction_id_list=list(instance.instruction_id_list),
            kwargs_list=list(instance.kwargs),
            response=final,
        ).to_dict()
        return Outcome(result.pop("score"), usd1 + usd2, {"draft": draft, "reply": final, **result})

    async def aclose(self) -> None:
        return None


class FakeIFBenchTask:
    """A dry run's task: the verdicts are drawn from a seed of the instance and both prompts, so
    a changed prompt changes the scores."""

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def _record(self, kind: str, sample: Sample, rng: random.Random) -> None:
        counts = {name: rng.randrange(100, 600) for name in TOKEN_FIELDS}
        self.ledger.record(kind, "dry", Decimal(0), {"sample": sample.id, **counts, "api_usd": "0"})

    async def run(self, instance: Sample, prompts: Mapping[str, str]) -> Outcome:
        sig = f"{digest(prompts['generate_response'])}-{digest(prompts['ensure_correct_response'])}"
        rng = random.Random(f"{instance.id}-{sig}")
        self._record("ifbench-stage1", instance, rng)
        self._record("ifbench-stage2", instance, rng)
        ok_s = rng.random() < 0.55
        ok_l = ok_s or rng.random() < 0.15
        constraints = [
            {"id": iid, "description": iid, "strict": ok_s, "loose": ok_l}
            for iid in instance.instruction_id_list
        ]
        return Outcome(
            0.5 * (int(ok_s) + int(ok_l)),
            Decimal(0),
            {
                "draft": f"Dry draft under {sig}.",
                "reply": f"Dry final response under {sig}.",
                "prompt_strict": ok_s,
                "prompt_loose": ok_l,
                "inst_strict": 1.0 if ok_s else 0.0,
                "inst_loose": 1.0 if ok_l else 0.0,
                "constraints": constraints,
            },
        )

    async def aclose(self) -> None:
        return None
