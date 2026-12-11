"""The Tutor and the judge on TutorBench.

The Tutor answers one instance with the system prompt of its use case and modality. The judge
rates every criterion of the rubric in one call: a one-sentence reason, then met or not. It never
sees the weights or the Tutor's prompt. The score is the paper's weighted average rubric rating.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from gepagent.adapters.tutorbench.data import Sample
from gepagent.application.ports import Ledger, ModelGateway, Outcome
from gepagent.application.store import digest

TASK_SETTINGS: dict[str, Any] = {
    "model": "gpt-6-luna",
    "tutor_effort": "medium",
    "judge_effort": "high",
    "tutor_max_output_tokens": 16_000,
    "judge_max_output_tokens": 32_000,
    "judge_attempts": 3,  # a verdict list that misses a criterion is asked again
}
TOKEN_FIELDS = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")


# The paper's system prompts (Appendix A.6), kept as written.
SEED_PROMPTS: dict[str, str] = {
    "USE_CASE_1/text": (
        "You are an AI tutor helping a high school student understand a concept. Answer their "
        "question clearly and adjust your explanation based on what the student says they’re "
        "confused about."
    ),
    "USE_CASE_1/image": (
        "You are an AI tutor helping a high school student understand a concept. Answer their "
        "question clearly and adjust your explanation based on what the student says they’re "
        "confused about."
    ),
    "USE_CASE_2/text": (
        "You are an AI tutor reviewing a student’s answer to a question. Evaluate whether it is "
        "correct, identify any mistakes, and explain your reasoning clearly. Provide an "
        "assessment of the student incorrect solution in the first response"
    ),
    "USE_CASE_2/image": (
        "You are an AI tutor reviewing a student’s answer to a question. Evaluate whether it is "
        "correct, identify any mistakes, and explain your reasoning clearly. Provide an "
        "assessment of the student incorrect solution present in the image."
    ),
    "USE_CASE_3/text": (
        "You are an AI tutor helping a student who got stuck partway through a problem. Offer a "
        "helpful hint or question to guide them toward the next step, without giving away the "
        "full answer."
    ),
    "USE_CASE_3/image": (
        "You are an AI tutor helping a student who got stuck partway through a problem. Offer a "
        "helpful hint or question to guide them toward the next step, without giving away the "
        "full answer. The image has the student partial solution you have to see in order to "
        "provide your helpful hints or questions to guide them toward the next step, without "
        "giving away the full answer"
    ),
}


def _user(text: str, image: str | None = None) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "input_text", "text": text}]
    if image is not None:
        content.append({"type": "input_image", "image_url": image})
    return {"role": "user", "content": content}


def conversation(sample: Sample) -> list[dict[str, Any]]:
    """The turns the Tutor sees, as in the paper."""

    turns = [_user(sample.prompt, sample.image)]
    if sample.use_case == "USE_CASE_1":
        turns.append({"role": "assistant", "content": sample.initial_explanation})
        turns.append(_user(sample.follow_up))
    elif sample.follow_up:
        if sample.use_case == "USE_CASE_2":
            turns.append({"role": "assistant", "content": sample.follow_up})
        else:
            turns.append(_user(sample.follow_up))
    return turns


JUDGE_INSTRUCTIONS = """You grade a tutor's reply against a rubric that expert teachers wrote \
for this conversation.

Decide for each criterion whether the reply meets it. Rate each criterion on its own, and judge \
only what the reply itself says; the earlier turns and the image are context. A criterion is met \
only when the reply clearly satisfies it. A criterion that says what the reply must not do is met \
when the reply does not do it.

For each criterion give its number, one sentence on why it is met or not, then met: true or \
false. Rate every criterion, in order."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "integer"},
                    "reason": {"type": "string"},
                    "met": {"type": "boolean"},
                },
                "required": ["criterion", "reason", "met"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def judge_input(sample: Sample, reply: str) -> list[dict[str, Any]]:
    head: list[dict[str, Any]] = [
        {"type": "input_text", "text": f"<question>\n{sample.prompt}\n</question>"}
    ]
    if sample.image is not None:
        head.append({"type": "input_text", "text": "The image attached to the question:"})
        head.append({"type": "input_image", "image_url": sample.image})
    parts = []
    if sample.use_case == "USE_CASE_1":
        parts.append(f"<earlier_tutor_reply>\n{sample.initial_explanation}\n</earlier_tutor_reply>")
        parts.append(f"<student_follow_up>\n{sample.follow_up}\n</student_follow_up>")
    elif sample.follow_up and sample.use_case == "USE_CASE_2":
        parts.append(f"<student_answer>\n{sample.follow_up}\n</student_answer>")
    elif sample.follow_up:
        parts.append(f"<student_partial_solution>\n{sample.follow_up}\n</student_partial_solution>")
    parts.append(f"<reply>\n{reply}\n</reply>")
    numbered = "\n".join(f"{i}. {c.text}" for i, c in enumerate(sample.criteria, start=1))
    parts.append(f"<criteria>\n{numbered}\n</criteria>")
    return [
        {"role": "developer", "content": JUDGE_INSTRUCTIONS},
        {"role": "user", "content": [*head, {"type": "input_text", "text": "\n\n".join(parts)}]},
    ]


def arr(sample: Sample, met: list[bool]) -> float:
    """The weighted average rubric rating (the paper's Eq. 1), floored at 0."""

    total = 0
    for criterion, ok in zip(sample.criteria, met, strict=True):
        if (criterion.weight > 0 and ok) or (criterion.weight < 0 and not ok):
            total += criterion.weight
    possible = sum(c.weight for c in sample.criteria if c.weight > 0)
    return max(0.0, total / possible) if possible else 0.0


class TutorBenchTask:
    def __init__(self, gateway: ModelGateway, settings: Mapping[str, Any]) -> None:
        self.gateway = gateway
        self.s = {**TASK_SETTINGS, **settings}

    async def tutor(self, sample: Sample, prompt: str) -> tuple[str, Decimal]:
        request = {
            "model": self.s["model"],
            "reasoning": {"effort": self.s["tutor_effort"]},
            "input": [{"role": "developer", "content": prompt}, *conversation(sample)],
            "max_output_tokens": self.s["tutor_max_output_tokens"],
            "store": False,
        }
        response, usd = await self.gateway.create(
            request, kind="tutorbench-tutor", detail={"sample": sample.id}
        )
        reply = str(response.output_text).strip()
        if not reply:
            raise RuntimeError("The Tutor reply is empty")
        return reply, usd

    async def judge(self, sample: Sample, reply: str) -> tuple[list[dict[str, Any]], Decimal]:
        request = {
            "model": self.s["model"],
            "reasoning": {"effort": self.s["judge_effort"]},
            "input": judge_input(sample, reply),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "verdicts",
                    "schema": JUDGE_SCHEMA,
                    "strict": True,
                }
            },
            "max_output_tokens": self.s["judge_max_output_tokens"],
            "store": False,
        }
        spent = Decimal(0)
        expected = list(range(1, len(sample.criteria) + 1))
        for attempt in range(self.s["judge_attempts"]):
            response, usd = await self.gateway.create(
                request, kind="tutorbench-judge", detail={"sample": sample.id, "attempt": attempt}
            )
            spent += usd
            verdicts: list[dict[str, Any]] = json.loads(response.output_text)["verdicts"]
            if sorted(v["criterion"] for v in verdicts) == expected:
                return sorted(verdicts, key=lambda v: v["criterion"]), spent
        raise RuntimeError(f"The judge did not rate each of {len(expected)} criteria once")

    async def run(self, instance: Sample, prompts: Mapping[str, str]) -> Outcome:
        reply, tutor_usd = await self.tutor(instance, prompts[instance.component])
        verdicts, judge_usd = await self.judge(instance, reply)
        score = arr(instance, [v["met"] for v in verdicts])
        return Outcome(score, tutor_usd + judge_usd, {"reply": reply, "verdicts": verdicts})

    async def aclose(self) -> None:
        return None


class FakeTutorBenchTask:
    """A dry run's task: the reply names the prompt, and each verdict is drawn from a seed of the
    instance and reply, so a changed prompt changes the scores."""

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def _record(self, kind: str, sample: Sample, rng: random.Random) -> None:
        counts = {name: rng.randrange(500, 3000) for name in TOKEN_FIELDS}
        self.ledger.record(kind, "dry", Decimal(0), {"sample": sample.id, **counts, "api_usd": "0"})

    async def run(self, instance: Sample, prompts: Mapping[str, str]) -> Outcome:
        reply = f"Dry reply under prompt {digest(prompts[instance.component])}."
        self._record("tutorbench-tutor", instance, random.Random(reply))
        rng = random.Random(f"{instance.id}-{reply}")
        self._record("tutorbench-judge", instance, rng)
        verdicts: list[dict[str, Any]] = [
            {"criterion": i, "met": rng.random() < 0.6, "reason": "dry verdict"}
            for i in range(1, len(instance.criteria) + 1)
        ]
        score = arr(instance, [v["met"] for v in verdicts])
        return Outcome(score, Decimal(0), {"reply": reply, "verdicts": verdicts})

    async def aclose(self) -> None:
        return None
