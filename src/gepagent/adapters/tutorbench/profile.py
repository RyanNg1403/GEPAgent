"""How TutorBench instances, replies and rubric verdicts are shown to the reflectors.

The texts are the ones the reported runs used. Numbers in them (minibatch sizes, budgets, limits)
come from the run's settings, so they read the same under the pinned presets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gepagent.adapters.tutorbench.data import Sample
from gepagent.adapters.tutorbench.task import SEED_PROMPTS
from gepagent.application.ports import LineageTexts, MutationView, Rollout
from gepagent.application.reflection.tools import function_tool
from gepagent.domain.settings import ComponentSelection, Settings

USE_CASES = {
    "USE_CASE_1": "adaptive explanation: the student asked a question, got an explanation, and "
    "says what still confuses them; the Tutor answers the follow-up",
    "USE_CASE_2": "assessment and feedback: the Tutor reviews the student's solution, says "
    "whether it is correct, finds the mistakes and explains them",
    "USE_CASE_3": "active learning support: the student is stuck partway through a problem; the "
    "Tutor gives a hint or question toward the next step without giving the answer away",
}
WEIGHT_LABELS = {5: "critical", 1: "not critical", -5: "critical, must not happen"}


def conversation_text(sample: Sample, image_label: str = "[image attached]") -> str:
    parts = [f"Student's question:\n{sample.prompt}"]
    if sample.image is not None:
        parts.append(image_label)
    if sample.use_case == "USE_CASE_1":
        parts.append(f"Earlier tutor explanation:\n{sample.initial_explanation}")
        parts.append(f"Student's follow-up:\n{sample.follow_up}")
    elif sample.follow_up and sample.use_case == "USE_CASE_2":
        parts.append(f"Student's answer to review:\n{sample.follow_up}")
    elif sample.follow_up:
        parts.append(f"Student's partial solution:\n{sample.follow_up}")
    return "\n\n".join(parts)


def _verdicts(rollout: Rollout) -> list[dict[str, Any]]:
    return list(rollout.data["verdicts"])


def _score(rollout: Rollout) -> float:
    assert rollout.score is not None
    return rollout.score


def feedback_text(sample: Sample, rollout: Rollout) -> str:
    lines = [f"Score (weighted rubric rating, 0 to 1): {_score(rollout):.3f}", "Rubric criteria:"]
    pairs = zip(sample.criteria, _verdicts(rollout), strict=True)
    for i, (criterion, verdict) in enumerate(pairs, 1):
        state = "met" if verdict["met"] else "not met"
        if criterion.weight < 0:
            state = "avoided" if verdict["met"] else "violated"
        lines.append(
            f"{i}. [{WEIGHT_LABELS.get(criterion.weight, criterion.weight)}] {criterion.text} "
            f"-> {state}: {verdict['reason']}"
        )
    return "\n".join(lines)


class TutorBenchProfile:
    multimodal = True

    # The agent -------------------------------------------------------------------------------

    def instructions(self, settings: Settings) -> str:
        r = settings.reflection
        multi = settings.component_selection is ComponentSelection.MULTI
        turns = "" if r.max_turns is None else f"{r.max_turns} LLM turns and "
        final_note = (
            " Your final turn only allows submit, so save your draft beforehand."
            if r.budget_notices
            else ""
        )
        if multi:
            scope = (
                f"There are six system prompts, one per use case and modality (text, or with an "
                f"image): {', '.join(SEED_PROMPTS)}. Each sample in your minibatch of "
                f"{settings.minibatch} samples is explicitly tagged with the prompt component that "
                "produced the Tutor's reply. You may edit one or more of the six prompts in this "
                "mutation (call edit_prompt once per prompt you want to change). After you submit, "
                f"the parent and your child are both run on an unseen acceptance minibatch of "
                f"{settings.acceptance_minibatch} other samples that use the prompt(s) you "
                "edited, and the child is kept only if its mean there beats the parent's by more "
                "than the noise margin."
            )
            edit_step = (
                "find failures that repeat across samples, decide which prompt component(s) caused "
                "them, edit those prompt(s) with edit_prompt(component, text), replay your draft "
                "on samples where it should help (and some where it could hurt), and submit."
            )
        else:
            scope = (
                "There are six system prompts, one per use case and modality (text, or with an "
                "image). You change one of them in this mutation: the one named in your first "
                f"message. You get the parent's scored replies on a minibatch of "
                f"{settings.minibatch} samples that use it. After you submit, the parent and your "
                f"child are both run on a second minibatch of {settings.acceptance_minibatch} "
                "other samples of this prompt that you never see, and the child is kept only if "
                "its mean there beats the parent's by more than the noise margin."
            )
            edit_step = (
                "find failures that repeat across samples, edit the prompt, replay your draft on "
                "samples where it should help (and some where it could hurt), and submit."
            )
        return f"""You improve the system prompt of an AI tutor on TutorBench, a benchmark of \
tutoring conversations in high school and college science and math. The tutor gets one system \
prompt and the conversation, and writes one reply. Expert teachers wrote a rubric for each \
sample; a judge model decides for each criterion whether the reply meets it. The sample's \
score is the weighted share of criteria met: critical criteria weigh 5, others 1, and a \
"must not happen" criterion that the reply violates subtracts 5.

{scope} A kept child is then scored on further held-out samples. So a change that only fits your \
minibatch fails; aim at failures that will recur on any samples of this kind.

Work like this: read the samples, above all the low scores and the critical criteria not met, \
{edit_step} Replay has {r.replay_rollouts} rollouts in total. You have at most \
{turns}{r.tool_call_budget} tool calls.{final_note} Every turn resends the whole conversation, so \
be efficient with turns: call several tools in one turn when you can (for example read several \
samples at once), read the samples that tell you something rather than all of them, and replay \
with a purpose. Do not cut corners that matter, though: read and replay enough to trust the \
change. Write general instructions about how to tutor and how to answer this kind of task; never \
rules for one sample, its topic or its numbers. Each prompt holds at most \
{r.prompt_characters:,} characters. The judge never sees the prompt, only the reply."""

    def memory_instructions(self, settings: Settings) -> str:
        r = settings.reflection
        return f"""

Memory: <memory> in your first message is MEMORY.md, the lessons earlier mutations of this run \
wrote for later ones, with its character count. Use it: do not repeat a change it records as \
rejected unless you change what made it fail, and build on what it records as accepted. An \
entry is a lesson, not proof: a change below the acceptance margin is mostly noise. Lessons may \
come from other prompts of the six; say which use case a lesson is about when it matters.

After you submit, you are told whether the child was accepted on the unseen acceptance \
minibatch: its mean change, how many samples went up and down, and the share of criteria met \
by parent and child. Then only edit_memory and submit can be called, for at \
most {r.memory_turns} turns: record what this mutation tested and its outcome as one general \
lesson, merge it into an entry on the same idea instead of adding a near copy, correct or \
remove entries the result contradicts, and call submit to finish.

Every entry must be sample-agnostic. No sample ids. No words quoted or paraphrased from a \
sample, and no question, answer, topic or number from one sample. Write what kind of prompt \
change moved which kinds of criteria and why, so the lesson holds for any minibatch. Keep the \
file under {settings.memory_characters:,} characters; when it is near the limit, merge or \
remove old entries first. You may also call edit_memory before you submit, to correct an entry \
the evidence in front of you contradicts."""

    def tools(self, settings: Settings) -> list[dict[str, Any]]:
        r = settings.reflection
        detail = (
            "the conversation the Tutor saw, the parent's reply, its score and each rubric "
            "criterion with its weight, the verdict and the judge's reason. A sample with an "
            "image gets the image in a message after the tool results."
        )
        if r.max_read_batch == 1:
            read = function_tool(
                "read_sample",
                f"One minibatch sample: {detail}",
                {"sample_id": {"type": "string"}},
                ["sample_id"],
            )
        else:
            read = function_tool(
                "read_samples",
                f"Up to {r.max_read_batch} minibatch samples, each with {detail}",
                {
                    "sample_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": r.max_read_batch,
                    }
                },
                ["sample_ids"],
            )
        multi = settings.component_selection is ComponentSelection.MULTI
        read_prompt = (
            function_tool(
                "read_prompt",
                "The full text of one prompt component (or all components if omitted) in an "
                "ancestor or in one of the rejected mutations listed in your first message.",
                {
                    "id": {"type": "string"},
                    "component": {
                        "type": "string",
                        "enum": list(SEED_PROMPTS),
                        "description": "Prompt component to read; omit to read all.",
                    },
                },
                ["id"],
            )
            if multi
            else function_tool(
                "read_prompt",
                "The full text of this prompt in an ancestor or in one of the rejected mutations "
                "listed in your first message.",
                {"id": {"type": "string"}},
                ["id"],
            )
        )
        edit_prompt = (
            function_tool(
                "edit_prompt",
                "Replaces your draft of the specified prompt component with this full text. Call "
                "once per component you want to edit in this step. At most "
                f"{r.prompt_characters:,} characters per prompt; a longer text is refused.",
                {
                    "component": {
                        "type": "string",
                        "enum": list(SEED_PROMPTS),
                        "description": "Which of the six tutor prompts to edit.",
                    },
                    "text": {"type": "string"},
                },
                ["component", "text"],
            )
            if multi
            else function_tool(
                "edit_prompt",
                "Replaces your draft of the prompt being changed with this full text. At most "
                f"{r.prompt_characters:,} characters; a longer text is refused. Returns the "
                "character count.",
                {"text": {"type": "string"}},
                ["text"],
            )
        )
        return [
            read,
            function_tool(
                "replay",
                "Runs your current draft prompt(s) (falling back to the parent's for any prompt "
                "you have not edited) on minibatch samples and judges each reply: score, the "
                f"criteria not met with reasons, and the reply. {r.replay_rollouts} rollouts "
                "(samples times runs) per mutation in total, split across calls as you like; each "
                "counts against the run's rollout budget.",
                {
                    "sample_ids": {"type": "array", "items": {"type": "string"}},
                    "times": {
                        "type": "integer",
                        "description": f"Runs per sample, 1 to {r.replay_max_times}; default 1.",
                    },
                },
                ["sample_ids"],
            ),
            read_prompt,
            edit_prompt,
        ]

    def edit_memory_tool(self, settings: Settings) -> dict[str, Any]:
        return function_tool(
            "edit_memory",
            "Adds, replaces or removes one entry of MEMORY.md, the run's memory of lessons for "
            "later mutations. Write only general lessons: what kind of prompt change raised or "
            "lowered which kinds of rubric criteria, why, and the outcome (accepted or rejected, "
            "minibatch change). Never write a sample id, words quoted or paraphrased from a "
            "sample, or a question, answer, topic or number from one sample; nothing in an entry "
            "may identify or describe a particular sample. add takes section and text and gets "
            "the next number; replace takes number and text (and section, to move the entry); "
            "remove takes number. Returns the file's character count after the edit; an edit "
            f"that would pass {settings.memory_characters:,} characters is refused and changes "
            "nothing.",
            {
                "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                "number": {"type": "integer", "description": "The entry, for replace and remove."},
                "section": {
                    "type": "string",
                    "description": "A section title you choose, for add (and replace, to move it).",
                },
                "text": {"type": "string", "description": "The lesson and its outcome."},
            },
            ["action"],
        )

    def submit_tool(self) -> dict[str, Any]:
        return function_tool(
            "submit",
            "Ends the mutation with your draft as the child's prompt. Give the reason: what "
            "failure in the minibatch the change fixes and why it should hold on other samples. "
            "Submitting with no draft, or a draft equal to the parent's prompt, ends with no "
            "child. After the verdict, submit only ends the memory update and its fields are "
            "ignored.",
            {"reason": {"type": "string"}},
            ["reason"],
        )

    def opening(self, context: MutationView[Sample], lineage: str) -> str:
        scores = [_score(r) for r in context.parent_rows.values()]
        mean = sum(scores) / len(scores) if scores else 0.0
        if context.component is None:
            rows = []
            for sample in context.batch:
                rollout = context.parent_rows.get(sample.id)
                if rollout is None:
                    continue
                pairs = list(zip(sample.criteria, _verdicts(rollout), strict=True))
                unmet = sum(1 for c, v in pairs if c.weight == 5 and not v["met"])
                violated = sum(1 for c, v in pairs if c.weight < 0 and not v["met"])
                rows.append(
                    f"- {sample.id} [{sample.component} | {sample.subject}]: "
                    f"{_score(rollout):.3f}, critical not met {unmet}, violated {violated}"
                )
            blocks = []
            for name in context.components:
                use_case, modality = name.split("/")
                prompt = context.parent.prompts[name]
                blocks.append(
                    f"{name} ({USE_CASES[use_case]}; "
                    f"{'with image' if modality == 'image' else 'text only'}; "
                    f"{len(prompt)} characters):\n"
                    f'<prompt component="{name}">\n{prompt}\n</prompt>'
                )
            return (
                f"Parent {context.parent.id} — all six editable prompts (you may edit one or more "
                "in this step with edit_prompt(component, text)):\n\n"
                + "\n\n".join(blocks)
                + f"\n\nMinibatch, the parent's scores (mean {mean:.3f}; each sample shows the "
                "prompt component that produced its reply):\n"
                + "\n".join(rows)
                + "\n\n"
                + lineage
            )
        use_case, modality = context.component.split("/")
        rows = []
        for sample in context.batch:
            rollout = context.parent_rows.get(sample.id)
            if rollout is None:
                continue
            pairs = list(zip(sample.criteria, _verdicts(rollout), strict=True))
            unmet = sum(1 for c, v in pairs if c.weight == 5 and not v["met"])
            violated = sum(1 for c, v in pairs if c.weight < 0 and not v["met"])
            rows.append(
                f"- {sample.id} ({sample.subject}): {_score(rollout):.3f}, critical not met "
                f"{unmet}, violated {violated}"
            )
        prompt = context.parent.prompts[context.component]
        return (
            f"The prompt to change: {context.component}, {USE_CASES[use_case]}; "
            f"{'the question comes with an image' if modality == 'image' else 'text only'}.\n\n"
            f"Parent {context.parent.id}, its prompt ({len(prompt)} "
            f"characters):\n<prompt>\n{prompt}\n</prompt>\n\n"
            f"Minibatch, the parent's scores (mean {mean:.3f}):\n"
            + "\n".join(rows)
            + "\n\n"
            + lineage
        )

    def lineage_texts(self) -> LineageTexts:
        return LineageTexts(
            ancestors_header=(
                "Ancestors of the parent, oldest first (only those that changed this prompt):"
            ),
            no_ancestors="- none; the parent's prompt is the paper's seed or came unchanged",
            rejected_header="The parent's last rejected mutations of this prompt:",
            change_label="minibatch change",
        )

    def read_block(self, instance: Sample, rollout: Rollout) -> str:
        return (
            f"Prompt component: {instance.component} (subject: {instance.subject})\n\n"
            f"{conversation_text(instance)}\n\nThe parent's reply:\n{rollout.data['reply']}\n\n"
            f"{feedback_text(instance, rollout)}"
        )

    def images(self, instance: Sample) -> list[str]:
        return [] if instance.image is None else [instance.image]

    def replay_entry(
        self, instance: Sample, run: int, rollout: Rollout | None, parent: Rollout | None
    ) -> dict[str, Any]:
        if rollout is None:
            return {"sample": instance.id, "run": run, "error": "the rollout failed"}
        pairs = zip(instance.criteria, _verdicts(rollout), strict=True)
        misses = [
            {
                "criterion": i,
                "weight": WEIGHT_LABELS.get(c.weight, c.weight),
                "text": c.text,
                "reason": v["reason"],
            }
            for i, (c, v) in enumerate(pairs, 1)
            if not v["met"]
        ]
        return {
            "sample": instance.id,
            "run": run,
            "score": round(_score(rollout), 3),
            "parent_minibatch_score": None if parent is None else round(_score(parent), 3),
            "not_met": misses,
            "reply": str(rollout.data["reply"])[:3000],
        }

    # GEPA's one-shot call ----------------------------------------------------------------------

    def oneshot_example(
        self, number: int, instance: Sample, rollout: Rollout, component: str, images: list[str]
    ) -> str:
        label = "[image attached]"
        if instance.image is not None:
            images.append(instance.image)
            label = f"[IMAGE-{len(images)} — see visual content]"
        return (
            f"# Example {number}\n"
            f"## Inputs\n{conversation_text(instance, label).strip()}\n\n"
            f"## Generated Outputs\n{str(rollout.data['reply']).strip()}\n\n"
            f"## Feedback\n{feedback_text(instance, rollout).strip()}\n\n"
        )

    # The verdict -----------------------------------------------------------------------------

    def acceptance_where(self, held: int) -> str:
        return f"the unseen acceptance minibatch ({held} samples you did not see)"

    def metric_summary(
        self,
        shared: Sequence[str],
        instances: Mapping[str, Sample],
        parent: Mapping[str, Rollout],
        child: Mapping[str, Rollout],
    ) -> str:
        def met_share(rows: Mapping[str, Rollout], negative: bool) -> str:
            values = [
                v["met"]
                for k in shared
                for v, c in zip(_verdicts(rows[k]), instances[k].criteria, strict=True)
                if (c.weight < 0) == negative
            ]
            return f"{sum(values) / len(values):.2f}" if values else "-"

        return (
            "Share of rubric criteria met, parent -> child: required criteria "
            f"{met_share(parent, False)} -> {met_share(child, False)}; criteria the reply "
            "must avoid breaking (met means avoided) "
            f"{met_share(parent, True)} -> {met_share(child, True)}."
        )

    def verdict_tail(self, settings: Settings) -> str:
        return (
            "Now update MEMORY.md with edit_memory: one general, sample-agnostic lesson from this "
            "mutation, merged with any entry on the same idea, and fix entries this result "
            "contradicts. Then call submit to finish (its fields are ignored)."
        )
