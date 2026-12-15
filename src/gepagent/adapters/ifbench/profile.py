"""How IFBench instances, pipeline outputs and verifier verdicts are shown to the reflectors.

The texts are the ones the reported runs used. Numbers in them (minibatch sizes, budgets, limits)
come from the run's settings, so they read the same under the pinned presets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gepagent.adapters.ifbench.data import Sample
from gepagent.adapters.ifbench.task import SEED_PROMPTS, stage2_input
from gepagent.application.ports import LineageTexts, MutationView, Rollout
from gepagent.application.reflection.tools import function_tool
from gepagent.domain.settings import ComponentSelection, Settings

MODULE_ROLES = {
    "generate_response": "Stage 1: drafts the initial response directly from the user query.",
    "ensure_correct_response": (
        "Stage 2: receives the user query and Stage 1's draft response, and rewrites it into the "
        "final response so every constraint is strictly satisfied."
    ),
}


def _row(rollout: Rollout) -> dict[str, Any]:
    return {**rollout.data, "score": rollout.score}


def feedback_text(rollout: Rollout) -> str:
    row = _row(rollout)
    lines = [
        f"Score: {row['score']:.2f} "
        f"(prompt_strict={row['prompt_strict']}, prompt_loose={row['prompt_loose']}, "
        f"inst_strict={row['inst_strict']:.2f}, inst_loose={row['inst_loose']:.2f})",
        "Constraints:",
    ]
    for i, c in enumerate(row.get("constraints") or [], 1):
        status = (
            "PASSED (strict & loose)"
            if c["strict"]
            else ("PASSED loose only (FAILED strict)" if c["loose"] else "FAILED (strict & loose)")
        )
        lines.append(f"{i}. [{c['id']}] {c['description']} -> {status}")
    return "\n".join(lines)


def _partner(component: str) -> str:
    return "ensure_correct_response" if component == "generate_response" else "generate_response"


class IFBenchProfile:
    multimodal = False

    # The agent -------------------------------------------------------------------------------

    def instructions(self, settings: Settings) -> str:
        r = settings.reflection
        multi = settings.component_selection is ComponentSelection.MULTI
        turns = "" if r.max_turns is None else f"{r.max_turns} LLM turns and "
        head = (
            "You improve the system prompts in a 2-stage instruction-following pipeline on IFBench "
            "(you may edit either or both prompts in this step with edit_prompt(component, text)):"
            if multi
            else (
                "You improve one system prompt in a 2-stage instruction-following pipeline on "
                "IFBench:"
            )
        )
        edit_step = (
            "edit the prompt(s) responsible with edit_prompt(component, text)"
            if multi
            else "edit the target prompt"
        )
        return f"""{head}
- Stage 1 (generate_response): drafts the answer to the user query.
- Stage 2 (ensure_correct_response): rewrites the draft so the final response strictly satisfies \
all formatting, lexical, structural, and content constraints in the query.

Every output is scored by deterministic Python verifiers on both strict and loose prompt-level \
compliance: score = 0.5 * (prompt_strict + prompt_loose) in {{0.0, 0.5, 1.0}}. A prompt passes \
only when EVERY constraint in the query is satisfied.

CRITICAL GENERALIZATION GOAL: The final test set (IFBench) evaluates 58 brand-new, unseen \
constraint types that NEVER appear in training. After you submit, your child is tested against \
the parent on an unseen acceptance minibatch of {settings.acceptance_minibatch} other training \
samples, and is kept only if its mean beats the parent by more than the noise margin. Therefore, \
NEVER write narrow rules memorizing specific training constraints or sample content; teach \
generalizable verification, counting, formatting, self-checking, and rewrite habits that \
transfer to any novel constraint.

Work like this: read failing minibatch samples in batches (read_samples), diagnose recurring \
failure patterns (e.g., missed strict formatting, off-by-one counts, preamble/postscript leaks, \
dropping one constraint while fixing another, Stage 2 over-editing or missing Stage 1 errors), \
{edit_step}, replay on failing + passing samples (at most {r.replay_rollouts} replay \
rollouts total), and submit. Budget: at most {turns}{r.tool_call_budget} tool \
calls; your final turn only allows submit, so save your draft beforehand. Prompt limit: \
{r.prompt_characters:,} characters per prompt."""

    def memory_instructions(self, settings: Settings) -> str:
        r = settings.reflection
        return f"""

Memory: <memory> in your first message is MEMORY.md, lessons from earlier mutations. Build on \
accepted patterns and avoid repeating rejected ideas unless you fix what caused them to fail.

After you submit, you receive the unseen {settings.acceptance_minibatch}-sample acceptance \
verdict (score delta, up/down counts, and strict/loose prompt & instruction rates). Then only \
edit_memory and submit are allowed for at most {r.memory_turns} turns. Updating MEMORY.md is \
optional: only call edit_memory if this verdict adds a clear, general, sample-agnostic lesson, \
refines an existing entry, or contradicts one (merge duplicates, stay under \
{settings.memory_characters:,} characters); if the result is noisy, inconclusive, or already \
covered, leave MEMORY.md unchanged and call submit directly."""

    def tools(self, settings: Settings) -> list[dict[str, Any]]:
        r = settings.reflection
        multi = settings.component_selection is ComponentSelection.MULTI
        edit_prompt = (
            function_tool(
                "edit_prompt",
                "Replaces your draft of the specified module prompt with this full text. Call "
                "once per module you want to edit in this step. At most "
                f"{r.prompt_characters:,} characters per prompt.",
                {
                    "component": {
                        "type": "string",
                        "enum": list(SEED_PROMPTS),
                        "description": "Which module prompt to edit.",
                    },
                    "text": {"type": "string"},
                },
                ["component", "text"],
            )
            if multi
            else function_tool(
                "edit_prompt",
                "Replaces your draft of the module prompt being changed with this full text. At "
                f"most {r.prompt_characters:,} characters; returns character count.",
                {"text": {"type": "string"}},
                ["text"],
            )
        )
        return [
            function_tool(
                "read_samples",
                f"Inspect 1 to {r.max_read_batch} minibatch samples in one call: for each sample, "
                "the user query, Stage 1 draft, Stage 2 final response, and deterministic "
                "strict/loose verdicts for every constraint.",
                {
                    "sample_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": r.max_read_batch,
                    }
                },
                ["sample_ids"],
            ),
            function_tool(
                "replay",
                "Run the 2-stage pipeline with your current draft prompt(s) (falling back to the "
                "parent's for any unchanged stage) on chosen minibatch samples and verify "
                f"deterministically. {r.replay_rollouts} rollouts (samples times runs) per "
                "mutation in total.",
                {
                    "sample_ids": {"type": "array", "items": {"type": "string"}},
                    "times": {
                        "type": "integer",
                        "description": f"Runs per sample, 1 to {r.replay_max_times}; default 1.",
                    },
                },
                ["sample_ids"],
            ),
            function_tool(
                "read_prompt",
                "Read the full text of either module prompt in an ancestor or rejected mutation.",
                {
                    "id": {"type": "string"},
                    "component": {
                        "type": "string",
                        "enum": list(SEED_PROMPTS),
                        "description": "Omit to read all modules (multi) or the target module.",
                    },
                },
                ["id"],
            ),
            edit_prompt,
        ]

    def edit_memory_tool(self, settings: Settings) -> dict[str, Any]:
        return function_tool(
            "edit_memory",
            "Adds, replaces or removes one entry of MEMORY.md, the run's memory of general "
            "lessons for later mutations. Write only general, sample-agnostic lessons about "
            "instruction-following strategies and what worked or failed across constraint "
            "families (never sample IDs, exact prompts, or single-problem cheats). "
            f"Limit: {settings.memory_characters:,} characters.",
            {
                "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                "number": {"type": "integer"},
                "section": {"type": "string"},
                "text": {"type": "string"},
            },
            ["action"],
        )

    def submit_tool(self) -> dict[str, Any]:
        return function_tool(
            "submit",
            "Ends the mutation with your draft prompt. Give a concise reason explaining which "
            "recurring constraint-following failure it fixes and why it generalizes to unseen "
            "constraints. After the verdict, submit simply ends the memory update.",
            {"reason": {"type": "string"}},
            ["reason"],
        )

    def opening(self, context: MutationView[Sample], lineage: str) -> str:
        rows = []
        for sample in context.batch:
            rollout = context.parent_rows.get(sample.id)
            if rollout is None:
                continue
            row = _row(rollout)
            failed = [c["id"] for c in row.get("constraints") or [] if not c["strict"]]
            rows.append(
                f"- {sample.id}: score={row['score']:.2f} "
                f"(strict={row['prompt_strict']}, loose={row['prompt_loose']}), "
                f"failed_strict={failed or 'none'}"
            )
        scores = [float(r.score or 0.0) for r in context.parent_rows.values()]
        mean = sum(scores) / len(scores) if scores else 0.0
        if context.component is None:
            blocks = "\n\n".join(
                f"{name} ({len(context.parent.prompts[name])} chars) — {MODULE_ROLES[name]}\n"
                f'<prompt component="{name}">\n{context.parent.prompts[name]}\n</prompt>'
                for name in context.components
            )
            return (
                f"Parent {context.parent.id} — editable modules (you may edit either or both in "
                "this step with edit_prompt(component, text)):\n\n"
                f"{blocks}\n\n"
                f"Minibatch ({context.settings.minibatch} samples, parent mean {mean:.3f}):\n"
                + "\n".join(rows)
                + "\n\n"
                + lineage
            )
        component = context.component
        other = _partner(component)
        target = context.parent.prompts[component]
        partner = context.parent.prompts[other]
        return (
            f"Target module to edit: {component} — {MODULE_ROLES[component]}\n\n"
            f"Parent {context.parent.id} — {component} ({len(target)} chars):\n"
            f"<prompt>\n{target}\n</prompt>\n\n"
            f"Partner module (read-only this step) — {other} ({len(partner)} chars):\n"
            f"<partner_prompt>\n{partner}\n</partner_prompt>\n\n"
            f"Minibatch ({context.settings.minibatch} samples, parent mean {mean:.3f}):\n"
            + "\n".join(rows)
            + "\n\n"
            + lineage
        )

    def lineage_texts(self) -> LineageTexts:
        return LineageTexts(
            ancestors_header="Ancestors of the parent that edited this module (oldest first):",
            no_ancestors="- none (still seed prompt)",
            rejected_header="Last rejected mutations of this module from the same parent:",
            change_label="delta",
        )

    def read_block(self, instance: Sample, rollout: Rollout) -> str:
        data = rollout.data
        return (
            f"=== Sample {instance.id} ===\n"
            f"User query:\n{instance.prompt}\n\n"
            f"Stage 1 draft:\n{(data.get('draft') or '')[:3500]}\n\n"
            f"Stage 2 final response:\n{(data.get('reply') or '')[:3500]}\n\n"
            f"{feedback_text(rollout)}"
        )

    def images(self, instance: Sample) -> list[str]:
        return []

    def replay_entry(
        self, instance: Sample, run: int, rollout: Rollout | None, parent: Rollout | None
    ) -> dict[str, Any]:
        if rollout is None:
            return {"sample": instance.id, "run": run, "error": "rollout failed"}
        data = rollout.data
        return {
            "sample": instance.id,
            "run": run,
            "score": rollout.score,
            "parent_score": None if parent is None else parent.score,
            "prompt_strict": data["prompt_strict"],
            "prompt_loose": data["prompt_loose"],
            "failed_strict": [c for c in data.get("constraints") or [] if not c["strict"]],
            "reply": (data.get("reply") or "")[:2500],
        }

    # GEPA's one-shot call ----------------------------------------------------------------------

    def oneshot_example(
        self, number: int, instance: Sample, rollout: Rollout, component: str, images: list[str]
    ) -> str:
        draft = (rollout.data.get("draft") or "").strip()
        if component == "generate_response":
            given, output = instance.prompt.strip(), draft
        else:
            given = stage2_input(instance.prompt.strip(), draft)
            output = (rollout.data.get("reply") or "").strip()
        return (
            f"# Example {number}\n"
            f"## Inputs\n{given[:3000]}\n\n"
            f"## Generated Outputs\n{output[:3000]}\n\n"
            f"## Feedback\n{feedback_text(rollout)}\n\n"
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
        def avg(rows: Mapping[str, Rollout], key: str) -> str:
            values = [float(rows[k].data[key]) for k in shared if key in rows[k].data]
            return f"{sum(values) / len(values):.3f}" if values else "-"

        parts = "; ".join(
            f"{key} {avg(parent, key)} -> {avg(child, key)}"
            for key in ("prompt_strict", "prompt_loose", "inst_strict", "inst_loose")
        )
        return f"Metrics (parent -> child): {parts}."

    def verdict_tail(self, settings: Settings) -> str:
        return (
            "Optionally update MEMORY.md with edit_memory if this result adds a clear, "
            "sample-agnostic lesson, merges with an existing idea, or contradicts an entry; "
            "otherwise leave MEMORY.md unchanged and call submit directly (its fields are ignored)."
        )
