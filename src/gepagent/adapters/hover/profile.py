"""How HoVer claims, the program's hops and the retrieval verdicts are shown to the reflectors.

The one-shot feedback is the GEPA paper's code (``provide_feedback_to_summary_module`` and
``provide_feedback_to_query_module`` in gepa-artifact): a module is told which gold articles the
hops after it found and which stayed missing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gepagent.adapters.hover.data import Sample
from gepagent.adapters.hover.task import MODULES, module_input, normalize_text
from gepagent.application.ports import LineageTexts, MutationView, Rollout
from gepagent.application.reflection.tools import function_tool
from gepagent.domain.settings import ComponentSelection, Settings

MODULE_ROLES = {
    "summarize1": "Hop 1: summarises the 7 passages retrieved with the claim itself (summary_1).",
    "create_query_hop2": "Hop 2: writes the search query for the next 7 passages from the claim "
    "and summary_1.",
    "summarize2": "Hop 2: summarises the hop-2 passages, given summary_1 as context (summary_2).",
    "create_query_hop3": "Hop 3: writes the search query for the last 10 passages from the "
    "claim, summary_1 and summary_2.",
}
SNIPPET = 160  # characters of each abstract a read shows
OUTPUTS = {
    "summarize1": "summary_1",
    "create_query_hop2": "query_hop2",
    "summarize2": "summary_2",
    "create_query_hop3": "query_hop3",
}


def _passages(passages: Sequence[str], limit: int) -> str:
    lines = []
    for i, passage in enumerate(passages, 1):
        text = passage if len(passage) <= limit else passage[:limit] + "…"
        lines.append(f"[{i}] {text}")
    return "\n".join(lines) or "(none)"


def verdict_text(instance: Sample, rollout: Rollout) -> str:
    data = rollout.data
    missing = data.get("missing_after") or [[], [], []]
    lines = [
        f"Score: {rollout.score:.0f} (1 only when all {len(instance.titles)} gold articles are "
        f"retrieved; found {len(data.get('found') or [])} of {len(instance.titles)})",
        f"Gold articles: {', '.join(instance.titles)}",
    ]
    for hop, titles in enumerate(missing, 1):
        lines.append(f"Missing after hop {hop}: {', '.join(titles) or 'none'}")
    return "\n".join(lines)


def module_feedback(component: str, rollout: Rollout) -> str:
    """The GEPA paper's feedback text for ``component`` on one rollout, word for word."""

    summary = component.startswith("summarize")
    if rollout.score == 1.0:
        if summary:
            return (
                "Your summaries are correct and useful in guiding query generation to retrieve "
                "relevant evidence documents."
            )
        return "Your queries are correct and useful in retrieving relevant evidence documents."
    after = [
        [normalize_text(t) for t in titles]
        for titles in rollout.data.get("missing_after") or [[], [], []]
    ]
    before = after[0] if component in ("summarize1", "create_query_hop2") else after[1]
    later = after[1] if component == "create_query_hop2" else after[2]
    helped = ", ".join(t for t in before if t not in later)
    not_helped = ", ".join(t for t in before if t in later)
    what = "summary" if summary else "query"
    success = (
        f"**Successful retrieval:** Your {what} correctly helped retrieve the following "
        f"evidence: {helped}. "
        if helped
        else ""
    )
    if summary:
        missing = (
            "**Missing evidence:** However, your summary could not help make the connection to "
            f"these key evidence: {not_helped}. "
            if not_helped
            else ""
        )
        gap = "\n\n" if component == "summarize1" else "\n"
        return (
            f"Your summaries are used to generate queries to identify evidence relevant to the "
            f"claim.{gap}{success}\n{missing}\n\nThink about how you can make the connection "
            "between the provided passages and the missed evidence relevant to the claim."
        )
    missing = (
        "**Missing evidence:** However, your query could not help retrieve these key evidence: "
        f"{not_helped}. "
        if not_helped
        else ""
    )
    gap = "\n\n" if component == "create_query_hop2" else "\n"
    return (
        f"Your queries are used to identify evidence relevant to the claim.\n{success}\n"
        f"{missing}{gap}Think about how you can modify your query to make the connection "
        "between the provided summary and the missed evidence relevant to the claim."
    )


def module_io(component: str, instance: Sample, data: Mapping[str, Any]) -> tuple[str, str]:
    """A module's input exactly as the model read it, and its output."""

    hops = data.get("hops") or [[], [], []]
    values: dict[str, str | Sequence[str]] = {
        "claim": instance.claim,
        "summary_1": data.get("summary_1") or "",
        "summary_2": data.get("summary_2") or "",
        "context": data.get("summary_1") or "",
        "passages": hops[1] if component == "summarize2" else hops[0],
    }
    return module_input(component, values), str(data.get(OUTPUTS[component]) or "")


class HoverProfile:
    multimodal = False

    # The agent -------------------------------------------------------------------------------

    def instructions(self, settings: Settings) -> str:
        r = settings.reflection
        multi = settings.component_selection is ComponentSelection.MULTI
        turns = "" if r.max_turns is None else f"{r.max_turns} LLM turns and "
        head = (
            "You improve the module prompts in a 3-hop retrieval program on HoVer (multi-hop "
            "claim verification over Wikipedia). You may edit one or more of the four prompts in "
            "this step with edit_prompt(component, text). For each claim the program:"
            if multi
            else "You improve one module prompt in a 3-hop retrieval program on HoVer (multi-hop "
            "claim verification over Wikipedia). For each claim the program:"
        )
        edit_step = (
            "edit the module prompt(s) responsible with edit_prompt(component, text)"
            if multi
            else "edit the target prompt"
        )
        return f"""{head}
- Hop 1: retrieves 7 passages with BM25 using the claim itself; summarize1 summarises them.
- Hop 2: create_query_hop2 writes a query from the claim and summary_1; BM25 returns 7 \
passages; summarize2 summarises them with summary_1 as context.
- Hop 3: create_query_hop3 writes a query from the claim and both summaries; BM25 returns 10 \
passages.
Each passage reads "<Wikipedia title> | <abstract>". The retriever is fixed: only the four \
prompts change.

Score: 1 when every gold Wikipedia article the claim needs (3 per claim) is among the up to 24 \
retrieved passages, else 0 (titles compared after lower-casing and stripping punctuation and \
articles). The SUPPORTED/NOT_SUPPORTED label is not scored: the goal is to find the evidence.

CRITICAL GENERALIZATION GOAL: the test claims are different claims about different articles. \
After you submit, your child is tested against the parent on an unseen acceptance minibatch of \
{settings.acceptance_minibatch} other training claims, and is kept only if its mean beats the \
parent by more than the noise margin. NEVER write rules about specific claims, entities or \
titles; teach general habits: name the bridging entity a hop must find, carry exact names, \
titles and dates from the passages into summaries and queries, keep queries short and \
keyword-like for BM25, and target what is still missing rather than what was already found.

Work like this: read failing minibatch samples in batches (read_samples), diagnose recurring \
failure patterns (e.g., the summary drops the bridging entity, the query restates the claim, the \
query targets an article already retrieved, vague or over-long queries), {edit_step}, replay on \
failing + passing samples (at most {r.replay_rollouts} replay rollouts total), and submit. Keep \
each edited prompt tight and direct, and instruct summaries to be brief (a few compact lines of \
exact bridging titles and entities rather than verbose prose) so multi-hop rollouts stay fast and \
focused. Budget: at most {turns}{r.tool_call_budget} tool calls; your final turn only allows \
submit, so save your draft beforehand. Prompt limit: {r.prompt_characters:,} characters \
per prompt."""

    def memory_instructions(self, settings: Settings) -> str:
        r = settings.reflection
        return f"""

Memory: <memory> in your first message is MEMORY.md, lessons from earlier mutations. Build on \
accepted patterns and avoid repeating rejected ideas unless you fix what caused them to fail.

After you submit, you receive the unseen {settings.acceptance_minibatch}-sample acceptance \
verdict (score delta and up/down counts). Then only edit_memory and \
submit are allowed for at most {r.memory_turns} turns. Updating MEMORY.md is optional: only call \
edit_memory if this verdict adds a clear, general, sample-agnostic lesson, refines an existing \
entry, or contradicts one (merge duplicates, stay under {settings.memory_characters:,} \
characters); if the result is noisy, inconclusive, or already covered, leave MEMORY.md unchanged \
and call submit directly."""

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
                        "enum": list(MODULES),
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
                "the claim, the gold articles, every hop's passages (abstracts cut), both "
                "summaries, both queries, and which gold articles were still missing after each "
                "hop.",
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
                "Run the 3-hop program with your current draft prompt(s) (falling back to the "
                "parent's for any unchanged module) on chosen minibatch samples and score the "
                f"retrieval. {r.replay_rollouts} rollouts (samples times runs) per mutation in "
                "total.",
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
                "Read the full text of any module prompt in an ancestor or rejected mutation.",
                {
                    "id": {"type": "string"},
                    "component": {
                        "type": "string",
                        "enum": list(MODULES),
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
            "summarising and query-writing strategies and what worked or failed (never sample "
            "IDs, claims, article titles, exact prompts, or single-claim cheats). "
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
            "recurring retrieval failure it fixes and why it generalizes to unseen claims. "
            "After the verdict, submit simply ends the memory update.",
            {"reason": {"type": "string"}},
            ["reason"],
        )

    def opening(self, context: MutationView[Sample], lineage: str) -> str:
        rows = []
        for sample in context.batch:
            rollout = context.parent_rows.get(sample.id)
            if rollout is None:
                continue
            missing = rollout.data.get("missing_after") or [[], [], []]
            rows.append(
                f"- {sample.id}: score={rollout.score:.0f}, "
                f"found={len(rollout.data.get('found') or [])}/{len(sample.titles)}, "
                f"missing after hops 1/2/3 = {'/'.join(str(len(m)) for m in missing)}"
            )
        scores = [float(r.score or 0.0) for r in context.parent_rows.values()]
        mean = sum(scores) / len(scores) if scores else 0.0
        if context.component is None:
            blocks = "\n\n".join(
                f"{name} ({len(context.parent.prompts[name])} chars) — {MODULE_ROLES[name]}\n"
                f'<prompt component="{name}">\n{context.parent.prompts[name]}\n</prompt>'
                for name in MODULES
            )
            return (
                f"Parent {context.parent.id} — editable modules (you may edit one or more in this "
                "step with edit_prompt(component, text)):\n\n"
                f"{blocks}\n\n"
                f"Minibatch ({context.settings.minibatch} samples, parent mean {mean:.3f}):\n"
                + "\n".join(rows)
                + "\n\n"
                + lineage
            )
        component = context.component
        target = context.parent.prompts[component]
        others = "\n\n".join(
            f"{name} ({len(context.parent.prompts[name])} chars):\n"
            f"<prompt>\n{context.parent.prompts[name]}\n</prompt>"
            for name in MODULES
            if name != component
        )
        return (
            f"Target module to edit: {component} — {MODULE_ROLES[component]}\n\n"
            f"Parent {context.parent.id} — {component} ({len(target)} chars):\n"
            f"<prompt>\n{target}\n</prompt>\n\n"
            f"Other modules (read-only this step):\n{others}\n\n"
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
        hops = data.get("hops") or [[], [], []]
        return (
            f"=== Sample {instance.id} ===\n"
            f"Claim: {instance.claim}\n\n"
            f"Hop 1 passages (query = the claim):\n{_passages(hops[0], SNIPPET)}\n\n"
            f"summary_1:\n{(data.get('summary_1') or '')[:1500]}\n\n"
            f"Hop 2 query: {data.get('query_hop2') or ''}\n"
            f"Hop 2 passages:\n{_passages(hops[1], SNIPPET)}\n\n"
            f"summary_2:\n{(data.get('summary_2') or '')[:1500]}\n\n"
            f"Hop 3 query: {data.get('query_hop3') or ''}\n"
            f"Hop 3 passages:\n{_passages(hops[2], SNIPPET)}\n\n"
            f"{verdict_text(instance, rollout)}"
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
            "found": data.get("found"),
            "missing_after_hops": data.get("missing_after"),
            "query_hop2": data.get("query_hop2"),
            "query_hop3": data.get("query_hop3"),
            "summary_1": (data.get("summary_1") or "")[:600],
            "summary_2": (data.get("summary_2") or "")[:600],
        }

    # GEPA's one-shot call ----------------------------------------------------------------------

    def oneshot_example(
        self, number: int, instance: Sample, rollout: Rollout, component: str, images: list[str]
    ) -> str:
        given, output = module_io(component, instance, rollout.data)
        return (
            f"# Example {number}\n"
            f"## Inputs\n{given}\n\n"
            f"## Generated Outputs\n{output}\n\n"
            f"## Feedback\n{module_feedback(component, rollout)}\n\n"
        )

    # The verdict -----------------------------------------------------------------------------

    def acceptance_where(self, held: int) -> str:
        return f"the unseen acceptance minibatch ({held} claims you did not see)"

    def metric_summary(
        self,
        shared: Sequence[str],
        instances: Mapping[str, Sample],
        parent: Mapping[str, Rollout],
        child: Mapping[str, Rollout],
    ) -> str:
        return ""

    def verdict_tail(self, settings: Settings) -> str:
        return (
            "Optionally update MEMORY.md with edit_memory if this result adds a clear, "
            "sample-agnostic lesson, merges with an existing idea, or contradicts an entry; "
            "otherwise leave MEMORY.md unchanged and call submit directly (its fields are ignored)."
        )
