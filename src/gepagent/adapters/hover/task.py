"""The GEPA paper's HoVer program (``HoverMultiHop``), scored as the paper's code scores it.

Hop 1 retrieves 7 passages with the claim; ``summarize1`` summarises them; ``create_query_hop2``
writes the hop-2 query (7 passages); ``summarize2`` summarises those given ``summary_1`` as
context; ``create_query_hop3`` writes the hop-3 query (10 passages). The score is 1 when every
gold article's title is among the up to 24 retrieved passages, else 0, after DSPy's
``normalize_text`` on both sides. The paper's modules are ``dspy.ChainOfThought``; here the
model reasons natively and writes only the output field.
"""

from __future__ import annotations

import asyncio
import random
import re
import string
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from gepagent.adapters.hover.data import Sample
from gepagent.adapters.hover.retriever import BM25Retriever, title
from gepagent.application.ports import Ledger, ModelGateway, Outcome
from gepagent.application.store import digest

TASK_SETTINGS: dict[str, Any] = {
    "model": "gpt-6-luna",
    "effort": "medium",
    "max_output_tokens": 16_000,
}
TOKEN_FIELDS = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")
K = (7, 7, 10)  # passages per hop, as in the paper's code

# The modules' inputs and output, in the order the program runs them.
MODULES: dict[str, tuple[tuple[str, ...], str]] = {
    "summarize1": (("claim", "passages"), "summary"),
    "create_query_hop2": (("claim", "summary_1"), "query"),
    "summarize2": (("claim", "context", "passages"), "summary"),
    "create_query_hop3": (("claim", "summary_1", "summary_2"), "query"),
}


def _signature(inputs: Sequence[str], output: str) -> str:
    fields = ", ".join(f"`{name}`" for name in inputs)
    return f"Given the fields {fields}, produce the fields `{output}`."


# DSPy's default instructions for these signatures: the paper's base prompts (Appendix L.5, L.6).
SEED_PROMPTS: dict[str, str] = {
    name: _signature(inputs, output) for name, (inputs, output) in MODULES.items()
}


def normalize_text(text: str) -> str:
    """``dspy.evaluate.normalize_text``: NFD, lower case, no punctuation, no articles."""

    text = unicodedata.normalize("NFD", text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def render_value(value: str | Sequence[str]) -> str:
    if isinstance(value, str):
        return value
    return "\n".join(f"[{i}] «{passage}»" for i, passage in enumerate(value, 1))


def module_input(component: str, values: Mapping[str, str | Sequence[str]]) -> str:
    inputs, output = MODULES[component]
    blocks = [f"{name}:\n{render_value(values[name])}" for name in inputs]
    return "\n\n".join(blocks) + f"\n\nReply with the `{output}` only."


def clean_output(text: str, output: str) -> str:
    text = text.strip()
    match = re.match(rf"^[`*\s]*{output}[`*\s]*:[`*\s]*", text, flags=re.IGNORECASE)
    return text[match.end() :].strip() if match else text


def outcome(
    sample: Sample,
    hops: Sequence[Sequence[str]],
    summaries: Sequence[str],
    queries: Sequence[str],
    usd: Decimal,
) -> Outcome:
    """The score, and what the reflector reads: each hop's passages and the titles still missing
    after it."""

    gold = {normalize_text(t): t for t in sample.titles}
    seen: set[str] = set()
    missing_after: list[list[str]] = []
    for passages in hops:
        seen |= {normalize_text(title(p)) for p in passages}
        missing_after.append([gold[key] for key in gold if key not in seen])
    found = [gold[key] for key in gold if key in seen]
    return Outcome(
        1.0 if not missing_after[-1] else 0.0,
        usd,
        {
            "hops": [list(p) for p in hops],
            "summary_1": summaries[0],
            "summary_2": summaries[1],
            "query_hop2": queries[0],
            "query_hop3": queries[1],
            "found": found,
            "missing_after": missing_after,
            "recall": len(found) / len(gold) if gold else 0.0,
        },
    )


class HoverTask:
    def __init__(
        self,
        gateway: ModelGateway,
        settings: Mapping[str, Any],
        open_retriever: Callable[[], BM25Retriever],
    ) -> None:
        self.gateway = gateway
        self.s = {**TASK_SETTINGS, **settings}
        self.open_retriever = open_retriever
        self._retriever: BM25Retriever | None = None
        self._lock = asyncio.Lock()

    async def retriever(self) -> BM25Retriever:
        async with self._lock:
            if self._retriever is None:
                self._retriever = await asyncio.to_thread(self.open_retriever)
            return self._retriever

    async def _search(self, query: str, k: int) -> list[str]:
        retriever = await self.retriever()
        return await asyncio.to_thread(retriever.search, query, k)

    async def _call(
        self,
        component: str,
        prompts: Mapping[str, str],
        values: Mapping[str, str | Sequence[str]],
        sample: Sample,
    ) -> tuple[str, Decimal]:
        request = {
            "model": self.s["model"],
            "reasoning": {"effort": self.s["effort"]},
            "input": [
                {"role": "developer", "content": prompts[component]},
                {"role": "user", "content": module_input(component, values)},
            ],
            "max_output_tokens": self.s["max_output_tokens"],
            "store": False,
        }
        response, usd = await self.gateway.create(
            request, kind=f"hover-{component}", detail={"sample": sample.id}
        )
        text = clean_output(str(response.output_text), MODULES[component][1])
        if not text:
            raise RuntimeError(f"{component} returned an empty response")
        return text, usd

    async def run(self, instance: Sample, prompts: Mapping[str, str]) -> Outcome:
        claim = instance.claim
        hop1 = await self._search(claim, K[0])
        s1, u1 = await self._call(
            "summarize1", prompts, {"claim": claim, "passages": hop1}, instance
        )
        q2, u2 = await self._call(
            "create_query_hop2", prompts, {"claim": claim, "summary_1": s1}, instance
        )
        hop2 = await self._search(q2, K[1])
        s2, u3 = await self._call(
            "summarize2", prompts, {"claim": claim, "context": s1, "passages": hop2}, instance
        )
        q3, u4 = await self._call(
            "create_query_hop3",
            prompts,
            {"claim": claim, "summary_1": s1, "summary_2": s2},
            instance,
        )
        hop3 = await self._search(q3, K[2])
        return outcome(instance, (hop1, hop2, hop3), (s1, s2), (q2, q3), u1 + u2 + u3 + u4)

    async def aclose(self) -> None:
        return None


class FakeHoverTask:
    """A dry run's task: each hop finds each still-missing gold article by a draw seeded with
    the instance and all four prompts, so a changed prompt changes the scores."""

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    async def run(self, instance: Sample, prompts: Mapping[str, str]) -> Outcome:
        sig = "-".join(digest(prompts[name]) for name in MODULES)
        rng = random.Random(f"{instance.id}-{sig}")
        for component in MODULES:
            counts = {name: rng.randrange(100, 600) for name in TOKEN_FIELDS}
            self.ledger.record(
                f"hover-{component}",
                "dry",
                Decimal(0),
                {"sample": instance.id, **counts, "api_usd": "0"},
            )
        hops: list[list[str]] = []
        for n, k in enumerate(K, 1):
            passages = [f"{t} | Dry abstract." for t in instance.titles if rng.random() < 0.45]
            passages += [f"Dry hop {n} article {i} | Dry abstract." for i in range(k)]
            hops.append(passages[:k])
        return outcome(
            instance,
            hops,
            (f"Dry summary 1 under {sig}.", f"Dry summary 2 under {sig}."),
            (f"dry hop 2 query {sig}", f"dry hop 3 query {sig}"),
            Decimal(0),
        )

    async def aclose(self) -> None:
        return None


def open_retriever(directory: Path) -> Callable[[], BM25Retriever]:
    return lambda: BM25Retriever.open(directory)
