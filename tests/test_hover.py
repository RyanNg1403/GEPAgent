"""HoVer: GEPA's split, its scorer, its per-module feedback and the BM25 retriever."""

import asyncio
import json
import random
import tarfile
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from gepagent.adapters.hover.benchmark import Hover
from gepagent.adapters.hover.data import SIZES, Sample, build, split
from gepagent.adapters.hover.profile import module_feedback
from gepagent.adapters.hover.retriever import BM25Retriever
from gepagent.adapters.hover.task import (
    SEED_PROMPTS,
    FakeHoverTask,
    clean_output,
    module_input,
    normalize_text,
    outcome,
)
from gepagent.application.ports import Rollout


def _item(i: int, hops: int) -> dict[str, Any]:
    facts = [[f"Article {i}-{j}", 0] for j in range(hops)] + [[f"Article {i}-0", 1]]
    return {"uid": f"u{i}", "claim": f"Claim {i}.", "supporting_facts": facts, "label": "SUPPORTED"}


def _gepa_split(items: list[dict[str, Any]]) -> dict[str, list[str]]:
    """The split as gepa-artifact's HoverBench writes it."""

    pool = [x for x in items if len({f[0] for f in x["supporting_facts"]}) == 3]
    random.Random(0).shuffle(pool)
    n = len(pool)
    parts = {
        "test": pool[: int(0.4 * n)],
        "pareto": pool[int(0.4 * n) : int(0.8 * n)],
        "feedback": pool[int(0.8 * n) :],
    }
    return {
        name: [x["uid"] for x in random.Random(1).sample(rows, SIZES[name])]
        for name, rows in parts.items()
    }


def test_split_is_gepas() -> None:
    items = [_item(i, 2 + i % 3) for i in range(3_000)]
    parts = split(items)
    assert {k: len(v) for k, v in parts.items()} == SIZES
    assert {k: [r["id"] for r in v] for k, v in parts.items()} == _gepa_split(items)
    ids = [r["id"] for rows in parts.values() for r in rows]
    assert len(ids) == len(set(ids))
    assert all(len(r["titles"]) == 3 for rows in parts.values() for r in rows)


def test_build_writes_the_splits(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    items = [_item(i, 3) for i in range(1_000)]
    (raw / "hover_train_release_v1.1.json").write_text(json.dumps(items))
    assert build(tmp_path, raw) == SIZES
    bench = Hover(tmp_path)
    assert len(bench.load_split("feedback")) == 150


def test_normalize_text_is_dspys() -> None:
    assert normalize_text("The Beatles (band)") == "beatles band"
    assert normalize_text("Café  Society, an Album") == normalize_text("café society album")


def test_score_needs_every_gold_article() -> None:
    sample = Sample("u1", "c", ("A", "The B", "C"), "SUPPORTED")
    hops = [["A | x"], ["b | y", "Z | z"], ["D | w"]]
    out = outcome(sample, hops, ("s1", "s2"), ("q2", "q3"), Decimal(0))
    assert out.score == 0.0
    assert out.data["missing_after"] == [["The B", "C"], ["C"], ["C"]]
    assert out.data["recall"] == 2 / 3
    hops[2].append("C | v")
    assert outcome(sample, hops, ("s1", "s2"), ("q2", "q3"), Decimal(0)).score == 1.0


def test_module_feedback_is_gepas() -> None:
    sample = Sample("u1", "c", ("Alpha", "Beta", "Gamma"), "SUPPORTED")
    hops = [["X | x"], ["Alpha | a"], ["Beta | b"]]
    out = outcome(sample, hops, ("s", "t"), ("q", "r"), Decimal(0))
    rollout = Rollout("k", "feedback", "u1", out.score, data=dict(out.data))
    assert module_feedback("create_query_hop2", rollout) == (
        "Your queries are used to identify evidence relevant to the claim.\n"
        "**Successful retrieval:** Your query correctly helped retrieve the following evidence: "
        "alpha. \n**Missing evidence:** However, your query could not help retrieve these key "
        "evidence: beta, gamma. \n\nThink about how you can modify your query to make the "
        "connection between the provided summary and the missed evidence relevant to the claim."
    )
    s1 = module_feedback("summarize1", rollout)
    assert "helped retrieve the following evidence: alpha, beta. " in s1
    assert "make the connection to these key evidence: gamma. " in s1
    assert "the following evidence: beta. " in module_feedback("create_query_hop3", rollout)
    passing = Rollout("k", "feedback", "u1", 1.0, data=dict(out.data))
    assert module_feedback("summarize2", passing).startswith("Your summaries are correct")


def test_module_input_and_output() -> None:
    text = module_input("summarize2", {"claim": "c", "context": "s", "passages": ["A | a"]})
    assert (
        text
        == "claim:\nc\n\ncontext:\ns\n\npassages:\n[1] «A | a»\n\nReply with the `summary` only."
    )
    assert clean_output("**Query:** Foo bar", "query") == "Foo bar"
    assert SEED_PROMPTS["create_query_hop3"] == (
        "Given the fields `claim`, `summary_1`, `summary_2`, produce the fields `query`."
    )


def test_bm25_retriever() -> None:
    retriever = BM25Retriever.build(
        [
            "Paris | Paris is the capital of France.",
            "Berlin | Berlin is the capital of Germany.",
            "Paris | Paris is the capital of France.",
            "Banana | A banana is a fruit.",
        ]
    )
    hits = retriever.search("capital city of France", 3)
    assert hits[0].startswith("Paris")
    assert len(hits) == len(set(hits))
    assert retriever.search("capital city of France", 3) is hits


def test_dry_task_is_deterministic() -> None:
    class Ledger:
        def record(self, *args: Any) -> None:
            pass

    sample = Sample("u1", "c", ("A", "B", "C"), "SUPPORTED")
    task = FakeHoverTask(Ledger())  # type: ignore[arg-type]
    a = asyncio.run(task.run(sample, SEED_PROMPTS))
    b = asyncio.run(task.run(sample, SEED_PROMPTS))
    assert a.data == b.data
    assert [len(h) for h in a.data["hops"]] == [7, 7, 10]


def test_retriever_opens_from_the_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "src" / "wiki.abstracts.2017"
    source.mkdir(parents=True)
    rows = [
        {"title": "Paris", "text": ["Paris is the capital", " of France."]},
        {"title": "Berlin", "text": ["Berlin is the capital of Germany."]},
    ]
    (source / "wiki.abstracts.2017.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    with tarfile.open(wiki / "wiki.abstracts.2017.tar.gz", "w:gz") as tar:
        tar.add(source, arcname="wiki.abstracts.2017")
    monkeypatch.setattr(urllib.request, "urlretrieve", None)  # must not download
    built = BM25Retriever.open(wiki)
    assert built.search("capital of France", 1) == ["Paris | Paris is the capital  of France."]
    loaded = BM25Retriever.open(wiki)
    assert loaded.search("capital of Germany", 1) == ["Berlin | Berlin is the capital of Germany."]
    assert sorted(p.name for p in wiki.iterdir()) == [
        "bm25s_retriever",
        "wiki.abstracts.2017.jsonl",
        "wiki.abstracts.2017.tar.gz",
    ]
