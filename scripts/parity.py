"""Replay a saved run of the first implementation through GEPAgent and compare.

The replay feeds the engine the run's own recorded results: every rollout comes from the saved
``rollouts.jsonl`` (looked up by the same key the engine computes, so a different minibatch,
acceptance minibatch or prompt shows up as a missing rollout), and every reflection call returns
the saved model output from ``mutations/<id>.jsonl``. The engine itself runs unchanged: parent
selection, minibatch sampling, the tools, budget notices, the verdict, memory edits, acceptance,
stopping and the final pick. The script then compares

- every mutation record (parent, component, minibatches, scores, decision, cost, rollouts),
- every transcript entry (the first messages, each tool result, the verdict, memory edits),
- the final state (pool, stop reason, pick) and ``MEMORY.md``,

and checks that the saved settings map to the benchmark's preset.

    uv run python scripts/parity.py run tutorbench agentic <saved run folder>
    uv run python scripts/parity.py test tutorbench <folder with test rollouts> <test.json>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import sys
from collections import defaultdict, deque
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn

from gepagent.adapters import benchmark as make_benchmark
from gepagent.application.evaluation import evaluate
from gepagent.application.optimizer import Optimizer
from gepagent.application.ports import Benchmark, Instance, Rollout
from gepagent.application.store import RolloutStore, digest
from gepagent.composition import acceptance_rule, reflector, sampler, stop_rule
from gepagent.domain.memory import Memory
from gepagent.domain.selection import ParetoSelector
from gepagent.domain.settings import Acceptance, Settings, Variant
from gepagent.infrastructure.files import RunFolder

SEED = 20261210  # the bootstrap seed of the saved D_test results
LEGACY_VARIANTS = {"adjusted": Variant.AGENTIC, "original": Variant.ORIGINAL}
ROW_FIELDS = {"key", "purpose", "sample", "arr", "score", "usd", "error", "attempt"}


def lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


# Settings ------------------------------------------------------------------------------------


def legacy_settings(raw: Mapping[str, Any], benchmark: str) -> dict[str, Any]:
    """The saved settings in GEPAgent's names."""

    if "acceptance_minibatch" in raw:
        held = raw["acceptance_minibatch"]
    else:
        held = 20 if raw.get("separate_acceptance") else 0
    margin = raw["acceptance_margin"]
    out = {
        "variant": LEGACY_VARIANTS[raw["variant"]],
        "seed": raw["seed"],
        "minibatch": raw["minibatch"],
        "acceptance_minibatch": held,
        "acceptance": Acceptance.T_TEST if margin is None else Acceptance.STRICT,
        "epsilon_dominance": raw["epsilon_dominance"]
        if "epsilon_dominance" in raw
        else raw["tie_margin"],
        "best_mean_probability": raw["best_mean_probability"]
        if "best_mean_probability" in raw
        else raw["epsilon"],
        "top_n": raw["top_n"],
        "rollout_budget": raw["rollout_budget"],
        "stall_limit": raw["stall_limit"],
        "memory": raw["memory"],
        "max_steps": raw["max_steps"],
        "pareto_limit": raw["pareto_limit"],
        "usd_budget": raw.get("budget_usd"),
    }
    if margin not in (None, 0.0):
        raise ValueError(f"{benchmark}: a margin of {margin} has no preset")
    return out


def check_settings(settings: Settings, raw: Mapping[str, Any], benchmark: str) -> list[str]:
    problems = []
    for name, value in legacy_settings(raw, benchmark).items():
        ours = getattr(settings, name)
        if ours != value:
            problems.append(f"settings.{name}: saved {value!r}, preset {ours!r}")
    return problems


# Replayed rollouts ---------------------------------------------------------------------------


def to_rollout(row: Mapping[str, Any]) -> Rollout:
    score = row.get("arr", row.get("score"))
    return Rollout(
        key=row["key"],
        purpose=row["purpose"],
        instance=row["sample"],
        score=None if score is None else float(score),
        usd=str(row.get("usd") or "0"),
        error=row.get("error"),
        attempt=row.get("attempt"),
        data={k: v for k, v in row.items() if k not in ROW_FIELDS},
    )


class ParityError(RuntimeError):
    pass


def score_of(row: Mapping[str, Any]) -> Any:
    return row.get("arr", row.get("score"))


def quoted_in(reply: str, text: str) -> bool:
    head = reply[:300]
    return any(json.dumps(head, ensure_ascii=a)[1:-1] in text for a in (False, True))


def order_copies(rows: list[dict[str, Any]], saved_run: Path) -> list[dict[str, Any]]:
    """Put the copy that counted last among rollouts saved twice under one key.

    A minibatch that spans two shuffle passes can hold an instance twice; both copies run at
    once and the one that finishes last is the one the mutation keeps. The saved files do not
    record which finished last, so the kept copy is the one whose score the saved mutation shows
    (and, when both copies scored the same, whose reply its transcript quotes). The engine pops
    copies in batch order, so the last one popped is the one it keeps.
    """

    groups: dict[str, list[int]] = defaultdict(list)
    for n, row in enumerate(rows):
        groups[row["key"]].append(n)
    records = {m["id"]: m for m in lines(saved_run / "mutations.jsonl")}
    order = list(range(len(rows)))
    for key, places in groups.items():
        if len(places) < 2:
            continue
        purpose, instance = key.split("|")[:2]
        mutation = records.get(purpose.split(":")[1]) if ":" in purpose else None
        if mutation is None:
            continue
        child = mutation.get("prompt") and digest(mutation["prompt"]) in key.split("|")[2:]
        names = (
            ("child_scores", "child_acceptance")
            if child
            else ("parent_scores", "parent_acceptance")
        )
        shown = {round(float(mutation[n][instance]), 12) for n in names if instance in mutation[n]}
        copies = [n for n in places if round(float(score_of(rows[n]) or 0), 12) in shown]
        if len(copies) > 1:
            text = (saved_run / "mutations" / f"{mutation['id']}.jsonl").read_text()
            quoted = [n for n in copies if quoted_in(str(rows[n].get("reply", "")), text)]
            copies = quoted or copies
        if copies:
            kept = copies[-1]
            rest = [n for n in places if n != kept]
            for slot, n in zip(places, [*rest, kept], strict=True):
                order[slot] = n
    return [rows[n] for n in order]


class ReplayStore[I: Instance](RolloutStore[I]):
    """The saved rollouts, handed out by key in the order they were written."""

    def __init__(self, rows: list[dict[str, Any]], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.saved: dict[str, deque[Rollout]] = defaultdict(deque)
        for row in rows:
            self.saved[row["key"]].append(to_rollout(row))

    async def _execute(self, purpose: str, instance: I, prompts: Mapping[str, str]) -> Rollout:
        await asyncio.sleep(0)  # a real task waits on the network: let the batch start together
        key = self.key(purpose, instance, prompts)
        queue = self.saved.get(key)
        if not queue:
            raise ParityError(f"no saved rollout for {key}")
        return queue.popleft()

    def left(self) -> int:
        return sum(len(q) for q in self.saved.values())


# Replayed model calls ------------------------------------------------------------------------


class Item:
    def __init__(self, raw: Mapping[str, Any]) -> None:
        self.raw = dict(raw)
        self.type = raw.get("type")
        self.name = raw.get("name")
        self.arguments = raw.get("arguments")
        self.call_id = raw.get("call_id")

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return dict(self.raw)


class Response:
    def __init__(self, output: list[Mapping[str, Any]], output_text: str = "") -> None:
        self.output = [Item(x) for x in output]
        self.output_text = output_text


class ReplayGateway:
    """Each mutation's saved model outputs, in order."""

    def __init__(self, run: Path, mutations: list[dict[str, Any]]) -> None:
        self.queues: dict[str, deque[tuple[Response, Decimal]]] = {}
        for record in mutations:
            mid = record["id"]
            entries = lines(run / "mutations" / f"{mid}.jsonl")
            queue: deque[tuple[Response, Decimal]] = deque()
            oneshot = [e for e in entries if e["type"] == "response" and "output_text" in e]
            if oneshot:  # one call or more; the transcript keeps only the mutation's total cost
                for n, e in enumerate(oneshot):
                    usd = Decimal(record["usd"]) if n == 0 else Decimal(0)
                    queue.append((Response([], e["output_text"]), usd))
            else:
                for e in entries:
                    if e["type"] in ("response", "memory_response"):
                        queue.append((Response(e["output"]), Decimal(e["usd"])))
            self.queues[mid] = queue

    async def create(
        self, request: Mapping[str, Any], *, kind: str, detail: Mapping[str, Any]
    ) -> tuple[Any, Decimal]:
        queue = self.queues.get(detail["mutation"])
        if not queue:
            raise ParityError(f"{detail['mutation']}: the engine made a model call the run did not")
        return queue.popleft()

    async def aclose(self) -> None:
        return None

    def left(self) -> dict[str, int]:
        return {k: len(q) for k, q in self.queues.items() if q}


# Comparison ----------------------------------------------------------------------------------


def same(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def compare_mutations(saved: list[dict[str, Any]], ours: list[dict[str, Any]]) -> list[str]:
    problems = []
    if len(saved) != len(ours):
        problems.append(f"mutations: saved {len(saved)}, replay {len(ours)}")
    for old, new in zip(saved, ours, strict=False):
        for name, value in old.items():
            mine = new.get(name)
            if name == "usd":
                equal = Decimal(str(value)) == Decimal(str(mine))
            else:
                equal = same(value, mine)
            if not equal:
                problems.append(
                    f"{old['id']}.{name}: saved {str(value)[:120]!r}, replay {str(mine)[:120]!r}"
                )
    return problems


def compare_transcripts(saved_run: Path, replay_run: Path, ids: list[str]) -> list[str]:
    problems = []
    for mid in ids:
        old = lines(saved_run / "mutations" / f"{mid}.jsonl")
        new = lines(replay_run / "mutations" / f"{mid}.jsonl")
        if len(old) != len(new):
            problems.append(f"{mid} transcript: saved {len(old)} entries, replay {len(new)}")
        for n, (a, b) in enumerate(zip(old, new, strict=False)):
            if not same(a, b):
                kind = a.get("type")
                diff = first_difference(
                    json.dumps(a, ensure_ascii=False), json.dumps(b, ensure_ascii=False)
                )
                problems.append(f"{mid} transcript entry {n} ({kind}) differs: {diff}")
                break
    return problems


def first_difference(a: str, b: str) -> str:
    at = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )
    return (
        f"at {at}: saved {a[max(0, at - 60) : at + 60]!r} / replay {b[max(0, at - 60) : at + 60]!r}"
    )


def compare_state(saved: Mapping[str, Any], ours: Mapping[str, Any]) -> list[str]:
    problems = []
    for name in ("rollouts", "mutations", "accepted", "stall", "pool", "final"):
        mine = ours[name]
        if name == "final" and mine:  # the first implementation's IFBench state had fewer fields
            mine = {
                **mine,
                "final": [
                    {k: f[k] for k in s}
                    for f, s in zip(mine["final"], saved[name]["final"], strict=False)
                ],
            }
        if not same(saved[name], mine):
            problems.append(
                f"state.{name}: saved {str(saved[name])[:300]}, replay {str(mine)[:300]}"
            )
    return problems


# The replay ----------------------------------------------------------------------------------


async def replay(name: str, variant: str, saved_run: Path, out: Path) -> list[str]:
    bench: Benchmark[Any] = make_benchmark(name)
    settings = bench.preset(variant)
    raw = json.loads((saved_run / "settings.json").read_text())
    problems = check_settings(settings, raw, name)

    folder = RunFolder(out)
    folder.save_settings(bench.name, settings)
    saved_mutations = lines(saved_run / "mutations.jsonl")
    rows = order_copies(
        [r for r in lines(saved_run / "rollouts.jsonl") if r["purpose"] != "test"], saved_run
    )
    gateway = ReplayGateway(saved_run, saved_mutations)
    store: ReplayStore[Any] = ReplayStore(
        rows,
        bench.task(None, settings, folder.ledger()),
        folder.rollout_log(),
        bench.prompts_used,
        workers=settings.workers,
        attempts=settings.rollout_attempts,
    )
    feedback, pareto = bench.load_split("feedback"), bench.load_split("pareto")
    memory = Memory(folder.memory_store(), settings.memory_characters) if settings.memory else None
    optimizer = Optimizer(
        benchmark=bench,
        settings=settings,
        repository=folder,
        store=store,
        reflector=reflector(settings, gateway),
        selector=ParetoSelector(
            settings.epsilon_dominance, settings.best_mean_probability, settings.top_n
        ),
        sampler=sampler(bench, settings, feedback),
        acceptance=acceptance_rule(settings),
        stop=stop_rule(settings),
        feedback=feedback,
        pareto=pareto,
        memory=memory,
        echo=False,
    )
    try:
        await optimizer.run()
    except ParityError as failure:
        problems.append(f"replay stopped: {failure}")

    ours = lines(out / "mutations.jsonl")
    problems += compare_mutations(saved_mutations, ours)
    problems += compare_transcripts(saved_run, out, [m["id"] for m in saved_mutations])
    if (out / "state.json").exists():
        problems += compare_state(
            json.loads((saved_run / "state.json").read_text()),
            json.loads((out / "state.json").read_text()),
        )
    if store.left():
        problems.append(f"{store.left()} saved rollouts were never asked for")
    if gateway.left():
        problems.append(f"saved model calls never made: {gateway.left()}")
    saved_md = saved_run / "MEMORY.md"
    if saved_md.exists() and saved_md.read_text() != (out / "MEMORY.md").read_text():
        problems.append("MEMORY.md differs")
    return problems


def replay_test(name: str, folder: Path, saved: Path, out: Path) -> list[str]:
    """Score the saved D_test picks again from the saved test rollouts and compare."""

    bench: Benchmark[Any] = make_benchmark(name)
    expected = json.loads(saved.read_text())
    picks: dict[str, dict[str, str]] = {}
    for label in expected:
        if label == "c0":
            continue
        run, cid = label.split(":")
        raw = json.loads((folder.parent / run / "candidates" / f"{cid}.json").read_text())
        picks[label] = dict(raw["prompts"])
    last: dict[str, dict[str, Any]] = {}  # each key's last kept rollout, as a resumed test used
    for row in lines(folder / "rollouts.jsonl"):
        if row["purpose"] == "test" and (score_of(row) is not None or row["key"] not in last):
            last[row["key"]] = row
    settings = Settings(task=bench.default_task_settings(), dry=True)
    store: ReplayStore[Any] = ReplayStore(
        list(last.values()),
        bench.task(None, settings, RunFolder(out).ledger()),
        RunFolder(out).rollout_log(),
        bench.prompts_used,
        workers=1,
        attempts=1,
    )
    try:
        result = asyncio.run(evaluate(bench, store, bench.load_split("test"), picks, SEED))
    except ParityError as failure:
        return [f"test replay stopped: {failure}"]
    problems = []
    for label, values in expected.items():
        mine = result.get(label, {})
        for key, value in values.items():
            if not same(value, mine.get(key)):
                problems.append(f"test {label}.{key}: saved {value}, replay {mine.get(key)}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="replay a saved run")
    run.add_argument("benchmark")
    run.add_argument("variant", choices=[v.value for v in Variant])
    run.add_argument("saved_run", type=Path)
    run.add_argument("--out", type=Path, help="the replay's run folder")
    test = commands.add_parser("test", help="score a saved D_test again from its rollouts")
    test.add_argument("benchmark")
    test.add_argument("folder", type=Path, help="the run folder that holds the test rollouts")
    test.add_argument("saved", type=Path, help="the saved D_test result")
    test.add_argument("--out", type=Path, help="a scratch folder")
    args = parser.parse_args()
    if args.command == "test":
        out = args.out or Path("runs") / "parity" / "test"
        if out.exists():
            shutil.rmtree(out)
        problems = replay_test(args.benchmark, args.folder, args.saved, out)
        print(f"{args.saved.name}: D_test of {len(json.loads(args.saved.read_text()))} prompts")
        report(problems)
    out = args.out or Path("runs") / "parity" / args.saved_run.name
    if out.exists():
        shutil.rmtree(out)
    problems = asyncio.run(replay(args.benchmark, args.variant, args.saved_run, out))
    state = json.loads((out / "state.json").read_text()) if (out / "state.json").exists() else {}
    final = state.get("final") or {}
    print(
        f"{args.saved_run.name}: {state.get('mutations')} mutations, "
        f"{state.get('rollouts')} rollouts, stopped by {final.get('stopped_by')}, "
        f"picked {final.get('picked')}"
    )
    report(problems)


def report(problems: list[str]) -> NoReturn:
    for problem in problems:
        print(f"  DIFF {problem}")
    print("  same" if not problems else f"  {len(problems)} differences")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
