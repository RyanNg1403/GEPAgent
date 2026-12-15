"""Summarise GEPAgent runs as one JSON object; ``dashboard.py`` pipes this into python3.

Usage: python3 dashboard_collector.py <runs> <logs> <run,run,...> [benchmark] [results]
"""

import contextlib
import datetime
import json
import math
import pathlib
import statistics
import subprocess
import sys
from typing import Any

BENCH_CONFIG: dict[str, dict[str, Any]] = {
    "hover": {
        "title": "HoVer",
        "rollout_kind": "hover-summarize1",
        "reflection_kind": "hover-reflection",
        "modules": ["summarize1", "create_query_hop2", "summarize2", "create_query_hop3"],
        "rejected_rollouts": 120,
    },
    "tutorbench": {
        "title": "TutorBench",
        "rollout_kind": "tutorbench-tutor",
        "reflection_kind": "tutorbench-reflection",
        "modules": [
            "USE_CASE_1/text",
            "USE_CASE_1/image",
            "USE_CASE_2/text",
            "USE_CASE_2/image",
            "USE_CASE_3/text",
            "USE_CASE_3/image",
        ],
        "rejected_rollouts": 80,
    },
    "ifbench": {
        "title": "IFBench",
        "rollout_kind": "ifbench-respond",
        "reflection_kind": "ifbench-reflection",
        "modules": ["system_prompt", "instruction_checklist"],
        "rejected_rollouts": 80,
    },
}

BENCH = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] in BENCH_CONFIG else "hover"
CFG = BENCH_CONFIG[BENCH]
ROLLOUT_KIND: str = CFG["rollout_kind"]
REFLECTION_KIND: str = CFG["reflection_kind"]
MODULES: list[str] = CFG["modules"]
REJECTED_ROLLOUTS: int = CFG["rejected_rollouts"]
ICT = datetime.timedelta(hours=7)
NOW = datetime.datetime.now(datetime.UTC)


def read_json(p: pathlib.Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def read_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out


def spend_curve(
    rows: list[dict[str, Any]], step: int = 25
) -> tuple[list[dict[str, Any]], float, float, int]:
    """Cumulative total and reflection spend per rollout (one ``summarize1`` row each)."""
    points, total, reflection, rollouts, emit = [], 0.0, 0.0, 0, 0
    for row in rows:
        usd = float(row.get("usd") or 0)
        total += usd
        if row.get("kind") == REFLECTION_KIND:
            reflection += usd
        elif row.get("kind") == ROLLOUT_KIND:
            rollouts += 1
            if rollouts >= emit:
                points.append({"r": rollouts, "tot": round(total, 4), "ref": round(reflection, 4)})
                emit = rollouts + step
    points.append({"r": rollouts, "tot": round(total, 4), "ref": round(reflection, 4)})
    return points, total, reflection, rollouts


def trace(p: pathlib.Path) -> dict[str, Any]:
    turns = calls = 0
    phase, memory = "reflecting", False
    for event in read_jsonl(p):
        kind, name = event.get("type"), event.get("name")
        if kind == "response":
            turns += 1
        elif kind == "tool":
            calls += 1
            memory = memory or name == "edit_memory"
            if name == "submit":
                phase = "scoring child"
        elif kind == "verdict":
            phase = "updating memory"
        elif kind == "memory_tool":
            memory = memory or name == "edit_memory"
    return {"turns": turns, "tool_calls": calls, "phase": phase, "memory_edited": memory}


def t_critical(df: int, alpha: float) -> float:
    """One-sided Student t quantile by bisection on a Simpson-integrated density."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def pdf(x: float) -> float:
        return c * math.pow(1 + x * x / df, -(df + 1) / 2)

    def tail(t: float, n: int = 400) -> float:
        h = t / n
        acc = pdf(0) + pdf(t) + sum((4 if i % 2 else 2) * pdf(i * h) for i in range(1, n))
        return 0.5 - acc * h / 3

    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) > alpha else (lo, mid)
    return (lo + hi) / 2


def needed(m: dict[str, Any], settings: dict[str, Any]) -> float | None:
    """Smallest mean paired gain that would have been accepted (minibatch if no acceptance set)."""
    ids = m.get("acceptance") or []
    parent, child = m.get("parent_acceptance") or {}, m.get("child_acceptance") or {}
    if not ids:
        ids, parent, child = (
            m.get("minibatch") or [],
            m.get("parent_scores") or {},
            m.get("child_scores") or {},
        )
    gains = [child[k] - parent[k] for k in ids if k in parent and k in child]
    if not gains:
        return None
    if settings.get("acceptance") != "t_test" or len(gains) < 2:
        return float(settings.get("acceptance_margin") or 0.0)
    mean = sum(gains) / len(gains)
    var = sum((g - mean) ** 2 for g in gains) / (len(gains) - 1)
    if var == 0:
        return None
    return t_critical(len(gains) - 1, settings.get("acceptance_alpha", 0.05)) * math.sqrt(
        var / len(gains)
    )


def processes() -> list[str]:
    try:
        out = subprocess.check_output(["ps", "-eo", "args"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [
        line.strip()
        for line in out.splitlines()
        if ("gepagent" in line or "eval_ablation" in line) and "dashboard_collector" not in line
    ]


def status_of(name: str, state: dict[str, Any], running: list[str]) -> str:
    for line in running:
        toks = line.split()
        if "eval_ablation" in line and BENCH in toks and name.endswith("-v2") and "v2" in line:
            return "scoring_dtest"
        if "gepagent" in line and "test" in toks and BENCH in toks and name in toks:
            return "scoring_dtest"
        if "gepagent" in line and "run" in toks and BENCH in toks and "--name" in toks:
            idx = toks.index("--name")
            if idx + 1 < len(toks) and toks[idx + 1] == name:
                return "running"
    return "finished" if state.get("final") else "stopped"


def mutation_rows(folder: pathlib.Path, state: dict[str, Any], start: int) -> list[dict[str, Any]]:
    settings = state.get("settings") or {}
    agent = (settings.get("reflection") or {}).get("kind") == "agent"
    pool = state.get("pool") or {}
    rows, at = [], start
    for m in read_jsonl(folder / "mutations.jsonl"):
        at += int(m.get("rollouts") or 0)
        mid = m.get("id", "")
        tr = trace(folder / "mutations" / f"{mid}.jsonl")
        need = needed(m, settings)
        candidate = (pool.get(mid) or {}).get("pareto_mean")
        comps = m.get("components") or ([m["component"]] if m.get("component") else [])
        rows.append(
            {
                "id": mid,
                "parent_id": m.get("parent_id"),
                "component": ", ".join(comps),
                "components": comps,
                "accepted": bool(m.get("accepted")),
                "outcome": m.get("outcome"),
                "delta": None if m.get("delta") is None else round(m["delta"], 4),
                "needed": None if need is None else round(need, 4),
                "cand_pareto": None if candidate is None else round(candidate, 4),
                "best_pareto": m.get("best_pareto_mean"),
                "rollouts": int(m.get("rollouts") or 0),
                "at": at,
                "usd": round(float(m.get("usd") or 0), 4),
                "turns": tr["turns"] if agent else None,
                "tool_calls": m.get("tool_calls"),
                "memory_edited": tr["memory_edited"],
                "reason": m.get("reason") or "",
            }
        )
    return rows


def reflection_stats(rows: list[dict[str, Any]], reflection: dict[str, Any]) -> dict[str, Any]:
    agent = reflection.get("kind") == "agent"
    cap_turns = int(reflection.get("max_turns") or 0)
    cap_calls = int(reflection.get("tool_call_budget") or 0)
    stats: dict[str, Any] = {
        "n": len(rows),
        "agent": agent,
        "cap_turns": cap_turns,
        "cap_calls": cap_calls,
    }
    if not rows:
        return stats
    n = len(rows)
    turns = [r["turns"] or 1 for r in rows]
    calls = [r["tool_calls"] or 0 for r in rows]
    hits = sum(
        1 for t, c in zip(turns, calls, strict=True) if agent and (t >= cap_turns or c >= cap_calls)
    )
    stats.update(
        {
            "usd_mean": round(sum(r["usd"] for r in rows) / n, 4),
            "turns_mean": round(sum(turns) / n, 2),
            "calls_mean": round(sum(calls) / n, 2),
            "cap_hits": hits,
            "memory_edits": sum(1 for r in rows if r["memory_edited"]),
            "accept_rate": round(sum(1 for r in rows if r["accepted"]) / n, 3),
        }
    )
    return stats


def by_module(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for module in MODULES:
        mine = [r for r in rows if module in (r.get("components") or [r.get("component")])]
        deltas = [r["delta"] for r in mine if r["delta"] is not None]
        out[module] = {
            "n": len(mine),
            "accepted": sum(1 for r in mine if r["accepted"]),
            "delta_mean": round(sum(deltas) / len(deltas), 4) if deltas else None,
        }
    return out


def ict(minutes: float) -> str:
    return (NOW + ICT + datetime.timedelta(minutes=minutes)).strftime("%H:%M")


def eta(run: dict[str, Any], state_rollouts: int, rate: float) -> dict[str, Any]:
    """Earliest stop: every remaining stall slot is a typical rejection; latest: the rollout or
    USD budget, whichever the current pace reaches first."""
    live, total = run["rollouts"], run["spend_tot"]
    stop_at = run["budget"]
    if run["usd_cap"] and total > 0:
        stop_at = min(stop_at, int(live * run["usd_cap"] / total))
    rejected = [r["rollouts"] for r in run["mutations"] if not r["accepted"]] or [REJECTED_ROLLOUTS]
    early = state_rollouts + (run["stall_limit"] - run["stall"]) * statistics.median(rejected)
    early = min(stop_at, max(live, early))
    return {
        "early": ict((early - live) / rate),
        "late": ict((stop_at - live) / rate),
        "rate": round(rate, 1),
    }


def run_summary(
    base: pathlib.Path,
    results_base: pathlib.Path | None,
    logs: pathlib.Path | None,
    name: str,
    running: list[str],
) -> dict[str, Any]:
    folder = base / name
    if not folder.exists() and results_base is not None and (results_base / name).exists():
        folder = results_base / name
    state = read_json(folder / "state.json") or {}
    settings = state.get("settings") or {}
    spend = read_jsonl(folder / "spend.jsonl")
    curve, total, reflection, spend_rollouts = spend_curve(spend)
    if not spend:
        spend_summary = read_json(folder / "spend.json") or {}
        if isinstance(spend_summary.get("all"), dict):
            total = float(spend_summary["all"].get("usd") or 0)
        if isinstance(spend_summary.get("reflection"), dict):
            reflection = float(spend_summary["reflection"].get("usd") or 0)
        curve = []
    pool = {k: v for k, v in (state.get("pool") or {}).items() if isinstance(v, dict)}
    seed = pool.get("c0", {})
    start = int(seed.get("pareto_samples") or 0)
    best_id = max(pool, key=lambda k: pool[k].get("pareto_mean", 0)) if pool else None
    rows = mutation_rows(folder, state, start)

    pareto = (
        [{"r": start, "best": round(seed["pareto_mean"], 4), "id": "c0"}]
        if "pareto_mean" in seed
        else []
    )
    pareto += [
        {"r": r["at"], "best": round(r["best_pareto"], 4), "id": r["id"]}
        for r in rows
        if r["best_pareto"] is not None
    ]

    done = {r["id"] for r in rows}
    traces = sorted((folder / "mutations").glob("m*.jsonl"), key=lambda p: int(p.stem[1:] or 0))
    active = (
        {"id": traces[-1].stem, **trace(traces[-1])}
        if traces and traces[-1].stem not in done
        else None
    )

    state_rollouts = int(state.get("rollouts") or 0)
    run: dict[str, Any] = {
        "name": name,
        "exists": folder.exists(),
        "status": status_of(name, state, running),
        "rollouts": max(state_rollouts, spend_rollouts),
        "budget": int(settings.get("rollout_budget") or 0),
        "usd_cap": float(settings.get("usd_budget") or 0),
        "mutations_done": int(state.get("mutations") or 0),
        "accepted": int(state.get("accepted") or 0),
        "stall": int(state.get("stall") or 0),
        "stall_limit": int(settings.get("stall_limit") or 10),
        "final": state.get("final"),
        "c0_pareto": seed.get("pareto_mean"),
        "best_pareto": pool[best_id]["pareto_mean"] if best_id else None,
        "best_id": best_id,
        "spend_tot": round(total, 4),
        "spend_ref": round(reflection, 4),
        "spend_curve": curve,
        "pareto_curve": pareto,
        "mutations": rows,
        "active": active,
        "refl": reflection_stats(rows, settings.get("reflection") or {}),
        "modules": by_module(rows),
        "elapsed_min": None,
        "eta": None,
        "logs": {},
    }
    if spend:
        t0 = datetime.datetime.fromisoformat(spend[0]["at"])
        t1 = NOW if run["status"] == "running" else datetime.datetime.fromisoformat(spend[-1]["at"])
        elapsed = max(0.1, (t1 - t0).total_seconds() / 60)
        run["elapsed_min"] = round(elapsed, 1)
        if run["status"] == "running" and run["rollouts"]:
            run["eta"] = eta(run, state_rollouts, run["rollouts"] / elapsed)
    if logs:
        candidates = [logs / f"{name}.log", logs / f"{name}.out"]
        if name.endswith("-v2"):
            candidates.append(logs / f"{BENCH}-v2.log")
        elif name == "agentic-multi":
            candidates.append(logs / f"{BENCH}.log")
        for p in candidates:
            if p.exists():
                run["logs"][p.name] = "\n".join(p.read_text(errors="replace").splitlines()[-30:])
    return run


def main() -> None:
    base = pathlib.Path(sys.argv[1])
    logs = pathlib.Path(sys.argv[2]) if sys.argv[2] else None
    names = sys.argv[3].split(",")
    results_base = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    running = processes()
    runs = {name: run_summary(base, results_base, logs, name, running) for name in names}
    test: dict[str, Any] = {}
    for candidate_test in (
        results_base / "test.json" if results_base else None,
        base / "test-ablation" / "test-ablation.json",
        base / "test-ablation-v2" / "test-ablation-v2.json",
    ):
        if candidate_test and (t := read_json(candidate_test)):
            for k, v in t.items():
                if k == "paired":
                    continue
                alias = {
                    "agentic_rr": "agentic",
                    "agentic_multi": "agentic-multi",
                    "agentic_multi_v1": "agentic-multi",
                    "agentic_multi_v2": "agentic-multi-v2",
                }.get(k, k)
                test[alias] = v
    test_spend = sum(
        float(r.get("usd") or 0)
        for p in (
            base / "test-ablation-v2" / "test-spend.jsonl",
            *(base / n / "test-spend.jsonl" for n in names),
        )
        for r in read_jsonl(p)
    )
    print(
        json.dumps(
            {
                "benchmark": BENCH,
                "title": CFG["title"],
                "fetched_at_ict": (NOW + ICT).strftime("%H:%M:%S"),
                "names": names,
                "modules": MODULES,
                "runs": runs,
                "test": test or None,
                "test_spend": round(test_spend, 4),
            }
        )
    )


main()
