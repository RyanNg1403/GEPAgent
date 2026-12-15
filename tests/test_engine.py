import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from gepagent.application.evaluation import evaluate
from gepagent.application.store import RolloutStore
from gepagent.composition import build_run
from gepagent.domain.candidate import mean_score
from gepagent.domain.settings import ComponentSelection
from gepagent.infrastructure.files import RunFolder
from tests.toy import Toy, ToyTask


def run(tmp: Path, variant: str, **overrides: Any) -> tuple[dict[str, Any], Path]:
    bench = Toy(tmp)
    directory = tmp / f"run-{variant}"
    wired = build_run(bench, bench.preset(variant, **overrides), directory, echo=False)
    return asyncio.run(wired.optimizer.run()), directory


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


@pytest.mark.parametrize("variant", ["original", "agentic"])
def test_dry_run_records_a_consistent_run(tmp_path: Path, variant: str) -> None:
    result, directory = run(tmp_path, variant, max_steps=8)
    state = json.loads((directory / "state.json").read_text())
    mutations = jsonl(directory / "mutations.jsonl")
    rollouts = jsonl(directory / "rollouts.jsonl")

    assert result["stopped_by"] == "max_steps"
    assert len(mutations) == state["mutations"] == 8
    assert state["rollouts"] == len(rollouts) == 12 + sum(m["rollouts"] for m in mutations)
    kept = {m["id"] for m in mutations if m["accepted"]}
    assert set(state["pool"]) == {"c0", *kept}
    assert {p.stem for p in (directory / "candidates").glob("*.json")} == {"c0", *kept}
    best = max(state["pool"], key=lambda c: (state["pool"][c]["pareto_mean"], c))
    assert state["pool"][result["picked"]]["pareto_mean"] == state["pool"][best]["pareto_mean"]
    for m in mutations:
        assert set(m["acceptance"]).isdisjoint(m["minibatch"])
        assert len(m["minibatch"]) == 4


def test_agentic_dry_run_writes_memory_and_verdicts(tmp_path: Path) -> None:
    _, directory = run(tmp_path, "agentic", max_steps=4)
    assert "Dry run" in (directory / "MEMORY.md").read_text()
    transcript = jsonl(directory / "mutations" / "m1.jsonl")
    assert any(e["type"] == "verdict" for e in transcript)
    assert any(e.get("name") == "replay" for e in transcript)


def test_runs_are_reproducible(tmp_path: Path) -> None:
    _, first = run(tmp_path / "one", "agentic", max_steps=6)
    _, second = run(tmp_path / "two", "agentic", max_steps=6)
    assert (first / "mutations.jsonl").read_text() == (second / "mutations.jsonl").read_text()


def test_a_child_reuses_rollouts_of_prompts_it_did_not_change(tmp_path: Path) -> None:
    _, directory = run(tmp_path, "original", max_steps=8)
    pareto = [r for r in jsonl(directory / "rollouts.jsonl") if r["purpose"] == "pareto"]
    accepted = sum(m["accepted"] for m in jsonl(directory / "mutations.jsonl"))
    assert len(pareto) == 12 + 6 * accepted  # a child rescored only the 6 instances it changes


def test_the_rollout_budget_stops_the_run(tmp_path: Path) -> None:
    result, directory = run(tmp_path, "original", rollout_budget=60)
    state = json.loads((directory / "state.json").read_text())
    assert result["stopped_by"] == "rollout_budget"
    assert state["rollouts"] >= 60


def test_saved_settings_win_on_resume(tmp_path: Path) -> None:
    bench = Toy(tmp_path)
    directory = tmp_path / "run"
    build_run(bench, bench.preset("original", max_steps=2), directory, echo=False)
    wired = build_run(bench, bench.preset("original", max_steps=9), directory, echo=False)
    assert wired.optimizer.settings.max_steps == 2


def test_evaluate_reports_the_gain_with_an_interval(tmp_path: Path) -> None:
    bench = Toy(tmp_path)
    folder = RunFolder(tmp_path / "test")
    store = RolloutStore(ToyTask(), folder.rollout_log(), bench.prompts_used, workers=4, attempts=1)
    picks = {"other": {"a": "Answer A well.", "b": "Answer B well."}}
    result = asyncio.run(evaluate(bench, store, bench.load_split("test"), picks, 7))
    gain = result["other"]["gain"]
    low, high = result["other"]["gain_95"]
    assert low <= gain <= high
    assert gain == pytest.approx(result["other"]["mean"] - result["c0"]["mean"])
    assert result["c0"]["scored"] == 30
    again = asyncio.run(evaluate(bench, store, bench.load_split("test"), picks, 7))
    assert again == result  # the kept rollouts are reused, the bootstrap is seeded
    assert mean_score({}) == float("-inf")


def test_agentic_defaults_to_multi_component_and_allows_round_robin(tmp_path: Path) -> None:
    _, multi_dir = run(tmp_path / "multi", "agentic", max_steps=4)
    multi_muts = jsonl(multi_dir / "mutations.jsonl")
    assert all(m["components"] == ["a", "b"] for m in multi_muts)
    assert all(set(m["prompts"]) == {"a", "b"} for m in multi_muts)
    assert all(set(m["acceptance"]).isdisjoint(m["minibatch"]) for m in multi_muts)

    _, rr_dir = run(
        tmp_path / "rr",
        "agentic",
        max_steps=4,
        component_selection=ComponentSelection.ROUND_ROBIN,
    )
    rr_muts = jsonl(rr_dir / "mutations.jsonl")
    assert all(len(m["components"]) == 1 for m in rr_muts)
    assert rr_muts[0]["component"] == "a"
