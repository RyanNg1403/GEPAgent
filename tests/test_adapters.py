"""The adapters pin the settings of the reported runs, and their texts follow the settings."""

from dataclasses import replace

import pytest

from gepagent.adapters import benchmark
from gepagent.adapters.hover.benchmark import Hover
from gepagent.adapters.ifbench.benchmark import IFBench
from gepagent.adapters.tutorbench.benchmark import TutorBench
from gepagent.domain.settings import Acceptance, ComponentSelection, MinibatchStream, ReflectorKind


def test_registry() -> None:
    assert isinstance(benchmark("tutorbench"), TutorBench)
    assert isinstance(benchmark("ifbench"), IFBench)
    assert isinstance(benchmark("hover"), Hover)
    with pytest.raises(KeyError):
        benchmark("nope")


def test_tutorbench_presets() -> None:
    original, agentic = TutorBench().preset("original"), TutorBench().preset("agentic")
    for s in (original, agentic):
        assert (s.seed, s.minibatch, s.rollout_budget, s.workers) == (20261210, 20, 5000, 12)
        assert s.usd_budget is None
    assert original.component_selection is ComponentSelection.ROUND_ROBIN
    assert original.minibatch_stream is MinibatchStream.PER_COMPONENT
    assert not original.distinct_sampling
    assert original.acceptance is Acceptance.STRICT
    assert original.reflection.kind is ReflectorKind.ONESHOT
    assert agentic.component_selection is ComponentSelection.MULTI
    assert agentic.minibatch_stream is MinibatchStream.SHARED
    assert agentic.distinct_sampling
    assert agentic.acceptance is Acceptance.T_TEST
    assert (
        agentic.acceptance_minibatch,
        agentic.epsilon_dominance,
        agentic.best_mean_probability,
    ) == (
        20,
        0.09,
        0.2,
    )
    assert (agentic.stall_limit, agentic.memory) == (10, True)
    r = agentic.reflection
    assert (r.tool_call_budget, r.max_turns, r.max_read_batch, r.budget_notices) == (
        10,
        10,
        5,
        True,
    )


def test_ifbench_presets() -> None:
    original, agentic = IFBench().preset("original"), IFBench().preset("agentic")
    for s in (original, agentic):
        assert (s.seed, s.minibatch, s.rollout_budget, s.workers) == (20261210, 20, 3600, 16)
        assert s.minibatch_stream is MinibatchStream.SHARED
        assert s.usd_budget == 30.0
    assert original.component_selection is ComponentSelection.ROUND_ROBIN
    assert agentic.component_selection is ComponentSelection.MULTI
    assert agentic.distinct_sampling
    assert (
        agentic.acceptance_minibatch,
        agentic.epsilon_dominance,
        agentic.best_mean_probability,
    ) == (
        40,
        0.0,
        0.2,
    )
    assert (agentic.stall_limit, agentic.memory) == (10, True)
    r = agentic.reflection
    assert (r.tool_call_budget, r.max_turns, r.max_read_batch, r.budget_notices) == (
        10,
        10,
        5,
        True,
    )


def test_hover_presets() -> None:
    original, agentic = Hover().preset("original"), Hover().preset("agentic")
    for s in (original, agentic):
        assert (s.seed, s.minibatch, s.rollout_budget, s.workers) == (20261210, 20, 7000, 16)
        assert s.minibatch_stream is MinibatchStream.SHARED
        assert s.usd_budget == 50.0
        assert s.task["model"] == "gpt-6-luna"
        assert s.task["effort"] == "medium"
    assert original.component_selection is ComponentSelection.ROUND_ROBIN
    assert agentic.component_selection is ComponentSelection.MULTI
    assert agentic.distinct_sampling
    assert original.acceptance is Acceptance.STRICT
    assert original.reflection.kind is ReflectorKind.ONESHOT
    assert (
        agentic.acceptance_minibatch,
        agentic.epsilon_dominance,
        agentic.best_mean_probability,
    ) == (
        40,
        0.0,
        0.2,
    )
    assert (agentic.stall_limit, agentic.memory) == (10, True)
    r = agentic.reflection
    assert (r.tool_call_budget, r.max_turns, r.max_read_batch, r.budget_notices) == (
        10,
        10,
        5,
        True,
    )


def test_overrides_reach_the_preset() -> None:
    assert TutorBench().preset("agentic", minibatch=8).minibatch == 8


@pytest.mark.parametrize("bench", [TutorBench(), IFBench(), Hover()])
def test_instructions_follow_the_settings(bench: TutorBench | IFBench | Hover) -> None:
    profile = bench.profile()
    s = bench.preset("agentic")
    text = profile.instructions(s) + profile.memory_instructions(s)
    changed = replace(
        s,
        memory_characters=2_500,
        reflection=replace(
            s.reflection, tool_call_budget=17, replay_rollouts=11, prompt_characters=1_234
        ),
    )
    new = profile.instructions(changed) + profile.memory_instructions(changed)
    assert "3,000 characters" in text
    assert "1,234 characters" in new
    assert "4,000 characters" in text
    assert "2,500 characters" in new
    assert "17 tool calls" in new
    assert "11 replay rollouts" in new or "11 rollouts" in new


def test_tutorbench_read_tool_follows_the_batch_size() -> None:
    bench = TutorBench()
    s = bench.preset("agentic")
    one = replace(s, reflection=replace(s.reflection, max_read_batch=1))
    many = replace(s, reflection=replace(s.reflection, max_read_batch=3))
    names = [t["name"] for t in bench.profile().tools(one)]
    assert "read_sample" in names
    assert "read_samples" not in names
    assert "read_samples" in [t["name"] for t in bench.profile().tools(many)]
