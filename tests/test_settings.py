from dataclasses import replace

import pytest

from gepagent.domain.settings import (
    Acceptance,
    ComponentSelection,
    MinibatchStream,
    ReflectorKind,
    Settings,
    Variant,
)


def test_original_preset_is_gepa_as_shipped() -> None:
    s = Settings.preset("original")
    assert s.variant is Variant.ORIGINAL
    assert s.acceptance is Acceptance.STRICT
    assert (s.acceptance_minibatch, s.epsilon_dominance, s.best_mean_probability) == (0, 0.0, 0.0)
    assert (s.stall_limit, s.memory) == (None, False)
    assert s.reflection.kind is ReflectorKind.ONESHOT


def test_agentic_preset_is_the_default() -> None:
    assert Settings.preset("agentic") == Settings()


def test_distinct_sampling_and_component_selection_defaults_and_archives() -> None:
    orig = Settings.preset(Variant.ORIGINAL)
    agent = Settings.preset(Variant.AGENTIC)
    assert orig.component_selection is ComponentSelection.ROUND_ROBIN
    assert not orig.distinct_sampling
    assert agent.component_selection is ComponentSelection.MULTI
    assert agent.distinct_sampling
    assert agent.minibatch_stream is MinibatchStream.SHARED

    # Archived JSON missing newer keys loads as legacy round-robin, non-distinct, per_component
    archived = agent.to_json()
    for key in ("component_selection", "distinct_sampling", "minibatch_stream"):
        del archived[key]
    loaded = Settings.from_json(archived)
    assert loaded.component_selection is ComponentSelection.ROUND_ROBIN
    assert not loaded.distinct_sampling
    assert loaded.minibatch_stream is MinibatchStream.PER_COMPONENT

    # GEPAgent still allows round-robin via override
    rr = agent.with_overrides({"component_selection": "round_robin", "distinct_sampling": "false"})
    assert rr.component_selection is ComponentSelection.ROUND_ROBIN
    assert not rr.distinct_sampling
    assert Settings.from_json(rr.to_json()) == rr


def test_overrides_parse_by_type() -> None:
    s = Settings(task={"model": "x", "effort": "low", "tokens": 10}).with_overrides(
        {
            "minibatch": "8",
            "best_mean_probability": "0.5",
            "memory": "false",
            "stall_limit": "none",
            "acceptance": "margin",
            "reflection.max_turns": "none",
            "reflection.tool_call_budget": "12",
            "task.tokens": "20",
        }
    )
    assert (s.minibatch, s.best_mean_probability, s.memory, s.stall_limit) == (8, 0.5, False, None)
    assert s.acceptance is Acceptance.MARGIN
    assert (s.reflection.max_turns, s.reflection.tool_call_budget) == (None, 12)
    assert s.task["tokens"] == 20


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("no_such", "1", KeyError),
        ("task.no_such", "1", KeyError),
        ("memory", "yes", ValueError),
        ("minibatch", "x", ValueError),
    ],
)
def test_bad_overrides_fail(key: str, value: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        Settings(task={"model": "x"}).with_overrides({key: value})


def test_json_round_trip() -> None:
    s = replace(Settings.preset("original"), task={"model": "m"}, usd_budget=3.5)
    assert Settings.from_json(s.to_json()) == s
