from dataclasses import replace

import pytest

from gepagent.domain.settings import Acceptance, ReflectorKind, Settings, Variant


def test_original_preset_is_gepa_as_shipped() -> None:
    s = Settings.preset("original")
    assert s.variant is Variant.ORIGINAL
    assert s.acceptance is Acceptance.STRICT
    assert (s.acceptance_minibatch, s.tie_margin, s.epsilon) == (0, 0.0, 0.0)
    assert (s.stall_limit, s.final_top, s.memory) == (None, 1, False)
    assert s.reflection.kind is ReflectorKind.ONESHOT


def test_agentic_preset_is_the_default() -> None:
    assert Settings.preset("agentic") == Settings()


@pytest.mark.parametrize("variant", list(Variant))
def test_distinct_sampling_is_opt_in_for_new_and_saved_runs(variant: Variant) -> None:
    settings = Settings.preset(variant)
    assert not settings.distinct_sampling
    archived = settings.to_json()
    del archived["distinct_sampling"]
    assert Settings.from_json(archived) == settings
    enabled = settings.with_overrides({"distinct_sampling": "true"})
    assert Settings.from_json(enabled.to_json()).distinct_sampling


def test_overrides_parse_by_type() -> None:
    s = Settings(task={"model": "x", "effort": "low", "tokens": 10}).with_overrides(
        {
            "minibatch": "8",
            "epsilon": "0.5",
            "memory": "false",
            "stall_limit": "none",
            "acceptance": "margin",
            "reflection.max_turns": "none",
            "reflection.tool_call_budget": "12",
            "task.tokens": "20",
        }
    )
    assert (s.minibatch, s.epsilon, s.memory, s.stall_limit) == (8, 0.5, False, None)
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
