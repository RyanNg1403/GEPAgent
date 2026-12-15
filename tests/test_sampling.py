from pathlib import Path

import pytest

from gepagent.application.sampling import PerComponentSampler, SharedSampler
from gepagent.composition import sampler
from gepagent.domain.candidate import Mutation
from gepagent.domain.settings import ComponentSelection, MinibatchStream, Settings
from tests.toy import Item, Toy

POOL = [Item(f"i{k:02d}", "a" if k < 30 else "b") for k in range(40)]


def uses(item: Item) -> tuple[str, ...]:
    return (item.component,)


def _done(component: str, n: int) -> list[Mutation]:
    return [Mutation(f"m{k}", "c0", "pareto", component, []) for k in range(n)]


def test_per_component_draws_only_instances_of_the_component() -> None:
    sampler = PerComponentSampler(POOL, uses, seed=1, minibatch=4, acceptance_minibatch=2)
    batch, held = sampler.draw(0, "b", [])
    assert all(i.component == "b" for i in [*batch, *held])
    assert (len(batch), len(held)) == (4, 2)


def test_each_pass_draws_every_instance_once() -> None:
    sampler = PerComponentSampler(POOL, uses, seed=1, minibatch=5, acceptance_minibatch=1)
    seen: list[str] = []
    for n in range(5):  # 5 draws of 6 = one pass over the 30 instances of a
        batch, held = sampler.draw(n, "a", _done("a", n))
        seen += [i.id for i in [*batch, *held]]
    assert sorted(seen) == sorted(i.id for i in POOL if i.component == "a")


def test_other_components_do_not_advance_a_stream() -> None:
    sampler = PerComponentSampler(POOL, uses, seed=1, minibatch=4, acceptance_minibatch=0)
    assert sampler.draw(3, "a", _done("b", 3)) == sampler.draw(0, "a", [])


def test_shared_stream_advances_every_step_and_is_seeded() -> None:
    sampler = SharedSampler(POOL, seed=2, minibatch=4, acceptance_minibatch=4)
    first, second = sampler.draw(0, "a", []), sampler.draw(1, "b", [])
    assert {i.id for i in first[0]}.isdisjoint(i.id for i in second[0])
    assert sampler.draw(0, "a", []) == first
    other = SharedSampler(POOL, seed=3, minibatch=4, acceptance_minibatch=4)
    assert other.draw(0, "a", []) != first


def test_a_small_pool_caps_the_draw() -> None:
    sampler = SharedSampler(POOL[:5], seed=2, minibatch=4, acceptance_minibatch=4)
    batch, held = sampler.draw(0, "a", [])
    assert (len(batch), len(held)) == (4, 1)


@pytest.mark.parametrize("stream", list(MinibatchStream))
def test_distinct_across_passes_and_on_resume(tmp_path: Path, stream: MinibatchStream) -> None:
    bench = Toy(tmp_path)
    pool = [Item(f"i{k:03d}", "a") for k in range(7)]
    settings = Settings(
        seed=2,
        minibatch=3,
        acceptance_minibatch=2,
        component_selection=ComponentSelection.ROUND_ROBIN,
        minibatch_stream=stream,
        distinct_sampling=False,
    )
    legacy = sampler(bench, settings, pool)
    batch, held = legacy.draw(1, "a", _done("a", 1))
    # Freeze the original shuffle boundary, including a repeat within or between batches.
    expected = [6, 3, 3, 4, 2] if stream is MinibatchStream.SHARED else [6, 2, 1, 2, 3]
    assert batch + held == [pool[i] for i in expected]

    enabled = settings.with_overrides({"distinct_sampling": "true"})
    distinct = sampler(bench, enabled, pool)
    assert distinct.draw(0, "a", []) == legacy.draw(0, "a", [])
    seen = []
    for step in range(14):
        batch, held = distinct.draw(step, "a", _done("a", step))
        assert (len(batch), len(held)) == (3, 2)
        assert len({item.id for item in batch + held}) == 5
        seen.extend(batch + held)
    for start in range(0, len(seen), len(pool)):
        assert set(seen[start : start + len(pool)]) == set(pool)
    resumed = sampler(bench, Settings.from_json(enabled.to_json()), list(reversed(pool)))
    assert resumed.draw(11, "a", _done("a", 11)) == (seen[55:58], seen[58:60])


def test_distinct_caps_draw_by_unique_ids() -> None:
    stream = SharedSampler(
        [*POOL[:5], POOL[0]], seed=2, minibatch=4, acceptance_minibatch=4, distinct_sampling=True
    )
    batch, held = stream.draw(1, "a", [])
    assert (len(batch), len(held)) == (4, 1)
    assert set(batch + held) == set(POOL[:5])


def test_distinct_component_stream_without_acceptance() -> None:
    stream = PerComponentSampler(
        POOL, uses, seed=1, minibatch=7, acceptance_minibatch=0, distinct_sampling=True
    )
    batch, held = stream.draw(4, "b", _done("a", 3) + _done("b", 1))
    assert not held
    assert len(set(batch)) == len(batch) == 7
    assert all(item.component == "b" for item in batch)
    assert stream.draw(1, "b", _done("b", 1)) == (batch, held)
    assert stream.draw(0, "missing", []) == ([], [])


def test_draw_for_edits_filters_routed_prompts_and_keeps_coupled_stream() -> None:
    stream = SharedSampler(
        POOL, seed=2, minibatch=4, acceptance_minibatch=6, distinct_sampling=True
    )
    batch, held_all = stream.draw(0, "*", [])
    batch_ids = [i.id for i in batch]

    # Coupled task: every item uses all prompts -> matches standard SharedSampler held slice
    coupled = stream.draw_for_edits(0, ["a"], batch_ids, lambda _: ("a", "b"))
    assert coupled == held_all

    # Routed task: only items using edited prompt 'b' are drawn, disjoint from batch
    routed_b = stream.draw_for_edits(0, ["b"], batch_ids, uses)
    assert len(routed_b) == 6
    assert all(i.component == "b" for i in routed_b)
    assert {i.id for i in routed_b}.isdisjoint(batch_ids)
    # Deterministic
    assert stream.draw_for_edits(0, ["b"], batch_ids, uses) == routed_b
