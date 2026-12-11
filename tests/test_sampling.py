from dataclasses import dataclass

from gepagent.application.sampling import PerComponentSampler, SharedSampler
from gepagent.domain.candidate import Mutation


@dataclass(frozen=True)
class Item:
    id: str
    component: str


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
