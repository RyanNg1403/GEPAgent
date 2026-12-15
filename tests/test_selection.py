import random

from gepagent.domain.candidate import Mutation
from gepagent.domain.selection import (
    ParetoSelector,
    best_by_mean,
    fronts,
    pareto_front,
    round_robin_index,
)

SCORES = {
    "c0": {"x": 0.5, "y": 0.5, "z": 0.5},
    "m1": {"x": 0.9, "y": 0.4, "z": 0.5},
    "m2": {"x": 0.85, "y": 0.6, "z": 0.1},
    "m3": {"x": 0.1, "y": 0.1, "z": 0.1},
}


def test_fronts_with_exact_and_additive_epsilon_dominance() -> None:
    assert fronts(SCORES, 0.0)["x"] == {"m1"}
    assert fronts(SCORES, epsilon_dominance=0.05)["x"] == {"m1", "m2"}
    assert fronts(SCORES, 0.0)["z"] == {"c0", "m1"}


def test_pareto_front_drops_covered_candidates() -> None:
    # c0 is best only on z, where m1 is best too, so m1 covers c0. m3 is never best.
    assert pareto_front(SCORES, 0.0) == {"m1", "m2"}


def test_best_by_mean_breaks_ties_by_id() -> None:
    assert best_by_mean({"b": {"x": 1.0}, "a": {"x": 1.0}, "c": {"x": 0.0}}, 2) == ["a", "b"]


def test_selector_is_seeded_and_labels_the_rule() -> None:
    selector = ParetoSelector(0.0, 0.0, 1)
    picks = {selector.select(SCORES, random.Random(f"s-{n}")) for n in range(50)}
    assert {by for _, by in picks} == {"pareto"}
    assert {cid for cid, _ in picks} <= {"m1", "m2"}
    assert selector.select(SCORES, random.Random(1)) == selector.select(SCORES, random.Random(1))


def test_best_mean_probability_one_always_takes_the_best_mean() -> None:
    selector = ParetoSelector(0.0, 1.0, 1)
    assert selector.select(SCORES, random.Random(3)) == ("m1", "best_mean")  # mean 0.6


def _m(mid: str, parent: str, accepted: bool) -> Mutation:
    return Mutation(mid, parent, "pareto", "a", [], accepted=accepted)


def test_round_robin_pointers_follow_gepa() -> None:
    assert round_robin_index([], "c0", 2) == 0
    history = [_m("m1", "c0", True)]  # c0 moves to 1; m1 inherits 1
    assert round_robin_index(history, "c0", 2) == 1
    assert round_robin_index(history, "m1", 2) == 1
    history.append(_m("m2", "m1", False))  # m1 moves to 0; m2 rejected keeps nothing
    assert round_robin_index(history, "m1", 2) == 0
    assert round_robin_index(history, "m2", 2) == 0
