import pytest

from gepagent.domain.candidate import Candidate, Mutation


def test_delta_uses_the_deciding_minibatch() -> None:
    m = Mutation("m1", "c0", "pareto", "a", ["x", "y"])
    m.parent_scores, m.child_scores = {"x": 0.2, "y": 0.4}, {"x": 0.6, "y": 0.4}
    assert m.delta == pytest.approx(0.2)
    m.acceptance = ["u", "v"]
    m.parent_acceptance, m.child_acceptance = {"u": 0.5, "v": 0.5}, {"u": 0.4}
    assert m.delta == pytest.approx(-0.1)  # only u is paired


def test_mutation_round_trip_ignores_extra_fields() -> None:
    m = Mutation("m1", "c0", "pareto", "a", ["x"], accepted=True, outcome="accepted")
    assert Mutation.from_json(m.to_json()) == m


def test_child_changes_one_component() -> None:
    seed = Candidate("c0", None, {"a": "A", "b": "B"})
    child = seed.child("m1", "b", "B2", "why")
    assert child.prompts == {"a": "A", "b": "B2"}
    assert (child.parent_id, child.component, child.reason) == ("c0", "b", "why")
    assert Candidate.from_json(child.to_json()) == child
