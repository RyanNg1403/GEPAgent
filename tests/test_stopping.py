from gepagent.domain.candidate import Mutation
from gepagent.domain.stopping import FirstOf, MaxSteps, Progress, RolloutBudget, StallLimit, stall


def _m(best: float | None) -> Mutation:
    return Mutation("m", "c0", "pareto", "a", [], best_pareto_mean=best)


def test_stall_counts_since_the_last_rise() -> None:
    assert stall([]) == 0
    assert stall([_m(0.4), _m(0.5), _m(0.5), _m(0.45)]) == 2
    assert stall([_m(0.4), _m(None), _m(0.41)]) == 0


def test_first_rule_that_fires_names_the_reason() -> None:
    rule = FirstOf((RolloutBudget(100), StallLimit(2), MaxSteps(10)))
    flat = [_m(0.5), _m(0.5), _m(0.5)]
    assert rule.reason(Progress(10, flat[:1])) is None
    assert rule.reason(Progress(10, flat)) == "stall"
    assert rule.reason(Progress(100, flat)) == "rollout_budget"
    assert MaxSteps(3).reason(Progress(0, flat)) == "max_steps"
