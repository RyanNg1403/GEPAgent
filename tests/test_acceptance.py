import pytest

from gepagent.domain.acceptance import FixedMargin, PairedTTest, StrictImprovement

IDS = ["a", "b", "c", "d"]


def test_strict_needs_a_higher_sum() -> None:
    parent = dict.fromkeys(IDS, 0.5)
    assert StrictImprovement().decide(parent, {**parent, "a": 0.6}, IDS).accepted
    assert not StrictImprovement().decide(parent, dict(parent), IDS).accepted


def test_rules_pair_only_shared_ids() -> None:
    parent = {"a": 0.0, "b": 1.0}
    child = {"a": 1.0, "c": 0.0}
    check = StrictImprovement().decide(parent, child, IDS)
    assert check.n == 1
    assert check.delta == pytest.approx(1.0)


def test_no_shared_ids_rejects() -> None:
    for rule in (StrictImprovement(), FixedMargin(0.0), PairedTTest()):
        check = rule.decide({"a": 0.0}, {"b": 1.0}, IDS)
        assert not check.accepted
        assert check.delta is None


def test_fixed_margin_is_strict() -> None:
    parent = dict.fromkeys(IDS, 0.5)
    child = dict.fromkeys(IDS, 0.6)
    assert FixedMargin(0.05).decide(parent, child, IDS).accepted
    assert not FixedMargin(0.1).decide(parent, child, IDS).accepted


def test_t_test_rejects_a_noisy_gain() -> None:
    parent = dict.fromkeys(IDS, 0.5)
    child = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.3}  # mean gain +0.075, large spread
    check = PairedTTest(0.05).decide(parent, child, IDS)
    assert check.delta == pytest.approx(0.075)
    assert not check.accepted
    assert check.threshold is not None
    assert check.delta is not None
    assert check.threshold > check.delta


def test_t_test_accepts_a_steady_gain() -> None:
    parent = dict.fromkeys(IDS, 0.5)
    child = {"a": 0.6, "b": 0.61, "c": 0.59, "d": 0.6}
    assert PairedTTest(0.05).decide(parent, child, IDS).accepted


def test_t_test_with_one_pair_needs_any_gain() -> None:
    check = PairedTTest().decide({"a": 0.2}, {"a": 0.3}, ["a"])
    assert check.accepted
    assert check.threshold == 0.0


def test_describe_texts() -> None:
    check = PairedTTest(0.05).decide(dict.fromkeys(IDS, 0.5), dict.fromkeys(IDS, 0.6), IDS)
    assert PairedTTest(0.05).describe(check).startswith("paired t-test threshold of 0.000")
    assert "one-sided 95%" in PairedTTest(0.05).describe(check)
    assert StrictImprovement().describe(check) == "acceptance margin of 0.0"
