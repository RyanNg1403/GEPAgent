import pytest

from gepagent.domain.stats import t_critical, upper_tail


@pytest.mark.parametrize(
    ("df", "alpha", "expected"),
    [(1, 0.05, 6.313752), (19, 0.05, 1.729133), (39, 0.05, 1.684875), (10, 0.01, 2.763769)],
)
def test_t_critical_matches_tables(df: int, alpha: float, expected: float) -> None:
    assert t_critical(df, alpha) == pytest.approx(expected, abs=1e-5)


def test_upper_tail_at_zero_is_half() -> None:
    assert upper_tail(0.0, 7) == pytest.approx(0.5)


@pytest.mark.parametrize(("df", "alpha"), [(0, 0.05), (5, 0.0), (5, 0.5)])
def test_t_critical_rejects_bad_input(df: int, alpha: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        t_critical(df, alpha)
